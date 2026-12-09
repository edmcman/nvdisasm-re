from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest

from research import shape_mechanisms, shape_mechanisms_corpus
from sass.semantics import bitvec, ordered
from sass.shapes import index
from sass.symbolic import execute, normal


def test_guarded_padding():
    x = bitvec.param("tid.x", 32)
    col = bitvec.op("urem", x, bitvec.const(6, 32))
    p = normal.Poly.atom(x)
    row = normal.quotient(p, 6)
    column = p - row.scale(6)
    active = x < 18
    cases = [(row.scale(16), active & (col == 0)), (row.scale(16) + column.scale(4) - normal.Poly.constant(4), active & (col > 0) & (col < 5)),
             (row.scale(16) + normal.Poly.constant(12), active & (col == 5))]
    accesses = tuple(index.Index(0x10, "load", 32, 1, offset, c, None, ()) for offset, c in cases)
    accesses += (index.Index(0x20, "store", 32, 0, normal.readable(x * 4), active, None, ()),)
    k = index.Kernel("pad", (8, 8), accesses, (), (), 32)
    result = shape_mechanisms.guarded(k, {"tid.x": 32})
    assert result["arguments"][1]["dims"] == [3, 4]
    assert result["arguments"][0]["dims"] == [3, 6]
    assert result["active_cases"] == 36
    unguarded = replace(k, indices=tuple(replace(i, condition=normal.TRUE) for i in accesses))
    with pytest.raises(shape_mechanisms.Refused, match="negative"):
        shape_mechanisms.guarded(unguarded, {"tid.x": 32})


def products(m=2, n=3, k=4):
    out = defaultdict(list)
    for i in range(m):
        for j in range(n):
            out[shape_mechanisms.Source(2, i * n + j)] = [(shape_mechanisms.Source(0, i * k + z), shape_mechanisms.Source(1, z * n + j)) for z in range(k)]
    return out


def test_contraction_layouts():
    result = shape_mechanisms.contraction(products())
    assert {a: v["dims"] for a, v in result["arguments"].items()} == {0: [2, 4], 1: [4, 3], 2: [2, 3]}
    assert result["products"] == 24


def test_contraction_rejects_changed_pairing():
    triples = products()
    last = triples[shape_mechanisms.Source(2, 5)]
    last[0], last[1] = (last[0][0], last[1][1]), (last[1][0], last[0][1])
    with pytest.raises(shape_mechanisms.Refused, match="pairing changes"):
        shape_mechanisms.contraction(triples)


def test_contraction_rejects_repeated_product():
    triples = products()
    terms = next(iter(triples.values()))
    terms.append(terms[0])
    with pytest.raises(shape_mechanisms.Refused, match="repeated"):
        shape_mechanisms.contraction(triples)


def shared_fixture():
    x, i = bitvec.param("tid.x", 32), bitvec.param("i.0x10", 32)
    args = [bitvec.param(f"arg{n}", 64) for n in range(3)]
    a, b, sa, sb, h = (bitvec.param(n, 32) for n in ("global_a", "global_b", "shared_a", "shared_b", "h.0x10.R0"))
    accesses = [
        execute.Access(0x11, "", "load", "ram", 32, args[0] + bitvec.zext(i * 4, 64), normal.TRUE, (0x10,), a),
        execute.Access(0x12, "", "load", "ram", 32, args[1] + bitvec.zext(i * 8 + x * 4, 64), normal.TRUE, (0x10,), b),
        execute.Access(0x30, "", "store", "shared", 32, bitvec.const(0, 32), x == 0, (0x10,), a),
        execute.Access(0x40, "", "store", "shared", 32, x * 4 + 4, normal.TRUE, (0x10,), b),
        execute.Access(0x60, "", "load", "shared", 32, bitvec.const(0, 32), normal.TRUE, (0x10,), sa),
        execute.Access(0x70, "", "load", "shared", 32, x * 4 + 4, normal.TRUE, (0x10,), sb),
        execute.Access(0x90, "", "store", "ram", 32, args[2] + bitvec.zext(x * 4, 64), normal.TRUE, (), bitvec.ffma(sa, sb, h))]
    kernel = SimpleNamespace(trips=[execute.Trips(0x10, None, normal.Poly.constant(2), normal.TRUE)],
                             image={"parameters": [{}, {}, {}]}, info={0x10: SimpleNamespace(init={h: bitvec.const(0, 32)})},
                             sems={pc: SimpleNamespace(text="BAR.SYNC 0x0", body=ordered.Block()) for pc in (0x20, 0x50)})
    return kernel, accesses


def test_shared_provenance():
    kernel, accesses = shared_fixture()
    result = shape_mechanisms.shared(kernel, accesses, {"tid.x": 2})
    assert {a: v["dims"] for a, v in result["arguments"].items()} == {0: [2], 1: [2, 2], 2: [2]}
    assert result["products"] == 4
    assert result["direct_global_operand_pairs"] == 0
    assert result["forwarded_scalars"] == 8


@pytest.mark.parametrize("fault", ["barrier", "writers", "uninitialized"])
def test_shared_rejects_invalid_provenance(fault):
    kernel, accesses = shared_fixture()
    match fault:
        case "barrier":
            kernel.sems.pop(0x50)
            reason = "no synchronized producer"
        case "writers":
            accesses[2] = replace(accesses[2], condition=normal.TRUE)
            reason = "overlapping shared writers"
        case "uninitialized":
            accesses[5] = replace(accesses[5], address=bitvec.const(1000, 32))
            reason = "no synchronized producer"
    with pytest.raises(shape_mechanisms.Refused, match=reason):
        shape_mechanisms.shared(kernel, accesses, {"tid.x": 2})


def test_scalar_provenance_slices():
    a, b = bitvec.param("a", 32), bitvec.param("b", 32)
    assert shape_mechanisms.word(bitvec.concat(b, a), 32) == (b, 0)
    with pytest.raises(shape_mechanisms.Refused, match="spans concatenated"):
        shape_mechanisms.word(bitvec.concat(bitvec.param("a16", 16), bitvec.param("b16", 16)))


def test_launch_consensus():
    a, b = {0: dict(dims=[4, 8])}, {0: dict(dims=[2, 16])}
    good, different = dict(arguments=a), dict(arguments=b)
    invalid = dict(refused="overlapping shared writers")
    unsupported = dict(refused="time budget exceeded")
    assert shape_mechanisms_corpus.consensus([good, good]) == a
    assert shape_mechanisms_corpus.consensus([good, different]) is None
    assert shape_mechanisms_corpus.consensus([good, invalid]) is None
    assert shape_mechanisms_corpus.consensus([good, invalid], True) == a
    assert shape_mechanisms_corpus.consensus([good, unsupported], True) is None


def test_corpus_policy_retains_regressions():
    before, enumerated, shared = ({0: dict(dims=dims, dtype="f32")} for dims in ([4, 8], [32], [2, 16]))
    predictions = shape_mechanisms_corpus.predictions(before, enumerated, shared)
    assert predictions["combined"] == shared
    assert predictions["guarded"] == enumerated
    assert shape_mechanisms_corpus.predictions(before, None, None)["combined"] == before


def test_enumeration_refuses_memory_dependent_condition():
    address = bitvec.const(0, 64)
    access = index.Index(0x10, "load", 32, 0, normal.Poly.atom(bitvec.param("tid.x", 32)).scale(4),
                         bitvec.load("ram", address, 32) == 0, None, ())
    k = index.Kernel("gather", (8,), (access,), (), (), 2)
    with pytest.raises(shape_mechanisms.Refused, match="memory-dependent"):
        shape_mechanisms_corpus.enumerate_view(k, {"tid.x": 2})


def test_corpus_summary_counts_gains_and_losses():
    modes = shape_mechanisms_corpus.MODES
    arguments = [dict(arg=0, modes={m: dict(score="exact" if m == "baseline" else "finer") for m in modes}),
                 dict(arg=1, modes={m: dict(score="wrong" if m == "baseline" else "exact") for m in modes}),
                 dict(arg=2, excluded="no_oracle")]
    records = [dict(corpus="sm_90", file="a.cubin", kernel="k", attempts={"guarded": [], "shared": []},
                    accepted={"guarded": False, "shared": False}, arguments=arguments),
               dict(corpus="sm_90", file="b.cubin", kernel="k", unsupported="call")]
    result = shape_mechanisms_corpus.summary(records)
    assert result["totals"]["sm_90"]["combined"] == {"exact": 1, "finer": 1, "no_oracle": 1, "unsupported kernels": 1}
    assert result["transitions"]["combined"] == {"exact -> finer": 1, "wrong -> exact": 1}
