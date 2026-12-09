"""Bounded experiments with guarded access views and synchronized shared-memory provenance."""
import argparse
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import permutations, product
from math import prod
from pathlib import Path
from unittest.mock import patch

from sass.check import shapes, vine
from sass.decode import cubin
from sass.semantics import bitvec, evaluate, ordered
from sass.shapes import digits, index, layout, types
from sass.symbolic import execute, normal


class Refused(Exception): pass


def ev(e, env, memo=None): return evaluate.evaluate(e, evaluate.State(), env, memo)


def sources():
    return {str(Path(m.__file__).relative_to(Path(__file__).resolve().parents[1])): sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (shapes, vine, cubin, bitvec, evaluate, digits, index, layout, types, execute, normal)}


def attempt(f, *args, **kwargs):
    try: return f(*args, **kwargs)
    except Refused as e: return dict(refused=str(e))


def points(limits, cap=100_000):
    if prod(limits.values()) > cap: raise Refused("finite domain exceeds budget")
    return (dict(zip(limits, values)) for values in product(*(range(n) for n in limits.values())))


def candidates(host, cu, name, pointers):
    options = []
    def capture(*args):
        options.extend(permutations(*args))
        return options
    with patch.object(vine, "permutations", capture): known = vine.launch(host, cu, name, pointers)
    if known: return [known]
    found = set()
    for choice in options:
        with patch.object(vine, "permutations", lambda *args: [choice]):
            if launch := vine.launch(host, cu, name, pointers): found.add(tuple(launch.items()))
    if not found: raise Refused("launch unavailable")
    return [dict(c) for c in sorted(found)]


def guarded(k, limits, constants=None):
    split = digits.Digits([i.offset for i in k.indices])
    element = {arg: min(i.width for i in k.indices if i.arg == arg) // 8 for arg in {i.arg for i in k.indices}}
    strides, offsets = defaultdict(set), defaultdict(set)
    for i in k.indices:
        terms = split.terms(i.offset)
        if terms.rest.terms: raise Refused("index has non-digit terms")
        for s, _ in terms.digits:
            if not s.is_constant() or s.terms.get((), 0) % element[i.arg]: raise Refused("nonconstant or unaligned stride")
            strides[i.arg].add(abs(s.terms.get((), 0) // element[i.arg]))
    checked = 0
    for env in points(limits):
        env |= constants or {}
        memo = {}
        for i in k.indices:
            if ev(i.condition, env, memo):
                offset = bitvec.signed(ev(i.offset.expr(normal.WIDE), env, memo), normal.WIDE)
                if offset < 0 or offset % element[i.arg]: raise Refused("negative or unaligned access")
                offsets[i.arg].update(range(offset // element[i.arg], (offset + i.width // 8) // element[i.arg]))
                checked += 1
    out = {}
    for arg, ss in strides.items():
        if not offsets[arg]: raise Refused("view is never reached")
        ss = sorted(ss)
        if not ss or ss[0] != 1 or any(b % a for a, b in zip(ss, ss[1:])): raise Refused("strides do not form a radix chain")
        coords = [tuple((v // s) % (ss[j + 1] // s) if j + 1 < len(ss) else v // s for j, s in enumerate(ss)) for v in offsets[arg]]
        lo = [min(c[j] for c in coords) for j in range(len(ss))]
        ext = [max(c[j] for c in coords) + 1 for j in range(len(ss))]
        if any(lo): raise Refused("view has nonzero origin")
        out[arg] = dict(dims=list(reversed(ext)), strides=list(reversed(ss)), distinct_elements=len(offsets[arg]),
                        dense=len(offsets[arg]) == prod(ext))
    return dict(arguments=out, active_cases=checked)


def baseline(k, limits):
    s = types.signature(k)
    env = {"n" + d: n for d, n in limits.items()}
    return {a.arg: dict(dims=[types.value(e, env) for _, e in a.dims], text=[t for t, _ in a.dims], dtype=a.dtype) for a in s.arguments}


@dataclass(frozen=True, order=True)
class Source:
    arg: int
    element: int


def word(e, lo=0):
    if lo < 0 or lo + 32 > e.w: raise Refused("scalar slice is outside its value")
    match e.op:
        case "extract": return word(e.args[0], lo + e.args[2])
        case "concat":
            for part in reversed(e.args):
                if lo + 32 <= part.w: return word(part, lo)
                if lo < part.w: raise Refused("scalar spans concatenated values")
                lo -= part.w
    return e, lo


def matrix_view(matrix):
    sizes = len(matrix), len(matrix[0])
    strides = [(matrix[1][0] - matrix[0][0]) if sizes[0] > 1 else None,
               (matrix[0][1] - matrix[0][0]) if sizes[1] > 1 else None]
    if matrix[0][0] != 0 or any(matrix[i][j] != (strides[0] or 0) * i + (strides[1] or 0) * j
                              for i in range(sizes[0]) for j in range(sizes[1])):
        raise Refused("contraction has a non-affine storage view")
    axes = sorted(((s, n) for s, n in zip(strides, sizes) if n > 1))
    span = 1
    for s, n in axes:
        if s != span: raise Refused("contraction storage is not dense")
        span *= n
    return dict(dims=[n for _, n in reversed(axes)], strides=[s for s, _ in reversed(axes)], distinct_elements=span, dense=True, dtype="f32")


def contraction(triples):
    roles = {(a.arg, b.arg, c.arg) for c, pairs in triples.items() for a, b in pairs}
    if len(roles) != 1: raise Refused("inconsistent contraction operands")
    aa, bb, cc = next(iter(roles))
    by = {}
    for c, pairs in triples.items():
        if len(pairs) != len(set(pairs)): raise Refused("repeated reduction product")
        x, y = frozenset(a.element for a, _ in pairs), frozenset(b.element for _, b in pairs)
        if len(x) != len(y) or len(x) != len(pairs): raise Refused("reduction is not bijective")
        if (x, y) in by: raise Refused("several outputs have identical operand sets")
        by[x, y] = c.element, {(a.element, b.element) for a, b in pairs}
    rows = sorted({x for x, _ in by}, key=min)
    cols = sorted({y for _, y in by}, key=min)
    if len(by) != len(rows) * len(cols): raise Refused("outputs do not form a Cartesian product")
    ref = sorted(by[rows[0], cols[0]][1])
    if any(len(pairs) != len(ref) for _, pairs in by.values()): raise Refused("unequal reduction lengths")
    amaps = [dict((b, a) for a, b in by[row, cols[0]][1]) for row in rows]
    bmaps = [dict(by[rows[0], col][1]) for col in cols]
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            expected = {(amaps[i][b], bmaps[j][a]) for a, b in ref}
            if by[row, col][1] != expected: raise Refused("reduction pairing changes across outputs")
    a = [[m[b] for _, b in ref] for m in amaps]
    b = [[m[x] for m in bmaps] for x, _ in ref]
    c = [[by[row, col][0] for col in cols] for row in rows]
    return dict(arguments={arg: matrix_view(mat) for arg, mat in ((aa, a), (bb, b), (cc, c))},
                contraction=dict(rows=len(rows), columns=len(cols), reduction=len(ref)), products=sum(map(len, triples.values())))


def shared(kernel, accesses, limits, witness=None):
    if len(kernel.trips) != 1 or (t := kernel.trips[0]).n is None or not t.n.is_constant():
        raise Refused("experiment requires one counted loop")
    count = t.n.terms.get((), 0)
    if not 0 < count <= 64: raise Refused("loop exceeds finite budget")
    solve = execute.counted(kernel.trips)
    read = lambda e: normal.readable(solve(e)).expr(normal.WIDE)
    conditions = {a: solve(a.condition) for a in accesses}
    addresses = {a: read(a.address) for a in accesses}
    loads = {a.value: a for a in accesses if a.kind == "load"}
    globals = {}
    for a in accesses:
        if a.space != "ram": continue
        p = normal.readable(solve(a.address))
        bases = [x for (m, c) in p.terms.items() if c == 1 and len(m) == 1 and (x := m[0]).op == "param" and re.fullmatch(r"arg\d+", x.args[0])]
        if len(bases) != 1: raise Refused("global access has no unique parameter base")
        globals[a] = int(bases[0].args[0][3:])
    barriers = [pc for pc, s in kernel.sems.items() if s.text == "BAR.SYNC 0x0"]
    shared_accesses = [a for a in accesses if a.space == "shared"]
    if not barriers: raise Refused("no full-block barriers")
    if not shared_accesses or any(a.loops != (t.header,) for a in shared_accesses): raise Refused("shared accesses are outside one loop")
    first, last = min(a.pc for a in shared_accesses), max(a.pc for a in shared_accesses)
    if any(isinstance(st, ordered.Transfer) for pc, s in kernel.sems.items() if first <= pc <= last
           for st in ordered.linearize(s.body)):
        raise Refused("branch inside shared phase")
    events = sorted([(pc, None) for pc in barriers if t.header <= pc <= last] + [(a.pc, a) for a in shared_accesses], key=lambda x: x[0])
    init = {h: v for info in kernel.info.values() for h, v in info.init.items()}

    def chain(e):
        match e.op:
            case "nanresult": return chain(e.args[0])
            case "ffma" if e.w == 32: return chain(e.args[2]) + [(word(e.args[0]), word(e.args[1]))]
            case "const" if bitvec.value(e) == 0: return []
            case "param" if e in init and bitvec.is_const(init[e], 0): return []
        raise Refused("output is not an f32 FMA reduction initialized to zero")

    outputs = {a: [chain(bitvec.extract(a.value, lo + 31, lo)) for lo in range(0, a.width, 32)]
               for a in accesses if a.space == "ram" and a.kind == "store"}
    if any(a.loops for a in outputs): raise Refused("output store is inside the reduction loop")
    if any(not xs for lanes in outputs.values() for xs in lanes): raise Refused("empty reduction")
    grid = {k: v for k, v in limits.items() if k.startswith("ctaid.")}
    block = {k: v for k, v in limits.items() if k.startswith("tid.")}
    if prod(limits.values()) * count > 100_000: raise Refused("launch exceeds finite budget")
    special = {p.args[0] for a in accesses for e in (addresses[a], conditions[a]) for p in bitvec.leaves(e)
               if p.args[0].startswith("SR_")}
    if any(not s.startswith("SR_CgaCtaId@") for s in special): raise Refused("unknown special register")
    initial = {k: 0 for k in special} | {k + d: 0 for k in ("tid.", "ctaid.") for d in "xyz"}
    initial |= {"n" + k: v for k, v in limits.items()} | {f"arg{i}": 0 for i in range(len(kernel.image["parameters"]))}
    exact_addresses = {a: solve(a.address) for a in accesses}
    triples, forwarded, zeros, checks = defaultdict(list), 0, 0, 0
    for cta in points(grid):
        for iteration in range(count):
            envs = [initial | cta | thread | {f"i.{t.header:#x}": iteration} for thread in points(block)]
            memos = [{} for _ in envs]
            memory, pending, observed = {}, {}, {}
            checked = set()

            def address(a, j):
                nonlocal checks
                env, memo = envs[j], memos[j]
                out = ev(addresses[a], env, memo)
                if (a, j) not in checked:
                    if ev(exact_addresses[a], env, memo) != out % (1 << a.address.w): raise Refused("readable address disagrees with exact address")
                    checks += 1
                    checked.add((a, j))
                return out

            def origin(e, lo, j):
                e, lo = word(e, lo)
                env, memo = envs[j], memos[j]
                if e in loads:
                    a = loads[e]
                    if lo % 32 or lo + 32 > a.width: raise Refused("unaligned scalar provenance")
                    if not ev(conditions[a], env, memo): raise Refused("use of a predicated-off load")
                    if a.space == "shared": return observed[j, a.pc, lo // 32]
                    byte = address(a, j) + lo // 8
                    if byte % 4: raise Refused("unaligned global scalar")
                    return Source(globals[a], byte // 4)
                match e.op:
                    case "const" if (bitvec.value(e) >> lo) & bitvec.mask(32) == 0: return None
                    case "ite": return origin(e.args[1 if ev(e.args[0], env, memo) else 2], lo, j)
                raise Refused("shared value is not a copied global scalar or zero")

            for _, a in events:
                if a is None:
                    memory.update(pending)
                    pending = {}
                    continue
                for j, (env, memo) in enumerate(zip(envs, memos)):
                    if not ev(conditions[a], env, memo): continue
                    at_base = address(a, j)
                    for lane in range(a.width // 32):
                        at = at_base + 4 * lane
                        match a.kind:
                            case "store":
                                if at in pending: raise Refused("overlapping shared writers")
                                pending[at] = origin(a.value, lane * 32, j)
                            case "load":
                                if at in pending or at not in memory: raise Refused("shared load has no synchronized producer")
                                observed[j, a.pc, lane] = memory[at]
                                forwarded += memory[at] is not None
                                zeros += memory[at] is None
                            case _: raise Refused("unsupported shared access")
            for a, lanes in outputs.items():
                for j, (env, memo) in enumerate(zip(envs, memos)):
                    if not ev(conditions[a], env, memo): continue
                    for lane, terms in enumerate(lanes):
                        out = Source(globals[a], address(a, j) // 4 + lane)
                        for x, y in terms:
                            aa, bb = origin(*x, j), origin(*y, j)
                            if aa is None or bb is None: continue
                            if aa.arg == bb.arg: raise Refused("both contraction factors come from one argument")
                            triples[out].append(tuple(sorted((aa, bb))))
    if not triples: raise Refused("no contraction products")
    if witness is not None: witness.update(triples)
    direct = layout.pairs([a.value for a in outputs], {id(a.value) for a in globals if a.kind == "load"})
    return contraction(triples) | dict(forwarded_scalars=forwarded, zero_scalars=zeros, barriers=barriers,
                                      loop_iterations=count, exact_address_checks=checks, direct_global_operand_pairs=len(direct))


def validate_padding(model, accesses, k, limits):
    mode, pad = {"ReplicationPad2d": ("replicate", 1), "ReflectionPad2d": ("reflect", 1), "ZeroPad2d": ("zero", 2)}[model]
    side = 16 + 2 * pad
    bases = {f"arg{i}": (i + 1) << 28 for i in range(2)}
    checked = 0
    for p in points(limits):
        env = {"ctaid.x": 0, "tid.x": 0} | bases | p
        flat = env["ctaid.x"] * limits["tid.x"] + env["tid.x"]
        expected = []
        if flat < 3 * side * side:
            channel, rem = divmod(flat, side * side)
            row, col = (v - pad for v in divmod(rem, side))
            expected.append(("store", bases["arg0"] + 4 * flat, 32))
            match mode:
                case "replicate": row, col = (max(0, min(15, v)) for v in (row, col))
                case "reflect": row, col = (reflected(v) for v in (row, col))
            if 0 <= row < 16 and 0 <= col < 16:
                expected.append(("load", bases["arg1"] + 4 * (channel * 256 + row * 16 + col), 32))
        memo = {}
        actual = [(a.kind, ev(a.address, env, memo), a.width) for a in accesses if a.space == "ram" and ev(a.condition, env, memo)]
        indices = [(i.kind, bases[f"arg{i.arg}"] + bitvec.signed(ev(i.offset.expr(normal.WIDE), env, memo), normal.WIDE), i.width)
                   for i in k.indices if ev(i.condition, env, memo)]
        assert Counter(actual) == Counter(expected), (model, p, actual, expected)
        assert Counter(indices) == Counter(expected), (model, p, indices, expected)
        checked += len(actual)
    return dict(threads=prod(limits.values()), exact_accesses_checked=checked, readable_accesses_checked=checked)


def reflected(v):
    match v:
        case v if v < 0: return -v
        case v if v >= 16: return 30 - v
        case _: return v


def validate_matmul(triples, truth, names):
    aa, bb, cc = next(iter({(a.arg, b.arg, c.arg) for c, pairs in triples.items() for a, b in pairs}))
    m, k = truth[names[aa]][0]
    bk, n = truth[names[bb]][0]
    assert bk == k and truth[names[cc]][0] == [m, n]
    assert {c.element for c in triples} == set(range(m * n))
    for c, pairs in triples.items():
        row, col = divmod(c.element, n)
        expected = {(Source(aa, row * k + j), Source(bb, j * n + col)) for j in range(k)}
        assert len(pairs) == k and set(pairs) == expected, c
    return dict(outputs_checked=m * n, multiplication_terms_checked=m * n * k)


def run(root, corpus, model, name, mechanism):
    source_hashes = sources()
    path = root / corpus / f"{model}.cubin"
    host, cu = ((path.parent / f"{model}{suffix}").read_text() for suffix in (".host.c", ".cu"))
    data = path.read_bytes()
    start = time.perf_counter()
    kernel = execute.Kernel(cubin.kernel_image(data, name))
    accesses = kernel.run()
    with patch.object(execute, "analysis", return_value=(accesses, kernel.trips)):
        k = index.kernel(data, name)
    analysis_seconds = time.perf_counter() - start
    launches = candidates(host, cu, name, sum(size == 8 for size in k.parameters))
    reports = []
    for limits in launches:
        start = time.perf_counter()
        before = baseline(k, limits)
        baseline_seconds = time.perf_counter() - start
        start = time.perf_counter()
        witness = {}
        result = attempt(guarded, k, limits) if mechanism == "guarded" else attempt(shared, kernel, accesses, limits, witness)
        elapsed = time.perf_counter() - start
        controls = {}
        match mechanism:
            case "guarded":
                with patch.object(layout, "lattice", lambda values: None): controls["no_unroll_lattice"] = baseline(k, limits)
                unguarded = replace(k, indices=tuple(replace(i, condition=normal.TRUE) for i in k.indices))
                controls["enumeration_without_conditions"] = attempt(guarded, unguarded, limits)
                result["validation"] = validate_padding(model, accesses, k, limits)
            case "shared" if "arguments" in result:
                pc = result["barriers"][-1]
                with patch.dict(kernel.sems, {pc: replace(kernel.sems[pc], text="NOP")}):
                    controls["without_producer_consumer_barrier"] = attempt(shared, kernel, accesses, limits)
                result["validation"] = validate_matmul(witness, shapes.signatures(host).get(re.sub(r"_kernel(_\d+)?$", "", name), {}), shapes.parameters(cu)[name])
        reports.append(dict(launch=limits, baseline=before, baseline_seconds=baseline_seconds,
                            experiment=result, experiment_seconds=elapsed, controls=controls))
    truth = shapes.signatures(host).get(re.sub(r"_kernel(_\d+)?$", "", name), {})
    names = shapes.parameters(cu)[name]
    for r in reports:
        for arguments in (r["baseline"], r["experiment"].get("arguments", {})):
            for arg, a in arguments.items():
                if names[arg] in truth:
                    dims, _ = truth[names[arg]]
                    a["oracle"] = dims
                    a["score"] = shapes.score(a["dims"], dims)
    if sources() != source_hashes: raise RuntimeError("analysis sources changed during the experiment")
    inputs = {suffix: sha256(content).hexdigest() for suffix, content in ((".cubin", data), (".cu", cu.encode()), (".host.c", host.encode()))}
    return dict(corpus=corpus, model=model, kernel=name, source_sha256=source_hashes, input_sha256=inputs,
                analysis_seconds=analysis_seconds, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--mechanism", choices=("guarded", "shared"), default="guarded")
    parser.add_argument("--model")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    targets = [("sm_90", "ReplicationPad2d", "replicate_pad_kernel", "guarded")] if args.mechanism == "guarded" else [
        ("sm_90_opt", "Linear-nobias", "matmul_kernel", "shared")]
    if args.heldout:
        targets += [("sm_90", m, k, "guarded") for m, k in (("ReflectionPad2d", "mirror_pad_kernel"), ("ZeroPad2d", "pad_kernel"))] if args.mechanism == "guarded" else [
            ("sm_90_opt", m, k, "shared") for m, k in (("Linear-Norm-GELU", "matmul_kernel"), ("MLP-Block", "matmul_kernel"),
                                                       ("MLP-Block", "matmul1_kernel"), ("Linear-64-256", "matmul_kernel"))]
    result = [run(args.artifacts, c, m, n, method) for c, m, n, method in targets if args.model is None or args.model == m]
    text = json.dumps(result, indent=2) + "\n"
    if args.output: args.output.write_text(text)
    else: print(text, end="")


if __name__ == "__main__": main()
