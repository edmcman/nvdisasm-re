import json, struct
from pathlib import Path
import pytest
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import discover_cli, discovery, kernel

pytestmark = pytest.mark.native
SOURCE = Path("examples/emulator/times3.sass")


@pytest.fixture(scope="module")
def times3():
    return cubin.kernel_image(assemble_cubin(SOURCE.read_text()), "times3")


def program(body, extra="", shared=""):
    return f""".target SM89
.kernel k
.param input, 8, 8
.param output, 8, 8
{extra}
.registers 16, 8
{shared}
S2R R0, SR_TID.X;
MOV R11, 4;
IMAD.WIDE.U32 R2, R0, R11, c[0][$input];
IMAD.WIDE.U32 R8, R0, R11, c[0][$output];
ULDC.64 UR4, c[0][0x118];
{body}
EXIT;
.endkernel"""


def generate(body, extra="", shared="", **options):
    image = cubin.kernel_image(assemble_cubin(program(body, extra, shared)), "k")
    return discovery.generate(image, grid=1, block=2, **options)


def words(regions):
    return [x for region in regions for x, in struct.iter_unpack("<I", bytes.fromhex(region["hex"]))]


def test_replay(times3):
    case = discovery.generate(times3, grid=2, block=3, seed=42)
    assert case == discovery.generate(times3, grid=2, block=3, seed=42)
    assert case.stats["address_inputs"] == ["arg0", "arg1"]
    assert words(case.writes) == [3*x + 1 for x in words(case.memory)]
    assert case.stats["initial_bytes"] == 24
    assert discovery.replay(times3, json.loads(json.dumps(case.json())))["threads"] == 6
    response = kernel.run_kernel(case.request(times3, dict(address=2 << 32)), "SM89")
    assert "".join(response["outputs"]) == case.writes[0]["hex"]
    for key, value, error in (("fingerprint", "", "fingerprint"), ("writes", [], "final bytes"),
                              ("memory", [], "missing initial byte"), ("version", 2, "version")):
        with pytest.raises((ValueError, RuntimeError), match=error):
            discovery.replay(times3, dict(case.json(), **{key: value}))


def test_in_place():
    case = generate("""LDG.E R5, [R2.64];
IADD3 R5, R5, 1, RZ;
STG.E [R2.64], R5;
LDG.E R6, [R2.64];
STG.E [R8.64], R6;""", max_memory=16)
    assert words(case.writes) == [x+1 for x in words(case.memory)] * 2
    assert case.stats["touched_bytes"] == 16
    assert len(case.stats["stored_inputs"]) == 2


def test_vector_add():
    case = generate("""LDG.E R5, [R2.64];
LDG.E R6, [R8.64];
IADD3 R5, R5, R6, RZ;
STG.E [R8.64], R5;""")
    a, b, c, d = words(case.memory)
    assert words(case.writes) == [a+c, b+d]


def test_partial_write_and_overlapping_load():
    case = generate("""MOV R5, 0x7f;
STG.E.U8 [R2.64], R5;
LDG.E.U16 R6, [R2.64];
LDG.E R7, [R2.64];
STG.E [R8.64], R7;""", pattern="random")
    assert sum(len(m["hex"]) for m in case.memory) == 12
    assert all(w & 255 == 127 for w in words(case.writes[-1:]))


def test_guard():
    case = generate("""ISETP.LT.U32.AND P0, PT, R0, c[0][$n], PT;
@P0 STG.E [R8.64], R0;""", ".param n, 4, 4", arguments={2: 1})
    assert words(case.writes) == [0]
    assert case.stats["control_inputs"] == ["arg2"]


def test_stride():
    case = generate("""IMAD R6, R0, c[0][$stride], RZ;
IMAD.WIDE.U32 R2, R6, R11, c[0][$input];
LDG.E R5, [R2.64];
STG.E [R8.64], R5;""", ".param stride, 4, 4", arguments={2: 3})
    assert [r["address"] for r in case.reads] == [1 << 32, (1 << 32)+12]


def test_gather():
    case = generate("""LDG.E R5, [R2.64];
IMAD.WIDE.U32 R6, R5, R11, c[0][$output];
LDG.E R10, [R6.64];
STG.E [R2.64], R10;""", pattern="random")
    assert case.stats["attempts"] > 1
    assert any(s.startswith("mem") for s in case.stats["address_inputs"])
    assert words(case.writes) == [words(case.memory)[-1]] * 2


def test_shared_sum():
    case = generate("""LDG.E R5, [R2.64];
IMAD R6, R0, 4, RZ;
STS [R6], R5;
BAR.SYNC 0;
LDS R6, [RZ];
LDS R7, [RZ+0x4];
IADD3 R5, R6, R7, RZ;
STG.E [R8.64], R5;""", shared=".shared 8")
    assert words(case.writes) == [sum(words(case.memory))] * 2


def test_wide_offset():
    case = generate("""MOV R4, c[0][$offset];
MOV R5, c[0][$offset+4];
IADD3 R2, P0, R2, R4, RZ;
IADD3.X R3, R3, R5, RZ, P0, !PT;
LDG.E R6, [R2.64];
STG.E [R8.64], R6;""", ".param offset, 8, 8")
    assert case.stats["attempts"] > 1
    assert case.reads[0]["address"] == (1 << 32) + 1


def test_limits(times3):
    with pytest.raises(RuntimeError, match="budget"):
        discovery.generate(times3, grid=1, block=2, max_memory=7)
    with pytest.raises(RuntimeError, match="instruction limit"):
        generate("again: BRA again;", max_steps=15)
    with pytest.raises(RuntimeError, match="outside allocations"):
        generate("MOV R2, 0; MOV R3, 0; LDG.E R5, [R2.64];")
    with pytest.raises(ValueError, match="inconsistent"):
        discovery.generate(times3, grid=1, block=1, pointers=[0], scalars=[0])


def test_cli(tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    discover_cli.main([str(SOURCE), "--kernel", "times3", "--grid", "1,2", "--block", "2,1,1",
                       "--count", "2", "--arg", "0=0x40000000", "--pointer", "0", "-o", str(path)])
    records = list(map(json.loads, path.read_text().splitlines()))
    assert [r["seed"] for r in records] == [0, 1]
    assert records[0]["memory"][0]["address"] == 0x40000000
    discover_cli.main([str(SOURCE), "--replay", str(path)])
    assert capsys.readouterr().err.count("replayed") == 2
    data = tmp_path / "one.cubin"
    data.write_bytes(assemble_cubin(program("STG.E [R8.64], R0;")))
    args = [str(data), "--grid", "1", "--block", "1"]
    discover_cli.main(args)
    assert json.loads(capsys.readouterr().out)["kernel"] == "k"
    for options, status in ((["--max-memory", "1"], 1), (["--block", "0"], 2)):
        with pytest.raises(SystemExit) as error: discover_cli.main(args + options)
        assert error.value.code == status


@pytest.mark.parametrize("body", [
    """ISETP.EQ.U32.AND P0, PT, R5, 1, PT;
@P0 STG.E [R8.64], R5;""",
    """again:
IADD3 R5, R5, -1, RZ;
ISETP.NE.U32.AND P0, PT, R5, 0, PT;
@P0 BRA again;
STG.E [R8.64], R5;""",
])
def test_control_refinement(body):
    case = generate("MOV R5, c[0][$n];\n" + body, ".param n, 4, 4", max_steps=12)
    assert case.stats["attempts"] == 2
    assert case.stats["control_inputs"] == ["arg2"]
    assert case.arguments[2] == "01000000"
