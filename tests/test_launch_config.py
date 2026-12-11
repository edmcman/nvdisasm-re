"""Launch configurations predicted from cubins (`docs/launch-config.md`)."""
import json
from pathlib import Path
import pytest
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.launch_config import check, infer
from sass.launch_config.__main__ import main
from sass.symbolic import execute

HERE = Path(__file__).parent
BOUNDS = (HERE / "launch_config/bounds.cubin").read_bytes()
CALLS = (HERE / "launch_config/calls.cubin").read_bytes()   # ptxas slowpath helper calls
CONV3D = (HERE / "symbolic/Conv3d-3x3x3.cubin").read_bytes()
TIMES3 = assemble_cubin((HERE.parent / "examples/emulator/times3.sass").read_text())
REPEAT = "race (a repeat along an unread axis)"


def kernel(body):
    return assemble_cubin(f".target SM89\n.kernel k\n.param data, 8, 8\n.param count, 4, 4\n.registers 16, 8\nMOV R9, 0x4;{body}\n.endkernel\n")


def store(index, guard=""):
    """A kernel storing element `index` (SASS leaving it in R0) of its data argument."""
    return f"\nS2R R0, SR_TID.X;\nS2R R1, SR_CTAID.X;\n{index}\n{guard}\nULDC.64 UR4, c[0][0x118];\nIMAD.WIDE R2, R0, R9, c[0][$data];\nSTG.E [R2.64], RZ;\nEXIT;"


FLAT = kernel(store("LEA R0, R1, R0, 0x8;", "ISETP.GE.AND P0, PT, R0, 0x3e8, PT;\n@P0 EXIT;"))   # 256*ctaid.x + tid.x < 1000
ARGUMENT = kernel(store("LEA R0, R1, R0, 0x8;", "ISETP.GE.AND P0, PT, R0, c[0][$count], PT;\n@P0 EXIT;"))
IDLE = kernel(store("LEA R0, R1, R0, 0x5;", "ISETP.GE.AND P0, PT, R0, 0x20, PT;\n@P0 EXIT;".replace("R0", "R4")).replace(
    "S2R R1, SR_CTAID.X;", "S2R R1, SR_CTAID.X;\nMOV R4, R0;"))   # only threads below 32 of each block store, at 32*ctaid.x + tid.x
# Two rows per block 256 bytes apart (MLP-Block's interleaved tiles): 16 threads store
# 4*tid.x + 256*row + 64*ctaid.x, so four blocks fill the rows and a fifth would race.
TILES = kernel("""
S2R R0, SR_TID.X;
S2R R1, SR_CTAID.X;
LEA R0, R1, R0, 0x4;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE R2, R0, R9, c[0][$data];
STG.E [R2.64], RZ;
STG.E [R2.64+0x100], RZ;
EXIT;""")

PERIODIC = kernel(store("LOP3.LUT R4, R1, 0x3, RZ, 0xc0, !PT;\nLEA R0, R4, R0, 0x5;"))   # tid.x + 32*(ctaid.x % 4)


def sizes(launch): return tuple(d.size for d in launch.block), tuple(d.size for d in launch.grid)


@pytest.mark.parametrize("data,name,block,grid", [
    (BOUNDS, "bounded", (256, 1, 1), (None, 1, 1)),
    (BOUNDS, "required", (32, 4, 2), (1, 1, 1)),
    (BOUNDS, "deep", (256, 1, 1), (1, None, None)),
    (BOUNDS, "clustered", (None,) * 3, (None,) * 3),
    (CONV3D, "conv3d_kernel", (1024, 1, 1), (None, 1, 1)),
    (CONV3D, "fused_reshape_add_kernel", (1024, 1, 1), (1, 1, 1)),
    (TIMES3, "times3", (None,) * 3, (None,) * 3),
    (FLAT, "k", (256, 1, 1), (4, 1, 1)),
    (ARGUMENT, "k", (None,) * 3, (None,) * 3),
    (IDLE, "k", (None,) * 3, (None, 1, 1)),
    (TILES, "k", (16, 1, 1), (4, 1, 1)),
    (PERIODIC, "k", (32, 1, 1), (4, 1, 1)),
    (CALLS, "divide", (256, 1, 1), (4, 1, 1)),
    (CALLS, "root", (128, 1, 1), (4, 1, 1)),
    (CALLS, "quotient", (64, 1, 1), (5, 1, 1)),
])
def test_sizes(data, name, block, grid):
    assert sizes(infer.infer(data, name)) == (block, grid)


def test_evidence():
    evidence = lambda data, name: tuple(d.evidence for d in infer.infer(data, name).block + infer.infer(data, name).grid)
    assert evidence(BOUNDS, "required")[:3] == ("EIATTR_REQNTID",) * 3
    assert evidence(BOUNDS, "bounded") == ("race/hole", REPEAT, REPEAT, "no block up to 2147483647 is idle", REPEAT, REPEAT)
    assert evidence(FLAT, "k")[3] == "no idle block"
    assert evidence(TILES, "k")[3] == "race/hole"
    assert evidence(PERIODIC, "k")[3] == "race (block 4 repeats block 0), most stores"
    # tid.x < 64: every block of 64 threads or more stores the same; __launch_bounds__(1024) picks one
    assert evidence(CONV3D, "fused_reshape_add_kernel")[0] == "race/hole, .maxntid count"
    assert evidence(TIMES3, "times3")[0] == "store 0xa0 reads ntid.x"
    assert evidence(ARGUMENT, "k")[0] == "store 0x80 reads arg1"


def test_idle_threads_leave_candidates():
    """Threads 32 and up of every block store nothing, so every block of 32 or more passes."""
    launch = infer.infer(IDLE, "k")
    assert launch.block[0].evidence.startswith("993 shapes fit") and len(launch.candidates) == 993


def shapes(data, name, cap=check.LIMIT):
    k = execute.Kernel(cubin.kernel_image(data, name))
    return check.shapes(*check.sites(k, k.run()), cap)


def test_race_and_hole():
    """In 256*ctaid.x + tid.x, smaller blocks leave a hole between blocks and larger ones race."""
    assert list(shapes(FLAT, "k").valid) == [(256, 1, 1)]
    assert shapes(TILES, "k").grids == {(16, 1, 1): {"x": 4}}


def test_launch_bounds_caps_the_search():
    assert set(shapes(IDLE, "k", cap=64).valid) == {(n, 1, 1) for n in range(32, 65)}


def struct(body): return assemble_cubin(f".target SM89\n.kernel k\n.param s, 48, 8\n.registers 16, 8\nMOV R9, 0x4;\nS2R R0, SR_TID.X;\nULDC.64 UR4, c[0][0x118];{body}\nSTG.E [R2.64], RZ;\nEXIT;\n.endkernel\n")


def test_struct_argument_fields():
    """A pointer field of a struct argument gets its own base; a store reading another field is
    unchecked, as a scalar argument is."""
    assert sizes(infer.infer(struct("\nIMAD.WIDE R2, R0, R9, c[0][$s+0x8];"), "k")) == ((1024, 1, 1), (1, 1, 1))
    scalar = struct("\nIMAD R0, R0, c[0][$s+0x20], RZ;\nIMAD.WIDE R2, R0, R9, c[0][$s];")
    assert infer.infer(scalar, "k").block[0].evidence == "store 0x50 reads arg0[287:256]"


def test_unsupported_kernel(monkeypatch):
    def unsupported(image): raise execute.Unsupported("call at 0x330")
    monkeypatch.setattr(execute, "Kernel", unsupported)
    assert infer.infer(BOUNDS, "required").block[0].evidence == "EIATTR_REQNTID"
    assert sizes(infer.infer(BOUNDS, "bounded"))[0] == (256, 1, 1)
    assert {d.evidence for d in infer.infer(BOUNDS, "bounded").block} == {".maxntid shape (unsupported: call at 0x330)"}
    assert {d.evidence for d in infer.infer(BOUNDS, "deep").block} == {"unsupported: call at 0x330"}


def bounded(monkeypatch, shape):
    image = cubin.kernel_image
    monkeypatch.setattr(cubin, "kernel_image", lambda data, name: image(data, name) | {"max_threads": shape})


def test_maxntid_shape_when_no_shape_passes(monkeypatch):
    """Every thread of a block storing element ctaid.x (a benign race) passes only as one thread;
    the host's .maxntid count of 64 rules that out, leaving .maxntid's shape."""
    bounded(monkeypatch, (16, 4, 1))
    launch = infer.infer(kernel(store("MOV R0, R1;")), "k")
    assert sizes(launch)[0] == (16, 4, 1)
    assert launch.block[0].evidence == ".maxntid shape (no shape passes the race/hole check with .maxntid's 64 threads)"


FIRST_ROW = kernel(store("S2R R4, SR_TID.Y;\nLEA R0, R4, R0, 0x5;", "ISETP.GE.AND P0, PT, R0, 0x20, PT;\n@P0 EXIT;"))   # tid.x + 32*tid.y < 32


@pytest.mark.parametrize("shape", [(64, 1, 1), (32, 2, 1)])
def test_maxntid_shape_breaks_ties(monkeypatch, shape):
    """Only FIRST_ROW's threads 0..31 store, so (64, 1, 1) and (32, 2, 1) store the most."""
    bounded(monkeypatch, shape)
    launch = infer.infer(FIRST_ROW, "k")
    assert sizes(launch)[0] == shape and launch.block[0].evidence == "race/hole, .maxntid count, most stores, .maxntid shape"


def test_cli(capsys):
    main([str(HERE / "launch_config/bounds.cubin"), "--kernel", "required", "--json"])
    record = json.loads(capsys.readouterr().out)
    assert [d["size"] for d in record["block"]] == [32, 4, 2] and record["kernel"] == "required"
