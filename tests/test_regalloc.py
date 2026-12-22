import subprocess
import pytest
from sass import ghidra_bridge, launch, paths
from sass.assemble import assemble_cubin, assemble_instruction
from sass.decode import cubin
from sass.emulate import reference
from sass.semantics import evaluate, lifter, runtime
from tests.harness import gpu, regalloc, selection


@pytest.mark.parametrize("arch", ("SM90", "SM100", "SM101", "SM103", "SM107", "SM120"))
@pytest.mark.parametrize("operand", ("40", "UR6"))
@pytest.mark.parametrize("mode", ("DEALLOC.CTAPOOL", "TRY_ALLOC.CTAPOOL UP0,", "TRY_ALLOC.CTAPOOL UPT,"))
def test_forms(arch, operand, mode):
    word = assemble_instruction(arch, f"USETMAXREG.{mode} {operand}")
    for fp in ("exact", "readable"):
        semantics = lifter.lift(arch, word, fp=fp)
        assert semantics.status == "native", semantics.reason
        with pytest.raises(runtime.UnsupportedSemantics, match="allocation context"):
            evaluate.execute(semantics, evaluate.State())


def test_disabled_preserves_predicate_without_context():
    word = assemble_instruction("SM90", "@!UPT USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 88")
    state = evaluate.State({("UP", 0): 1})
    assert evaluate.execute(lifter.lift("SM90", word), state).regs == state.regs


def run(body, warps=1, blocks=1, read="S2R R4, SR_REGALLOC;"):
    image = cubin.kernel_image(assemble_cubin(f"""
.target SM90
.kernel allocation
.registers 64, 16
S2R R0, SR_TID.X;
R2UR UR6, R0;
UISETP.LT.AND UP1, UPT, UR6, 32, UPT;
MOV R2, 0x200000;
S2R R3, SR_CTAID.X;
IMAD R2, R3, {warps * 128}, R2;
IMAD R2, R0, 4, R2;
{body}
{read}
STG [R2], R4;
EXIT;
.endkernel
"""), "allocation")
    request = launch.kernel_request(image, (), [], warps * 32 * blocks, warps * 32, dict(address=0x200000, stride=4),
                                    scope="launch")
    return reference.run_kernel(request, "SM90")


@pytest.mark.parametrize("body,reason", [
    ("USETMAXREG.DEALLOC.CTAPOOL 65;", "direction"),
    ("USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 63;", "direction"),
    ("USETMAXREG.DEALLOC.CTAPOOL 23;", "limit"),
    ("USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 257;", "limit"),
])
def test_unsupported_requests(body, reason):
    assert reason in run(body)["error"]


def check_competition(fixture, values):
    assert len(values) == fixture.threads
    assert values == [value for value in values[::32] for _ in range(32)]
    for pool in range(4):
        # The two consumers can win in either order. Compare whole records within a pool.
        assert sorted(values[pool * 32::128]) == sorted(fixture.expected[pool * 32::128])


@pytest.mark.parametrize("schedule", ("round_robin", "reverse"))
def test_competition(schedule):
    fixture = regalloc.fixture("race", 4, 40, 88, warps=12)
    request = gpu.request(fixture)
    request["kernel"].update(scope="launch", schedule=schedule)
    result = reference.run_kernel(request, "SM90")
    check_competition(fixture, ghidra_bridge.outputs(result))


@pytest.mark.gpu
def test_competition_gpu(request):
    if gpu.target(request.config) != "SM90": pytest.skip("requires SM90")
    fixture = regalloc.fixture("race", 4, 40, 88, warps=12)
    driver = gpu.Driver("SM90")
    try: check_competition(fixture, driver.run(fixture))
    finally: driver.close()


@pytest.mark.parametrize("read,expected", [
    ("CS2R R4, SR_GEMASK; LOP3.LUT R4, R4, R5, RZ, 0xfc, !PT;", 0),
    ("CS2R.32 R4, SR_REGALLOC;", 0),
    ("CS2R.32 R4, SR_GEMASK;", 0),
    ("S2UR UR8, SR_REGALLOC; IMAD.U32 R4, RZ, RZ, UR8;", 40),
])
def test_regalloc_reads(read, expected):
    result = run("USETMAXREG.DEALLOC.CTAPOOL 40;", read=read)
    assert ghidra_bridge.outputs(result) == [expected] * 32


def test_exit_does_not_release():
    result = run("""
PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x0;
@P0 EXIT;
BAR.SYNC 0;
USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 88;
""", 5)
    assert ghidra_bridge.outputs(result)[32:] == [64] * 128


def test_block_isolation():
    result = run("""
R2UR UR7, R3;
UISETP.EQ.AND UP2, UPT, UR7, URZ, UPT;
@UP2 USETMAXREG.DEALLOC.CTAPOOL 40;
@!UP2 USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 88;
""", blocks=2)
    assert ghidra_bridge.outputs(result) == [40] * 32 + [64] * 32


def test_compiler_retry_after_release(tmp_path):
    if reason := selection.missing(paths.PTXAS): pytest.skip(reason)
    binary = tmp_path / "retry.cubin"
    source = paths.ROOT / "tests/ptx/usetmaxreg/retry.ptx"
    subprocess.run([paths.PTXAS, "-arch=sm_90a", "-O3", source, "-o", binary], check=True)
    image = cubin.kernel_image(binary.read_bytes(), "test")
    request = launch.kernel_request(image, [0], [], 256, 256, dict(address=0, size=0), scope="launch")
    request["kernel"].update(trace=True, max_steps=100)
    result = reference.run_kernel(request, "SM90")
    assert result.get("exit") == "EXIT", result
    assert [step["writes"]["UP0"] for step in result["trace"] if "USETMAXREG.TRY_ALLOC" in step["text"]] == [0, 1]
