import subprocess
import pytest
from sass import ghidra_bridge, launch, paths
from sass.assemble import assemble_instruction
from sass.decode import cubin
from sass.emulate import kernel, reference
from sass.semantics import evaluate, lifter, runtime
from tests.harness import gpu, selection, synchronization
from tests.refs import cluster


BLOCK_SIZES = (1, 37)


def compile_exchange(arch, directory):
    if reason := selection.missing(paths.PTXAS): pytest.skip(reason)
    binary = directory / "exchange.cubin"
    source = paths.ROOT / "tests/ptx/ucgabar/exchange.ptx"
    subprocess.run([paths.PTXAS, f"-arch=sm_{arch[2:]}", source, "-o", binary], check=True)
    return binary.read_bytes()


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    return compile_exchange("SM90", tmp_path_factory.mktemp("cluster"))


def fixture(binary, block):
    return gpu.Fixture("exchange", binary, "exchange", bytes(48 * block), cluster.exchange(4, block, 1),
                       block=block, grid=4, scope="launch", targets=("UCGABAR_ARV", "UCGABAR_WAIT", "CGAERRBAR"))


@pytest.fixture(params=BLOCK_SIZES)
def exchange(binary, request):
    return fixture(binary, request.param)


def check_exchange(exchange, result):
    assert result.get("exit") == "EXIT", result
    assert ghidra_bridge.outputs(result) == exchange.expected
    image = gpu.Template(exchange.image, exchange.kernel)
    visited = {gpu.mnemonic(image.decoded(pc)) for pc in result["visited"]}
    assert set(exchange.targets) <= visited
    assert not any(op.startswith("BAR.SYNC") for op in visited)


@pytest.mark.parametrize("engine", [reference, kernel])
def test_compiler_exchange(exchange, engine):
    request = gpu.request(exchange)
    assert request["kernel"]["cluster"] == (2, 1, 1)
    check_exchange(exchange, engine.run_kernel(request, "SM90"))


@pytest.mark.parametrize("arch", ("SM100", "SM103", "SM120"))
def test_cluster_selector(arch, tmp_path):
    exchange = fixture(compile_exchange(arch, tmp_path), 1)
    check_exchange(exchange, reference.run_kernel(gpu.request(exchange), arch))


@pytest.mark.gpu
def test_exchange_gpu(exchange, request):
    if gpu.target(request.config) != "SM90": pytest.skip("requires SM90")
    driver = gpu.Driver("SM90")
    try: assert driver.run(exchange) == exchange.expected
    finally: driver.close()


@pytest.mark.ghidra
def test_exchange_ghidra(binary, request):
    if "SM90" not in selection.arches(request.config): pytest.skip("requires SM90")
    exchanges = [fixture(binary, block) for block in BLOCK_SIZES]
    for mode in selection.modes(request.config):
        selection.require_languages([("SM90", mode)])
        results = ghidra_bridge.emulate("SM90", mode, [gpu.request(f) for f in exchanges])
        for f, result in zip(exchanges, results, strict=True): check_exchange(f, result)


@pytest.mark.parametrize("arch", ("SM90", "SM100", "SM101", "SM103", "SM107", "SM120"))
def test_forms(arch):
    for opcode in ("UCGABAR_ARV", "UCGABAR_WAIT"):
        for fp in ("exact", "readable"):
            def lift(prefix): return lifter.lift(arch, assemble_instruction(arch, prefix + opcode), fp=fp)
            with pytest.raises(runtime.UnsupportedSemantics, match="cluster launch"):
                evaluate.execute(lift(""), evaluate.State())
            evaluate.execute(lift("@!UPT "), evaluate.State())
    assert lifter.lift(arch, assemble_instruction(arch, "UCGABAR_ARV.SYNCALL")).status != "native"


@pytest.mark.parametrize("options,reason", [
    (dict(cluster=1), "disagrees"),
    (dict(grid=3), "divide grid"),
    (dict(scope="block"), "launch scope"),
    (dict(scope="thread"), "launch scope"),
    (dict(grid=None, threads=7), "complete blocks"),
])
def test_invalid_cluster(binary, options, reason):
    image = cubin.kernel_image(binary, "exchange")
    with pytest.raises(ValueError, match=reason):
        launch.kernel_request(image, (0, 0), [], **(dict(grid=4, block=2) | options))


def cooperative(body, block=32, grid=4, shape=2, schedule="round_robin"):
    body = "MOV R12, c[0x0][$input]; MOV R13, c[0x0][$input+4];\n" + body
    image = cubin.kernel_image(synchronization.image(body, "SM90", global_index=True), "synchronize")
    return launch.kernel_request(image, (gpu.INPUT, gpu.OUTPUT), [], block=block, grid=grid, cluster=shape,
                                 schedule=schedule, output=dict(address=gpu.OUTPUT))


def compare(request, expected):
    result = reference.run_kernel(request, "SM90")
    assert result.get("exit") == "EXIT", result
    assert ghidra_bridge.outputs(result) == expected
    assert kernel.run_kernel(request, "SM90") == result


@pytest.mark.parametrize("schedule", ["round_robin", "reverse", "seeded"])
def test_generations(schedule):
    # Delay one block before publication and the other between arrival and wait.
    body = """
    LOP3.LUT R6, R0, 64, RZ, 0x3c, !PT;
    IMAD.WIDE.U32 R14, R6, 4, R12;
    IMAD.WIDE.U32 R12, R0, 4, R12;
    LOP3.LUT R6, R10, 1, RZ, 0xc0, !PT;
    ISETP.EQ.U32.AND P2, PT, R6, RZ, PT;
    MOV R8, R0;
    @P2 BRA publish;
    """ + "NOP;\n" * 12 + """
    publish:
    STG.E desc[UR4][R12.64], R8;
    UCGABAR_ARV;
    @!P2 BRA join;
    """ + "NOP;\n" * 24 + """
    join:
    UCGABAR_WAIT;
    LDG.E R8, desc[UR4][R14.64];
    IADD3 R8, R8, 1, RZ;
    STG.E desc[UR4][R12.64+0x400], R8;
    UCGABAR_ARV;
    UCGABAR_WAIT;
    LDG.E R8, desc[UR4][R14.64+0x400];
    IADD3 R8, R8, 1, RZ;
    """
    request = cooperative(body, block=64, schedule=schedule)
    request["kernel"].update(trace=True, trace_threads=128)
    for engine in (reference, kernel):
        result = engine.run_kernel(request, "SM90")
        assert result.get("exit") == "EXIT", result
        assert ghidra_bridge.outputs(result) == cluster.exchange(4, 64, 2)
        events = ((step["thread"], step["text"]) for step in result["trace"] if step["text"].startswith("UCGABAR"))
        assert cluster.generations(events, range(128), 64) == (2, True)


@pytest.mark.parametrize("block", [1, 17, 37])
def test_partial_warps_and_uniform_predicates(block):
    body = """
    R2UR UR7, R10;
    UISETP.LT.AND UP2, UPT, UR7, 2, UPT;
    @UP2 UCGABAR_ARV;
    @!UP2 UCGABAR_ARV;
    @UP2 UCGABAR_WAIT;
    @!UP2 UCGABAR_WAIT;
    MOV R8, 7;
    """
    compare(cooperative(body, block=block), [7] * (4 * block))


@pytest.mark.parametrize("body,shape,error", [
    ("UCGABAR_ARV;", None, "cluster launch context"),
    ("CGAERRBAR;", None, "cluster launch context"),
    ("UCGABAR_WAIT;", 2, "without arrival"),
    ("UCGABAR_ARV; UCGABAR_ARV;", 2, "repeated"),
])
def test_invalid_participation(body, shape, error):
    request = cooperative(body, shape=shape)
    for engine in (reference, kernel):
        assert error in engine.run_kernel(request, "SM90").get("error", "")


@pytest.mark.parametrize("schedule", ["round_robin", "reverse", "seeded"])
def test_independent_columns(schedule):
    # X=1 waits for X=0 to finish its barrier. A grid-wide or row barrier deadlocks.
    body = """
    S2R R7, SR_CTAID.Y;
    IMAD.WIDE.U32 R20, R7, 8, R20;
    ISETP.NE.U32.AND P2, PT, R10, RZ, PT;
    @!P2 BRA column;
    spin:
    LDG.E R8, desc[UR4][R12.64];
    ISETP.EQ.U32.AND P3, PT, R8, RZ, PT;
    @P3 BRA spin;
    column:
    UCGABAR_ARV;
    UCGABAR_WAIT;
    MOV R8, 1;
    ISETP.EQ.U32.AND P3, PT, R7, RZ, !P2;
    @P3 STG.E desc[UR4][R12.64], R8;
    """
    request = cooperative(body, block=1, grid=(2, 2), shape=(1, 2), schedule=schedule)
    request["kernel"]["max_steps"] = 100
    compare(request, [1] * 4)


def test_nonblocking_arrival():
    body = """
    MOV R8, 1;
    @P0 BRA consumer;
    UCGABAR_ARV;
    STG.E desc[UR4][R12.64], R8;
    BRA join;
    consumer:
    LDG.E R8, desc[UR4][R12.64];
    ISETP.EQ.U32.AND P3, PT, R8, RZ, PT;
    @P3 BRA consumer;
    UCGABAR_ARV;
    join:
    UCGABAR_WAIT;
    """
    request = cooperative(body, block=1, grid=2)
    request["kernel"]["max_steps"] = 100
    compare(request, [1, 1])


def test_exit_during_arrival():
    body = """
    @P0 BRA done;
    UCGABAR_ARV;
    UCGABAR_WAIT;
    MOV R8, 1;
    BRA end;
    done:
    EXIT;
    end:
    """
    compare(cooperative(body, block=37, grid=2), [1, 0] * 37)


def test_pending_cluster_error():
    request = cooperative("CGAERRBAR;", block=1)
    request["context"] = dict(pending_error=True)
    for engine in (reference, kernel):
        assert "pending asynchronous error" in engine.run_kernel(request, "SM90").get("error", "")


def test_singleton_clusters():
    compare(cooperative("UCGABAR_ARV; UCGABAR_WAIT; MOV R8, 3;", block=5, shape=1), [3] * 20)
