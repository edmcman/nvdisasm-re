from functools import cache
import pytest
from sass.assemble import assemble_instruction
from sass.emulate import machine
from sass.semantics import evaluate, lifter, ordered, runtime
from tests.harness import autocases, lifted
from tests.refs import grid

ARCHES = ("SM90", "SM100", "SM101", "SM103", "SM107", "SM120")
pytestmark = pytest.mark.usefixtures("selected_architecture")


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("fp", ("exact", "readable"))
def test_grid_wait_generated_cases(arch, fp):
    cases = autocases.generate(arch, "acqbulk_", {}, fp, sample=100)
    assert len(cases) == 8
    assert all(lifted.applies(case) for case in cases)
    for case in cases:
        status, problems = lifted.run(arch, fp, case)
        assert status == "native" and not problems, (case, problems)


def test_grid_wait_effect_and_completed_launch_default():
    word = assemble_instruction("SM90", "ACQBULK")
    semantics = lifter.lift("SM90", word)
    effects = [s.operation for s in ordered.linearize(semantics.body) if isinstance(s, ordered.Special)]
    assert effects == [ordered.GRID_WAIT]
    provider = runtime.Runtime(90)
    state = evaluate.State({("R", 8): 123, ("UR", 8): 456})
    evaluate.apply(semantics, state, runtime=provider)
    assert provider.events == grid.wait(True)["__event_values"]
    assert state.read("R", 8, 1) == 123 and state.read("UR", 8, 1) == 456


def test_grid_wait_handler_publishes_memory_before_subsequent_load():
    state = evaluate.State({("R", 2): 0x100})
    state.store("ram", 0x100, 32, 7)
    calls = []

    def acquire(arguments, size, context):
        assert arguments == [] and size == 0
        calls.append("acquire")
        state.store("ram", 0x100, 32, 19)
        return 0

    provider = runtime.Runtime(90, {"grid_dependencies_complete": False}, {"sass_grid_wait": acquire})
    for text in ("ACQBULK", "LDG R8, [R2]"):
        evaluate.apply(lifter.lift("SM90", assemble_instruction("SM90", text)), state, runtime=provider)
    assert calls == ["acquire"] and state.read("R", 8, 1) == 19


@cache
def fragment(arch, fp):
    words = [assemble_instruction(arch, text) for text in ("ACQBULK", "@P0 ACQBULK", "@!P0 ACQBULK")]
    return machine.Fragments([(arch, word, 0x1000) for word in words], fp)


@pytest.mark.native
@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("fp", ("exact", "readable"))
def test_grid_wait_native_pending_and_predication(arch, fp):
    library = fragment(arch, fp)
    for complete in (False, True):
        for index, predicate, enabled in ((0, 0, True), (1, 0, False), (1, 1, True), (2, 0, True), (2, 1, False)):
            state = evaluate.State({("P", 0): predicate, ("R", 8): 123})
            context = dict(grid_dependencies_complete=complete)
            expected = grid.wait(complete, enabled)
            if "error" in expected:
                with pytest.raises(runtime.UnsupportedSemantics, match=expected["error"]):
                    library.execute(index, state, context)
            else:
                found = library.execute(index, state, context)
                assert found.read("R", 8, 1) == 123 and found.read("P", 0, 1) == predicate
    assert library.execute(0, evaluate.State(), {}).pc == 0x1010


def test_grid_wait_sample_retains_active_and_disabled_paths():
    cases = autocases.generate("SM90", "acqbulk_", {}, sample=0)
    events = [c.expected.get("__event_values") for c in cases]
    assert [dict(op="grid_wait")] in events and [] in events
    assert any("error" in c.expected for c in cases)


@pytest.mark.native
@pytest.mark.parametrize("complete", (False, True))
def test_grid_wait_kernel_prerequisites(complete):
    from sass.emulate import kernel, reference
    from tests.cases import grid_dependencies
    from tests.harness import gpu, hardware
    fixture, = grid_dependencies.gpu_fixtures("SM90")
    request = gpu.request(fixture)
    request["context"] = dict(grid_dependencies_complete=complete)
    found = reference.run_kernel(request, "SM90")
    assert kernel.run_kernel(request, "SM90") == found
    match complete:
        case True: assert not hardware.emulated_problems(fixture, found), found
        case False: assert grid.wait(False)["error"] in found["error"]


def test_grid_wait_fixture_keeps_acquire_in_evidence_path():
    from sass.sleigh.gen import Gen
    from tests import evidence
    from tests.cases import grid_dependencies
    from tests.harness import gpu
    fixture, = grid_dependencies.gpu_fixtures("SM90")
    template = gpu.Template(fixture.image, fixture.kernel)
    acquired = {offset for offset, decoded in evidence.decoded("SM90", template.code)
                if decoded.klass.mnemonic == "ACQBULK"}
    assert acquired and acquired <= evidence.fixture_path(Gen("SM90"), fixture, template.code)
