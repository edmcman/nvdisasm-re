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
@pytest.mark.parametrize("cls", ("acqbulk_", "preexit_"))
def test_grid_generated_cases(arch, fp, cls):
    cases = autocases.generate(arch, cls, {}, fp, sample=100)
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


def test_repeated_grid_triggers_preserve_pending_work():
    from sass.formal import k
    state = evaluate.State()
    provider = runtime.Runtime(90, dict(grid_dependencies_complete=False, async_record=True))

    def lift(text):
        return lifter.lift("SM90", assemble_instruction("SM90", text), 0x1000)

    trigger = lift("PREEXIT")
    assert k.export_instruction(trigger).operations == (ordered.BLOCK_WAIT_DEFERRED, ordered.GRID_TRIGGER)
    for instruction in (trigger, trigger, lift("@!PT PREEXIT")):
        evaluate.apply(instruction, state, runtime=provider)
    assert provider.events == 2 * grid.trigger()["__event_values"]
    with pytest.raises(runtime.UnsupportedSemantics, match=grid.wait(False)["error"]):
        evaluate.apply(lift("ACQBULK"), state, runtime=provider)
    evaluate.apply(lift("@!PT PREEXIT @sched(req_bit_set=8)"), state, runtime=provider)
    assert provider.events == 2 * grid.trigger()["__event_values"] + [dict(op="dependency_wait", args=[8])]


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
    words = [assemble_instruction(arch, guard + opcode) for opcode in ("ACQBULK", "PREEXIT")
             for guard in ("", "@P0 ", "@!P0 ")]
    return machine.Fragments([(arch, word, 0x1000) for word in words], fp)


@pytest.mark.native
@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("fp", ("exact", "readable"))
@pytest.mark.parametrize("trigger", (False, True))
def test_grid_native_pending_and_predication(arch, fp, trigger):
    library = fragment(arch, fp)
    start = 3 if trigger else 0
    for complete in (False, True):
        for index, predicate, enabled in ((0, 0, True), (1, 0, False), (1, 1, True), (2, 0, True), (2, 1, False)):
            state = evaluate.State({("P", 0): predicate, ("R", 8): 123})
            context = dict(grid_dependencies_complete=complete)
            index += start
            expected = grid.trigger(enabled) if trigger else grid.wait(complete, enabled)
            if "error" in expected:
                with pytest.raises(runtime.UnsupportedSemantics, match=expected["error"]):
                    library.execute(index, state, context)
            else:
                found = library.execute(index, state, context)
                assert found.read("R", 8, 1) == 123 and found.read("P", 0, 1) == predicate
    assert library.execute(start, evaluate.State(), {}).pc == 0x1010


@pytest.mark.parametrize("cls, action", (("acqbulk_", "grid_wait"), ("preexit_", "grid_trigger")))
def test_grid_sample_retains_active_and_disabled_paths(cls, action):
    cases = autocases.generate("SM90", cls, {}, sample=0)
    events = [c.expected.get("__event_values") for c in cases]
    assert [dict(op=action)] in events and [] in events
    assert any("error" in c.expected for c in cases) == (cls == "acqbulk_")


@pytest.fixture(params=("ACQBULK", "PREEXIT"))
def fixture(request):
    from tests.cases import grid_dependencies
    return next(f for f in grid_dependencies.gpu_fixtures("SM90") if request.param in f.targets)


@pytest.mark.native
@pytest.mark.parametrize("complete", (False, True))
def test_grid_kernel_prerequisites(complete, fixture):
    from sass.emulate import kernel, reference
    from tests.harness import gpu, hardware
    request = gpu.request(fixture)
    request["context"] = dict(grid_dependencies_complete=complete)
    found = reference.run_kernel(request, "SM90")
    assert kernel.run_kernel(request, "SM90") == found
    match complete or "PREEXIT" in fixture.targets:
        case True: assert not hardware.emulated_problems(fixture, found), found
        case False: assert grid.wait(False)["error"] in found["error"]


def test_grid_fixture_keeps_effect_in_evidence_path(fixture):
    from sass.sleigh.gen import Gen
    from tests import evidence
    from tests.harness import gpu
    template = gpu.Template(fixture.image, fixture.kernel)
    offsets = {offset for offset, decoded in evidence.decoded("SM90", template.code)
               if decoded.klass.mnemonic in fixture.targets}
    assert offsets and offsets <= evidence.fixture_path(Gen("SM90"), fixture, template.code)


# name: (producer, (early, repeat, late block masks), progress at each block's first trigger or exit, programmatic launch)
DEPENDENT = dict(
    no_trigger=("producer_without_trigger", (), (2, 0), True),
    disabled=("producer", (0, 0, 0), (2, 0), True),
    all_blocks=("producer", (3, 0, 0), (0, 0), True),
    last_block_late=("producer", (2, 0, 1), (1, 0), True),
    repeats_count_once=("producer", (2, 2, 1), (1, 0), True),
    first_trigger_counts=("producer", (3, 0, 1), (0, 0), True),
    exit_counts=("producer", (1, 0, 0), (0, 0), True),
    ordinary_launch=("producer", (3, 0, 0), (0, 0), False))


def test_dependent_producer_has_predicated_triggers():
    from tests import evidence
    from tests.harness import gpu
    image = gpu.compile("grid_dependents", arch="SM90")
    def triggers(kernel):
        code = gpu.Template(image, kernel).code
        return [d for _, d in evidence.decoded("SM90", code) if d.klass.mnemonic == "PREEXIT"]
    assert len(triggers("producer")) == 3 and not triggers("producer_without_trigger")


@pytest.mark.gpu
@pytest.mark.parametrize("name", DEPENDENT)
def test_dependent_launch_gpu(name, request):
    from tests.harness import dependent_launch, gpu
    if gpu.target(request.config) != "SM90": pytest.skip("requires SM90")
    producer, masks, events, programmatic = DEPENDENT[name]
    earliest = grid.dependent_start(events, programmatic)
    driver = gpu.Driver("SM90")
    try:
        with dependent_launch.pair(driver, gpu.compile("grid_dependents", arch="SM90")) as launch:
            states = [launch(producer, *masks, programmatic=programmatic) for _ in range(10)]
    finally: driver.close()
    assert all(s.wait_prepared and s.wait_finished and s.wait_time >= s.finish_time for s in states), states
    starts = [s.start_prepared + s.start_finished for s in states]
    assert min(starts) >= earliest, states
    # Overlap is optional in PTX, but an idle H100 starts the dependent grid as soon as it may.
    assert earliest in starts, states
