"""The Ghidra result caches' key (`ghidra_bridge.sources`) covers every module the Ghidra-side
emulator loads, and excludes generators only because the emulator never loads them."""
import json, subprocess, sys, threading
from pathlib import Path
import pytest
from sass import ghidra_bridge
from sass.paths import GHIDRA_PY, LDEFS, language
from tests.cases import emulator_cases
from tests.harness import hardware
from tests.harness.selection import arches, require_languages

@pytest.mark.ghidra
@pytest.mark.parametrize("address", [0x8000000000001000, 0xffffffffffffffe0])
def test_unsigned_instruction_address(address, pytestconfig):
    from sass.assemble import assemble_instruction
    if "SM89" not in arches(pytestconfig): pytest.skip("SM89 not selected")
    require_languages([("SM89", "exact")])
    word = assemble_instruction("SM89", "MOV R8, 42")
    request = dict(word=word.hex(), address=address, registers={}, observe=["R8"])
    result, = ghidra_bridge.emulate("SM89", "exact", [request])
    assert result["registers"] == {"R8": 42}
    assert result["counter"] == address + 16


PROBE = """
import atexit, runpy, sys
atexit.register(lambda: print("MODULES", *sys.modules, file=sys.stderr))
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.ghidra
def test_ghidra_programs_skip_generators(request):
    """Single instructions, runtime CALLOTHERs (MUFU), launch kernels and cooperative warp
    collectives (operand spans from family.roles)."""
    if "SM89" not in arches(request.config): pytest.skip("SM89 launch kernels: --arch does not select SM89")
    require_languages([("SM89", "exact")])
    cases = emulator_cases("SM89", "exact", ("control", "mufu"), 0, generated=False)
    requests = [c.request for family in cases.values() for c in family] + [hardware.request(f) for _, f in hardware.fixtures(("threads",))]
    program = Path(ghidra_bridge.__file__).parent / "ghidra_emulate.py"
    p = subprocess.run([GHIDRA_PY, "-c", PROBE, str(program), str(LDEFS), language("SM89", "exact")],
                       input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True, text=True, cwd="/")
    assert p.returncode == 0 and sum(line.startswith("{") for line in p.stdout.splitlines()) == len(requests), p.stderr[-3000:]
    loaded = next(line for line in p.stderr.splitlines() if line.startswith("MODULES ")).split()[1:]
    modules = [m for m in loaded if m.startswith("sass.")] + [f"{ghidra_bridge.__name__}.{m}" for m in loaded if ghidra_bridge.module_file(f"{ghidra_bridge.__name__}.{m}")]
    assert not [m for m in modules if ghidra_bridge.generator(m)]
    assert {ghidra_bridge.module_file(m) for m in modules} - {None} <= set(ghidra_bridge.sources(program.name))


def test_stamp_ignores_other_languages_and_checkout_location(tmp_path, monkeypatch):
    """Building another language (a new sass.ldefs entry) or moving the checkout keeps a language's
    cached results; changing its own ldefs entry or language does not."""
    from sass.sleigh.gen import LANG, LDEFS as TEMPLATE
    def checkout(root, variants, description="NVIDIA SASS", output=None):
        languages = output or root / "processor/SASS/data/languages"; languages.mkdir(parents=True, exist_ok=True)
        for f in ("sass_sm89.sla", "sass_sm89.pspec", "sass.cspec"): (languages / f).write_text(f)
        entries = "".join(LANG.format(v=v, V=v.upper(), D="", pspec=f"sass_{v.split('_')[0]}.pspec")
                          for v in variants).replace("NVIDIA SASS", description)
        (languages / "sass.ldefs").write_text(TEMPLATE.format(entries))
        monkeypatch.setattr(ghidra_bridge, "ROOT", root); monkeypatch.setattr(ghidra_bridge, "LANGUAGES", languages)
        monkeypatch.setattr(ghidra_bridge, "LDEFS", languages / "sass.ldefs")
        return ghidra_bridge.stamp("ghidra_emulate.py", "SM89", "exact")
    monkeypatch.setattr(ghidra_bridge, "sources", lambda program, instruction: [])
    alone = checkout(tmp_path / "a", ["sm89"])
    assert checkout(tmp_path / "a", ["sm89", "sm90", "sm90_readable"]) == alone
    assert checkout(tmp_path / "b", ["sm89"]) == alone
    assert checkout(tmp_path / "a", ["sm89"], output=tmp_path / "external-languages") == alone
    assert checkout(tmp_path / "a", ["sm89"], "changed") != alone


def test_stamp_hashes_selected_processor_spec(tmp_path, monkeypatch):
    from sass.sleigh import gen
    monkeypatch.setattr(ghidra_bridge, "ROOT", tmp_path)
    monkeypatch.setattr(ghidra_bridge, "LANGUAGES", tmp_path)
    monkeypatch.setattr(ghidra_bridge, "LDEFS", tmp_path / "sass.ldefs")
    monkeypatch.setattr(ghidra_bridge, "sources", lambda program, instruction: [])
    entry = gen.LANG.format(v="sm89", V="SM89", D="", pspec="sass_sm89.pspec")
    (tmp_path / "sass.ldefs").write_text(gen.LDEFS.format(entry))
    (tmp_path / "sass_sm89.pspec").write_text("original")
    original = ghidra_bridge.stamp("ghidra_emulate.py", "SM89", "exact")
    (tmp_path / "sass.pspec").write_text("template changed")
    (tmp_path / "sass_sm90.pspec").write_text("another language changed")
    assert ghidra_bridge.stamp("ghidra_emulate.py", "SM89", "exact") == original
    (tmp_path / "sass_sm89.pspec").write_text("selected spec changed")
    assert ghidra_bridge.stamp("ghidra_emulate.py", "SM89", "exact") != original


def test_threads_keep_their_own_sessions(tmp_path):
    """emulate_sharded's threads ask different languages at once: each gets its own program's
    answers to its own lines, and a thread's close leaves the others' programs running."""
    echo = tmp_path / "echo.py"
    echo.write_text("import json, sys\nprint('start-up noise', flush=True)\n"
                    "for line in sys.stdin: print(json.dumps(dict(language=sys.argv[2], line=line.strip())), flush=True)\n")
    def job(i):
        argv, lines = [sys.executable, str(echo), "ldefs", f"language{i % 2}"], [f"{i}-{n}" for n in range(200)]
        try: return [json.loads(r) for r in ghidra_bridge.ask(argv, lines)] == [dict(language=argv[3], line=line) for line in lines]
        finally: ghidra_bridge.close()
    answers = {}
    # Daemon threads and a bounded join: shared sessions made threads wait forever on each other's answers.
    threads = [threading.Thread(target=lambda i=i: answers.update({i: job(i)}), daemon=True) for i in range(16)]
    for t in threads: t.start()
    for t in threads: t.join(30)
    assert answers == dict.fromkeys(range(16), True)


def test_scheduler_changes_only_invalidate_kernel_results(tmp_path, monkeypatch):
    from sass.emulate import metadata
    program = "ghidra_emulate.py"
    scheduler = Path(metadata.__file__)
    assert scheduler in ghidra_bridge.sources(program)
    assert scheduler not in ghidra_bridge.sources(program, instruction=True)
    monkeypatch.setattr(ghidra_bridge, "CACHE", tmp_path)
    stats = tmp_path / "stats"
    monkeypatch.setenv("SASS_GHIDRA_CACHE_STATS", str(stats))
    calls = []

    def ask(argv, lines):
        calls.extend(map(json.loads, lines))
        return ["{}"] * len(lines)
    monkeypatch.setattr(ghidra_bridge, "ask", ask)
    word, kernel = {"word": "00"}, {"kernel": {}}
    def run():
        for request in (word, kernel):
            assert ghidra_bridge.emulate("SM89", "exact", [request]) == [{}]
    run()
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"changed" if p == scheduler else b""))
    run()
    assert calls == [word, kernel, kernel]
    assert stats.read_text().splitlines() == ["instruction 0 1", "ghidra_emulate 0 1", "instruction 1 0", "ghidra_emulate 0 1"]
