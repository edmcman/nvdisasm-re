from sass.emulate import reference
from sass.semantics import lifter, ordered


def test_lift_cache_keys_and_request_isolation(monkeypatch):
    calls = []
    def lift(arch, word, pc, fp):
        calls.append((arch, word, pc, fp))
        return lifter.Semantics(arch, "test", "", pc, "native", body=ordered.Block())
    monkeypatch.setattr(lifter, "lift", lift)
    reference.lifted.cache_clear()
    def kernel(arch="SM89", word=bytes(16), pc=0x1000, fp="exact"):
        return reference.Kernel(dict(kernel=dict(code=word.hex(), address=pc, threads=1)), arch, fp)
    try:
        first, second = kernel(), kernel()
        original = first.lift(0x1000)
        original.reason = "request-local mutation"
        assert first.lift(0x1000) is original
        assert second.lift(0x1000) is not original and second.lift(0x1000).reason == ""
        assert len(calls) == 1
        for instance, pc in ((kernel(arch="SM90"), 0x1000), (kernel(word=bytes([1]) * 16), 0x1000),
                             (kernel(pc=0x2000), 0x2000), (kernel(fp="readable"), 0x1000)):
            instance.lift(pc)
        assert calls == [("SM89", bytes(16), 0x1000, "exact"),
                         ("SM90", bytes(16), 0x1000, "exact"),
                         ("SM89", bytes([1]) * 16, 0x1000, "exact"),
                         ("SM89", bytes(16), 0x2000, "exact"),
                         ("SM89", bytes(16), 0x1000, "readable")]
        monkeypatch.setattr(lifter, "lift", lambda *args: lift(*args))
        kernel().lift(0x1000)
        assert len(calls) == 6
    finally: reference.lifted.cache_clear()


def test_callback_scheduler_reuses_library_across_programs():
    from sass.assemble import assemble_instruction
    from sass.emulate import callbacks
    exit_ = assemble_instruction("SM89", "EXIT")
    code = assemble_instruction("SM89", "NOP") + exit_
    programs = [(exit_, 0x1000), (code, 0x2000)]
    first, second = (callbacks.compiled("SM89", *p) for p in programs)
    assert first.lib._name == second.lib._name
    for words, address in programs:
        request = dict(kernel=dict(code=words.hex(), address=address, threads=1), output=dict(address=0x3000))
        result = reference.run_kernel(request, "SM89")
        assert result["visited"] == list(range(0, len(words), 16))


def test_callback_caches_locations_but_reads_each_lane():
    from sass.assemble import assemble_instruction
    code = b"".join(assemble_instruction("SM89", text) for text in (
        "S2R R0, SR_TID.X", "ISETP.EQ.U32.AND P0, PT, R0, RZ, PT",
        "@!P0 MOV R1, R0", "EXIT"))
    request = dict(kernel=dict(code=code.hex(), threads=3, block=3, scope="launch",
                               trace=True, trace_threads=3), output=dict(address=0x3000))
    result = reference.run_kernel(request, "SM89")
    assert {s["thread"]: s["writes"] for s in result["trace"] if s["pc"] == 32} == {
        0: {}, 1: {"R1": 1}, 2: {"R1": 2}}


def test_callback_retirement_preserves_steps_and_empty_outputs():
    from sass.assemble import assemble_instruction
    code = b"".join(assemble_instruction("SM89", text) for text in (
        "S2R R0, SR_CTAID.X", "ISETP.EQ.U32.AND P0, PT, R0, RZ, PT",
        "@P0 EXIT", "NOP", "EXIT"))
    for order in ("round_robin", "reverse", "seeded"):
        spec = dict(code=code.hex(), threads=6, block=2, scope="launch", schedule=order)
        result = reference.run_kernel(dict(kernel=spec, output=dict(address=0, size=0)), "SM89")
        assert result["steps"] == 2 * 3 + 4 * 5
        assert result["outputs"] == [""] * 6
        assert result["visited"] == list(range(0, len(code), 16))
