import pytest
from sass.assemble import assemble_instruction
from sass.emulate import codegen, kernel
from sass.semantics import ordered

pytestmark = pytest.mark.native


def test_native_instrumentation(tmp_path):
    header = tmp_path / "counter.hpp"

    class Count:
        preamble = '#include "counter.hpp"\n'
        headers = (header,)

        def declarations(self, types, suspends): return []

        def before(self, statement, position, lower, target, value):
            if isinstance(statement, ordered.WriteMemory): lower.emit("++events;")

    code = b"".join(assemble_instruction("SM89", op) for op in
                    ("MOV R0, 1", "IADD3 R0, R0, R0, RZ", "STG [R10], R0", "EXIT"))
    request = dict(kernel=dict(code=code.hex(), address=0x1000, threads=2, block_size=2,
                               registers={"R10": 0x2000}), output=dict(address=0x2000, size=4, stride=0))

    def source(**options):
        return codegen.kernel("SM89", code, 0x1000, **options)[0]

    assert source() == source(fusion=True) != source(fusion=False)
    hooks = Count()
    assert source(instrumentation=hooks) == source(instrumentation=hooks, fusion=False)
    assert source(instrumentation=hooks) != source(instrumentation=hooks, fusion=True)

    expected = kernel.Kernel("SM89", code, 0x1000, fusion=False).run(request)
    assert kernel.Kernel("SM89", code, 0x1000).run(request) == expected
    for bias in (0, 10):
        header.write_text(f'static unsigned events = {bias};\nextern "C" unsigned observed() {{ return events; }}\n')
        engine = kernel.Kernel("SM89", code, 0x1000, instrumentation=Count(), fusion=True)
        assert engine.run(request) == expected
        assert engine.lib.observed() == bias + 2
