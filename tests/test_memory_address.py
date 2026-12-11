import pytest
from sass.assemble import encoding, source
from sass.decode import pydecode
from sass.semantics import family
from sass.sleigh import gen, modifiers
from tests.harness import autocases, lifted


@pytest.mark.parametrize("arch", ["SM75", "SM80", "SM86", "SM89", "SM90", "SM100", "SM101", "SM103", "SM107", "SM120"])
@pytest.mark.parametrize("opcode", ["ldg", "stg", "ld", "st"])
@pytest.mark.parametrize("bits", [32, 64])
def test_uniform_address(arch, opcode, bits):
    cls = f"{opcode}_uniform__Ra{bits}"
    try: klass = encoding.klass(arch, cls)
    except StopIteration: pytest.skip("form absent")
    e = klass.operand_types.get("e")
    fields = dict(Ra=2, Ra_offset=0, sz="32")
    if e: fields["e"] = "E"
    decoded = pydecode.decode(arch, bytes.fromhex(encoding.encode(arch, cls, **fields)))
    cases = autocases.generate(arch, cls, modifiers.settings(arch, decoded), sample=100)
    assert cases
    for case in cases:
        assert not lifted.run(arch, "exact", case)[1], case


@pytest.mark.parametrize("arch", ["SM75", "SM80", "SM86", "SM89", "SM90", "SM100", "SM101", "SM103", "SM107", "SM120"])
def test_explicit_address_spans(arch):
    generator = gen.Gen(arch)
    for klass in generator.arch.classes:
        bits = next((bits for bits in (32, 64) if f"input_reg_sz_{bits}_dist" in klass.operand_types), None)
        if bits is None: continue
        for roles in (family.roles(arch), source.roles(arch), generator.roles):
            operand = next(o for o in roles[klass.name]["operands"] if o["name"] == "Ra")
            assert operand["span"] == bits // 32, klass.name
