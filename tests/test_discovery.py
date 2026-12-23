import json, struct
from pathlib import Path
import pytest
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import discover_cli, discovery, discovery_trace, kernel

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


def generate(body, extra="", shared="", grid=1, **options):
    options.setdefault("provenance", True)
    image = cubin.kernel_image(assemble_cubin(program(body, extra, shared)), "k")
    return discovery.generate(image, grid=grid, block=2, **options)


def words(regions):
    return [x for region in regions for x, in struct.iter_unpack("<I", bytes.fromhex(region["hex"]))]


def test_replay(times3):
    case = discovery.generate(times3, grid=2, block=3, seed=42, provenance=True)
    assert case == discovery.generate(times3, grid=2, block=3, seed=42, provenance=True)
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
    assert case.reads[0]["address"] == 1 << 32


def test_limits(times3):
    with pytest.raises(RuntimeError, match="budget"):
        discovery.generate(times3, grid=1, block=2, max_memory=7)
    with pytest.raises(RuntimeError, match="instruction limit"):
        generate("again: BRA again;", max_steps=15)
    with pytest.raises(RuntimeError, match="outside allocations"):
        generate("MOV R2, 0; MOV R3, 0; LDG.E R5, [R2.64];")
    with pytest.raises(ValueError, match="inconsistent"):
        discovery.generate(times3, grid=1, block=1, pointers=[0], scalars=[0])


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('packed', [False, True])
def test_inactive_control_repairs(native, packed):
    if packed:
        extra = ".param shape, 16, 8"
        condition = """LDC.64 R4, c[0][$shape];
ISETP.LE.AND P0, PT, R4, RZ, PT;
ISETP.LE.OR P0, PT, R5, RZ, P0;"""
    else:
        extra = ".param count, 4, 4\n.param mode, 4, 4"
        condition = """MOV R4, c[0][$count];
MOV R5, c[0][$mode];
ISETP.LE.AND P0, PT, R4, RZ, PT;
ISETP.NE.OR P0, PT, R5, RZ, P0;"""
    image = cubin.kernel_image(assemble_cubin(program(condition + """
@P0 EXIT;
STG.E [R8.64], R0;""", extra)), 'k')
    case = discovery.generate(image, grid=1, block=2, native=native, max_attempts=12)
    assert case.stats["attempts"] > 1
    assert words(case.writes) == [0, 1]
    if packed:
        assert struct.unpack_from("<II", bytes.fromhex(case.arguments[2])) == (1, 1)
    else:
        assert int.from_bytes(bytes.fromhex(case.arguments[2]), "little") > 0
        assert case.arguments[3] == "00000000"
    discovery.replay(image, case)


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('memory, diagnostic', [(8, 'global memory budget exceeded'), (32, 'access outside allocations')])
def test_loop_bound_reclassified(native, memory, diagnostic, monkeypatch):
    monkeypatch.setattr(discovery, 'WINDOW', 16)
    source = program("""MOV R5, c[0][$count+4];
ISETP.NE.U32.AND P1, PT, R5, RZ, PT;
again:
ISETP.LT.U32.OR P0, PT, R0, c[0][$count], P1;
@!P0 EXIT;
IMAD.WIDE.U32 R8, R0, R11, c[0][$output];
STG.E [R8.64], R0;
IADD3 R0, R0, 2, RZ;
BRA again;""", ".param count, 8, 8")
    image = cubin.kernel_image(assemble_cubin(source), 'k')
    case = discovery.generate(image, grid=1, block=2, max_memory=memory, native=native, max_attempts=2)
    assert diagnostic in case.stats['failures'][0]
    assert case.arguments[2] == "0200000000000000"
    assert words(case.writes) == [0, 1]
    assert len(case.allocations) == 2
    discovery.replay(image, case, max_memory=memory)


def test_budget_keeps_buffer_pointers():
    with pytest.raises(RuntimeError, match=r"^discovery failed \(global memory budget exceeded, limit 7 bytes\)") as error:
        generate("""LDG.E R5, [R2.64];
STG.E [R8.64], R5;""", max_memory=7)
    assert len(str(error.value).splitlines()) == 1


@pytest.fixture(params=[2, 3333])
def counted_loop(request):
    iterations = request.param
    body = f"""UMOV UR4, URZ;
again:
UIADD3 UR4, UPT, UPT, UR4, 1, URZ;
UISETP.NE.AND UP0, UPT, UR4, {iterations}, UPT;
BRA.U UP0, again;
STG.E [R8.64], R0;"""
    image = cubin.kernel_image(assemble_cubin(program(body)), "k")
    return image, 8 + 3 * iterations


def test_bounded_loop_budget(counted_loop):
    image, steps = counted_loop
    case = discovery.generate(image, grid=1, block=2)
    assert case.status == "verified"
    assert case.stats["max_steps"] == discovery.MAX_STEPS == 200000
    assert case.stats["steps"] == 2 * steps
    assert words(case.writes) == [0, 1]
    assert discovery.generate(image, grid=1, block=2, max_steps=steps).stats["steps"] == 2 * steps
    assert discovery.replay(image, case, max_steps=steps)["steps"] == 2 * steps
    saved = dict(case.json(), stats=dict(case.stats, max_steps=steps - 1))
    with pytest.raises(RuntimeError, match=f"instruction limit \\({steps - 1}\\)"):
        discovery.replay(image, saved)
    assert discovery.replay(image, saved, max_steps=steps)["steps"] == 2 * steps
    for limit in {steps - 1, min(10000, steps - 1)}:
        with pytest.raises(RuntimeError, match=f"instruction limit \\({limit}\\)"):
            discovery.generate(image, grid=1, block=2, max_steps=limit)


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('blocks', [1, 2])
def test_total_instruction_budget(counted_loop, native, blocks):
    image, steps = counted_loop
    options = dict(grid=blocks, block=2, native=native)
    total = 2 * blocks * steps
    case = discovery.generate(image, max_total_steps=total, **options)
    assert case.stats["steps"] == total
    assert discovery.replay(image, case, native=native)["steps"] == total
    with pytest.raises(RuntimeError, match=f"total instruction limit \\({total - 1}\\)"):
        discovery.generate(image, max_total_steps=total - 1, max_attempts=1, **options)


def test_cli(tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    discover_cli.main([str(SOURCE), "--kernel", "times3", "--grid", "1,2", "--block", "2,1,1",
                       "--count", "2", "--arg", "0=0x40000000", "--pointer", "0", "-o", str(path)])
    records = list(map(json.loads, path.read_text().splitlines()))
    assert [r["seed"] for r in records] == [0, 1]
    assert records[0]["stats"]["max_steps"] == discovery.MAX_STEPS
    assert records[0]["memory"][0]["address"] == 0x40000000
    discover_cli.main([str(SOURCE), "--replay", str(path)])
    assert capsys.readouterr().err.count("replayed") == 2
    data = tmp_path / "one.cubin"
    data.write_bytes(assemble_cubin(program("STG.E [R8.64], R0;")))
    args = [str(data), "--grid", "1", "--block", "1"]
    discover_cli.main(args)
    assert json.loads(capsys.readouterr().out)["kernel"] == "k"
    discover_cli.main(args + ["--max-steps", "7"])
    assert json.loads(capsys.readouterr().out)["stats"]["max_steps"] == 7
    for options, status in ((["--max-memory", "1"], 1), (["--max-steps", "6"], 1), (["--max-total-steps", "6"], 1), (["--block", "0"], 2)):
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


@pytest.mark.parametrize('vector', [False, True])
def test_wide_indices(vector):
    load = 'LDG.E.128 R4, [R2.64];' if vector else 'LDG.E.64 R4, [R2.64];'
    case = generate(f'''{load}
IADD3 R6, P0, R8, R4, RZ;
IADD3.X R7, R9, R5, RZ, P0, !PT;
LDG.E R10, [R6.64];
STG.E [R8.64], R10;''', pattern='random')
    assert case.status == 'verified'
    assert any(r['width'] == 8 for r in case.stats['inferred_widths'])
    assert case.stats['attempts'] <= 3
    if vector:
        data = bytes.fromhex(case.memory[0]['hex'])
        assert data[:8] == bytes(8)
        assert data[8:16] != bytes(8)


@pytest.mark.parametrize("grid", [1, 10])
def test_repairs_across_buffer_preserve_data(grid):
    body = '''LDG.E R5, [R2.64];
IMAD.WIDE.U32 R6, R5, R11, c[0][$output];
LDG.E R10, [R6.64];
STG.E [R8.64], R10;'''
    a = generate(body, grid=grid, pattern='random', seed=17)
    b = generate(body, grid=grid, pattern='random', seed=17)
    assert a == b
    assert a.stats['attempts'] == 2
    assert len(a.stats['repairs']) == 1
    assert words(a.memory)[:2] == [0, 0]
    assert words(a.memory)[-1] != 0
    fixed = generate(body, grid=grid, pattern='random', seed=17, arguments={0: 0x40000000, 1: 0x80000000})
    assert list(map(lambda s: int.from_bytes(bytes.fromhex(s), 'little'), fixed.arguments)) == [0x40000000, 0x80000000]


def test_pointer_windows():
    def field(start, width=8):
        return discovery_trace.Source('arg', 0, start, start+width)

    sources = {field(i, 4) for i in range(48, 64, 4)} | {field(80, 4)}
    windows = discovery.pointer_windows(sources, [152], set(), set())
    assert windows == [field(48), field(56), *(field(i) for i in range(49, 56))]
    assert discovery.pointer_windows(sources, [152], set(), {field(48)}) == [field(56)]
    assert not discovery.pointer_windows(sources, [152], {0}, set())
    assert discovery.pointer_windows({field(i, 1) for i in range(3, 11)}, [16], set(), set()) == [field(3)]


def test_unchanged_fault_tries_sibling_pointer():
    image = cubin.kernel_image(assemble_cubin('''.target SM89
.kernel k
.param params, 32, 8
.registers 16, 8
S2R R0, SR_TID.X;
MOV R2, c[0][$params+16];
MOV R3, c[0][$params+20];
IMAD R2, R0, c[0][$params], R2;
IMAD R3, R0, c[0][$params+4], R3;
ULDC.64 UR4, c[0][0x118];
LDG.E R5, [R2.64];
EXIT;
.endkernel'''), 'k')
    case = discovery.generate(image, grid=1, block=2, max_attempts=3)
    assert case.stats["attempts"] == 3
    assert len(case.allocations) == 1
    assert bytes.fromhex(case.arguments[0])[:16] == bytes(16)


def structured_image(split=False):
    pointer = 'MOV R2, c[0][$params+8]; MOV R3, c[0][$params+12];' if split else 'ULDC.64 UR2, c[0][$params+8]; MOV R2, UR2; MOV R3, UR3;'
    return cubin.kernel_image(assemble_cubin(f'''.target SM89
.kernel k
.param params, 288, 8
.registers 16, 8
S2R R0, SR_TID.X;
ISETP.GE.U32.AND P0, PT, R0, c[0][$params+272], PT;
@P0 EXIT;
{pointer}
ULDC.64 UR4, c[0][0x118];
LDG.E R5, [R2.64];
STG.E [R2.64], R5;
EXIT;
.endkernel'''), 'k')


@pytest.mark.parametrize('split', [False, True])
def test_structured_fields(split):
    image = structured_image(split)
    case = discovery.generate(image, grid=1, block=2)
    payload = bytes.fromhex(case.arguments[0])
    assert int.from_bytes(payload[272:276], 'little') == 2
    assert int.from_bytes(payload[8:16], 'little') >= 1 << 32
    assert payload[:8] + payload[16:272] + payload[276:] == bytes(276)
    assert 'arg0[272:276]' in case.stats['control_inputs']
    assert len(case.allocations) == 1
    discovery.replay(image, case)
    with pytest.raises(RuntimeError, match='no global memory activity'):
        discovery.generate(image, grid=1, block=2, arguments={0: 0})


def patch_call(image, call):
    from sass.assemble import instruction
    code = bytearray(image['code'])
    nop = instruction.assemble('SM89', 'NOP')[0]
    pc = next(i*16 for i,w in enumerate(cubin.words(code)) if w == nop)
    code[pc:pc+16] = instruction.assemble('SM89', call+';')[0]
    image['code'] = bytes(code)
    return pc


def assertion_image(symbol='__assertfail', condition='NE', overwritten=False, addend=0):
    image = cubin.kernel_image(assemble_cubin(program(f'''MOV R5, c[0][$n];
ISETP.{condition}.U32.AND P0, PT, R5, 1, PT;
@P0 BRA fail;
STG.E [R8.64], R5;
EXIT;
fail:
MOV R0, 0;
LDC.64 R2, c[4][R0];
LEPC R14;
{'MOV R2, 0;' if overwritten else ''}
NOP;
EXIT;''', '.param n, 4, 4')), 'k')
    patch_call(image, 'CALL.ABS.NOINC R2')
    image.update(constants={**image['constants'], 4: bytes(8)},
                 relocations=[dict(section='.nv.constant4', offset=0, symbol=symbol, type=2, addend=addend)])
    return image


@pytest.mark.parametrize("grid", [1, 10])
def test_assertion_refinement(grid):
    image = assertion_image()
    case = discovery.generate(image, grid=grid, block=2)
    assert case.stats['attempts'] == 2
    assert case.stats['engine'] == 'native'
    reference = discovery.generate(image, grid=grid, block=2, native=False)
    assert (case.arguments, case.memory, case.writes) == (reference.arguments, reference.memory, reference.writes)
    for key in ('assertions', 'attempts', 'failures', 'argument_repairs', 'repairs'):
        assert case.stats[key] == reference.stats[key]
    assert case.stats['assertions'][0]['symbol'] == '__assertfail'
    assert case.stats['assertions'][0]['dependencies'] == ['arg2']
    assert case.stats['assertions'][0]['lane'] == 0
    discovery.replay(image, case)
    with pytest.raises(RuntimeError, match='confirmed device assertion'):
        discovery.generate(image, grid=1, block=2, max_attempts=1)
    with pytest.raises(RuntimeError, match='confirmed device assertion'):
        discovery.generate(image, grid=1, block=2, arguments={2: 2})


@pytest.mark.parametrize('symbol,overwritten,addend', [('ordinary', False, 0), ('__assertfail', True, 0), ('__assertfail', False, 8)])
def test_ordinary_call_keeps_emulator_error(symbol, overwritten, addend):
    from sass import launch
    from sass.emulate import reference
    image = assertion_image(symbol, overwritten=overwritten, addend=addend)
    request = launch.kernel_request(image, [1 << 32, 2 << 32, 2], [], grid=1, block=2, output=dict(address=0, size=0))
    expected = reference.run_kernel(request, image['arch'])['error']
    with pytest.raises(RuntimeError) as error:
        discovery.generate(image, grid=1, block=2)
    assert str(error.value) == expected
    assert 'confirmed device assertion' not in str(error.value)


@pytest.mark.parametrize('affects', ['address', 'control', 'stored'])
@pytest.mark.parametrize("grid", [1, 10])
def test_approximation_provenance(affects, grid):
    tail = dict(address='''F2I.U32.TRUNC.NTZ R6, R5;
IMAD.WIDE.U32 R6, R6, R11, c[0][$input];
LDG.E R5, [R6.64];
STG.E [R8.64], R5;''', control='''FSETP.GE.AND P0, PT, R5, RZ, PT;
@P0 STG.E [R8.64], R5;''', stored='STG.E [R8.64], R5;')[affects]
    body = f'MOV R5, 0x40000000; MUFU.LG2 R5, R5;\n{tail}'
    with pytest.raises(RuntimeError, match='MUFU approximation is unresolved'):
        generate(body)
    case = generate(body, grid=grid, approximate=True)
    assert case.status == 'unverified'
    record, = case.stats['approximations']
    assert record['operation'] == 'MUFU.LG2'
    assert affects in record['affects']
    assert set(record['affects']) <= {'address', 'control', 'stored'}
    image = cubin.kernel_image(assemble_cubin(program(body)), 'k')
    with pytest.raises(RuntimeError, match='MUFU approximation is unresolved'):
        discovery.replay(image, case)


def test_approximation_prefers_exact_and_preserves_errors(times3):
    assert discovery.generate(times3, grid=1, block=2, approximate=True).status == 'verified'
    with pytest.raises(RuntimeError, match='outside allocations'):
        generate('MOV R5, 0x3f800000; MUFU.LG2 R5, R5; MOV R2, 0; MOV R3, 0; LDG.E R5, [R2.64];', approximate=True)
    with pytest.raises(RuntimeError, match='instruction limit'):
        generate('MOV R5, 0x3f800000; MUFU.LG2 R5, R5; again: BRA again;', approximate=True, max_steps=20)


@pytest.mark.parametrize('operation,bits,result', [
    ('lg2', 0x40000000, 0x3f800000), ('lg2', 0, 0xff800000),
    ('ex2', 0xff800000, 0), ('ex2', 0x7f800000, 0x7f800000),
    ('ex2', 0x7f7fffff, 0x7f800000), ('sqrt', 0x80000000, 0x80000000),
    ('sqrt', 0x7f800000, 0x7f800000),
])
def test_host_fp32(operation, bits, result):
    from sass.emulate import discovery_runtime
    assert discovery_runtime.fp32(operation, bits) == result


def test_legacy_case(times3):
    record = discovery.generate(times3, grid=1, block=2).json()
    assert record.pop('status') == 'verified'
    assert discovery.Case(**record).status == 'verified'
    discovery.replay(times3, record)


def test_approximate_cli(tmp_path, capsys):
    source = tmp_path/'mufu.sass'
    source.write_text(program('MOV R5, 0x3f800000; MUFU.LG2 R5, R5; STG.E [R8.64], R5;'))
    output = tmp_path/'mixed.jsonl'
    discover_cli.main([str(source), '--grid', '1', '--block', '1', '--approximate', '-o', str(output)])
    record = json.loads(output.read_text())
    assert record['status'] == 'unverified'
    assert 'unverified' in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        discover_cli.main([str(source), '--replay', str(output), '--approximate'])
    assert error.value.code == 1


@pytest.mark.parametrize('rela', [False, True])
def test_elf_assertion_relocations(rela):
    names = b'\0.names\0.strings\0.symbols\0.nv.constant4\0.reloc\0'
    strings = b'\0__assertfail\0'
    symbols = bytes(24) + struct.pack('<IBBHQQ', 1, 0x12, 0, 0, 0, 0)
    relocation = struct.pack('<QQ', 8, 1 << 32 | 2) + (struct.pack('<q', -4) if rela else b'')
    bodies = [b'', names, strings, symbols, bytes(16), relocation]
    data = bytearray(64)
    headers = []
    for i, (name, body) in enumerate(zip(('', '.names', '.strings', '.symbols', '.nv.constant4', '.reloc'), bodies)):
        offset = len(data)
        data.extend(body)
        type_, link, info, entry = {0: (0, 0, 0, 0), 1: (3, 0, 0, 0), 2: (3, 0, 0, 0),
                                   3: (2, 2, 1, 24), 4: (1, 0, 0, 0), 5: (4 if rela else 9, 3, 4, len(relocation))}[i]
        headers.append(struct.pack('<IIQQQQIIQQ', names.index(name.encode()) if name else 0, type_, 0, 0,
                                   offset, len(body), link, info, 1, entry))
    shoff = len(data)
    data.extend(b''.join(headers))
    data[:4] = b'\x7fELF'
    struct.pack_into('<Q', data, 0x28, shoff)
    struct.pack_into('<HHH', data, 0x3a, 64, len(headers), 1)
    record, = cubin.relocation_metadata(bytes(data))
    assert record == dict(section='.nv.constant4', offset=8, type=2, symbol='__assertfail',
                          symbol_section='', value=0, size=0, undefined=True, addend=-4 if rela else 0)


def test_mixed_status_jsonl(tmp_path, capsys):
    path = tmp_path/'mixed.sass'
    path.write_text(program('''LDG.E R5, [R2.64];
ISETP.LT.U32.AND P0, PT, R5, 3, PT;
@P0 BRA store;
MOV R5, 0x3f800000;
MUFU.LG2 R5, R5;
store: STG.E [R8.64], R5;'''))
    out = tmp_path/'cases.jsonl'
    discover_cli.main([str(path), '--grid', '1', '--block', '1', '--count', '2', '--approximate', '-o', str(out)])
    records = list(map(json.loads, out.read_text().splitlines()))
    assert {r['status'] for r in records} == {'verified', 'unverified'}
    assert {'verified', 'unverified'} <= set(capsys.readouterr().err.split())


def test_approximation_replay_discrepancies(monkeypatch):
    original = discovery.replay
    def corrupt(image, case, **options):
        case.writes[0]['hex'] = '00000000'
        return original(image, case, **options)
    monkeypatch.setattr(discovery, 'replay', corrupt)
    # A replay discrepancy must not become an unverified candidate, even with opt-in enabled.
    with pytest.raises(ValueError, match='final bytes'):
        generate('MOV R5, 7; STG.E [R8.64], R5;', approximate=True)


def test_overlapping_wide_loads():
    body = '''LDG.E R4, [R2.64+0x4];
LDG.E.64 R4, [R2.64];
IADD3 R6, P0, R8, R4, RZ;
IADD3.X R7, R9, R5, RZ, P0, !PT;
LDG.E R10, [R6.64];
STG.E [R8.64], R10;'''
    case = generate(body, pattern='random')
    assert case == generate(body, pattern='random')
    assert case.status == 'verified'
    assert case.stats['attempts'] <= discovery.MAX_ATTEMPTS


@pytest.mark.parametrize('external', [False, True])
@pytest.mark.parametrize('assert_metadata', [False, True])
def test_independent_structure_controls_and_pointers(external, assert_metadata):
    source = '''.target SM89
.kernel k
.param params, 40, 8
.registers 16, 8
S2R R0, SR_TID.X;
ISETP.GE.U32.AND P0, PT, R0, c[0][$params+16], PT;
@P0 EXIT;
MOV R5, c[0][$params+20];
ISETP.NE.U32.AND P0, PT, R5, 1, PT;
@P0 EXIT;
ULDC.64 UR2, c[0][$params];
MOV R2, UR2;
MOV R3, UR3;
ULDC.64 UR6, c[0][$params+8];
MOV R6, UR6;
MOV R7, UR7;
ULDC.64 UR4, c[0][0x118];
LDG.E R5, [R2.64];
STG.E [R6.64], R5;
EXIT;
.endkernel'''
    if external: source = source.replace('.param params, 40, 8', '.param params, 40, 8\n.param external, 8, 8')
    if assert_metadata:
        source = source.replace('S2R R0, SR_TID.X;', 'LDC.64 R10, c[4][RZ];\nS2R R0, SR_TID.X;')
    image = cubin.kernel_image(assemble_cubin(source), 'k')
    if assert_metadata:
        image['constants'][4] = bytes(8)
        image['relocations'] = [dict(section='.nv.constant4', offset=0, symbol='__assertfail', type=2)]
    case = discovery.generate(image, grid=1, block=2, arguments={1: 4 << 32} if external else {})
    payload = bytes.fromhex(case.arguments[0])
    assert struct.unpack_from('<II', payload, 16) == (2, 1)
    assert len({lo for lo, _ in case.allocations}) == 2+external
    if external: assert int.from_bytes(bytes.fromhex(case.arguments[1]), 'little') == 4 << 32
    assert 'count' in case.stats['argument_roles']['arg0[16:20]']
    assert payload[24:] == bytes(16)
    discovery.replay(image, case)


def test_approximation_prefers_exact():
    case = generate('MOV R5, 0x3f800000; MUFU.EX2 R5, R5; STG.E [R8.64], R5;', approximate=True)
    assert case.status == 'verified'
    assert case.stats['approximations'] == []


def test_approximation_control_dependency():
    case = generate('''MOV R5, 0x3f800000;
MUFU.LG2 R5, R5;
FSETP.GE.AND P0, PT, R5, RZ, PT;
@P0 MOV R6, 7;
STG.E [R8.64], R6;''', approximate=True)
    assert {'control', 'stored'} <= set(case.stats['approximations'][0]['affects'])


def test_unrelated_strict_replay_error(monkeypatch):
    def failure(*args, **options): raise RuntimeError('unrelated replay failure')
    monkeypatch.setattr(discovery, 'replay', failure)
    with pytest.raises(RuntimeError, match='unrelated replay failure'):
        generate('MOV R5, 0x3f800000; MUFU.LG2 R5, R5; STG.E [R8.64], R5;', approximate=True)


def test_same_load_keeps_other_allocation():
    case = generate('''ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
SEL R6, R2, R8, P0;
SEL R7, R3, R9, P0;
LDG.E R5, [R6.64];
@P0 IMAD.WIDE.U32 R6, R5, R11, c[0][$input];
@P0 LDG.E R10, [R6.64];
STG.E [R8.64], R5;''', pattern='random')
    assert case.stats['attempts'] == 2
    assert words(case.memory)[0] == 0
    assert words(case.memory)[-1] != 0
    assert words(case.writes) == [0, words(case.memory)[-1]]


def test_cli_links_device_call(tmp_path, capsys):
    import subprocess
    from sass import paths
    from tests.harness.selection import missing

    if reason := missing(paths.PTXAS):
        pytest.skip(reason)
    source = (paths.ROOT / "tests/kernels/lepc.ptx").read_text()
    ptx, obj, saved = (tmp_path / name for name in ("direct.ptx", "direct.cubin", "cases.jsonl"))
    ptx.write_text(source.replace("ptr, (), proto", "anchor, ()")
                   .replace("sub.u64 delta, value, ptr;", "mov.u64 delta, value;"))
    subprocess.run([paths.PTXAS, "-arch=sm_89", "-c", "-pic=false", ptx, "-o", obj], check=True)
    data = obj.read_bytes()
    call, = [r for r in cubin.relocation_metadata(data) if r["type"] == 58]
    assert call["symbol_section"] == ".text.anchor"
    assert call["section"] == ".text.lepc_anchor"
    discover_cli.main([str(obj), "--kernel", "lepc_anchor", "--grid", "1", "--block", "1",
                       "-o", str(saved)])
    case = json.loads(saved.read_text())
    assert case["status"] == "verified"
    assert [write["hex"] for write in case["writes"]] == ["8877665544332211"]
    discover_cli.main([str(obj), "--replay", str(saved)])
    assert "replayed" in capsys.readouterr().err


def test_merge_dependencies():
    from random import Random
    rng = Random(42)
    for count in (0, 1, 4, 32, 256):
        sources = set()
        covered = {}
        for _ in range(count):
            key = rng.choice(('mem', 'arg')), rng.randrange(4)
            start = rng.randrange(64)
            stop = start + rng.randrange(1, 9)
            sources.add(discovery_trace.Source(*key, start, stop))
            covered.setdefault(key, set()).update(range(start, stop))
        expected = set()
        for key, offsets in covered.items():
            for start in offsets:
                if start - 1 in offsets: continue
                stop = start + 1
                while stop in offsets: stop += 1
                expected.add(discovery_trace.Source(*key, start, stop))
        assert discovery_trace.merged(sources) == expected


@pytest.mark.parametrize("total,limit,ids", [(2, 3, None), (3, 3, None), (4, 1, [0]), (10, 3, [0, 4, 9])])
def test_block_selection(times3, total, limit, ids):
    case = discovery.generate(times3, grid=total, block=3, max_blocks=limit)
    assert case.block_ids == ids
    assert case.version == (2 if ids else 1)
    assert ("block_ids" in case.json()) == bool(ids)
    expected = ids or list(range(total))
    assert case.stats["threads"] == discovery.replay(times3, json.loads(json.dumps(case.json())))["threads"] == 3 * len(expected)
    assert case.stats["total_threads"] == total * 3
    assert words(case.writes) == [3*x + 1 for x in words(case.memory)]
    if ids:
        assert [m["address"] for m in case.memory] == [(1 << 32) + i * 12 for i in ids]
        with pytest.raises(ValueError, match="sampled"): case.request(times3)


def test_invalid_blocks(times3):
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_blocks"):
            discovery.generate(times3, grid=3, block=1, max_blocks=limit)
    case = discovery.generate(times3, grid=10, block=1)
    assert case.block_ids == [0, 1, 2, 3, 5, 6, 7, 9]
    for ids in (None, [], [0, 0], [10], [-1], [True], [0.0], "1", list(range(10))):
        with pytest.raises(ValueError, match="selection"): discovery.replay(times3, dict(case.json(), block_ids=ids))


def test_sampled_geometry():
    body = """S2R R4, SR_CTAID.X;
S2R R5, SR_CTAID.Y;
S2R R6, SR_CTAID.Z;
IMAD R5, R6, c[0][0x10], R5;
IMAD R4, R5, c[0][0xc], R4;
IMAD R4, R4, c[0][0], R0;
IMAD.WIDE.U32 R8, R4, R11, c[0][$output];
MOV R5, c[0][0xc];
IMAD R5, R5, c[0][0], R4;
STG.E [R8.64], R5;"""
    image = cubin.kernel_image(assemble_cubin(program(body)), "k")
    case = discovery.generate(image, grid=(3, 2, 2), block=2, max_blocks=4)
    assert words(case.writes) == [6 + i for i in (0, 1, 6, 7, 14, 15, 22, 23)]


def test_sampled_communication():
    body = """LDG.E R5, [R2.64];
IADD3 R5, R5, 1, RZ;
STG.E [R2.64], R5;
SHFL.IDX PT, R6, R5, 0x1, 0x1f;
STS [RZ], R6;
BAR.SYNC 0;
LDS R7, [RZ];
STG.E [R8.64], R7;"""
    image = cubin.kernel_image(assemble_cubin(program(body, shared=".shared 4")), "k")
    case = discovery.generate(image, grid=100, block=2, max_blocks=3)
    x, y = words(case.memory)
    assert words(case.writes) == [x+3, y+3, y+3, y+3]


def test_sampled_residency(times3, monkeypatch):
    from weakref import WeakSet
    live, starts = WeakSet(), []
    group = discovery_trace.Kernel.group

    def track(self, threads, scope):
        lanes = group(self, threads, scope)
        assert not live
        live.update(lanes)
        starts.append(threads.start)
        return lanes

    monkeypatch.setattr(discovery_trace.Kernel, "group", track)
    case = discovery.generate(times3, grid=65536, block=4, native=False)
    assert starts == [4 * i for i in case.block_ids] * 2


def test_sampled_cli(tmp_path, capsys):
    path = tmp_path / "sample.jsonl"
    discover_cli.main([str(SOURCE), "--kernel", "times3", "--grid", "10", "--block", "3",
                       "--max-blocks", "2", "-o", str(path)])
    discover_cli.main([str(SOURCE), "--replay", str(path)])
    log = capsys.readouterr().err
    assert log.count("2/10 blocks, 6/30 threads, strict sampled replay passed") == 2
    assert json.loads(path.read_text())["stats"]["sampled"]


def test_resolved_dependency_cache_evicts_without_losing_sources(monkeypatch):
    from sys import getsizeof
    from sass.emulate import discovery_dependencies

    sources = [discovery_trace.Source("mem", i, i, i+1) for i in range(8)]
    pair = frozenset(sources[:2])
    monkeypatch.setattr(discovery_dependencies, "RESOLVED_CACHE_BYTES", getsizeof(pair))
    pool = discovery_dependencies.Pool()
    ids = [pool.source(source) for source in sources]
    first = pool.union(*ids[:2])
    second = pool.union(*ids[2:4])

    assert pool.resolve(first) == pair
    assert pool.resolve(second) == frozenset(sources[2:4])
    assert first not in pool.resolved
    assert pool.resolve(pool.union(first, second, *ids[4:])) == frozenset(sources)
    assert pool.resolve(first) == pair
    assert list(pool.resolved) == [first]


def test_assertion_replay():
    image = assertion_image()
    case = discovery.generate(image, grid=1, block=2)
    case.arguments[2] = '02000000'
    for native in (True, False):
        with pytest.raises(RuntimeError, match='thread 0 .*confirmed device assertion __assertfail'):
            discovery.replay(image, case, native=native)


def test_invalid_assertion_relocations():
    image = assertion_image()
    valid, = image['relocations']
    image['relocations'] = [dict(valid, **change) for change in (
        dict(offset=-1), dict(offset=1), dict(section='.nv.constant4.other'), dict(addend=1),
        dict(type=56, section='.text.k'), dict(type=58, section='.text.k', offset=3))]
    assert cubin.assertions(image) == ((), ())
