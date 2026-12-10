"""Memory extents checked against source indexing, independently of the range calculation."""
import json
from itertools import product
from pathlib import Path
import pytest
from sass.assemble import assemble_cubin
from sass.semantics import bitvec
from sass.symbolic import bounds, buffers, execute, normal
from sass.symbolic.__main__ import main

HERE = Path(__file__).parent
CONV3D = (HERE / "symbolic/Conv3d-3x3x3.cubin").read_bytes()
TILES = (HERE / "symbolic/tiles.cubin").read_bytes()
TIMES3 = assemble_cubin((HERE.parent / "examples/emulator/times3.sass").read_text())
EMPTY = assemble_cubin(".target SM89\n.kernel k\n.param p, 8, 8\n.param n, 4, 4\n.registers 4, 4\nEXIT;\n.endkernel\n")


def by_pointer(result):
    assert not result.unresolved
    return {b.pointer: b for b in result.buffers}


def require(b, addresses, values):
    assert b.status != "unknown", b.reasons
    lo = min(addresses, default=0)
    hi = max((a + w for a, w in addresses.items()), default=0)
    actual_lo, actual_hi = b.min_offset.evaluate(values), b.end_offset.evaluate(values)
    assert actual_lo <= lo and actual_hi >= hi
    if b.status == "exact": assert (actual_lo, actual_hi) == (lo, hi)
    assert b.bytes.evaluate(values) == max(0, actual_hi)
    return actual_hi


def synthetic(monkeypatch, offset, guard=normal.TRUE, *, width=32, kind="load", extra=(), trips=(), loops=()):
    pointer = bitvec.param("arg0", 64)
    access = execute.Access(0x10, "test", kind, "ram", width, pointer + offset, guard, loops)
    monkeypatch.setattr(execute, "analysis", lambda *_: ([access, *extra], trips))
    return buffers.analyze(EMPTY, "k")


def test_times3():
    result = by_pointer(buffers.analyze(TIMES3, "times3"))
    assert set(result) == {"arg0", "arg1"}
    for b in result.values():
        assert b.status == "exact" and str(b.bytes) == "4*nctaid.x*ntid.x"
        for block, grid in product((1, 7, 32), (1, 3, 9)):
            assert b.bytes.evaluate({"ntid.x": block, "nctaid.x": grid}) == 4 * block * grid
    concrete = buffers.analyze(TIMES3, "times3", block=(32, 1, 1), grid=(3, 1, 1))
    assert all(b.bytes.evaluate({}) == 384 for b in concrete.buffers)


@pytest.mark.parametrize("stride,shift,width", [(4, 0, 32), (8, 16, 32), (4, -8, 32), (4, -128, 32), (16, 0, 128)])
def test_guarded_strides(monkeypatch, stride, shift, width):
    i, n = bitvec.param("tid.x", 64), bitvec.zext(bitvec.param("arg1", 32), 64)
    result = synthetic(monkeypatch, i * stride + shift, i < n, width=width)
    b, = result.buffers
    assert b.status == "exact"
    for block, count in product((1, 4, 17), (0, 1, 3, 20)):
        values = {"ntid.x": block, "arg1": count}
        offsets = {stride * j + shift: width // 8 for j in range(min(block, count))}
        require(b, offsets, values)
        assert b.preceding_bytes.evaluate(values) == max(0, -min(offsets, default=0))


def test_guard_not_in_address(monkeypatch):
    i, n = bitvec.param("tid.x", 32), bitvec.param("arg1", 32)
    b, = synthetic(monkeypatch, bitvec.const(16, 64), i < n).buffers
    assert b.bytes.evaluate({"ntid.x": 32, "arg1": 0}) == 0
    assert b.bytes.evaluate({"ntid.x": 32, "arg1": 1}) == 20


def test_negative_coefficient_and_lower_guard(monkeypatch):
    i = bitvec.param("tid.x", 64)
    b, = synthetic(monkeypatch, 64 - 4 * i, bitvec.const(3, 64) <= i).buffers
    for block in (1, 3, 4, 9):
        require(b, {64 - 4 * j: 4 for j in range(3, block)}, {"ntid.x": block})


def test_combined_access_widths_and_atomics(monkeypatch):
    p, i = bitvec.param("arg0", 64), bitvec.param("tid.x", 64)
    extra = [execute.Access(0x20, "store", "store", "ram", 128, p + 4 * i + 64, normal.TRUE),
             execute.Access(0x30, "atomic", "atomic", "ram", 32, p + 4 * i + 128, normal.TRUE)]
    b, = synthetic(monkeypatch, 4 * i, extra=extra).buffers
    assert b.sites == (0x10, 0x20, 0x30)
    require(b, {4*j + shift: size for j in range(7) for shift, size in ((0, 4), (64, 16), (128, 4))}, {"ntid.x": 7})


def test_correlated_index_is_not_exact(monkeypatch):
    i = bitvec.param("tid.x", 64)
    b, = synthetic(monkeypatch, i * (16 - i)).buffers
    assert b.status == "upper_bound"
    for n in range(1, 17): require(b, {j * (16-j): 4 for j in range(n)}, {"ntid.x": n})


def test_loaded_index_and_unattributed_access(monkeypatch):
    b, = synthetic(monkeypatch, bitvec.param("ld@0.0", 64)).buffers
    assert b.status == "unknown" and b.bytes is None
    unknown = execute.Access(0x20, "load", "load", "ram", 32, bitvec.param("entry.R0", 64), normal.TRUE)
    result = synthetic(monkeypatch, bitvec.const(0, 64), extra=[unknown])
    assert result.unresolved and result.buffers[0].status == "unknown"
    assert result.buffers[0].partial and result.buffers[0].json()["partial"]["end_offset"] == "4"


def test_pointer_combination_is_not_scalar_size(monkeypatch):
    other = bitvec.param("arg2", 64)
    result = synthetic(monkeypatch, other)
    assert result.unresolved and not result.buffers


def test_unsolved_loop(monkeypatch):
    i = bitvec.param("i.0x40", 64)
    t = execute.Trips(0x40, None, None, normal.TRUE)
    b, = synthetic(monkeypatch, 4 * i, trips=[t], loops=(0x40,)).buffers
    assert b.status == "upper_bound"
    for n in (0, 1, 5): require(b, {4*j: 4 for j in range(n)}, {"n.0x40": n})


def test_data_guard_is_conservative(monkeypatch):
    i = bitvec.param("tid.x", 64)
    b, = synthetic(monkeypatch, 4 * i, bitvec.param("ld@0.0", 32) < bitvec.const(10, 32)).buffers
    assert b.status == "upper_bound" and b.bytes.evaluate({"ntid.x": 8}) == 32


def test_unsigned_range_guard(monkeypatch):
    i = bitvec.param("tid.x", 32)
    guard = i - bitvec.const(1, 32) < bitvec.const(4, 32)
    b, = synthetic(monkeypatch, 4 * bitvec.zext(i, 64), guard).buffers
    for block in (1, 2, 4, 8):
        require(b, {4*j: 4 for j in range(block) if ((j-1) & 0xffffffff) < 4}, {"ntid.x": block})


def test_solved_loop_and_false_guard(monkeypatch):
    i = bitvec.param("i.0x40", 64)
    count = normal.Poly.atom(bitvec.param("arg1", 32))
    trip = execute.Trips(0x40, None, count, normal.TRUE)
    b, = synthetic(monkeypatch, 4 * i, trips=[trip], loops=(0x40,)).buffers
    for n in (0, 1, 5): require(b, {4*j: 4 for j in range(n)}, {"arg1": n})
    b, = synthetic(monkeypatch, bitvec.const(16, 64), normal.FALSE).buffers
    assert b.bytes.evaluate({}) == 0


def test_thread_dependent_trip_count_is_conservative(monkeypatch):
    i, thread = bitvec.param("i.0x40", 64), bitvec.param("tid.x", 64)
    count = normal.Poly.atom(thread) + normal.Poly.constant(1)
    trip = execute.Trips(0x40, None, count, normal.TRUE)
    b, = synthetic(monkeypatch, 4 * (thread-i), trips=[trip], loops=(0x40,)).buffers
    assert b.status == "upper_bound"
    for size in (1, 4, 9):
        require(b, {4*(t-j): 4 for t in range(size) for j in range(t+1)}, {"ntid.x": size})


@pytest.fixture(scope="module")
def gemm(): return by_pointer(buffers.analyze(TILES, "tiled_gemm", block=(16, 16, 1)))


@pytest.mark.parametrize("m,n,k,gx,gy", [(17,19,23,2,2), (32,32,32,2,2), (7,9,40,1,1),
                                             (17,19,23,1,1), (33,35,1,2,1), (17,0,23,2,1), (0,19,23,1,2), (17,19,0,2,2)])
def test_tiled_gemm(gemm, m, n, k, gx, gy):
    values = {"arg0[223:192]": m, "arg0[255:224]": n, "arg0[287:256]": k,
              "nctaid.x": gx, "nctaid.y": gy}
    refs = {p: {} for p in gemm}
    for bx, by, x, y in product(range(gx), range(gy), range(16), range(16)):
        row, col = 16 * bx + x, 16 * by + y
        if row < m and col < n: refs["arg0[63:0]"][4 * (row + col * m)] = 4
        for t in range((k + 15) // 16):
            ak, bk = 16 * t + y, 16 * t + x
            if row < m and ak < k: refs["arg0[127:64]"][4 * (row + ak * m)] = 4
            if bk < k and col < n: refs["arg0[191:128]"][4 * (bk + col * k)] = 4
    assert set(gemm) == {"arg0[63:0]", "arg0[127:64]", "arg0[191:128]"}
    for p, b in gemm.items():
        # These fixtures must remain useful even though correlated guard ranges are marked conservative.
        assert require(b, refs[p], values) == max((a + w for a, w in refs[p].items()), default=0)
    if m and n and k and gx * 16 >= m and gy * 16 >= n:
        assert [gemm[p].bytes.evaluate(values) for p in ("arg0[127:64]", "arg0[191:128]", "arg0[63:0]")] == [4*m*k, 4*k*n, 4*m*n]


@pytest.fixture(scope="module")
def copy(): return by_pointer(buffers.analyze(TILES, "tile_copy", block=(8, 8, 1)))


@pytest.mark.parametrize("w,h,gx,gy", [(19,17,3,3), (16,16,2,2), (19,17,1,2), (1,1,1,1), (0,17,1,3)])
def test_tile_copy(copy, w, h, gx, gy):
    offsets = {4 * (y*w+x): 4 for bx, by, tx, ty in product(range(gx), range(gy), range(8), range(8))
               if (x := bx*8+tx) < w and (y := by*8+ty) < h}
    for b in copy.values():
        values = {"arg2": w, "arg3": h, "nctaid.x": gx, "nctaid.y": gy}
        assert require(b, offsets, values) == max((a + s for a, s in offsets.items()), default=0)


def test_interleaved_rows():
    from tests.test_launch_config import TILES
    result = by_pointer(buffers.analyze(TILES, "k", block=(16, 1, 1), grid=(2, 1, 1)))
    offsets = {64*b + 4*t + row: 4 for b, t, row in product(range(2), range(16), (0, 256))}
    b = result["arg0"]
    assert require(b, offsets, {}) == 384
    assert b.bytes.evaluate({}) > sum(offsets.values())


def test_conv3d():
    result = by_pointer(buffers.analyze(CONV3D, "conv3d_kernel", block=(1024, 1, 1), grid=(64, 1, 1)))
    from tests.test_symbolic import conv3d_reference
    # Boundary threads include every padding face and the unpadded interior.
    loads = {"arg0": {}, "arg2": {}}
    for bx, z, y, x, iteration in product(range(64), range(4), (0, 1, 14, 15), (0, 1, 14, 15), (0, 7)):
        for (pointer, index) in conv3d_reference(bx, z*256+y*16+x, iteration): loads[pointer][4*index] = 4
    require(result["arg0"], loads["arg0"], {})
    require(result["arg2"], loads["arg2"], {})
    require(result["arg1"], {0: 4, 262140: 4}, {})
    assert result["arg0"].bytes.evaluate({}) == 13824
    assert result["arg1"].bytes.evaluate({}) == 262144
    assert result["arg2"].min_offset.evaluate({}) == 0
    assert result["arg2"].bytes.evaluate({}) == 131072
    assert max(loads["arg0"]) + 4 == 13824 and max(loads["arg2"]) + 4 == 131072


def symbols(e):
    return {e.args[0]} if e.op == "symbol" else set().union(*(symbols(a) for a in e.args if isinstance(a, bounds.Expr)))


@pytest.fixture(scope="module")
def symbolic_conv3d(): return by_pointer(buffers.analyze(CONV3D, "conv3d_kernel"))


@pytest.mark.parametrize("block,grid", [(1,1), (17,2), (63,3), (129,5), (513,7)])
def test_conv3d_symbolic_launch(symbolic_conv3d, block, grid):
    from tests.test_symbolic import conv3d_reference
    refs = {p: {} for p in symbolic_conv3d}
    for bx, tx in product(range(grid), range(block)):
        refs["arg1"][4 * (1024*bx + tx)] = 4
        for i in range(8):
            for (p, index) in conv3d_reference(bx, tx, i): refs[p][4*index] = 4
    values = {"ntid.x": block, "nctaid.x": grid}
    for p, b in symbolic_conv3d.items():
        require(b, refs[p], values)
        assert symbols(b.bytes) <= values.keys()
    assert symbols(symbolic_conv3d["arg1"].bytes) == values.keys()
    assert symbols(symbolic_conv3d["arg2"].bytes) == values.keys()


def test_conv3d_symbolic_formula_at_full_launch(symbolic_conv3d):
    values = {"ntid.x": 1024, "nctaid.x": 64}
    assert [(b.min_offset.evaluate(values), b.end_offset.evaluate(values)) for b in symbolic_conv3d.values()] == [
        (0, 13824), (0, 262144), (0, 131072)]
    assert symbolic_conv3d["arg2"].status == "upper_bound"


@pytest.mark.parametrize("dx,dy", tuple(product((-1, 0, 1), repeat=2)))
def test_guarded_coordinates_symbolic_launch(monkeypatch, dx, dy):
    t, b = bitvec.param("tid.x", 64), bitvec.param("ctaid.x", 64)
    x, y = t & 7, (t >> 3) & 7
    guard = bitvec.all_of(x + dx < 8, y + dy < 8)
    result, = synthetic(monkeypatch, 4 * (64*b + t + 8*dy + dx), guard).buffers
    for block, grid in product((1, 7, 8, 13, 63, 64, 65, 129), (1, 3)):
        ref = {4*(64*b + t + 8*dy + dx): 4 for b, t in product(range(grid), range(block))
               if 0 <= t%8+dx < 8 and 0 <= (t//8)%8+dy < 8}
        require(result, ref, {"ntid.x": block, "nctaid.x": grid})


def test_coordinate_rewrite_identity():
    from tests.test_symbolic import value
    t = bitvec.param("tid.x", 64)
    coordinates = buffers.Coordinates(normal.readable(e) for e in (t & 7, (t >> 3) & 7, t >> 6, t & 31))
    p = normal.readable(t + 2*(t >> 3) + (t & 31))
    rewritten = coordinates.expand(p)
    assert coordinates.expand(rewritten).key() == rewritten.key()
    for n in range(1025):
        assert value(rewritten.expr(128), {"tid.x": n}, {}) == n + 2*(n//8) + n%32


@pytest.mark.parametrize("kwargs", [dict(block=(1025,1,1)), dict(block=(32,33,1)), dict(grid=(0,1,1)),
                                    dict(grid=(1,65536,1)), dict(block=(1,2)), dict(block=(1.0,1,1))])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError): buffers.analyze(TIMES3, "times3", **kwargs)


def test_required_block_and_unsupported(monkeypatch):
    data = (HERE / "launch_config/bounds.cubin").read_bytes()
    with pytest.raises(ValueError, match="required"): buffers.analyze(data, "required", block=(32,1,1))
    implicit = buffers.analyze(data, "required")
    explicit = buffers.analyze(data, "required", block=(32,4,2))
    assert implicit.json() == explicit.json()
    def unsupported(*_): raise execute.Unsupported("call at 0x30")
    monkeypatch.setattr(execute, "analysis", unsupported)
    assert buffers.analyze(TIMES3, "times3").unresolved == ("call at 0x30",)


def test_cli(capsys):
    path = str(HERE / "symbolic/tiles.cubin")
    main([path, "--kernel", "tile_copy", "--buffers", "--block", "8,8,1", "--json"])
    record = json.loads(capsys.readouterr().out)
    assert record["kernel"] == "tile_copy" and len(record["buffers"]) == 2
    assert record["assumptions"] and not record["unresolved"]
    main([path, "--kernel", "tile_copy", "--buffers", "--block", "8,8,1"])
    assert "arg0:" in capsys.readouterr().out
    for args in ([path, "--block", "8,8,1"], [path, "--buffers", "--grid", "1,0,1"]):
        with pytest.raises(SystemExit): main(args)


def test_integer_formulas_do_not_wrap():
    x = bounds.symbol("n")
    assert (4*x*x).evaluate({"n": 1 << 63}) == 1 << 128
