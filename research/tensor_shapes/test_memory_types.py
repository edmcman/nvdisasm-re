import unittest

from infer_types import Graph, Inference, kernel
from memory_types import MemoryTypes, footprint, infer
from access_relations import Normal, PrecisionLimit
from type_system import InferenceError, floating, integer
from common_shapes import CommonShapes
from test_infer_types import CORPUS


class MemoryTypeTests(unittest.TestCase):
    def test_mixed_scalar_and_vector_accesses_share_storage_and_cover_every_lane(self):
        for width in (64, 128):
            g = Graph()
            base = g.input("p", 64)
            vector = g.node("load", width, "ram", g.node("add", 64, base, g.node("const", 64, 4)), origin="vector")
            scalar = g.node("load", 32, "ram", base, origin="scalar")
            lanes = [g.extract(vector, lo + 31, lo) for lo in range(0, width, 32)]
            for lane in [scalar, *lanes]: g.node("fadd", 32, lane, g.node("const", 32, 0), "RN")
            g.blocks = {0: {"successors": [], "predecessors": []}}
            g.source_blocks = {"vector": 0, "scalar": 0}
            inference, _ = infer(g)
            self.assertEqual(inference.solver.resolve(inference.types[base]).args[1], floating(32))
            self.assertEqual([a["bytes"] for a in inference.accesses], [4, 4])
            self.assertEqual(inference.accesses[0]["span"], width // 8)
            tensor, = CommonShapes(inference).report()["tensors"]
            self.assertEqual(tensor["dimensions"], [str(width // 32 + 1)])
            self.assertTrue(tensor["dimensions_recovered"])

    def test_wide_float_scalar_retains_its_format(self):
        g = Graph()
        base = g.input("p", 64)
        value = g.node("load", 64, "ram", base)
        g.node("fadd", 64, value, g.node("const", 64, 0), "RN")
        inference, _ = infer(g)
        self.assertEqual(inference.solver.resolve(inference.types[base]).args[1], floating(64))
        self.assertEqual(inference.accesses[0]["bytes"], 8)
        self.assertNotIn("span", inference.accesses[0])

    def test_float_bit_fields_do_not_define_storage_lanes(self):
        g = Graph()
        base = g.input("p", 64)
        value = g.node("load", 32, "ram", base)
        g.node("fadd", 32, value, g.node("const", 32, 0), "RN")
        for hi, lo in ((30, 23), (31, 24)):
            g.node("and", 8, g.extract(value, hi, lo), g.node("const", 8, 127))
        parts = [g.node("and", 8, g.input(f"byte{i}", 8), g.node("const", 8, 127)) for i in range(4)]
        packed = g.concat(tuple(parts))
        g.node("fadd", 32, packed, value, "RN")
        g.accesses.append(("write", "ram", base, packed, None, "store"))
        inference, _ = infer(g)
        self.assertEqual(inference.solver.resolve(inference.types[base]).args[1], floating(32))
        self.assertEqual([a["bytes"] for a in inference.accesses], [4, 4])
        self.assertTrue(all("span" not in a for a in inference.accesses))

    def test_incompatible_scalar_views_do_not_guess_a_storage_type(self):
        g = Graph()
        base = g.input("p", 64)
        for width in (32, 64):
            value = g.node("load", width, "ram", base)
            g.node("fadd", width, value, g.node("const", width, 0), "RN")
        inference, _ = infer(g)
        self.assertNotIsInstance(inference.solver.resolve(inference.types[base]).args[1], type(floating(32)))

    def test_shared_cell_connects_global_load_to_float_consumer(self):
        g = Graph()
        p = g.input("p", 64)
        value = g.node("load", 32, "ram", p)
        address = g.node("const", 64, 1024)
        g.accesses.append(("write", "shared", address, value, None, "write"))
        loaded = g.node("load", 32, "shared", address)
        g.node("fadd", 32, loaded, g.node("const", 32, 0), "RN")
        i, memory = infer(g)
        self.assertEqual(i.solver.resolve(i.types[p]).args[1], floating(32))
        self.assertEqual(memory.report()["cell_types"], {"shared:0x400": "f32"})
        self.assertFalse(memory.report()["initialization_proven"])

    def test_distinct_shared_cells_retain_distinct_types(self):
        g = Graph()
        a, b = g.node("const", 64, 1024), g.node("const", 64, 2048)
        x, y = g.node("load", 32, "shared", a), g.node("load", 32, "shared", b)
        g.node("fadd", 32, x, g.node("const", 32, 0), "RN")
        g.node("shl", 32, y, g.node("const", 32, 1))
        i, memory = infer(g)
        self.assertEqual(i.solver.resolve(i.types[x]), floating(32))
        self.assertEqual(i.solver.resolve(i.types[y]), integer(32))
        self.assertEqual(set(memory.report()["cell_types"].values()), {"f32", "i32"})

    def test_conflicting_cell_schemas_are_rejected(self):
        g = Graph()
        a = g.node("const", 64, 1024)
        x = g.node("load", 32, "shared", a, origin="float")
        y = g.node("load", 32, "shared", a, origin="integer")
        g.node("fadd", 32, x, g.node("const", 32, 0), "RN")
        g.node("shl", 32, y, g.node("const", 32, 1))
        i = Inference(g).generate()
        i.solver.constrain(i.types[y], integer(32), "fixed integer cell schema")
        MemoryTypes(i).generate()
        with self.assertRaisesRegex(InferenceError, "shared cell"): i.solve()

    def test_wide_shared_load_has_independently_typed_lanes(self):
        g = Graph()
        a = g.node("const", 64, 1024)
        vector = g.node("load", 128, "shared", a)
        floats = [g.extract(vector, k * 32 + 31, k * 32) for k in range(4)]
        for value in floats: g.node("fadd", 32, value, g.node("const", 32, 0), "RN")
        i, memory = infer(g)
        self.assertEqual(set(memory.report()["cell_types"].values()), {"f32"})
        self.assertEqual(len(memory.cells), 4)

    def test_missing_thread_range_stays_residual(self):
        g = Graph()
        thread = g.input("SR33", 32)
        address = g.node("zext", 64, g.node("mul", 32, thread, g.node("const", 32, 4)))
        g.node("load", 32, "shared", address)
        _, memory = infer(g)
        self.assertEqual(len(memory.residuals), 1)
        self.assertEqual(memory.cells, {})

    def test_enumerated_footprint_is_complete_and_bounded(self):
        g = Graph()
        thread = g.input("SR33", 32)
        expression = g.node("add", 32, g.node("const", 32, 1024), g.node("mul", 32, thread, g.node("const", 32, 4)))
        term = Normal(g)(expression)
        self.assertEqual(footprint(term, {"SR33:32": [0, 15]}), set(range(1024, 1088, 4)))
        with self.assertRaises(PrecisionLimit): footprint(term, {"SR33:32": [0, 100000]})


@unittest.skipUnless(CORPUS.exists(), "set SHAPE_CORPUS to the handwritten cubin corpus")
class CorpusMemoryTests(unittest.TestCase):
    def test_tiled_matrix_inputs_infer_float_through_shared_memory(self):
        path = CORPUS / "KC_sgemm_tiled_smem" / "KC_sgemm_tiled_smem_sm90.elf"
        ranges = {"SR33:32": [0, 15], "SR34:32": [0, 15], "SR136:32": [0, 0]}
        inference, memory = infer(kernel(path), ranges)
        for name in ("cb210", "cb218", "cb220"):
            p = inference.solver.resolve(inference.types[inference.graph.inputs[name, 64]])
            self.assertEqual(p.args[1], floating(32))
        self.assertEqual(len(memory.cells), 512)
        self.assertEqual(memory.residuals, [])
        self.assertEqual(set(memory.report()["cell_types"].values()), {"f32"})

    def test_reduction_output_infers_float_through_shared_memory(self):
        path = CORPUS / "KC_nrm2_unrolled" / "KC_nrm2_unrolled_sm90.elf"
        inference, memory = infer(kernel(path), {"SR33:32": [0, 127], "SR136:32": [0, 0]})
        p = inference.solver.resolve(inference.types[inference.graph.inputs["cb218", 64]])
        self.assertEqual(p.args[1], floating(32))
        self.assertEqual(memory.residuals, [])


if __name__ == "__main__": unittest.main()
