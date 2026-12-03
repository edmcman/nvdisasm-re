import unittest

import call_graph
from infer_types import build
from sass.semantics import bitvec, lifter, ordered
from type_system import InferenceError


def graph(body):
    return build([lifter.Semantics('SM90', 'test', 'ordered', 0, 'native', body=body)])


class OrderedInferenceTests(unittest.TestCase):
    def test_register_reads_capture_the_value_at_the_statement(self):
        body = ordered.Builder()
        body.emit(ordered.WriteRegister(('R', 0, 1), bitvec.const(7, 32)))
        before = body.read_register('R', 0)
        body.emit(ordered.WriteRegister(('R', 0, 1), bitvec.const(9, 32)))
        after = body.read_register('R', 0)
        for address, value in enumerate((before, after)):
            body.emit(ordered.WriteMemory('ram', bitvec.const(address * 4, 64), value))
        self.assertEqual([value.args[0] for _, _, _, value, _, _ in graph(body.block()).accesses], [7, 9])

    def test_branch_results_survive_their_local_temporaries(self):
        body = ordered.Builder()
        predicate = body.read_register('P', 0)
        result, = body.if_else(predicate, lambda arm: (arm.move(bitvec.const(11, 32)),),
                             lambda arm: (arm.move(bitvec.const(13, 32)),))
        body.emit(ordered.WriteMemory('ram', bitvec.const(0, 64), result))
        value = graph(body.block()).accesses[0][3]
        self.assertEqual(value.op, 'ite')
        self.assertEqual([v.args[0] for v in value.args[1:]], [11, 13])

    def test_conditional_memory_reads_keep_their_execution_guard(self):
        body = ordered.Builder()
        predicate = body.read_register('P', 0)
        result, = body.if_else(predicate, lambda arm: (arm.read_memory('ram', bitvec.const(0, 64), 32),),
                             lambda arm: (bitvec.const(0, 32),))
        body.emit(ordered.WriteRegister(('R', 0, 1), result))
        g = graph(body.block())
        load, = [v for v in g.values if v.op == 'load']
        self.assertIsNotNone(g.load_guards[load])

    def test_repeated_loads_union_their_execution_guards(self):
        body = ordered.Builder()
        predicate = body.read_register('P', 0)
        body.if_else(predicate, lambda arm: (arm.read_memory('ram', bitvec.param('address', 64), 32),),
                     lambda arm: (arm.read_memory('ram', bitvec.param('address', 64), 32),))
        g = graph(body.block())
        load, = [v for v in g.values if v.op == 'load']
        self.assertEqual(g.load_guards[load].op, 'or')

    def test_unknown_intra_instruction_memory_forwarding_is_rejected(self):
        body = ordered.Builder()
        body.emit(ordered.WriteMemory('ram', bitvec.const(0, 64), bitvec.const(7, 32)))
        result = body.read_memory('ram', bitvec.const(0, 64), 32)
        body.emit(ordered.WriteRegister(('R', 0, 1), result))
        with self.assertRaisesRegex(InferenceError, 'intra-instruction memory forwarding'):
            graph(body.block())

    def test_mutually_exclusive_store_and_load_are_supported(self):
        body = ordered.Builder()
        predicate = body.read_register('P', 0)
        yes = ordered.Block((ordered.WriteMemory('ram', bitvec.const(0, 64), bitvec.const(7, 32)),))
        no = ordered.Builder(body.count)
        no.read_memory('ram', bitvec.const(0, 64), 32)
        body.emit(ordered.If(predicate, yes, no.block()))
        g = graph(body.block())
        self.assertEqual(len(g.accesses), 1)
        self.assertEqual(len(g.load_guards), 1)

    def test_control_target_uses_ordered_register_state(self):
        body = ordered.Builder()
        body.emit(ordered.WriteRegister(('R', 4, 2), bitvec.const(64, 64)))
        target = body.read_register('R', 4, 2)
        body.emit(ordered.Transfer('goto', target))
        sem = lifter.Semantics('SM90', 'test', 'ordered', 0, 'native', body=body.block())
        control = call_graph.control(sem)
        self.assertTrue(bitvec.is_const(control.target, 64))
        self.assertIsNone(control.condition)
