"""Decoded instruction facts consumed by the common scheduler."""
import json
from sass.decode import ir, pydecode
from sass.emulate import schedule
from sass.semantics import primitive

FILE_IDS = {"R": 0, "UR": 1, "SR": 2, "P": 3, "UP": 4}
STRONG_ADDRESSES = ('__sImmOffset', '__uImmOffset', '_memdesc__Ra64', '_uniform__Ra32', '_uniform__Ra64', '_uniform__RaRZ')


def operand(location):
    """The fields of sass::Operand from schedule.operand_location (None: no operand, reading 0)."""
    match location:
        case None: return 0, 0, 0, 0, 0
        case "const", value: return 1, 0, 0, 0, value
        case file, index, span: return 2, FILE_IDS[file], index, span, 0


class Instruction:
    def __init__(self, arch, word):
        self.word = int.from_bytes(word, 'little')
        self.decoded = self.error = None
        try: self.decoded = pydecode.decode(arch, word)
        except pydecode.NoMatch as error: self.error = str(error)

    def unsupported_scope(self, arch):
        d = self.decoded
        if d is None: return 0
        k = d.klass
        labels = {n: ir.load(arch).rev_enums[a.type].get(d.env[n], '')
                  for n, a in k.operand_types.items() if n in ('sem', 'sco') and n in d.env}
        match arch, labels.get('sco'), k.mnemonic, labels.get('sem'):
            case 'SM75', 'SYS', 'LDG' | 'STG', 'WEAK': return 1
            case 'SM75', 'SYS', 'LDG', 'CONSTANT': return 1
            case _, 'SYS', 'LDG' | 'STG', 'STRONG' if self.isolated_strong_access(arch): return 1
        return 2 if k.mnemonic in ('ATOM', 'ATOMG', 'ATOMS', 'RED', 'REDG', 'MEMBAR', 'FENCE') or labels.get('sem') == 'MMIO' or labels.get('sco') in ('SYS', 'VC') else 1

    def isolated_strong_access(self, arch):
        d = self.decoded
        if d.klass.name.removeprefix(d.klass.mnemonic.lower()) not in STRONG_ADDRESSES: return False
        enums = ir.load(arch).rev_enums
        size = d.klass.operand_types['sz']
        return enums[size.type].get(d.env.get('sz'), size.default) in ('U8', 'S8', 'U16', 'S16', '32', '64', '128')

    def unsupported(self, arch):
        d = self.decoded
        if d is None: return None
        k = d.klass
        if k.mnemonic == 'BAR' and not k.name.startswith(('bar__SYNC_', 'bar__SYNC_dfrBlk_', 'bar__RED_', 'bar__ARV_')):
            return 'unsupported barrier in cooperative scope: ' + d.text
        if k.mnemonic == 'BAR' and {'Rb', 'Rc'} <= k.operand_types.keys():
            return 'unresolved packed-register barrier: ' + d.text
        if k.mnemonic == 'BMOV':
            match k.name:
                case 'bmov_clear__Rd' if d.env['cbu_state'] < 16: return None
                case 'bmov_clear_barrier_' if d.env['clear']: return None
                case 'bmov_pquad__RIR' | 'bmov_pquad__RRR' if not d.env['pquad'] and d.env['cbu_state'] < 16: return None
            return 'unsupported synchronization in cooperative scope: ' + d.text
        if k.mnemonic == 'WARPSYNC' and not primitive.supported_warp_sync(k):
            return 'unsupported warp synchronization in cooperative scope: ' + d.text
        if primitive.shared_update(k) or k.name in primitive.ASYNC_FENCES: return None
        if k.mnemonic in ('RED', 'REDG'):
            def label(name):
                return ir.load(arch).rev_enums[k.operand_types[name].type].get(d.env.get(name))
            if primitive.gpu_add(k.name, label): return None
        if self.unsupported_scope(arch) == 2 and k.mnemonic not in ('ATOMG', 'MEMBAR'):
            return 'unsupported ordering in launch scope: ' + d.text
        return None

    def facts(self, arch):
        d = self.decoded
        if d is None: return 0, 0, 0, operand(None), self.error, None, 0
        k, env = d.klass, d.env
        def location(name):
            if name not in k.operand_types: return None
            match k.operand_types[name].type:
                case 'UImm' | 'SImm': return 'const', env[name]
                case _: return schedule.operand_location(arch, d, name)
        if reason := primitive.cluster_preemption_error(d):
            return 0, 0, env.get(("UPg", "not"), 0), operand(location("UPg")), self.error, reason, 0
        return (int(k.mnemonic == "EXIT"), int(k.mnemonic in schedule.WARP_CONTEXT or k.name == "r2ur__noOR"),
                env.get(("Pg", "not"), 0), operand(location("Pg")), self.error,
                self.unsupported(arch), self.unsupported_scope(arch))

    def uniform_destination(self, arch):
        d = self.decoded
        if d is None: return 0
        if d.klass.name not in ("r2ur__noOR", "elect_Pp_"): return 0
        if d.klass.name == "elect_Pp_" and d.env["ignoreKill"]: return 0
        index = d.env["URd"]
        return index + 1 if index != ir.load(arch).enums["UniformRegister"]["URZ"] else 0

    def info(self, arch, i, dests=()):
        exit_, collective, negate, guard, error, unsupported, scope = self.facts(arch)
        kind, file, index, span, value = guard
        constant = f"UINT64_C({value:#x})" if kind == 1 else "0"
        op = f"{{{kind}, {file}, {index}, {span}, {constant}}}"
        fields = [exit_, collective, negate, len(dests), op, json.dumps(error) if error else "nullptr",
                  f"D{i}" if dests else "nullptr", json.dumps(unsupported) if unsupported else "nullptr", scope,
                  self.uniform_destination(arch)]
        return "{" + ", ".join(map(str, fields)) + "}"
