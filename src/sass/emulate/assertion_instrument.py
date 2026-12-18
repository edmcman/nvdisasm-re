"""Generate byte tags only for kernels referencing __assertfail."""
from sass.emulate import discovery_assertions, discovery_instrument
from sass.semantics import ordered


class Assertions:
    def __init__(self, metadata, hooks):
        self.direct, self.pointers = metadata
        self.hooks = hooks
        self.preamble = hooks.preamble if hooks else ''
        self.tracked = isinstance(hooks, discovery_instrument.Provenance)

    def select(self, instructions, i):
        self.check = ''
        decoded = instructions[i].decoded
        if decoded.klass.mnemonic not in ('LEPC', 'CALL'): return
        call = discovery_assertions.site(i*16, len(instructions)*16, self.direct, self.pointers,
                                         lambda pc: instructions[pc//16].decoded,
                                         lambda pc: instructions[pc//16].semantics)
        if not call: return
        target, reg = call
        conditions = [f'bool(t.p[{p}]) != {int(inv)}' if p != 7 else 'false'
                      for p, inv in discovery_assertions.guards(decoded)]
        if reg is not None:
            conditions.extend(f'c.local.assertion_bytes[{reg*4+j}] == {j+1}' for j in range(8))
        report = f'd.assertion(c, {i*16}, {target});' if self.tracked else ''
        self.check = f'if ({" && ".join(conditions) or "true"}) {{ {report} throw sass::Fault{{"confirmed device assertion __assertfail at {target:#x}"}}; }}'

    def declarations(self, types, suspends):
        lines = self.hooks.declarations(types, suspends) if self.hooks else []
        if self.check: lines.append(self.check)
        if self.pointers:
            lines.extend(f'std::array<uint8_t,{(w+7)//8}> a{i}{{}};' for i,w in types.items() if isinstance(w,int))
        return lines

    def before(self, statement, position, lower, target, value):
        if self.hooks: self.hooks.before(statement, position, lower, target, value)
        if not self.pointers: return

        def parts(expr):
            n = (expr.w+7)//8
            match expr.op, expr.args:
                case 'temp', _: return [f'a{ordered.temp_index(expr)}[{j}]' for j in range(n)]
                case 'extract', (arg, hi, lo) if lo%8 == 0 and hi%8 == 7: return parts(arg)[lo//8:hi//8+1]
                case 'concat', args if all(a.w%8 == 0 for a in args): return [x for a in reversed(args) for x in parts(a)]
                case 'zext', (arg,): return (parts(arg)+['0']*n)[:n]
            return ['0']*n

        def register(file, index): return f'c.local.assertion_bytes.data()+{4*index + (1024 if file == "UR" else 0)}'

        match statement:
            case ordered.WriteRegister((file,index,count), expr) if file in ('R','UR'):
                for j, part in enumerate(parts(expr)[:4*count]):
                    lower.emit(f'({register(file,index)})[{j}] = {part};')
            case ordered.ReadRegister(dest, (file,index,count)) if file in ('R','UR'):
                lower.emit(f'std::copy_n({register(file,index)}, {dest.w//8}, a{ordered.temp_index(dest)}.begin());')
            case ordered.Move(dest, expr):
                lower.emit(f'a{ordered.temp_index(dest)} = {{{", ".join(parts(expr))}}};')
            case ordered.ReadMemory(dest, 'cbank', address):
                for ptr in self.pointers:
                    lower.emit(f'for (unsigned j=0;j<{dest.w//8};++j) {{ uint64_t k = {value(address)} + j - UINT64_C({ptr}); if (k<8) a{ordered.temp_index(dest)}[j]=k+1; }}')
