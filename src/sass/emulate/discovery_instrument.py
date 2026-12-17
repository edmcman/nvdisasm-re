"""Compile-time hooks emitting discovery's native instrumentation."""
from sass.semantics import ordered


class Accesses:
    preamble = '#include "sass/discovery.hpp"\n'

    def declarations(self, types, suspends): return []

    def before(self, statement, position, lower, target, value):
        match statement:
            case ordered.ReadMemory(destination, 'ram', address):
                lower.emit(f"sass::discovery::current->access(c, {value(address)}, {destination.w//8}, false);")
            case ordered.WriteMemory('ram', address, expr):
                lower.emit(f"sass::discovery::current->access(c, {value(address)}, {expr.w//8}, true);")
            case ordered.Branch(condition):
                lower.emit(f"sass::discovery::current->branch(c.t.pc, {position}, bool({value(condition)}));")


class Provenance(Accesses):
    def declarations(self, types, suspends):
        return ['auto &d = sass::discovery::current->dependencies;',
                f'auto &lane = d.enter(c, {"f.pending" if suspends else "false"});',
                *(f'auto &p{index} = lane.temps[{index}];' for index in types)]

    def before(self, statement, position, lower, target, value):
        from sass.emulate import cxx, discovery_trace, metadata

        def parts(expr):
            if isinstance(expr, ordered.Handle): return f'p{expr.index}'
            n = max(1, (expr.w+7)//8)
            match expr.op, expr.args:
                case 'temp', _: return f'p{ordered.temp_index(expr)}'
                case 'extract', (arg, hi, lo) if lo % 8 == 0: return f'{parts(arg)}.slice({lo//8}, {hi//8+1})'
                case 'concat', args: return 'sass::discovery::concat({' + ', '.join(parts(a) for a in reversed(args)) + '})'
                case 'zext', (arg,): return f'{parts(arg)}.extend({n})'
                case 'const', _: return f'sass::discovery::Parts::fill({n})'
                case _:
                    inputs = ', '.join(f'p{i}' for i in discovery_trace.inputs(expr))
                    return f'd.combine({{{inputs}}}, {n})'

        def tags(expr): return f'{parts(expr)}.joined(d.pool)'

        def destination(expr): return f'p{ordered.temp_index(expr)}'

        def assign(dest, expression, inherit=True):
            name = destination(dest)
            lower.emit(f'const bool indexed_{name} = {name}.indexed;')
            lower.emit(f'{name} = {expression};')
            lower.emit(f'{name}.indexed {"|=" if inherit else "="} indexed_{name};')

        def location(loc):
            file, start, count = loc
            return f'{metadata.FILE_IDS[file]}, {start}, {count}'

        match statement:
            case ordered.Move(dest, expr):
                assign(dest, parts(expr))
                for role, expr in discovery_trace.arithmetic_roles(expr):
                    index = {'stride': 3, 'offset': 4, 'count': 5}[role]
                    cond = f'if ({parts(expr)}.indexed) ' if role == 'count' else ''
                    lower.emit(f'{cond}d.use({tags(expr)}, {index});')
            case ordered.ReadRegister(dest, loc):
                assign(dest, f'd.read(lane, {location(loc)}, {dest.w})')
            case ordered.WriteRegister(loc, expr):
                lower.emit(f'd.write(lane, {location(loc)}, {parts(expr)});')
            case ordered.ReadMemory(dest, space, address):
                if space == 'ram':
                    lower.emit(f'sass::discovery::current->access(c, {value(address)}, {dest.w//8}, false, {tags(address)});')
                assign(dest, f'd.load(lane, {cxx.SPACES[space]}, {value(address)}, {dest.w//8})', False)
            case ordered.WriteMemory(space, address, expr):
                if space == 'ram':
                    lower.emit(f'sass::discovery::current->access(c, {value(address)}, {expr.w//8}, true, {tags(address)});')
                lower.emit(f'd.store(lane, {cxx.SPACES[space]}, {value(address)}, {parts(expr)});')
            case ordered.Special(_, args, results):
                args = ', '.join(parts(a) for a in args)
                for result in results:
                    n = 1 if isinstance(result, ordered.Handle) else max(1, result.w//8)
                    assign(result, f'd.combine({{{args}}}, {n})', False)
            case ordered.Branch(condition):
                super().before(statement, position, lower, target, value)
                lower.emit(f'd.branch(c, {tags(condition)});')
            case ordered.Transfer(_, dest):
                lower.emit(f'd.control = d.pool.join(d.control, {tags(dest)}); d.use({tags(dest)}, 1);')
