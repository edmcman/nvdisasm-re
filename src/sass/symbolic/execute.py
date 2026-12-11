"""Symbolic execution of a whole kernel over its lifted ordered semantics.

Registers hold bitvec expressions over the kernel's inputs (`inputs.Inputs`). Paths merge at
joins: a joined register is an ite over the absolute conditions of the incoming edges, which are
mutually exclusive in an acyclic region. A natural loop's body runs once, from fresh header
symbols `h.<header>.<reg>`; what it computes, its exits included, stays in terms of them. Each
reported expression is then resolved, innermost loop first (`Kernel.resolve`): inside the loop at
iteration `i.<header>`, after it at its last, `n.<header> - 1`.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from sass.decode import cubin
from sass.semantics import bitvec, lifter, ordered
from sass.symbolic import normal
from sass.symbolic.normal import TRUE, FALSE, conj, disj, given, negate
from sass.symbolic.inputs import Inputs

ELEMENT = {"P": 1, "UP": 1}


class Unsupported(Exception): pass


@dataclass(frozen=True)
class Access:
    pc: int
    text: str
    kind: str          # load | store | atomic
    space: str         # ram (global or generic) | shared | localmem
    width: int         # bits
    address: bitvec.Expr
    condition: bitvec.Expr
    loops: tuple = ()  # the headers of the loops it is in, outermost first
    # The stored value, or the loaded value's symbol, as the loop pass built it (h.<header>
    # symbols unresolved), so a load's value is the same expression where another value uses it.
    value: bitvec.Expr | None = None


@dataclass
class Loop:
    """A natural loop's single pass: header symbols -> entry values and values after one iteration."""
    i: bitvec.Expr
    n: bitvec.Expr
    init: dict
    next: dict
    nested: frozenset
    back: bitvec.Expr = TRUE   # the condition, over header symbols, that an iteration takes a back edge
    outer: tuple = ()          # the enclosing loops' headers, outermost first


@dataclass(frozen=True)
class Trips:
    """A loop's trip count n: solved (a polynomial, under readable's assumptions) or None, with the
    back-edge condition at iteration i it was solved from."""
    header: int
    parent: int | None
    n: normal.Poly | None
    back: bitvec.Expr


def solved(c, i):
    """n for a loop whose iteration i takes the back edge while c(i): c's one conjunct over i is
    L < R, L <= R or L != R with R - L = d0 - s·i, s a constant step. The back edge is taken for
    i = 0 .. n - 2, so n = ⌈d0 / s⌉ + 1 (for !=, d0 / s + 1, s dividing d0)."""
    over = [x for x in normal.conjuncts(normal.tidy(c)) if any(y is i for y in bitvec.leaves(x))]
    if len(over) != 1 or (x := over[0]).op not in ("ult", "ule", "slt", "sle", "ne"): return None
    d = normal.readable(x.args[1]) - normal.readable(x.args[0]) + normal.Poly.constant(x.op in ("ule", "sle"))
    s = -d.terms.get((i,), 0)
    if not s or any(any(a is i for a in m) for m in d.terms if not (len(m) == 1 and m[0] is i)): return None
    d0 = d + normal.Poly({(i,): s})
    if x.op == "ne" and s < 0: d0, s = -d0, -s
    if s < 0: return None
    if s == 1: return d0 + normal.Poly.constant(1)
    if not d0.is_constant(): return None
    k = d0.terms.get((), 0)
    if x.op == "ne": return normal.Poly.constant(k // s + 1) if k % s == 0 else None
    return normal.Poly.constant(max(0, -(-k // s)) + 1)


def joined(parts):
    """concat(parts), most significant first, with adjacent slices of one value rejoined:
    {x[63:32], x[31:0]} is x, and parts all chosen by one condition (a predicated wide write) one
    choice: {c ? a : b, c ? d : e} is c ? {a, d} : {b, e}."""
    if len(parts) > 1 and all(p.op == "ite" and p.args[0] is parts[0].args[0] for p in parts):
        return bitvec.ite(parts[0].args[0], joined([p.args[1] for p in parts]), joined([p.args[2] for p in parts]))
    out = []
    for p in parts:
        q = out[-1] if out else None
        if q is not None and p.op == q.op == "extract" and p.args[0] is q.args[0] and q.args[2] == p.args[1] + 1:
            out[-1] = bitvec.extract(p.args[0], q.args[1], p.args[2])
        else: out.append(p)
    return bitvec.concat(*out)


def width(file): return ELEMENT.get(file, 32)


def name(key): return f"{key[0]}{key[1]}"


def independent(e, symbols): return not set(bitvec.leaves(e)) & symbols


def independent_poly(p, symbols): return all(independent(a, symbols) for a in p.atoms())


def same_at_zero(value, init, at):
    """Whether value equals init (exactly, as polynomials) at the iteration where `at` is 0, at
    being an iteration symbol plus a constant."""
    p = normal.exact(at)
    symbol = next(a for m in p.terms for a in m) if p.atoms() else None
    if symbol is None or len(p.atoms()) != 1 or p.terms.get((symbol,)) != 1: return False
    zero = bitvec.const(-p.terms.get((), 0), at.w)
    return not (normal.exact(bitvec.substitute(value, lambda x: zero if x is symbol else None)) - normal.exact(init)).terms


class Kernel:
    def __init__(self, image):
        self.image, self.inputs = image, Inputs(image)
        words = cubin.words(image["code"])
        self.sems = {i * 16: lifter.lift(image["arch"], w, i * 16) for i, w in enumerate(words)}
        if opaque := [s for s in self.sems.values() if s.body is None]:
            s = opaque[0]
            raise Unsupported(f"{len(opaque)} opaque instructions, first {s.addr:#x} {s.text}: {s.reason}")
        self.stored = {st.space for s in self.sems.values() for st in ordered.linearize(s.body) if isinstance(st, ordered.WriteMemory)}
        self.cfg()

    def cfg(self):
        pcs = sorted(self.sems)
        transfers = {pc: [st for st in ordered.linearize(self.sems[pc].body) if isinstance(st, ordered.Transfer)] for pc in pcs}
        leaders, self.rets, calls = {pcs[0]}, set(), {}
        for pc, ts in transfers.items():
            for t in ts:
                match t.kind:
                    case "goto" | "call" if not bitvec.is_const(t.target): raise Unsupported(f"indirect {t.kind} at {pc:#x} {self.sems[pc].text}")
                    case "goto": leaders.add(bitvec.value(t.target))
                    case "call": leaders.add(calls.setdefault(pc, bitvec.value(t.target)))
                    case "return" if not bitvec.is_const(t.target): self.rets.add(pc)
                    case "return": pass
                    case kind: raise Unsupported(f"{kind} at {pc:#x} {self.sems[pc].text}")
            if ts: leaders.add(pc + 16)
        starts = sorted(leaders & self.sems.keys())
        self.blocks = {a: [pc for pc in pcs if a <= pc < b] for a, b in zip(starts, starts[1:] + [pcs[-1] + 16])}

        def successors(a, returning):
            """A call to a function that returns falls through to its return address; any other
            call is a branch, like BRA."""
            last = self.blocks[a][-1]
            targets = {bitvec.value(t.target) for t in transfers[last] if t.kind == "goto"}
            if last in calls and calls[last] not in returning: targets.add(calls[last])
            # The static fall-through is conservative: execution decides whether it is taken.
            through = {last + 16} if not unconditional(self.sems[last].body) or calls.get(last) in returning else set()
            return sorted((targets | through) & self.blocks.keys())

        def postorder(root, succ):
            order, seen = [], set()
            def visit(a):
                seen.add(a)
                for b in succ[a]:
                    if b not in seen: visit(b)
                order.append(a)
            visit(root)
            return order

        # A function returns if it reaches a RET, the calls it makes falling through. A call it
        # makes to one that never returns may make it look returning: inlined, it returns nothing.
        everything = set(calls.values())
        succ = {a: successors(a, everything) for a in self.blocks}
        returning = {t for t in everything if any(self.blocks[b][-1] in self.rets for b in postorder(t, succ))}
        self.succ = succ = {a: successors(a, returning) for a in self.blocks}
        reach = {t: postorder(t, succ) for t in returning}
        self.calls = {pc: t for pc, t in calls.items() if t in returning}
        self.functions = {t: set(order) for t, order in reach.items()}
        self.entry = starts[0]
        orders = [postorder(self.entry, succ)[::-1]] + [reach[t][::-1] for t in sorted(returning)]
        if len(blocks := [a for order in orders for a in order]) != len(set(blocks)):
            raise Unsupported("code shared by the kernel and a function it calls, or by two functions")
        self.rpo = blocks
        index = {a: i for i, a in enumerate(self.rpo)}
        preds = defaultdict(list)
        for a in self.rpo:
            for b in succ[a]: preds[b].append(a)
        dom = {}
        for order in orders:
            d = {a: set(order) for a in order}
            d[order[0]] = {order[0]}
            changed = True
            while changed:
                changed = False
                for a in order[1:]:
                    new = {a} | set.intersection(*(d[p] for p in preds[a] if p in d))
                    if new != d[a]: d[a], changed = new, True
            dom |= d
        self.loops = defaultdict(set)
        for a in self.rpo:
            for h in succ[a]:
                if h in dom[a]:   # a back edge a -> h
                    body, todo = {h}, [a]
                    while todo:
                        x = todo.pop()
                        if x not in body: body.add(x); todo.extend(preds[x])
                    self.loops[h] |= body
        for h, body in self.loops.items():
            if any(index[b] < index[h] for b in body): raise Unsupported(f"irreducible loop at {h:#x}")
        self.order = index
        self.depth = {h: sum(h in body for body in self.loops.values()) for h in self.loops}

    def closure(self, blocks):
        """`blocks` and the blocks of the functions they call, transitively."""
        out, todo = set(blocks), list(blocks)
        while todo:
            if (t := self.calls.get(self.blocks[todo.pop()][-1])) is not None:
                todo.extend(self.functions[t] - out)
                out |= self.functions[t]
        return out

    def run(self):
        self.accesses, self.stack, self.info, self.owner = [], [], {}, {}
        self.calling = []   # (target, conditions of the paths that ended inside it) of each active call
        self.region(set(self.rpo), self.entry, {}, TRUE, None)
        done = {}
        resolved = memoized(lambda e, loops: normal.settled(self.resolve(e, frozenset(loops)), done))
        self.trips = []
        for h, info in sorted(self.info.items(), key=lambda x: (len(x[1].outer), x[0])):
            back = resolved(info.back, info.outer + (h,))
            self.trips.append(Trips(h, info.outer[-1] if info.outer else None, solved(back, info.i), back))
        return [replace(a, address=resolved(a.address, a.loops), condition=resolved(a.condition, a.loops)) for a in self.accesses]

    def resolve(self, e, inside, within=None):
        """e free of header symbols, innermost and latest loop first (`within`: only loops nested in
        that one). A loop's iteration is i when e is inside it, else its last, n - 1."""
        while loops := {self.owner[x] for x in bitvec.leaves(e) if x in self.owner} & (self.info[within].nested if within else set(self.info)):
            h = max(loops, key=lambda h: (self.depth[h], self.order[h]))
            info = self.info[h]
            e = self.at_iteration(e, h, inside, info.i if h in inside else info.n - 1, {}, set())
        return e

    def at_iteration(self, e, h, inside, at, memo, pending):
        """e at iteration `at` of loop h, free of its header symbols. The largest subexpressions E
        whose first difference ΔE = E(next(h)) - E(h), exact modulo 2^w, is free of them are
        E(init) + at ΔE. A header symbol outside those is its entry value at iteration 0 and its
        next value at the previous iteration otherwise; on a cycle, a fresh loop symbol."""
        if not isinstance(e, bitvec.Expr) or e.op in ("const", "sel"): return e
        if (e, at) in memo: return memo[e, at]
        info = self.info[h]
        if independent(e, info.next.keys()): out = e
        else:
            stepped = self.resolve(bitvec.substitute(e, info.next.get), inside - info.nested, h)
            delta = normal.exact(stepped) - normal.exact(e)
            if independent_poly(delta, info.next.keys()) and (e.w > 1 or not delta.terms):
                out = bitvec.substitute(e, info.init.get) + (bitvec.resize(at, e.w) * delta.expr(e.w) if delta.terms else 0)
            elif e in info.next and e in pending: out = bitvec.param("loop" + e.args[0].removeprefix("h"), e.w)
            elif e in info.next:
                pending.add(e)
                previous = self.at_iteration(info.next[e], h, inside, at - 1, memo, pending)
                pending.discard(e)
                out = previous if same_at_zero(previous, info.init[e], at) else bitvec.ite(at == 0, info.init[e], previous)
            else: out = bitvec.rebuilt(e, [self.at_iteration(a, h, inside, at, memo, pending) for a in e.args])
        memo[e, at] = out
        return out

    def region(self, blocks, start, state, cond, header):
        """Run `blocks` from `start`; returns (back-edge contributions to `header`, exits)."""
        incoming = defaultdict(list)
        incoming[start].append((cond, state))
        back, exits, done = [], [], set()
        for b in (a for a in self.rpo if a in blocks):
            if b in done or not incoming[b]: continue
            c, s = self.join(incoming[b])
            if b in self.loops and b != header:
                outs = self.loop(b, s, c)
                done |= self.loops[b]
            else: outs = self.block(b, s, c)
            for target, c, s in outs:
                if target == header: back.append((c, s))
                elif target in blocks and target not in done: incoming[target].append((c, s))
                else: exits.append((target, c, s))
        return back, exits

    def loop(self, h, state, cond):
        if h in self.info: raise Unsupported(f"loop at {h:#x} runs in more than one call")
        body = self.loops[h]
        written = {(f, i + k) for b in self.closure(body) for pc in self.blocks[b] for f, i, n in self.sems[pc].written_locations() for k in range(n)}
        fresh = {k: bitvec.param(f"h.{h:#x}.{name(k)}", width(k[0])) for k in written}
        self.owner |= dict.fromkeys(fresh.values(), h)
        self.stack.append(h)
        back, exits = self.region(body, h, {**state, **fresh}, cond, h)
        self.stack.pop()
        _, after = self.join(back)
        i, n = bitvec.param(f"i.{h:#x}", 32), bitvec.param(f"n.{h:#x}", 32)
        init = {v: self.value(state, k) for k, v in fresh.items()}
        next_ = {v: after.get(k, v) for k, v in fresh.items()}
        self.info[h] = Loop(i, n, init, next_, frozenset(self.loops[h] & self.loops.keys()) - {h},
                            self.join(back)[0], tuple(self.stack))
        return exits

    def value(self, state, key):
        return state[key] if key in state else bitvec.param(f"entry.{name(key)}", width(key[0]))

    def join(self, contributions):
        if len(contributions) == 1: return contributions[0]
        cond = disj([c for c, _ in contributions])
        keys = {k for _, s in contributions for k in s}
        state = {}
        for k in keys:
            values = [(c, self.value(s, k)) for c, s in contributions]
            out = values[-1][1]
            for c, v in reversed(values[:-1]): out = bitvec.ite(c, v, out)
            state[k] = out
        return cond, state

    def block(self, b, state, cond):
        state = dict(state)
        for pc in self.blocks[b]:
            transfers, state = Instruction(self, pc, state, cond).run()
            if transfers:
                outs = []
                for kind, t, g in transfers:
                    c = conj(cond, g)
                    match kind:
                        case "goto" | "call" if pc not in self.calls: outs.append((bitvec.value(t), c, state))
                        case "call": outs += self.call(pc, bitvec.value(t), state, c)
                        case "return" if pc in self.rets:
                            if not bitvec.is_const(t): raise Unsupported(f"return to a computed address at {pc:#x} {self.sems[pc].text}")
                            outs.append((bitvec.value(t), c, state))
                        case "return":   # the thread ends (EXIT), inside every active call
                            for _, ended in self.calling: ended.append((c, len(self.stack)))
                rest = conj(cond, negate(disj([g for _, _, g in transfers])))
                return outs + ([] if bitvec.is_const(rest, 0) else [(pc + 16, rest, state)])
        return [(self.blocks[b][-1] + 16, cond, state)]


    def call(self, pc, target, state, cond):
        """The function at `target` inlined: its paths returning to pc + 16. They are the paths of
        `cond` that did not end inside it, whatever branches split them on the way."""
        if any(t == target for t, _ in self.calling): raise Unsupported(f"recursive call at {pc:#x}")
        if self.stack and self.functions[target] & self.loops.keys():
            raise Unsupported(f"call at {pc:#x} inside a loop to a function with a loop")
        self.calling.append((target, ended := []))
        _, exits = self.region(self.functions[target], target, state, cond, None)
        self.calling.pop()
        if wrong := [t for t, _, _ in exits if t != pc + 16]:
            raise Unsupported(f"return to {wrong[0]:#x} from call at {pc:#x}")
        if not exits: return []
        returned, state = self.join([(c, s) for _, c, s in exits])
        # A path that ended in one of the function's loops has a per-iteration condition, which
        # means nothing after the loop; the returns' own conditions are then kept.
        if any(depth > len(self.stack) for _, depth in ended): return [(pc + 16, returned, state)]
        return [(pc + 16, conj(cond, negate(disj([given(c, cond) for c, _ in ended]))), state)]


def unconditional(body):
    """Whether a transfer in `body` is always taken: no guard but constant-true ones encloses it."""
    for st in body.statements:
        match st:
            case ordered.Transfer(): return True
            case ordered.If(condition, yes, _, _) if bitvec.is_const(condition) and bitvec.value(condition): return unconditional(yes)
    return False


class Instruction:
    """One instruction's ordered body executed on a symbolic state (updated in place)."""

    def __init__(self, kernel, pc, state, cond):
        self.k, self.pc, self.state, self.cond = kernel, pc, state, cond
        self.sem = kernel.sems[pc]
        self.loads = 0

    def run(self):
        self.transfers = []
        self.execute(self.sem.body, {}, TRUE)
        return self.transfers, self.state

    def read(self, file, index, count):
        if file == "SR": return self.k.inputs.special(index, self.pc)
        return joined([self.k.value(self.state, (file, i)) for i in reversed(range(index, index + count))])

    def resolve(self, e, temps):
        memo = {}
        def walk(x):
            if not isinstance(x, bitvec.Expr): return x
            if x in memo: return memo[x]
            match x.op:
                case "temp": out = temps[x.args[0]]
                case "const" | "param" | "sel": out = x
                case "reg": out = self.read(*x.args)
                case "load" if x.args[0] == "cbank": out = self.k.inputs.cbank(walk(x.args[1]), x.w)
                case _: out = normal.simplified(bitvec.rebuilt(x, [walk(a) for a in x.args]))
            memo[x] = out
            return out
        return walk(e)

    def value(self, v, temps):
        return temps[v.index] if isinstance(v, ordered.Handle) else self.resolve(v, temps)

    def access(self, kind, space, w, address, guard, value):
        if space != "cbank":
            self.k.accesses.append(Access(self.pc, self.sem.text, kind, space, w, address, conj(self.cond, guard), tuple(self.k.stack), value))

    def execute(self, body, temps, guard):
        for st in body.statements:
            match st:
                case ordered.Move(target, v): temps[ordered.temp_index(target)] = self.value(v, temps)
                case ordered.ReadRegister(target, location): temps[ordered.temp_index(target)] = self.read(*location)
                case ordered.ReadMemory(target, space, address):
                    a = self.resolve(address, temps)
                    if space == "cbank": v = self.k.inputs.cbank(a, target.w)
                    elif space in self.k.stored:
                        v = bitvec.param(f"ld@{self.pc:#x}.{self.loads}", target.w)
                        self.loads += 1
                    else: v = bitvec.load(space, a, target.w)
                    temps[ordered.temp_index(target)] = v
                    self.access("load", space, target.w, a, guard, v)
                case ordered.WriteRegister((file, index, count), v):
                    v, w = self.resolve(v, temps), width(file)
                    for k in range(count): self.state[file, index + k] = bitvec.extract(v, (k + 1) * w - 1, k * w)
                case ordered.WriteMemory(space, address, v):
                    v = self.resolve(v, temps)
                    self.access("store", space, v.w, self.resolve(address, temps), guard, v)
                case ordered.If(condition, yes, no, results):
                    p = self.resolve(condition, temps)
                    if bitvec.is_const(p):
                        values = self.execute(yes if bitvec.value(p) else no, temps, guard)
                    else:
                        before = dict(self.state)
                        values_yes = self.execute(yes, dict(temps), conj(guard, p))
                        after_yes, self.state = self.state, dict(before)
                        values_no = self.execute(no, dict(temps), conj(guard, negate(p)))
                        after_no = self.state
                        self.state = before
                        for k in after_yes.keys() | after_no.keys():
                            old = self.k.value(before, k)
                            self.state[k] = bitvec.ite(p, after_yes.get(k, old), after_no.get(k, old))
                        values = [bitvec.ite(p, x, y) if isinstance(x, bitvec.Expr) else x for x, y in zip(values_yes, values_no)]
                    temps.update((ordered.temp_index(t), v) for t, v in zip(results, values))
                case ordered.Atomic(inner):
                    start = len(self.k.accesses)
                    self.execute(inner, temps, guard)
                    self.k.accesses[start:] = merged(self.k.accesses[start:])
                case ordered.Special(spec, arguments, results):
                    for k, t in enumerate(results):
                        temps[ordered.temp_index(t)] = (t if isinstance(t, ordered.Handle) else
                                                        bitvec.param(f"{spec.name}@{self.pc:#x}.{k}", t.w))
                case ordered.Transfer(kind, target):
                    self.transfers.append((kind, self.resolve(target, temps), guard))
                case _: raise Unsupported(f"{type(st).__name__} at {self.pc:#x} {self.sem.text}")
        return [self.value(v, temps) for v in body.results]


def memoized(f):
    table = {}
    return lambda *key: table[key] if key in table else table.setdefault(key, f(*key))


def merged(group):
    """An atomic body's accesses, a read and a write of one location becoming one atomic access
    whose value is the one written."""
    out = {}
    for a in group:
        key = a.space, a.address, a.condition
        out[key] = replace(a, kind="atomic", width=max(a.width, out[key].width)) if key in out else a
    return list(out.values())


def counted(trips):
    """Readable forms' substitution of each solved trip count n.<pc>, and each constant one's
    counter i.<pc> as a symbol of the bits n - 1 needs (its range, as `inputs` gives tid.x's), so
    divisions of it can be proved exact."""
    counts = {f"n.{t.header:#x}": t.n.expr(32) for t in trips if t.n is not None}
    for t in trips:
        if t.n is not None and t.n.is_constant() and (n := t.n.terms.get((), 0)) > 0:
            counts[f"i.{t.header:#x}"] = bitvec.zext(bitvec.param(f"i.{t.header:#x}", b), 32) if (b := (n - 1).bit_length()) else bitvec.const(0, 32)
    return lambda e: bitvec.substitute(e, lambda x: counts.get(x.args[0]) if x.op == "param" and x.w == 32 else None)


def analysis(data, name):
    """(accesses, trip counts) of kernel `name` in cubin `data`."""
    k = Kernel(cubin.kernel_image(data, name))
    return k.run(), k.trips


def accesses(data, name):
    """The memory accesses of kernel `name` in cubin `data`."""
    return analysis(data, name)[0]


def kernels(data): return [s.removeprefix(".text.") for s in cubin.text_sections(data)]
