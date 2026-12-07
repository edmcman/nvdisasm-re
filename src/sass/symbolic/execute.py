"""Symbolic execution of a whole kernel over its lifted ordered semantics.

Registers hold bitvec expressions over the kernel's inputs (`inputs.Inputs`). Paths merge at
joins: a joined register is an ite over the absolute conditions of the incoming edges, which are
mutually exclusive in an acyclic region. A natural loop runs twice: once with fresh header values
to find each written register's step, then with registers stepping by a loop-invariant amount
summarized as `init + i.<header> * step` (others as fresh `loop.<header>.<reg>` symbols), recording
its accesses. Exits replace the iteration `i.<header>` by the trip count `n.<header>`.
"""
from collections import defaultdict
from dataclasses import dataclass
from sass.decode import cubin
from sass.semantics import bitvec, lifter, ordered
from sass.symbolic import normal
from sass.symbolic.normal import TRUE, FALSE, conj, disj, negate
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


def joined(parts):
    """concat(parts), most significant first, with adjacent slices of one value rejoined:
    {x[63:32], x[31:0]} is x."""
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


def affine(init, head, next_, i, heads):
    """init + i*step when one iteration adds a loop-invariant step to the header symbol `head`
    (exactly, modulo 2^w), else None."""
    step = normal.exact(next_) - normal.exact(head)
    if not independent_poly(step, heads): return None
    if not step.terms: return init
    return init + bitvec.resize(i, head.w) * step.expr(head.w) if head.w > 1 else None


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
        leaders = {pcs[0]}
        for pc, ts in transfers.items():
            for t in ts:
                if t.kind not in ("goto", "return"): raise Unsupported(f"{t.kind} at {pc:#x} {self.sems[pc].text}")
                if t.kind == "goto":
                    if not bitvec.is_const(t.target): raise Unsupported(f"indirect branch at {pc:#x} {self.sems[pc].text}")
                    leaders.add(bitvec.value(t.target))
            if ts: leaders.add(pc + 16)
        starts = sorted(leaders & self.sems.keys())
        self.blocks = {a: [pc for pc in pcs if a <= pc < b] for a, b in zip(starts, starts[1:] + [pcs[-1] + 16])}
        succ = {}
        for a, block in self.blocks.items():
            last = block[-1]
            ts = transfers[last]
            targets = {bitvec.value(t.target) for t in ts if t.kind == "goto"}
            # The static fall-through is conservative: execution decides whether it is taken.
            succ[a] = sorted((targets | {last + 16}) & self.blocks.keys())
        self.succ = succ
        order, seen = [], set()
        def visit(a):
            seen.add(a)
            for b in succ[a]:
                if b not in seen: visit(b)
            order.append(a)
        visit(starts[0])
        self.entry, self.rpo = starts[0], order[::-1]
        index = {a: i for i, a in enumerate(self.rpo)}
        preds = defaultdict(list)
        for a in self.rpo:
            for b in succ[a]: preds[b].append(a)
        dom = {a: set(self.rpo) for a in self.rpo}
        dom[self.entry] = {self.entry}
        changed = True
        while changed:
            changed = False
            for a in self.rpo[1:]:
                new = {a} | set.intersection(*(dom[p] for p in preds[a] if p in dom))
                if new != dom[a]: dom[a], changed = new, True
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

    def run(self):
        self.accesses = []
        self.region(set(self.rpo), self.entry, {}, TRUE, True, None)
        return self.accesses

    def region(self, blocks, start, state, cond, record, header):
        """Run `blocks` from `start`; returns (back-edge contributions to `header`, exits)."""
        incoming = defaultdict(list)
        incoming[start].append((cond, state))
        back, exits, done = [], [], set()
        for b in (a for a in self.rpo if a in blocks):
            if b in done or not incoming[b]: continue
            c, s = self.join(incoming[b])
            if b in self.loops and b != header:
                outs = self.loop(b, s, c, record)
                done |= self.loops[b]
            else: outs = self.block(b, s, c, record)
            for target, c, s in outs:
                if target == header: back.append((c, s))
                elif target in blocks and target not in done: incoming[target].append((c, s))
                else: exits.append((target, c, s))
        return back, exits

    def loop(self, h, state, cond, record):
        body = self.loops[h]
        written = {(f, i + k) for b in body for pc in self.blocks[b] for f, i, n in self.sems[pc].written_locations() for k in range(n)}
        fresh = {k: bitvec.param(f"h.{h:#x}.{name(k)}", width(k[0])) for k in written}
        back, _ = self.region(body, h, {**state, **fresh}, cond, False, h)
        _, after = self.join(back)
        i, n = bitvec.param(f"i.{h:#x}", 32), bitvec.param(f"n.{h:#x}", 32)
        heads = set(fresh.values())
        init = {k: self.value(state, k) for k in fresh}
        next_ = {k: after.get(k, v) for k, v in fresh.items()}
        summary = {k: s for k, v in fresh.items() if (s := affine(init[k], v, next_[k], i, heads)) is not None}
        owner = {v: k for k, v in fresh.items()}
        for hi in [k for k in fresh if k not in summary and width(k[0]) == 32]:
            # A 64-bit value stepped through a carry into `hi`: the low half is among the header symbols its step reads.
            step = normal.exact(next_[hi]) - normal.exact(fresh[hi])
            for lo in dict.fromkeys(owner[x] for a in step.atoms() for x in bitvec.leaves(a) if x in owner):
                if lo == hi or width(lo[0]) != 32: continue
                pair = affine(*(joined([v[hi], v[lo]]) for v in (init, fresh, next_)), i, heads)
                if pair is not None:
                    summary[lo], summary[hi] = bitvec.extract(pair, 31, 0), bitvec.extract(pair, 63, 32)
                    break
        # Values computed from summarized ones: value(i) = next(value(i - 1)) after the first iteration.
        progress = True
        while progress:
            progress = False
            earlier = {fresh[k]: bitvec.substitute(v, lambda x: i - 1 if x is i else None) for k, v in summary.items()}
            for k in [k for k in fresh if k not in summary]:
                n_ = bitvec.substitute(next_[k], earlier.get)
                if independent(n_, heads):
                    summary[k], progress = bitvec.ite(i == 0, init[k], n_), True
        summary |= {k: bitvec.param(f"loop.{h:#x}.{name(k)}", v.w) for k, v in fresh.items() if k not in summary}
        _, exits = self.region(body, h, {**state, **summary}, cond, record, h)
        last = lambda e: bitvec.substitute(e, lambda x: n - 1 if x is i else None)   # exits leave during iteration n - 1
        return [(t, last(c), {k: last(v) for k, v in s.items()}) for t, c, s in exits]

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

    def block(self, b, state, cond, record):
        state = dict(state)
        for pc in self.blocks[b]:
            transfers, state = Instruction(self, pc, state, cond, record).run()
            if transfers:
                outs = [(bitvec.value(t), conj(cond, g), state) for kind, t, g in transfers if kind == "goto"]
                rest = conj(cond, negate(disj([g for _, _, g in transfers])))
                return outs + ([] if bitvec.is_const(rest, 0) else [(pc + 16, rest, state)])
        return [(self.blocks[b][-1] + 16, cond, state)]


class Instruction:
    """One instruction's ordered body executed on a symbolic state (updated in place)."""

    def __init__(self, kernel, pc, state, cond, record):
        self.k, self.pc, self.state, self.cond, self.record = kernel, pc, state, cond, record
        self.sem = kernel.sems[pc]
        self.loads = 0

    def run(self):
        self.transfers = []
        self.execute(self.sem.body, {}, TRUE, False)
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
                case _: out = normal.boolean(bitvec.rebuilt(x, [walk(a) for a in x.args]))
            memo[x] = out
            return out
        return walk(e)

    def value(self, v, temps):
        return temps[v.index] if isinstance(v, ordered.Handle) else self.resolve(v, temps)

    def access(self, kind, space, w, address, guard, atomic):
        if self.record and space != "cbank":
            self.k.accesses.append(Access(self.pc, self.sem.text, kind, space, w, address, conj(self.cond, guard)))

    def execute(self, body, temps, guard, atomic):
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
                    self.access("load", space, target.w, a, guard, atomic)
                case ordered.WriteRegister((file, index, count), v):
                    v, w = self.resolve(v, temps), width(file)
                    for k in range(count): self.state[file, index + k] = bitvec.extract(v, (k + 1) * w - 1, k * w)
                case ordered.WriteMemory(space, address, v):
                    v = self.resolve(v, temps)
                    self.access("store", space, v.w, self.resolve(address, temps), guard, atomic)
                case ordered.If(condition, yes, no, results):
                    p = self.resolve(condition, temps)
                    if bitvec.is_const(p):
                        values = self.execute(yes if bitvec.value(p) else no, temps, guard, atomic)
                    else:
                        before = dict(self.state)
                        values_yes = self.execute(yes, dict(temps), conj(guard, p), atomic)
                        after_yes, self.state = self.state, dict(before)
                        values_no = self.execute(no, dict(temps), conj(guard, negate(p)), atomic)
                        after_no = self.state
                        self.state = before
                        for k in after_yes.keys() | after_no.keys():
                            old = self.k.value(before, k)
                            self.state[k] = bitvec.ite(p, after_yes.get(k, old), after_no.get(k, old))
                        values = [bitvec.ite(p, x, y) if isinstance(x, bitvec.Expr) else x for x, y in zip(values_yes, values_no)]
                    temps.update((ordered.temp_index(t), v) for t, v in zip(results, values))
                case ordered.Atomic(inner):
                    start = len(self.k.accesses)
                    self.execute(inner, temps, guard, True)
                    self.k.accesses[start:] = merged(self.k.accesses[start:])
                case ordered.Special(spec, arguments, results):
                    for k, t in enumerate(results):
                        temps[ordered.temp_index(t)] = (t if isinstance(t, ordered.Handle) else
                                                        bitvec.param(f"{spec.name}@{self.pc:#x}.{k}", t.w))
                case ordered.Transfer(kind, target):
                    self.transfers.append((kind, self.resolve(target, temps), guard))
                case _: raise Unsupported(f"{type(st).__name__} at {self.pc:#x} {self.sem.text}")
        return [self.value(v, temps) for v in body.results]


def merged(group):
    """An atomic body's accesses, a read and a write of one location becoming one atomic access."""
    out = {}
    for a in group:
        key = a.space, a.address, a.condition
        out[key] = Access(a.pc, a.text, "atomic", a.space, max(a.width, out[key].width), a.address, a.condition) if key in out else a
    return list(out.values())


def accesses(data, name):
    """The memory accesses of kernel `name` in cubin `data`."""
    return Kernel(cubin.kernel_image(data, name)).run()


def kernels(data): return [s.removeprefix(".text.") for s in cubin.text_sections(data)]
