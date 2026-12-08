"""Tensor types: dimensions unified across a kernel's arguments, printed ML-style.

Two dimensions are one type variable when their coordinates are the same digit combination
(any constant offset: a padded input's `d - 1` and the output's `d`). A variable's extent is the
most specific one any of its dimensions has: a number (from strides, guards or digits), a scalar
argument (`'a = arg3`, that argument then typed by it), or the launch (`'a = ceil(nctaid.x / 4)`,
from the grid's bound on its digits). Variables shared by several arguments print as such, so a
matmul reads `(arg0: f32['a, 'b], arg1: f32['b, 'c], arg2: f32['a, 'c])` with `where` bindings."""
from dataclasses import dataclass
from string import ascii_lowercase
from sass.shapes import dtype, index, layout
from sass.symbolic import normal

Poly = normal.Poly


@dataclass
class Signature:
    name: str
    arguments: list           # (arg, dtype, [extent text], kinds) per pointer argument, by ordinal
    scalars: dict             # arg -> type variable it defines
    where: dict               # variable -> extent text
    irregular: list           # args with accesses not linear in digits


def coordinate_key(d):
    return frozenset((k, r.key()) for k, r in d.coordinate)


LAUNCH = {"tid.x": "ntid.x", "tid.y": "ntid.y", "tid.z": "ntid.z", "ctaid.x": "nctaid.x", "ctaid.y": "nctaid.y", "ctaid.z": "nctaid.z"}


@dataclass(frozen=True)
class Ceil:
    """⌈p / d⌉: a top digit's extent from the launch."""
    p: Poly
    d: int

    def __str__(self): return f"ceil(({self.p}) / {self.d})"


def value(e, env):
    """Extent e (Poly, Ceil or None) as a number once `env` gives its parameters, else None."""
    if e is None: return None
    if isinstance(e, Ceil): return None if (v := value(e.p, env)) is None else -(-v // e.d)
    out = e.substitute(lambda a: Poly.constant(env[a.args[0]]) if a.op == "param" and a.args[0] in env else None)
    return out.terms.get((), 0) if out.is_constant() else None


def digit_extent(key, named):
    """A digit's extent, from the launch dimensions where nothing else bounds it."""
    if (e := named[key].extent) is not None: return e
    if key[0] == "unroll": return None
    source, lo, hi = key
    top = Poly.constant(1)
    for m, c in dict(source).items():
        if not m or (bound := LAUNCH.get(m[0].args[0])) is None: return None
        top += Poly({(normal.bitvec.param(bound, 32),): c}) - Poly.constant(c)
    return top if lo == 1 else Ceil(top, lo)


def launch_extent(d, named):
    """A dim's extent from its digits' (Σ r (e - 1) + 1), the grid's among them: relu's
    `tid.x + 1024*ctaid.x` spans 1024*nctaid.x."""
    parts = [(r, digit_extent(key, named)) for key, r in d.coordinate]
    if any(e is None for _, e in parts): return None
    if len(parts) == 1 and parts[0][0].key() == Poly.constant(1).key(): return parts[0][1]
    if any(isinstance(e, Ceil) for _, e in parts): return None
    return sum((r * (e - Poly.constant(1)) for r, e in parts), Poly.constant(1))


def specific(members):
    """The most specific extent of a class of dims: a number, else a polynomial (a scalar argument)."""
    known = [d.extent for _, d in members if d.extent is not None]
    return next((e for e in known if e.is_constant()), known[0] if known else None)


def partitioned(members):
    """A coordinate's dims split by their known extents (a slice's input [65] and output [64] index
    one coordinate but differ in size); a dim of unknown extent joins the one known extent."""
    known = {}
    for m in members:
        if m[1].extent is not None: known.setdefault(m[1].extent.key(), []).append(m)
    unknown = [m for m in members if m[1].extent is None]
    if len(known) <= 1: return [members]
    return list(known.values()) + ([unknown] if unknown else [])


@dataclass
class Argument:
    arg: int
    dtype: str
    dims: list                # (text, extent) outermost first: a variable's name or the extent itself
    kinds: list


def signature(k):
    tensors, named = layout.build(k)
    layout.layout(tensors, named)
    types = dtype.types(tensors, [i.offset for i in k.indices])
    classes = {}
    for t in tensors.values():
        for d in t.dims: classes.setdefault(coordinate_key(d), []).append((t.arg, d))
    classes = {(key, i): part for key, members in classes.items() for i, part in enumerate(partitioned(members))}
    member = {id(d): key for key, part in classes.items() for _, d in part}
    variables, where, scalars, extent = {}, {}, {}, {}
    for key, members in classes.items():
        e = specific(members)
        if e is None: e = next((x for _, d in members if (x := launch_extent(d, named)) is not None), None)
        extent[key] = e
        if len({arg for arg, _ in members}) > 1 or not (isinstance(e, Poly) and e.is_constant()):
            v = "'" + ascii_lowercase[len(variables) % 26] + ("" if len(variables) < 26 else str(len(variables) // 26))
            variables[key], where[v] = v, e
            if isinstance(e, Poly) and len(e.terms) == 1 and (m := next(iter(e.terms))) and len(m) == 1 and e.terms[m] == 1 and m[0].op == "param" and m[0].args[0].startswith("arg"):
                scalars[int(m[0].args[0][3:])] = v
    arguments = [Argument(t.arg, types[t.arg], [(variables.get(member[id(d)]) or str(extent[member[id(d)]]), extent[member[id(d)]]) for d in t.dims],
                          sorted(t.kinds - {"irregular"})) for t in sorted(tensors.values(), key=lambda t: t.arg)]
    return Signature(k.name, arguments, scalars, where, sorted(t.arg for t in tensors.values() if "irregular" in t.kinds))


def show(s, parameters):
    """`name(arg0: f32['a, 64], arg3: i32 = 'b, ...)  where 'a = 64`."""
    pointers = {a.arg: f"arg{a.arg}: {a.dtype}[{', '.join(text for text, _ in a.dims)}]" for a in s.arguments}
    scalars = {arg: f"arg{arg}: i32 = {v}" for arg, v in s.scalars.items()}
    args = [pointers.get(i) or scalars.get(i) or f"arg{i}" for i in range(len(parameters))]
    where = ", ".join(f"{v} = {'?' if e is None else e}" for v, e in s.where.items())
    return f"{s.name}({', '.join(args)})" + (f"  where {where}" if where else "")
