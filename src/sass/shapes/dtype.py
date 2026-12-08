"""Element types from use: what consumes each tensor's loaded values and produces its stored ones.

A loaded value used by a float operation (`ffma`, `fadd`, `fmul`, `mufu`, or a definition typed
`.f16`/`.f32`/`.f64` such as `setp.geu.f32` and `max.f32`) is a float of its width; one used by
integer arithmetic, a typed integer definition (`shf.l.clamp.u32`) or another access's address is
an integer. A conversion `cvt.<rounding>.<to>.<from>` types its operand <from> and its result <to>.
A stored value is typed by its operation, or by the tensor it was loaded from. Selections, NaN
canonicalization, resizing and bitwise operations carry no evidence. Conflicting or no evidence
leaves the width alone (`b32`)."""
import re
from sass.semantics import bitvec
from sass.shapes.layout import TRANSPARENT

FLOAT = ("ffma", "fadd", "fmul", "mufu")
INTEGER = ("add", "sub", "mul", "shl", "shr", "sar", "udiv", "urem", "ult", "ule", "slt", "sle")
TYPE = re.compile(r"\.([fsub])(8|16|32|64)\b")


def named(kind, w):
    return {"f": f"f{w}", "s": f"i{w}", "u": f"u{w}", "b": f"b{w}"}[kind]


def operand_type(op, w):
    """The type an operation reads its operands as, or None."""
    if op in FLOAT: return f"f{w}"
    if op in INTEGER: return f"i{w}"
    types = TYPE.findall(op)
    if not types: return None
    kind, bits = types[-1]   # cvt.<rounding>.<to>.<from>: the operand is <from>
    return named(kind, bits)


def result_type(e):
    if e.op in FLOAT: return f"f{e.w}"
    if e.op in INTEGER: return f"i{e.w}"
    types = TYPE.findall(e.op)
    if not types or e.op.startswith("setp"): return None
    kind, bits = types[0] if e.op.startswith("cvt") else types[-1]
    return named(kind, bits)


def peeled(e):
    while isinstance(e, bitvec.Expr) and e.op in TRANSPARENT:
        e = next((a for a in e.args[1:] if isinstance(a, bitvec.Expr) and not bitvec.is_const(a)), e.args[0]) if e.op == "ite" else e.args[0]
    return e


def types(tensors, addresses):
    """{arg: dtype}: `tensors` from `layout.build`, `addresses` the access offsets (an index use)."""
    owner = {id(v): t.arg for t in tensors.values() for kind, v in t.values if kind == "load" and v is not None}
    width = {id(v): v.w for t in tensors.values() for kind, v in t.values if kind == "load" and v is not None}
    evidence = {arg: set() for arg in tensors}
    seen, stack = set(), [v for t in tensors.values() for _, v in t.values if v is not None]
    def operands(e):   # the loaded values e reads, through transparent operations
        out, todo = set(), list(e.args)
        while todo:
            x = todo.pop()
            if not isinstance(x, bitvec.Expr): continue
            if id(x) in owner: out.add(id(x))
            elif x.op in TRANSPARENT: todo += x.args
        return out
    while stack:
        e = stack.pop()
        if not isinstance(e, bitvec.Expr) or id(e) in seen: continue
        seen.add(id(e))
        if e.op not in TRANSPARENT and id(e) not in owner:
            for v in operands(e):
                if (ty := operand_type(e.op, width[v])) is not None: evidence[owner[v]].add(ty)
        stack += e.args
    for v in {id(x) for p in addresses for m in p.terms for a in m for x in walk(a) if id(x) in owner}:
        evidence[owner[v]].add(f"i{width[v]}")
    stored = {}
    for t in tensors.values():
        for kind, v in t.values:
            if kind != "load" and v is not None and not bitvec.is_const(v := peeled(v)):
                stored.setdefault(t.arg, []).append(v)
    out = {}
    for _ in range(3):   # a stored load takes its source tensor's type
        for arg, vs in stored.items():
            for v in vs:
                ty = out.get(owner[id(v)]) if id(v) in owner else result_type(v)
                if ty: evidence[arg].add(ty)
        out = {arg: decided(ev, tensors[arg]) for arg, ev in evidence.items()}
    return out


def walk(e):
    seen, stack = set(), [e]
    while stack:
        x = stack.pop()
        if not isinstance(x, bitvec.Expr) or id(x) in seen: continue
        seen.add(id(x))
        yield x
        stack += x.args


def decided(evidence, t):
    w = t.element * 8
    fitting = {ty for ty in evidence if ty.endswith(str(w))}
    floats = {ty for ty in fitting if ty[0] == "f"}
    ints = fitting - floats
    if len(floats) == 1 and not ints: return floats.pop()
    if ints and not floats: return "i" + str(w) if any(ty[0] == "i" for ty in ints) or len(ints) > 1 else ints.pop()
    return f"b{w}"
