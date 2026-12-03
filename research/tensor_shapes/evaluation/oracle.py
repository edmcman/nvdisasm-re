import ast
import math
import re


DTYPES = {
    "float": "f32", "double": "f64", "half": "f16",
    "float16": "f16", "float32": "f32", "float64": "f64",
    "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
    "int": "i32", "long": "i64", "bool": "bool",
}
DECLARATION = re.compile(
    r'\bvoid\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)\s*\(([^)]*)\)'
)


def model_inputs(source):
    tree = ast.parse(source)
    assignment = next((n.value for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "INPUTS" for t in n.targets)), None)
    if not isinstance(assignment, (ast.List, ast.Tuple)):
        return []
    result = []
    for index, call in enumerate(assignment.elts):
        record = {"input": index}
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            args = call.args
            if call.func.attr == "randint":
                args = args[-1:]
            try:
                values = [ast.literal_eval(a) for a in args]
                shape = list(values[0]) if len(values) == 1 and isinstance(values[0], (list, tuple)) else values
                if shape and all(type(n) is int and n >= 0 for n in shape):
                    record.update(shape=shape, numel=math.prod(shape))
            except (ValueError, TypeError):
                pass
            dtype = "i64" if call.func.attr == "randint" else "f32"
            for keyword in call.keywords:
                if keyword.arg == "dtype" and isinstance(keyword.value, ast.Attribute):
                    dtype = DTYPES.get(keyword.value.attr)
            record["dtype"] = dtype
        result.append(record)
    return result


def signatures(source):
    result = {}
    for match in DECLARATION.finditer(source):
        params = []
        for ordinal, argument in enumerate(match[2].split(",")):
            names = re.findall(r"\b\w+\b", argument)
            if not names:
                continue
            name = names[-1]
            input_match = re.fullmatch(r"input(\d+)_ptr", name)
            params.append({
                "ordinal": ordinal, "name": name, "pointer": "*" in argument,
                "input": int(input_match[1]) if input_match else None,
                "dtype": next((DTYPES[t] for t in names[:-1] if t in DTYPES), None),
            })
        result.setdefault(match[1], params)
    return result


def input_oracle(python_source, cuda_source, entry, parameters, base):
    inputs = model_inputs(python_source)
    mapped = []
    for parameter in signatures(cuda_source).get(entry, []):
        index, ordinal = parameter["input"], parameter["ordinal"]
        if index is None or index >= len(inputs) or ordinal >= len(parameters):
            continue
        mapped.append({
            **inputs[index], "ordinal": ordinal, "parameter": parameter["name"],
            "offset": base + parameters[ordinal]["offset"],
            "evidence": "INPUTS literal and CUDA declaration",
        })
    return mapped


def constant(expression):
    try:
        node = ast.parse(expression, mode="eval").body
    except (SyntaxError, TypeError):
        return None

    def value(n):
        match n:
            case ast.Constant(value=int(x)) if type(x) is int:
                return x
            case ast.UnaryOp(op=ast.USub(), operand=a):
                return -value(a)
            case ast.BinOp(left=a, op=ast.Add(), right=b):
                return value(a) + value(b)
            case ast.BinOp(left=a, op=ast.Mult(), right=b):
                return value(a) * value(b)
            case _:
                raise ValueError
    try:
        return value(node)
    except ValueError:
        return None


def polynomial(expression):
    expression = re.sub(r"\b(cb[0-9a-f]+):32\b", r"\1", expression)
    expression = expression.replace("gridDim.x", "grid_x")
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None

    def terms(n):
        match n:
            case ast.Constant(value=int(x)) if type(x) is int:
                return {(): x} if x else {}
            case ast.Name(id=name):
                return {(name,): 1}
            case ast.UnaryOp(op=ast.USub(), operand=a):
                return {m: -v for m, v in terms(a).items()}
            case ast.BinOp(left=a, op=ast.Add() | ast.Sub(), right=b):
                result = terms(a)
                for m, v in terms(b).items():
                    result[m] = result.get(m, 0) + (-v if isinstance(n.op, ast.Sub) else v)
                return {m: v for m, v in result.items() if v}
            case ast.BinOp(left=a, op=ast.Mult(), right=b):
                result = {}
                for ma, va in terms(a).items():
                    for mb, vb in terms(b).items():
                        m = tuple(sorted(ma + mb))
                        result[m] = result.get(m, 0) + va * vb
                return {m: v for m, v in result.items() if v}
            case _:
                raise ValueError
    try:
        return terms(node)
    except ValueError:
        return None


def grid_compatible(expression, truth):
    if not expression:
        return False
    coefficient, intercept = 0, 0
    for term in expression.split("+"):
        term = term.strip()
        match = re.fullmatch(r"(\d+)\*gridDim\.x", term)
        if match:
            coefficient += int(match[1])
        elif re.fullmatch(r"-?\d+", term):
            intercept += int(term)
        else:
            return False
    return bool(coefficient and (truth - intercept) % coefficient == 0
                and (truth - intercept) // coefficient >= 1)


def score(tensor, truth):
    if tensor is None:
        return {"size": "missing", "dtype": "missing"}
    got, expected = tensor.get("numel"), truth.get("numel")
    expression = tensor.get("numel_expr")
    expected_expression = truth.get("numel_expr")
    got_polynomial = polynomial(expression) if expression else None
    expected_polynomial = polynomial(expected_expression) if expected_expression else None
    match got, expected:
        case int(), int():
            size = "exact" if got == expected else "over" if got > expected else "under"
        case _ if expected_expression and got_polynomial is not None and got_polynomial == expected_polynomial:
            size = "conditional_exact"
        case _, None:
            size = "no_oracle"
        case _ if expression:
            size = "grid_compatible" if grid_compatible(expression, expected) else "symbolic"
        case _:
            size = "unresolved"
    dtype = ("unknown" if not tensor.get("dtype") or not truth.get("dtype")
             else "correct" if tensor["dtype"] == truth["dtype"] else "incorrect")
    return {"size": size, "dtype": dtype, "expected_numel": expected, "numel": got,
            "numel_expr": expression, "expected_dtype": truth.get("dtype"),
            "dtype_got": tensor.get("dtype"), "complete": tensor.get("complete", False)}
