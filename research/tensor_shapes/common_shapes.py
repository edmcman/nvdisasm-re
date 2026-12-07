from dataclasses import dataclass, replace
from fractions import Fraction

from access_relations import Atom, execution_dependent
from common_constraints import CommonConstraints, freeze, show, thaw
from constraint_domain import Equalities, add, multiply, order
from constraint_state import ConstraintState
from type_system import Printer, Type
from word_ranges import Infeasible
from discovery import SampledBounds, Unsupported


def uniform(expression):
    return all(a.operation not in ("variable", "nondeterministic", "iteration") and
               not (a.operation == "word" and execution_dependent(a.arguments[0])) for m in expression for a in m)


def substitute(expression, atom, replacement):
    result = {}
    for factors, coefficient in expression.items():
        term = {(): coefficient}
        for factor in factors: term = multiply(term, replacement if factor == atom else {(factor,): 1})
        result = add(result, term)
    return result


def coefficient(expression, atom):
    result = {}
    for factors, c in expression.items():
        if factors.count(atom) > 1: return None
        if atom in factors: result[tuple(a for a in factors if a != atom)] = c
    return result


def normalize_coefficients(state, expression):
    groups = {}
    for feature, value in expression.items():
        fixed = tuple(a for a in feature if uniform({(a,): 1}))
        moving = tuple(a for a in feature if not uniform({(a,): 1}))
        groups[moving] = add(groups.get(moving, {}), {fixed: value})
    result = {}
    for moving, values in groups.items(): result = add(result, multiply(state.reduce(values), {moving: 1}))
    return result


def divide(expression, radix):
    if len(radix) != 1: return None
    (factors, denominator), = radix.items()
    denominator = Fraction(denominator)
    if denominator.denominator != 1 or denominator <= 0: return None
    quotient, remainder = {}, {}
    for monomial, c in expression.items():
        c = Fraction(c)
        remaining = list(monomial)
        for a in factors:
            if a not in remaining: break
            remaining.remove(a)
        else:
            if not factors:
                if c.denominator != 1: return None
                q, r = divmod(int(c), int(denominator))
            elif (c / denominator).denominator == 1: q, r = c / denominator, 0
            else: q, r = 0, c
            if q: quotient[tuple(remaining)] = q
            if r: remainder[monomial] = r
            continue
        remainder[monomial] = c
    return quotient, remainder


@dataclass
class Access:
    record: dict
    state: object
    index: dict
    coordinates: list
    original: dict
    unresolved: str | None = None
    proofs: object = None
    retain_whole: bool = False
    sampling: object = None

    def expand(self, expression):
        result = expression
        for atom, definition in reversed(self.coordinates): result = substitute(result, atom, definition)
        return result

    def upper(self, expression, limit=None):
        expanded = self.expand(expression)
        if self.sampling is not None: return self.sampling.upper(expanded, limit)
        bound = self.state.query(expanded)
        if limit is not None and (bound is None or bound > limit) and self.proofs is not None:
            if self.proofs.entails(self.state, expanded, limit, block=self.record.get('block')): return limit
        return bound


def decompose(access, expression, extent):
    divided = divide(expression, extent)
    if divided is None: return None
    quotient, remainder = divided
    if quotient and access.retain_whole:
        upper = access.upper(add(expression, extent, -1))
        lower = access.upper({m: -c for m, c in expression.items()})
        if upper is not None and upper <= -1 and lower is not None and lower <= 0:
            return {}, expression
    upper = access.upper(remainder)
    lower = access.upper(add({m: -c for m, c in remainder.items()}, extent, -1))
    if upper is not None and upper <= -1 and lower is not None and lower <= 0:
        return add(quotient, {(): -1}), add(remainder, extent)
    lower = access.upper(add(extent, remainder, -1))
    if lower is not None and lower <= 0 and (upper := access.upper(add(remainder, extent, -2))) is not None and upper <= -1:
        return add(quotient, {(): 1}), add(remainder, extent, -1)
    return quotient, remainder


def bounded_remainders(accesses, expressions, extent):
    for access, expression in zip(accesses, expressions):
        divided = decompose(access, expression, extent)
        if divided is None: return False
        remainder = divided[1]
        lower = access.upper({m: -c for m, c in remainder.items()}, 0)
        upper = access.upper(add(remainder, extent, -1), -1)
        if lower is None or lower > 0 or upper is None or upper > -1: return False
    return True


class CommonShapes:
    def __init__(self, inference, ranges=None, proof_limits=None, discovery_settings=None):
        self.inference, self.ranges = inference, ranges or {}
        self.access_states = {}
        self.analysis = CommonConstraints(inference, ranges, proof_limits=proof_limits,
                                          discovery_settings=discovery_settings).solve()
        if not self.analysis.verify(): raise RuntimeError("common constraint fixed point did not verify")
        self.printer = Printer(inference.solver)
        self.roots = {}
        for (name, width), value in inference.graph.inputs.items():
            if isinstance(resolved := inference.solver.resolve(inference.types[value]), Type) and resolved.tag == "pointer":
                expression = self.analysis.value(value)
                if len(expression) == 1:
                    (m, c), = expression.items()
                    if len(m) == 1 and c == 1: self.roots[m[0]] = name
        program = set()
        for alternatives in self.analysis.conditions:
            for conjunction in alternatives:
                for c in conjunction:
                    left, right = thaw(c.left), thaw(c.right)
                    for side in (left, right):
                        if uniform(side): program.add(freeze(side))
                    upper = add(right, {(): int(c.relation == '<=')}) if c.relation in ('<', '<=') and not uniform(left) and uniform(right) else add(left, {(): int(c.relation == '>=')}) if c.relation in ('>', '>=') and uniform(left) and not uniform(right) else None
                    if upper is not None: program.add(freeze(upper))
        self.program_extents = program
        candidates = program | {c.right for c in self.analysis.environment}
        self.extents = [thaw(row) for row in candidates if uniform(thaw(row)) and thaw(row) and
                        (set(thaw(row)) != {()} or thaw(row)[()] > 0)]

    def coordinates(self, state, index, block):
        index = normalize_coefficients(state, index)
        expressions = []
        for alternatives in self.analysis.conditions:
            for conjunction in alternatives:
                for c in conjunction:
                    if c.width != 32: continue
                    for expression in (thaw(c.left), thaw(c.right)):
                        if expression and not uniform(expression): expressions.append(expression)
        launch_coordinates = {freeze(expression) for c in self.analysis.environment
                              for expression in (thaw(c.left), thaw(c.right))
                              if len(expression) == 1 and next(iter(expression)) in index and not uniform(expression)}
        expressions.extend(thaw(expression) for expression in sorted(launch_coordinates, key=repr))
        expressions.extend({(a,): 1} for m in self.analysis.features[block] for a in m if a in self.analysis.variables and self.analysis.variables[a][1] - self.analysis.variables[a][2] == 31)
        expressions.extend({(a,): 1} for m in index for a in m
                           if a.operation == 'word' and execution_dependent(a.arguments[0]))
        result, substitutions = [], []
        changed = True
        while changed:
            changed, seen = False, set()
            for raw in expressions:
                expression = state.reduce(raw)
                if freeze(expression) in seen: continue
                seen.add(freeze(expression))
                if not any(state.query(add(expression, extent, -1)) is not None and state.query(add(expression, extent, -1)) <= -1 for extent in self.extents): continue
                for atom, replacement in substitutions: expression = substitute(expression, atom, replacement)
                if freeze(raw) in launch_coordinates and any(a.operation == "coordinate" for m in expression for a in m): continue
                possible = []
                for m, c in expression.items():
                    if len(m) != 1: continue
                    atom = m[0]
                    changing = atom.operation == "variable" or atom.operation == "word" and execution_dependent(atom.arguments[0])
                    if not changing or any(atom == a for a, _ in substitutions): continue
                    stride = coefficient(index, atom)
                    if stride is None: continue
                    stride = {f: v / c for f, v in stride.items()}
                    if stride and uniform(stride) and all(v > 0 for v in stride.values()): possible.append((atom, c))
                if not possible: continue
                atom, c = min(possible, key=lambda x: order((x[0],)))
                coordinate = Atom("coordinate", 64, (f"c{len(result)}",))
                replacement = {m: v / c for m, v in add({(coordinate,): 1}, add(expression, {(atom,): c}, -1), -1).items()}
                index = normalize_coefficients(state, substitute(index, atom, replacement))
                substitutions.append((atom, replacement))
                result.append((coordinate, raw))
                changed = True
        return index, result

    def access(self, record, exact=False):
        if record["block"] not in self.analysis.states: return None
        temporaries = frozenset(a for m in record["expression"] for a in m if a.operation == "variable")
        context = record["block"], record["guard"], temporaries, exact
        state = self.access_states.get(context)
        if state is None:
            state = self.analysis.states[record["block"]]
            alternatives = [[]]
            if record["guard"] is not None:
                alternatives = self.analysis.predicates(self.inference.graph.values[record["guard"]], True, record["origin"])
            guarded = [s for conjunction in alternatives if (s := self.analysis.assume(state, conjunction, record["block"])) is not None]
            if not guarded: return None
            state = guarded[0]
            for other in guarded[1:]: state = state.join(other, self.analysis.templates[record["block"]])
            state = self.analysis.refine_selects(state, record['block'])
            if state is None: return None
            if record['guard'] is not None:
                try:
                    equalities, inequalities = self.analysis.scalar_constraints(
                        record['block'], self.inference.graph.values[record['guard']])
                except Infeasible: return None
                state = state.assume(self.analysis.lift_equalities(equalities, self.analysis.features[record['block']]), inequalities)
                if state is None: return None
            state = self.analysis.numeric_reduce(state, record['block'], exact=exact)
            if state is None: return None
            key = lambda m: (not any(a in temporaries for a in m),
                             not any(a in self.analysis.word_operations for a in m) if exact else False,
                             order(m))
            state = ConstraintState(Equalities.make([dict(r) for r in state.rows], key), state.bounds)
            self.access_states[context] = state
        expression = state.reduce(record["expression"])
        bases = [(a, c) for m, c in expression.items() if len(m) == 1 for a in m if a in self.roots]
        if "base" in record:
            root = next(iter(self.analysis.value(self.inference.graph.values[record["base"]])))[0]
            offset = state.reduce(record["offset"])
        elif len(bases) == 1 and bases[0][1] == 1:
            root = bases[0][0]
            offset = add(expression, {(root,): 1}, -1)
        else:
            return Access(record, state, {}, [], {}, "address base not determined by common constraints")
        index = {m: c / record["bytes"] for m, c in offset.items()}
        rewritten, coordinates = self.coordinates(state, index, record["block"])
        record = {**record, "buffer": self.roots[root]}
        return Access(record, state, rewritten, coordinates, index, proofs=self.analysis.exact if exact else None)

    def options(self, access, expression):
        return {freeze(access.state.reduce(extent)) for extent in self.extents
                if (upper := access.upper(add(expression, extent, -1), -1)) is not None and upper <= -1}

    def dimension(self, accesses, expressions):
        choices, strides = [], set()
        for access, expression in zip(accesses, expressions):
            for atom, _ in access.coordinates:
                stride = coefficient(expression, atom)
                if stride == {(): 1}: choices.append(self.options(access, {(atom,): 1}))
                elif stride and uniform(stride): strides.add(freeze(stride))
        constants = [e.get((), 0) for e in expressions if not e or set(e) == {()}]
        if len(constants) == len(expressions) and all(Fraction(c).denominator == 1 for c in constants):
            extent = {(): Fraction(max(constants, default=0) + 1)}
            return extent if bounded_remainders(accesses, expressions, extent) else None
        common = set.intersection(*choices) if choices else set()
        structural = {s for s in common & strides if bounded_remainders(accesses, expressions, thaw(s))}
        if len(structural) == 1: return thaw(next(iter(structural)))
        whole = [self.options(a, e) for a, e in zip(accesses, expressions)]
        bounded = set.intersection(*whole) if whole else set()
        common = {c for c in bounded | common | strides if bounded_remainders(accesses, expressions, thaw(c))}
        minimal = []
        for candidate in common:
            dominated = any(other != candidate and all((u := a.state.query(add(thaw(other), thaw(candidate), -1))) is not None and u <= 0 for a in accesses)
                            and (repr(other) < repr(candidate) or not all((u := a.state.query(add(thaw(candidate), thaw(other), -1))) is not None and u <= 0 for a in accesses)) for other in common)
            if not dominated: minimal.append(candidate)
        preferred = [candidate for candidate in minimal if candidate in self.program_extents]
        minimal = preferred or minimal
        return thaw(minimal[0]) if len(minimal) == 1 else None

    def tensor(self, root, group, finish=False):
        expressions = [a.index for a in group]
        dimensions, checks = [], []
        for _ in range(4):
            extent = self.dimension(group, expressions)
            if extent is None: break
            divided = [decompose(access, expression, extent) for access, expression in zip(group, expressions)]
            if any(value is None for value in divided): break
            dimensions.append(extent)
            for access, (_, remainder) in zip(group, divided):
                upper = access.upper(add(remainder, extent, -1), -1)
                lower = access.upper({m: -c for m, c in remainder.items()}, 0)
                checks.append({"origin": access.record["origin"], "dimension": len(dimensions) - 1,
                               "upper_bound_proven": upper is not None and upper <= -1,
                               "nonnegative_proven": lower is not None and lower <= 0})
            expressions = [value[0] for value in divided]
            if not any(expressions): break
        if finish and any(expressions):
            expanded = [a.expand(e) for a, e in zip(group, expressions)]
            extent = self.launch_extent(expanded)
            if extent is not None:
                bounds = [(a.upper({m: -c for m, c in e.items()}, 0), a.upper(add(e, extent, -1), -1))
                          for a, e in zip(group, expanded)]
                if all(lo is not None and lo <= 0 and hi is not None and hi <= -1 for lo, hi in bounds):
                    dimensions.append(extent)
                    checks.extend({"origin": a.record["origin"], "dimension": len(dimensions) - 1,
                                   "upper_bound_proven": True, "nonnegative_proven": True} for a in group)
                    expressions = [{} for _ in group]
        complete = bool(dimensions) and not any(expressions) and all(c["upper_bound_proven"] and c["nonnegative_proven"] for c in checks)
        return {"buffer": root, "dimensions": [show(d) for d in dimensions], "dimensions_recovered": complete,
                "accesses": len(group), "coordinate_checks": checks,
                "remaining_index": [show(a.expand(e)) for a, e in zip(group, expressions) if e],
                "integer_interpretation_proven": False}

    def launch_extent(self, expressions):
        coordinates = {freeze(thaw(c.left)): thaw(c.right) for c in self.analysis.environment
                       if c.relation == '<' and not uniform(thaw(c.left))}
        bounds = []
        for expression in expressions:
            bound = {(): expression.get((), 0) + 1}
            for factors, coefficient in expression.items():
                if not factors: continue
                if uniform({factors: coefficient}):
                    bound = add(bound, {factors: coefficient})
                    continue
                moving = tuple(a for a in factors if not uniform({(a,): 1}))
                fixed = tuple(a for a in factors if uniform({(a,): 1}))
                extent = coordinates.get(freeze({moving: 1}))
                if extent is None or coefficient <= 0: return None
                bound = add(bound, multiply({fixed: coefficient}, add(extent, {(): -1}), self.analysis.degree))
            bounds.append(bound)
        if not bounds: return None
        fixed = [{m: c for m, c in b.items() if m} for b in bounds]
        if any(b != fixed[0] for b in fixed[1:]): return None
        return add(fixed[0], {(): max(b.get((), 0) for b in bounds)})

    def sampled_tensor(self, root, group):
        try:
            sampled = [replace(a, proofs=None, retain_whole=True, sampling=SampledBounds(self.analysis, a))
                       for a in group]
        except Unsupported: return None
        result = self.tensor(root, sampled, finish=True)
        if not result['dimensions_recovered']: return None
        for check in result['coordinate_checks']:
            check['upper_bound_observed'] = check.pop('upper_bound_proven')
            check['nonnegative_observed'] = check.pop('nonnegative_proven')
        settings = self.analysis.discovery.settings
        return {**result, "dimensions_recovered": False, "decomposition_complete": True, "evidence": "sampled",
                "seed": settings.seed, "samples": settings.samples, "validation_samples": settings.validation_samples,
                "valid_samples": [len(a.sampling.valid) for a in sampled],
                "assumptions": ["independent phi values within scalar ranges; applicable access guards and launch bounds",
                                "sampled states need not be reachable executions"],
                "relationships": [r['id'] for r in self.analysis.discovery.records],
                "validation": [a.sampling.validate() for a in sampled]}

    def report(self):
        accesses, residuals = [], []
        unresolved = set()
        for record in self.analysis.accesses:
            access = self.access(record)
            if access is None: continue
            if access.unresolved:
                key = tuple(record[k] for k in ("origin", "kind", "address", "value", "guard")), access.unresolved
                if key not in unresolved:
                    residuals.append({"origin": record["origin"], "reason": access.unresolved})
                    unresolved.add(key)
            else: accesses.append(access)
        tensors, hypotheses = [], []
        for root in sorted({a.record["buffer"] for a in accesses}):
            group = [a for a in accesses if a.record["buffer"] == root]
            candidates = [self.tensor(root, group)]
            if not candidates[0]['dimensions_recovered'] and self.analysis.exact.limits.queries:
                refined = [self.access(access.record, exact=True) for access in group]
                if all(access is not None and not access.unresolved and access.record['buffer'] == root for access in refined):
                    candidates.append(self.tensor(root, refined))
            if not any(t['dimensions_recovered'] for t in candidates):
                candidates.append(self.tensor(root, [replace(a, retain_whole=True) for a in group], finish=True))
            tensors.append(max(candidates, key=lambda t: (t['dimensions_recovered'], len(t['dimensions']))))
            if not tensors[-1]['dimensions_recovered'] and self.analysis.discovery.settings.enabled:
                hypothesis = self.sampled_tensor(root, group)
                if hypothesis is not None: hypotheses.append(hypothesis)
        return {"analysis": "common equality and inequality fixed point", "fixed_point_verified": True,
                "tensors": tensors, "residuals": residuals, "iterations": self.analysis.iterations,
                "numerical_assumptions": ["MUFU.RCP has at most one ulp error for positive normal operands and results"] if self.analysis.numeric_relation_blocks else [],
                "source_rank_inferred": False, "integer_interpretation_proven": False,
                "hypotheses": hypotheses, "discovery": self.analysis.discovery.report(
                    [self.analysis.graph.values[a['address']] for a in self.analysis.accesses])}
