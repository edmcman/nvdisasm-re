from fractions import Fraction

import z3


class LinearBounds:
    def __init__(self, bounds):
        self.bounds = [(dict(row), upper) for row, upper in bounds]
        self.direct = {frozenset(row.items()): upper for row, upper in self.bounds}
        self.intervals = {}
        for row, upper in self.bounds:
            if len(row) != 1: continue
            (feature, coefficient), = row.items()
            if not feature: continue
            low, high = self.intervals.get(feature, (None, None))
            bound = Fraction(upper) / coefficient
            self.intervals[feature] = ((max(low, bound) if low is not None else bound), high) if coefficient < 0 else (
                low, min(high, bound) if high is not None else bound)
        features = sorted({m for row, _ in bounds for m, _ in row if m}, key=repr)
        self.symbols = {m: z3.Real(f'f{i}') for i, m in enumerate(features)}
        self.solver = z3.Optimize()
        self.solver.add(*(self.expression(dict(row)) <= z3.RealVal(str(upper)) for row, upper in bounds))
        self.witness = dict.fromkeys(features, 0)
        for m, (low, high) in self.intervals.items():
            value = max(low, 0) if low is not None else 0
            self.witness[m] = min(high, value) if high is not None else value
        if not self.satisfies(self.witness): self.witness = None
        self.checks, self.fast_bounds = 0, 0

    @staticmethod
    def value(row, witness): return sum(c * witness[m] if m else c for m, c in row.items())

    def satisfies(self, witness): return all(self.value(row, witness) <= upper for row, upper in self.bounds)

    def expression(self, row):
        return z3.Sum([z3.RealVal(str(c)) * (self.symbols[m] if m else 1) for m, c in row.items()])

    def feasible(self):
        if self.witness is not None: return True
        self.checks += 1
        result = self.solver.check()
        if result == z3.unknown: raise RuntimeError("linear feasibility solver returned unknown")
        if result == z3.sat:
            model = self.solver.model()
            self.witness = {m: Fraction(str(model.eval(symbol, model_completion=True))) for m, symbol in self.symbols.items()}
        return result == z3.sat

    def upper(self, row):
        if any(m and m not in self.symbols for m in row): return None
        upper = self.direct.get(frozenset(row.items()))
        corner = dict(self.witness) if self.witness is not None else None
        for feature, coefficient in row.items():
            if not feature: continue
            interval = self.intervals.get(feature, (None, None))
            bound = interval[int(coefficient > 0)]
            if bound is None:
                corner = None
                break
            if corner is not None: corner[feature] = bound
        if corner is not None:
            box = self.value(row, corner)
            upper = min(upper, box) if upper is not None else box
        if upper is not None:
            if self.witness is not None and self.value(row, self.witness) == upper:
                self.fast_bounds += 1
                return upper
            if corner is not None and self.value(row, corner) == upper and self.satisfies(corner):
                self.witness = corner
                self.fast_bounds += 1
                return upper
        self.solver.push()
        try:
            objective = self.solver.maximize(self.expression(row))
            self.witness = None
            if not self.feasible(): raise RuntimeError("infeasible constraint state reached bound projection")
            bound = objective.upper()
            return Fraction(str(bound)) if z3.is_rational_value(bound) or z3.is_int_value(bound) else None
        finally: self.solver.pop()
