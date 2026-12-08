"""sass-check-symbolic: sass-symbolic's address forms against the expressions they rewrite, over a
VINE artifact directory (`docs/symbolic.md`, Verification).

- exact: each case's exact address and tidied condition evaluate like the original expression at
  random inputs (small edge values or any of their width);
- readable: each case's readable address, after its solved trip counts, evaluates like the
  original on inputs an execution can have: the access's condition holds, blockIdx and threadIdx
  within the host's launch (`vine.launch`), loop counters below solved constant trip counts, the
  rest below 256. Up to 64 draws keep the first 4 where the access happens.

Mismatches print as `model kernel pc form`."""
import argparse
import random
import time
from collections import Counter
from pathlib import Path
from sass.check import vine
from sass.decode import cubin
from sass.semantics import bitvec, evaluate
from sass.symbolic import execute, normal

EDGES = (0, 1, 2, 15, 16, 31, 32, 255, 256, 1023)


def evaluated(e, env):
    try: return evaluate.evaluate(e, evaluate.State(), env, {})
    except Exception: return None   # an input the expression cannot evaluate (a load of unknown memory)


def names(*es): return {p.args[0]: p.w for e in es for p in bitvec.leaves(e) if p.op == "param"}


def exact(rng, x, y, counts, tries=8):
    """Whether x and y agree at random inputs."""
    agree = True
    for _ in range(tries):
        env = {k: rng.choice(EDGES + (rng.getrandbits(w),)) & bitvec.mask(w) for k, w in names(x, y).items()}
        if (u := evaluated(x, env)) is None or (v := evaluated(y, env)) is None: continue
        counts["exact evaluations"] += 1
        agree &= u == v
    return agree


def readable(rng, c, x, limits, counts, draws=64, kept=4):
    """Whether x's readable form agrees with x where the access happens; None if no draw reached it."""
    y, agree, reached = normal.readable(x).expr(normal.WIDE), True, 0
    width = names(x, y, c)
    for _ in range(draws):
        env = {k: rng.randrange(limits.get(k, 256)) & bitvec.mask(w) for k, w in width.items()}
        if not evaluated(c, env) or (u := evaluated(x, env)) is None or (v := evaluated(y, env)) is None: continue
        counts["readable evaluations"] += 1
        agree &= u == v % (1 << x.w)
        if (reached := reached + 1) == kept: break
    return agree if reached else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="VINE artifacts for one architecture (…/artifacts/sm_90)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    rng, counts, start = random.Random(args.seed), Counter(), time.time()
    for path in sorted(args.directory.glob("*.cubin")):
        host, cu = ((args.directory / f"{vine.model(path)}{suffix}").read_text() for suffix in (".host.c", ".cu"))
        data = path.read_bytes()
        for name in execute.kernels(data):
            counts["kernels"] += 1
            try: accesses, trips = execute.analysis(data, name)
            except execute.Unsupported:
                counts["unsupported kernels"] += 1
                continue
            image = cubin.kernel_image(data, name)
            limits = vine.launch(host, cu, name, sum(p["size"] == 8 for p in image["parameters"]))
            counts["launches read" if limits else "launches not read"] += 1
            limits |= {f"i.{t.header:#x}": t.n.terms[()] for t in trips if t.n is not None and t.n.is_constant() and t.n.terms.get((), 0) > 0}
            solve = execute.counted(trips)
            for a in accesses:
                for c, x in normal.cases(a.address, a.condition):
                    counts["cases"] += 1
                    if not exact(rng, x, normal.exact(x).expr(x.w), counts) or ((t := normal.tidy(c)) is not c and not exact(rng, c, t, counts)):
                        counts["exact mismatches"] += 1
                        print(path.stem, name, hex(a.pc), "exact")
                for c, x in normal.cases(solve(a.address), solve(a.condition)):
                    match readable(rng, c, x, limits, counts):
                        case None: counts["readable cases not reached"] += 1
                        case False:
                            counts["readable mismatches"] += 1
                            print(path.stem, name, hex(a.pc), "readable")
    print(dict(counts), f"{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
