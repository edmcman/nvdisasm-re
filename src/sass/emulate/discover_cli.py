"""Generate or replay concrete kernel inputs with bounded global memory."""
import argparse, json, struct, sys
from contextlib import nullcontext
from math import prod
from pathlib import Path
from sass import launch
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import discovery


def dimensions(text):
    return launch.dimensions(tuple(map(int, text.split(","))))


def argument(text):
    index, value = text.split("=", 1)
    return int(index), int(value, 0)


def positive(text):
    value = int(text)
    if value < 1: raise ValueError(text)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="cubin or .sass source")
    parser.add_argument("--kernel")
    parser.add_argument("--grid", type=dimensions, metavar="X[,Y,Z]")
    parser.add_argument("--block", type=dimensions, metavar="X[,Y,Z]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=positive, default=1)
    parser.add_argument("--arg", action="append", type=argument, default=[], metavar="INDEX=VALUE")
    for hint in ("pointer", "scalar"):
        parser.add_argument("--" + hint, action="append", type=int, default=[], metavar="INDEX")
    parser.add_argument("--pattern", choices=("small", "random", "boundary"), default="small")
    parser.add_argument("--max-attempts", type=positive, default=discovery.MAX_ATTEMPTS)
    parser.add_argument("--max-blocks", type=positive, default=discovery.MAX_BLOCKS,
                        help="maximum complete blocks to execute during generation (default %(default)s)")
    parser.add_argument("--max-steps", type=positive)
    parser.add_argument("--max-total-steps", type=positive, help="instructions per attempt over all threads")
    parser.add_argument("--max-memory", type=positive, default=discovery.MAX_MEMORY, help="distinct global bytes")
    parser.add_argument("--replay", type=Path, metavar="FILE")
    parser.add_argument("--provenance", action="store_true", help="collect full input dependencies")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--approximate", action="store_true", help="allow discovery-only FP32 MUFU approximations")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        if args.output or args.grid or args.block or args.arg or args.pointer or args.scalar or args.count != 1:
            parser.error("replay uses the saved launches")
    elif not (args.grid and args.block): parser.error("generation requires --grid and --block")
    if args.output and args.output.resolve() == args.file.resolve(): parser.error("output would overwrite input")

    def log(message): print(message, file=sys.stderr)

    def summary(case, verified):
        n, total, size = len(case.blocks()), prod(case.grid), prod(case.block)
        scope = "sampled" if case.block_ids else "complete"
        verification = f"strict {scope} replay passed" if verified else "approximate"
        return (f"{case.kernel} seed {case.seed} {scope}, {n}/{total} blocks, "
                f"{n * size}/{total * size} threads, {verification}")

    try:
        data = assemble_cubin(args.file.read_text()) if args.file.suffix == ".sass" else args.file.read_bytes()
        if not cubin.is_elf(data): raise ValueError("expected a CUDA cubin or .sass source")
        if args.replay:
            with args.replay.open() as source:
                count = 0
                for line in source:
                    if not line.strip(): continue
                    case = discovery.Case(**json.loads(line))
                    image = cubin.kernel_image(data, args.kernel or case.kernel)
                    result = discovery.replay(image, case, max_steps=args.max_steps, max_memory=args.max_memory)
                    count += 1
                    log(f"{summary(case, True)}, replayed {result['steps']} steps")
                if not count: raise ValueError("empty replay file")
            return
        name = args.kernel
        if not name:
            names = [s[6:] for s in cubin.text_sections(data)]
            if len(names) != 1: parser.error("select --kernel from " + ", ".join(names))
            name, = names
        image = cubin.kernel_image(data, name)
        with args.output.open("w") if args.output else nullcontext(sys.stdout) as dest:
            for seed in range(args.seed, args.seed + args.count):
                case = discovery.generate(image, grid=args.grid, block=args.block, seed=seed,
                                          arguments=args.arg, pointers=args.pointer, scalars=args.scalar,
                                          pattern=args.pattern, max_blocks=args.max_blocks, max_attempts=args.max_attempts,
                                          max_steps=args.max_steps or discovery.MAX_STEPS, max_total_steps=args.max_total_steps,
                                          max_memory=args.max_memory, report=log if args.verbose else None,
                                          approximate=args.approximate, provenance=args.provenance)
                print(json.dumps(case.json()), file=dest, flush=True)
                log(f"{summary(case, case.status == 'verified')}, {case.status} in {case.stats['attempts']} attempts, "
                    f"{case.stats['steps']} steps, {case.stats['initial_bytes']} input bytes, "
                    f"{len(case.stats['repairs'])} memory repairs, {len(case.stats['argument_repairs'])} argument repairs")
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, struct.error) as error:
        parser.exit(1, f"sass-discover: {error}\n")


if __name__ == "__main__": main()
