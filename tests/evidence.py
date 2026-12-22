"""Per-class verification evidence, derived from the tests: GPU fixtures' data paths (`gpu`),
annotated `tests/ptx` probes compiled by ptxas (`ptxas`) and emulator cases checked against
`tests/refs` (`reference`), each with the forms it ran: the modifier combinations decoded from the
instruction words (FADD's `ftz=FTZ rnd=RZ sat=nosat ...`; src/sass/sleigh/modifiers.py), since
one class spans them all. The emulator cases stream shard by shard on every core
(tests/harness/sharded.py). Writes sass_smXX_evidence.json beside the coverage manifests, which
`sass-coverage` folds into processor/SASS/semantics/evidence.json and the report.

usage: python -m tests.evidence [SMxx ...] [--output DIR] [--sample PERCENT | --exhaustive]
"""
import argparse, json, os, re, subprocess, tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from sass.decode import cubin, ir, pydecode
from sass.paths import LANGUAGES, PTXAS, ROOT
from sass.sleigh.build import ARCHES
from sass.sleigh.gen import MODES, Gen, update
from sass.sleigh.modifiers import form, settings
from tests.cases import FAMILIES, gpu_fixtures, stream
from tests.harness import sampling, sharded
from tests.harness.dataflow import expected
from tests.harness.gpu import Template, hits, mnemonic
from tests.harness.hardware import passed

PROBES = ROOT / "tests/ptx"


def decoded(arch, code):
    """(offset, Decoded) for the decodable instruction words of `code`."""
    for o in range(0, len(code) - 15, 16):
        try: yield o, pydecode.decode(arch, code[o:o + 16])
        except Exception: pass


def reference(job):
    """(arch, {class: [cases, raw forms, positive forms]}) for one streamed shard of a language's emulator
    cases. Minimal selection retains every available modifier form and retained regression."""
    arch, out, words = job[0], {}, {}
    for case in stream(*job):
        word = case.request.get("word")
        if word is not None and word not in words:
            cls, selected = sampling.form(arch, word)   # decoded when sampling chose the case
            words[word] = cls, dict(selected)
        found = out.setdefault(words[word][0] if word in words else case.cls, [0, {}, {}]); found[0] += 1
        if word in words:
            settings = words[word][1]
            key = form(settings)
            found[1][key] = settings
            if 'error' not in case.expected and '__opaque' not in case.expected:
                found[2][key] = settings
    return arch, out


def references(architectures, sample=sampling.DEFAULT):
    """{arch: {class: [cases, raw forms, positive forms]}} over both fp lowerings, shard by shard."""
    out = defaultdict(dict)
    for arch, part in sharded.run(reference, tuple((a, fp) for a in architectures for fp in MODES), FAMILIES, sample):
        for cls, (n, forms, positive) in part.items():
            found = out[arch].setdefault(cls, [0, {}, {}]); found[0] += n; found[1] |= forms; found[2] |= positive
    return out


LOADS, STORES = ("LDG", "LDS", "LDL", "LDC", "ULDC", "LD"), ("STG", "STS", "STL", "ST")


def address(d):
    """A load's or store's address operands (the md names them Ra* or memoryDescriptor)."""
    return [n for n in d.klass.operand_types if n.startswith("Ra") or n == "memoryDescriptor"] if d.klass.mnemonic in LOADS + STORES else []


def backward(insts, branch=lambda o: False):
    """Offsets whose results reach an output store (STG), following each instruction's reads; a
    sliced load also needs every earlier store, through memory."""
    needed, memory, out = set(), False, set()
    for o, d, reads, writes in reversed(insts):
        if d.klass.mnemonic == "STG" or writes & needed or memory and d.klass.mnemonic in STORES or branch(o, d):
            out.add(o); needed = needed - writes | reads; memory |= d.klass.mnemonic in LOADS
    return out


def on_data_path(g, code):
    """Offsets of the instructions a fixture's output comparison checks, over md register reads and
    writes (tests/harness/dataflow.py:expected) in code order: those whose results reach the stored
    data other than through a load or store address (constants included), and those that see the
    test vectors (the forward slice of the input loads, LDG) and reach the output at all (an index
    into a table, a branch on a sliced predicate). A store of a sliced value carries it through
    memory to later loads."""
    insts = [(o, d, *expected(g, d, optimized=True)) for o, d in decoded(g.arch.name, code)]
    tainted, memory, forward = set(), False, set()
    for o, d, reads, writes in insts:
        if d.klass.mnemonic == "LDG" or reads & tainted or memory and d.klass.mnemonic in LOADS:
            forward.add(o); tainted |= writes; memory |= d.klass.mnemonic in STORES
        else: tainted -= writes
    branch = lambda o, d: o in forward and g.props.get(d.klass.name, {}).get("BRANCH_TYPE", "BRT_NONE") != "BRT_NONE"
    data = [(o, d, expected(g, d, optimized=True, ignore=address(d))[0], writes) for o, d, _, writes in insts]
    return backward(data, branch) | forward & backward(insts, branch)


def fixture_path(g, fixture, code):
    effects = {'BAR', 'BSSY', 'BSYNC', 'WARPSYNC', 'CCTL', 'ACQBULK', 'PREEXIT', 'USETMAXREG'}
    return on_data_path(g, code) | {
        offset for offset, d in decoded(g.arch.name, code)
        if fixture.scope != 'thread' and
        (d.klass.mnemonic == 'BMOV' and offset in fixture.visited or
         d.klass.mnemonic in effects and any(hits(mnemonic(d), target) for target in fixture.targets))}


@cache
def gpu(arch="SM89", sample=sampling.DEFAULT):
    """(class, settings, fixture name) for the target instructions on the data path of a GPU fixture
    that passed on the GPU exactly as it is now (tests/baseline/gpu_passes.json, written by `pytest -m gpu`), and
    the shared cases at `sample` whose every GPU scenario passes on its recorded observations
    (tests/baseline/gpu_observations)."""
    g, out = Gen(arch), []
    for f in (f for _, f in gpu_fixtures(arch=arch) if passed(f)):
        code = Template(f.image, f.kernel).code
        sliced = fixture_path(g, f, code)
        out += [(d.klass.name, settings(arch, d), f.name) for o, d in decoded(arch, code) if o in sliced]
    from tests.harness import device_evidence
    for family, word in device_evidence.verified_words(arch, sample):
        d = pydecode.decode(arch, bytes.fromhex(word))
        out.append((d.klass.name, settings(arch, d), 'cases/' + family))
    return out


def verdicts(arch, sample=sampling.DEFAULT):
    """{family: {verdict: GPU scenarios}} of the recorded observations; prints those that disagree with
    the current expectations, as a GPU run would report them."""
    from tests.harness import device_evidence
    for s in device_evidence.summaries(FAMILIES, sample, arch=arch).values():
        for id, _, problems in s['failures']: print(f"{arch}: hardware disagreement {id}: {'; '.join(problems)}", flush=True)
    return device_evidence.verdicts(arch, sample)


def ptxas(arch):
    """(class, settings, probe path) from the annotated probes targeting `arch`; fails on a broken expectation."""
    out, broken = [], []
    for probe in sorted(PROBES.rglob("*.ptx")):
        text, name = probe.read_text(), str(probe.relative_to(PROBES))
        want = [t for line in re.findall(r"^// sass: (.+)$", text, re.M) for t in line.split()]
        absent = [t for line in re.findall(r"^// sass-absent: (.+)$", text, re.M) for t in line.split()]
        target = re.search(r"^\.target (sm_(\d+)\w*)", text, re.M)
        if not want and not absent or f"SM{target[2]}" != arch: continue
        target = target[1]
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "probe.cubin"
            subprocess.run([PTXAS, f"-arch={target}", "-O3", str(probe), "-o", str(image)], check=True, capture_output=True)
            data = image.read_bytes()
        found = [(mnemonic(d), d) for _, d in decoded(arch, b"".join(cubin.text_words(data)))]
        broken += [f"{name}: ptxas emitted no {t}" for t in want if not any(hits(op, t) for op, _ in found)]
        broken += [f"{name}: ptxas emitted {t}" for t in absent if any(hits(op, t) for op, _ in found)]
        out += [(d.klass.name, settings(arch, d), name) for op, d in found if any(hits(op, t) for t in want)]
    if broken: raise SystemExit("\n".join(broken))
    return out


def evidence(sources, references):
    """{class: {"gpu": [fixtures], "ptxas": [probes], "reference": case count, "modifiers": [names],
    "forms": {kind: [[label per modifier]]}}}, keys present only when non-empty, from the gpu and
    ptxas rows and the merged reference shards: the forms are the modifier combinations each kind
    of evidence ran, the empty one for a class without modifiers."""
    out, forms = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    for kind, rows in sources.items():
        for cls, found, label in rows:
            out[cls].setdefault(kind, set()).add(label)
            forms[cls][kind][form(found)] = found
    for cls, (n, found, positive) in references.items():
        out[cls]["reference"] = n
        if found: forms[cls]["reference"] = found
    for cls, by_kind in forms.items():
        names = sorted({m for found in by_kind.values() for s in found.values() for m in s})
        out[cls] |= dict(modifiers=names, forms={k: [[s.get(m) for m in names] for _, s in sorted(f.items())] for k, f in by_kind.items()})
        if cls in references:
            out[cls]['verification_forms'] = dict(reference=[
                [s.get(m) for m in names] for _, s in sorted(references[cls][2].items())])
    return {cls: {k: sorted(v) if isinstance(v, set) else v for k, v in sorted(e.items())} for cls, e in sorted(out.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("architectures", nargs="*", default=ARCHES, metavar="SMxx")
    p.add_argument("--output", type=Path, default=LANGUAGES)
    sampling.add_arguments(p)
    a = p.parse_args()
    sample = sampling.resolve(a.sample, a.exhaustive)
    a.output.mkdir(parents=True, exist_ok=True)
    found = references(a.architectures, sample)
    for arch, classes in found.items():
        print(f"{arch}: sample {sample}%, {sum(n for n, _, _ in classes.values()):,} reference cases, "
              f"{sum(len(forms) for _, forms, _ in classes.values()):,} recorded modifier forms", flush=True)
    with ProcessPoolExecutor(min(len(a.architectures), os.cpu_count() or 1)) as pool:
        probes = list(pool.map(ptxas, a.architectures))
    for arch, rows in zip(a.architectures, probes):
        sources = {"gpu": gpu(arch, sample) if arch in ("SM89", "SM90") else [], "ptxas": rows}
        update(a.output / f"sass_{arch.lower()}_evidence.json", json.dumps(evidence(sources, found[arch]), indent=1, sort_keys=True) + "\n")
        if arch in ("SM89", "SM90"): update(a.output / f"sass_{arch.lower()}_gpu_verdicts.json", json.dumps(verdicts(arch, sample), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
