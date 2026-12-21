# Decoding SASS from the machine descriptions

## Code and tools
- `src/sass/md/parse.py` parses md classes/enums/tables; `src/sass/decode/ir.py` builds per-class decode IR; `src/sass/decode/pydecode.py` is the reference decoder (`uv run sass-decode [--arch SMxx] [--float-hex] INPUT...`; `--arch` is optional for cubins).
- `uv run sass-compare-pydecode ARCH [real|synthetic|mutated] [N] [--show K] [--cls REGEX]` (`src/sass/check/pydecode_disasm.py`) diffs pydecode against nvdisasm through the oracle (`src/sass/oracle.py`, sqlite cache in `.cache/`; `src/sass/paths.py` locates the CUDA 13.4 nvdisasm). Real corpus (`src/sass/corpus.py`) = `.text.*` of cubins extracted by cuobjdump from `/usr/local/cuda/lib64` libs; synthetic words come from `src/sass/synth.py`.
- Tests: `uv run pytest -k pydecode` ratchets per-class pass/fail against `tests/baseline/SMxx.json` (`--update-baseline` to accept, `--full` for the whole real corpus). See `tests/README.md` for the other tests.

## The nvdisasm oracle
- `nvdisasm -b SMxx raw.bin` decodes raw 128-bit words (~70k/s). One illegal word fails the batch (rc=1, empty stdout), but stderr lists every bad address; drop them and rerun. Branch targets are absolute, so results depend on the word's address in the batch (recorded). Ambiguous encodings can abort with `nvdisasm fatal : More than one pattern matched ... at address` (also parsed).
- Some decodable words print blank (JSON shows `opcode:""`): GATHER/SCATTER/`__HIR*`/PAUSE/E6M9 and others. The cause is open (`docs/open.md`); they are treated as status `blank`.

## Matching
- Opcode (`BITS_13_91_91_11_0`, ranges concatenated MSB first) + literal `=N` fields; `=*N` and unlisted bits are ignored. `=*X` operands (and the arguments of starred tables `=*T(a,b)`, which still decode) must hold a valid enum value or the class does not match (this separates classes sharing an opcode, e.g. NonZeroRegister vs ZeroRegister); plain `=X` operands out of their enum print `???N`. Tables decode by inverse lookup (first row wins; no row = illegal). Multi-field `ConstBankAddress2` stores offset/4; `IDENTICAL(a,b)` puts one field in both.
- ALTERNATE classes are assembler syntax and never printed, except pseudo classes whose `FORMAT_ALIAS` table (`GetPseudoOp*` in TABLES, `-` wildcard, first match) is non-zero and whose `$(...)$` scheduling operands are valid enum values (IMAD.MOV/SHL/IADD). md bug: GetPseudoOpRIR lists 32768 twice and lacks 65536, so 0x10000 is never SHL.
- md ambiguity: two non-ALTERNATE classes matching one word make nvdisasm abort (`More than one pattern matched`, e.g. SM75 ald_PHYS_ vs ald__PATCH_*); pydecode treats the word as illegal too.

## Printing
- For a value with several enum names the last *definition* wins (PT over P7, "64" over "_64", explicit `SR138=138` over the earlier `SR_CgaLinearMemorySlot`).
- Defaults are compared by value and omitted (`UImm(n/d*)` and `/PRINT` always print); a default operand that carries a modifier still prints (`[RZ.X8+UR4]`); `e_desc` (bit 101) off hides `desc[URx]`.
- Floats: `%.20e` if |x|>=1e9 else `%.20g`; `+INF`/`-QNAN`/`+SNAN`/`-0.0` with a trailing space (`+QNAN .H1`).
- Flags `-|..|` wrap an operand plus directly following modifiers, but not those after a `{/REUSE}` group; a `c[..][..]` bank followed by a modifier prints as `c[b] [o].MOD`; adjacent operands without a literal are space-separated (`RET.REL R2 -0x1240`).
- FORMAT-only operands: SM100/101/103/120 `txq_urc_` prints `tid8` as an integer even though ENCODING has no source for it. The decoder renders an absent integer as zero; assembly accepts only that zero and rejects nonzero values rather than silently dropping a requested operand.

The assembler and cubin writer are in [assembling.md](assembling.md).

## Cubin relocations

The reader uses the last nonempty SHT_SYMTAB or SHT_DYNSYM for all REL and RELA
symbol indices, matching nvdisasm. A relocation section's sh_info selects the target.
CUDA 12.0 nvcc -G can set the relocation's sh_link to .debug_line. Only the symbol
table's sh_link is needed to find symbol names. An unreadable relocation group for
nonallocated, nonexecutable debug data is skipped. Other malformed groups raise
ValueError with the relocation section and, when known, its target.
