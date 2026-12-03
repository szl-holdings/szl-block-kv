# szl-block-kv adversarial bench (C-2)

Adversarial correctness bench for the szl-block-kv pinned CPU reference.
This is a BENCH, not the gate: it never reads or writes the C-1 golden set,
and it is not a promotion authority. The C-1 differential-equivalence gate
(`scripts/run_diffeq_gate.py` + `tests/golden/diffeq/v1/`) remains the only
promotion authority (STATE-MAP invariant: any future kernel must prove
bit-exact equivalence vs the pinned CPU reference).

Design source: Kimi Pro adjudication rounds r7/r7b (2026-12-02); receipts in
the estate lane.

## Binding non-claims

- No performance claims of any kind. Wall-clock timings are recorded as
  observational diagnostics only; they are never compared or aggregated.
- No parity claims against any other implementation.
- No merge recommendation; nothing here merges or unblocks PR #63.
- No hardware coverage claims: CPU-only, pinned torch, pinned pytest.
- No silent skips; every skip in tests is disclosed with a printed reason.
- No real candidate kernel exists yet: without candidate flags the bench is
  reference-vs-reference plus mutation detection (c13 proves the compare
  path is real).

## Catalog

13 categories (seeds 4201-4213) expand to 49 concrete probes:

| category | seed | probes | pinned expectations |
|---|---|---|---|
| c01-batch-sizes | 4201 | 6 | B in {1,2,3,8,16,17} PASS |
| c02-ragged-batch-sequence | 4202 | 1 | unequal contexts PASS |
| c03-dtype-layout-matrix | 4203 | 6 | f32/f64/f16/bf16 PASS; int32 cache and k-dtype mismatch fail closed |
| c04-noncontig-offset-strided-views | 4204 | 2 | strided views accepted |
| c05-page-boundary-partial-pages | 4205 | 6 | ctx 3..9 vs page 4 |
| c06-sequence-zero-one-just-over-page | 4206 | 3 | zero-query, ctx0, just-over-page |
| c07-block-size-extremes-and-invalid | 4207 | 6 | bs 1/2/3/64 valid; 0 and -4 fail closed |
| c08-power-of-two-boundaries | 4208 | 9 | ctx 15..65 vs page 8 |
| c09-alignment-and-pointer-offsets | 4209 | 2 | storage-offset views accepted |
| c10-nan-inf-subnormal-extremes | 4210 | 4 | NaN/Inf under allows_nan; subnormals bit-exact |
| c11-determinism-repeat-and-stream | 4211 | 1 | fresh cache per call; runner double-runs bitwise |
| c12-capacity-and-oom-fail-closed | 4212 | 1 | capacity overflow raises in materialize |
| c13-reference-oracle-mutation | 4213 | 2 | output mutations MUST be detected |

## Expectations are measured, not invented

Every expectation was pinned by a calibration run against the pinned CPU
reference (2026-12-02) or by reading the package source. Measured facts
banked: zero-length queries are accepted end-to-end; noncontiguous and
storage-offset views of q/k/v are accepted; non-power-of-two block_size is
valid; an int32 cache succeeds at reshape_and_cache but fails closed at
paged_attn; block_size=0 fails at reshape_and_cache with 'cache.block_size must be positive';
negative block_size fails at cache construction.

## Usage

```bash
python benchmarks/adversarial/run.py --out bench-report.json
python benchmarks/adversarial/run.py --out bench-report.json --report bench-report.md
python benchmarks/adversarial/run.py --out bench-report.json \
    --candidate-module my_candidate.py --candidate-factory build_adapter \
    --candidate-id my-kernel-v0 --candidate-digest <sha256>
```

Exit code 0 iff every probe meets its pinned expectation; the strict-JSON
report is written even on failure. A candidate module must expose a factory
returning an adapter with the reference_adapter contract:
`adapter(case) -> {"out": tensor}` with identical dtype and shape.

## Disclosed adaptations (vs the r7b design text)

- Location: `benchmarks/adversarial/` (repo convention is "benchmarks"),
  not `bench/` as written in the design receipt.
- Kimi's 13 "cases" are categories that expand to 49 concrete probes;
  per-probe granularity keeps the report honest and debuggable.
- `_diffeq_vectors.materialize` cannot express an empty slot mapping
  (min() of an empty tensor raises), so the zero-query probe calls the public
  API directly.
- c13 mutates candidate OUTPUTS (flip / dtype-cast), not the package source:
  it proves the harness detects tampering without mutating the oracle in
  place. Mutating installed package source mid-run would not be reproducible.
- Candidate injection applies to materializable probes only; direct-API
  probes stay reference-vs-reference in candidate mode.
- Allocation-failure (OOM) paths are not probed by forced allocation: the
  package has no silent catch, so allocation failures fail closed by
  exception construction; this is disclosed rather than simulated.
