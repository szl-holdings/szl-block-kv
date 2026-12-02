# Candidate mode (C-1 differential-equivalence gate)

## 1. What candidate mode is

The C-1 gate (`scripts/run_diffeq_gate.py`) proves bit-exact equivalence
between an injected candidate implementation and the pinned CPU reference
(`szl_block_kv._diffeq_vectors.reference_adapter`, reference digest
`b7804eaf77f0c076ec6407adce365f1362c3ccd5`) over the committed golden set
(`tests/golden/diffeq/v1/`, 15 cases). Candidate mode is how ANY future
kernel (Triton or otherwise) is judged. This is the STATE-MAP invariant:
promotion requires the gate verdict PASS, nothing else.

## 2. Command line

```bash
# self-reference: the pinned reference vs its own golden set (CI runs this)
python scripts/run_diffeq_gate.py --self-reference \
    --golden tests/golden/diffeq/v1 --receipt receipt.json

# candidate mode: an injected implementation vs the live pinned reference
python scripts/run_diffeq_gate.py \
    --golden tests/golden/diffeq/v1 \
    --candidate-module my_kernel.py --candidate-factory build_adapter \
    --candidate-id my-kernel-v0 --candidate-digest <sha256> \
    --receipt receipt.json
```

The candidate module must expose a factory returning an adapter with the
`reference_adapter` contract: `adapter(case) -> {"out": tensor}`, same
dtype and shape as the reference. No cross-dtype casting is ever applied to
make a candidate pass.

## 3. Fail-closed ordering and the gating target (r6 doctrine)

In candidate mode the golden set is fully verified (hashes + reference
digest) BEFORE any candidate code is imported or executed. The GATING
comparison target is the pinned CPU reference recomputed LIVE on the same
machine (cross-CPU float-reduction bit drift is real under the same torch
pin); the stored expected bytes are provenance-only (a non-gating
`live_vs_stored` comparison). Every run records fail-closed environment
stamps. A corrupted or tampered golden set is ERROR, never FAIL-that-passes.

## 4. Environment requirements

Python 3.12, pytest==8.4.2, torch==2.15.0 (both pinned: bit-exact
self-differential depends on stable CPU kernels; an unpinned upgrade could
mask drift or fake a red gate), CPU-only. Canonical byte extraction is
numpy-free (`bytes(uint8 view tolist())`) because torch CI images may ship
without the numpy bridge.

## 5. Reading results

Receipts use schema `szl.diffeq.receipt.v1`. Statuses: PASS (bit-exact),
FAIL (a real difference: never relabeled), ERROR (contract violation, golden
tampering, environment failure: fail-closed). Exit code 0 iff PASS; every
failure path emits a receipt when `--receipt` is given; no failure escapes
as an uncaught traceback.

## 6. Candidate contract

- `factory()` returns `adapter(case)`; any ImportError, RuntimeError, or
  syntax error in candidate code is ERROR (fail-closed).
- Outputs must match the reference dtype and shape exactly; floats compare
  per-dtype with atol=rtol=0.0 (bit-exact); NaN counts only where the case
  sets `allows_nan`; infinities must match including sign; integers and
  booleans compare exactly with a true mismatch count.

## 7. Adversarial bench (C-2)

`benchmarks/adversarial/` provides a 13-category adversarial bench
(49 probes) for the reference contract itself: batch/page/dtype/layout
boundaries, nonfinite extremes, fail-closed negative cases, and
mutation-detection probes. It is a bench, not the gate: it never reads or
writes the golden set and carries binding non-claims (no performance claims
of any kind; timings are observational diagnostics only). See
`benchmarks/adversarial/README.md`.

## 8. Non-claims and propose-only policy

The gate and the bench make no performance, parity, hardware-coverage, or
merge recommendation. PRs in this lane are propose-only: merging requires a
named owner directive (a generic "handle it" is not a named merge
directive); the gate stays the only promotion authority for any future
kernel.
