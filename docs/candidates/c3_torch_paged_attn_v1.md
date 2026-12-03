# C-3 candidate: torch_paged_attn_v1 (c3-torch-paged-attn-v1)

Pure-torch, CPU-only candidate implementation of the v0 noncausal
paged-attention path, judged by the C-1 differential-equivalence gate in
candidate mode. This is the estate's FIRST REAL CANDIDATE through the gate
(the C-1 lane shipped the gate; the C-2 lane shipped the adversarial bench
and candidate-mode documentation; this lane runs a real candidate through
both).

## Identity

- Candidate id: `c3-torch-paged-attn-v1`
- Module: `candidates/torch_paged_attn_v1.py`
- Factory (for `--candidate-factory`): `build_candidate_adapter`
- Adapter contract: `adapter(case) -> {"out": tensor}` - exactly one output
  key, matching the reference dtype and shape. Extra or renamed keys fail
  closed (the e1c913b rule).
- Candidate digest: MEASURED, never hard-coded. Compute it with
  `python -c "import importlib.util as iu; s=iu.spec_from_file_location('c','candidates/torch_paged_attn_v1.py'); m=iu.module_from_spec(s); s.loader.exec_module(m); print(m.candidate_source_digest())"`
  and pass the value via `--candidate-digest` (receipt provenance).

## What it reimplements (and what it does not)

Scope is `paged_attn` ONLY (r8 ruling):

- Cache construction and slot mapping reuse the pinned reference setup
  (`PagedCache` + `reshape_and_cache`) unchanged.
  `reshape_and_cache` is NOT candidate coverage.
- The attention reduction is the SAME `F.scaled_dot_product_attention`
  primitive the reference calls, with byte-identical inputs: same q, same
  contiguous gathered K/V `[B, H, Tmax, D]`, same bool mask construction,
  same arguments (`dropout_p=0.0, is_causal=False, scale=None`).
- The restructure is the gather and validation walk: an explicit
  per-request, per-block loop replaces the reference's vectorized
  active-page pre-pass. It is arithmetic-neutral (exact copies only; no
  float math happens in the gather), which is what makes bit-exactness a
  construction rather than a hope.

Why the attention core is NOT re-formulated: substituting einsum,
batched-GEMM, fused alternatives or wider accumulation would change the
reduction order and void bit-exactness at the gate's zero tolerance. The
r8 design forbids exactly those substitutions; the same-primitive call is
the only construction that satisfies the gate honestly. A structurally
reduced candidate of this kind is functionally close to the reference - its
value is as a bit-exact correctness oracle and a real end-to-end exercise
of candidate mode, NOT as an improvement of any kind.

## Supported domain

Exactly the exercised domain, nothing more: CPU, dtypes float32 / float64 /
float16 / bfloat16 (the gate's dtype policy), shapes and layouts covered by
the 15 review-pinned golden cases (`tests/golden/diffeq/v1`), noncausal
attention only. `causal=True` (and the default) fail closed with the same
documented exception category as the public contract.

## Invocation (gate candidate mode)

```bash
python scripts/run_diffeq_gate.py \
    --golden tests/golden/diffeq/v1 \
    --candidate-module candidates/torch_paged_attn_v1.py \
    --candidate-factory build_candidate_adapter \
    --candidate-id c3-torch-paged-attn-v1 \
    --candidate-digest <measured-sha256> \
    --receipt c3-candidate-receipt.json
```

The golden set is fully hash-verified before any candidate code runs; the
gating target is the LIVE pinned CPU reference recomputed on the same
machine (r6 doctrine); the comparison is bit-exact per dtype
(atol=rtol=0). Exit code 0 iff PASS.

## Limitations and no-claims (binding)

1. No Triton kernel, no GPU kernel, no kernel promotion, no production
   readiness - this is a CPU torch candidate, nothing more.
2. No performance, latency, throughput, memory or scaling claim of any
   kind; no benchmark numbers from this lane are improvements.
3. No equivalence claim outside the exercised CPU dtypes, shapes, layouts
   and causal=False domain.
4. No claim that reshape_and_cache or the whole public adapter has a
   candidate implementation.
5. No claim that golden vectors were regenerated, that the reference
   changed, or that the gate proves mathematical equivalence beyond its
   measured cases.
6. No claim that this PR was merged, reviewed, approved or owner-signed
   when it was not.
7. No weakening of the STATE-MAP invariant: any future kernel still
   requires bit-exact differential equivalence before promotion.

## Stacked-lane and propose-only policy

This lane is stacked on the C-2 branch (`c-2-adversarial-docs`): it MUST
NOT merge before PR #64 merges, and merging anything requires a named
owner directive (a generic "handle it" is not one). The candidate exists
to keep the gate exercised with a real implementation; promotion of any
kernel remains governed by the C-1 gate alone.
