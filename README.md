# szl-block-kv
<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

Canonical GitHub source for `SZLHOLDINGS/szl-block-kv`.

**Original SZL construction in the paged-KV category.** Inspired by Kwon et al. PagedAttention SOSP 2023 https://arxiv.org/abs/2309.06180. **NOT a rehost of vLLM or kernels-community/paged-attention.** **Distinct from a11oy MODELED H2O eviction.**

Doctrine v11. **Λ = Conjecture 1 OPEN** (advisory; uniqueness unproven).

<!-- SZL-KERNEL-STATUS:import-LIVE:START -->
## Scope and data boundary

Clinical scope and accepted data types are UNKNOWN. The excerpt does not state that the repository is non-clinical or define a patient-data, PHI, clinical-record, or synthetic-only boundary.

## Status

> **STATUS: import-LIVE** on CPU (`torch_gather` / Kernel Hub `get_kernel`). Triton page kernel is **UNAVAILABLE**.

| Thing | Label | Method / N / date / what-NOT |
|---|---|---|
| CPU import / `selfcheck` | **import-LIVE** | Local source-tree import + `selfcheck` ok on 2026-11-04 (HQ; torch 2.14.1; CUDA false). `path=torch_gather`, `chain_ok=true`, `max_abs_vs_contiguous=2.38e-07`. Historical Hub load (2026-08-28, kernels `0.16.1`, HEAD [`d3ede3e`](https://huggingface.co/kernels/SZLHOLDINGS/szl-block-kv/commit/d3ede3e471b51080492b1c69306283507dcf507e)) also import-LIVE; no immutable-pin rerun claimed here. What-NOT: no tokens/s; no joules. |
| Triton page kernel | **UNAVAILABLE** | Not claimed LIVE. GPU / Triton page kernel is UNAVAILABLE. |

<!-- SZL-KERNEL-STATUS:import-LIVE:END -->

v0 is a **labeled torch gather** over a block table. GPU paged Triton is **UNAVAILABLE**. **No speedup claim.**

## Where to get the kernel

Use the [Kernel Hub release](https://huggingface.co/kernels/SZLHOLDINGS/szl-block-kv)
or the reviewed source in [torch-ext/szl_block_kv](torch-ext/szl_block_kv).
Follow the [revision and verification instructions](hf/README.md) before loading remote code.

The yanked PyPI wheel for `szl-block-kv==0.1.0` reserved the name. Its initializer
defines a version but contains no cache implementation. A matching version string
alone cannot identify a usable kernel. The root `pyproject.toml` is marked
`Private :: Do Not Upload` under the
[organization package policy](https://github.com/szl-holdings/szl-org-health/blob/main/governance/pypi/pypi-packages.v1.json).

## Invariant-keyed blocks

A paged-KV block addressed by its token content alone is reusable by any request
that presents the same tokens. That is arithmetically sound and governance-unsound:
a block computed while a permissive invariant bundle was in force can be served to
a request running under a stricter one, and nothing in the cache layer can see the
difference.

Token IDs must be integral values (excluding booleans). Floats, including `1.0`,
and numeric strings are rejected before lookup/admission changes table state or
emits receipts; they are never truncated or coerced into another token's key.
Valid integer sequences, including integer Tensor token sequences, retain their
existing keys and cross-regime behavior. Boolean and floating Tensor IDs are
rejected too.

Table capacities and explicit physical block addresses use the same exact
integer contract. Invalid addresses raise before changing bindings or receipts,
including when the token run is already cached. Admission also checks physical
bounds; `bundle_of` returns `None` for an unknown valid integer address.

`InvariantKeyedBlockTable` makes the governance regime part of the address:

```
block_key = SHA3-256( "szl.block-kv.invariant-key" || canonical(token_ids) || bundle_id )
```

Same tokens under a different bundle produce a different key, so the lookup misses
and the block is recomputed under the regime that asked for it. There is no code
path that returns a block keyed to another bundle.

The Kernel Hub repo is written only by this repository's `hf-kernel-publish`
workflow ([publication notes](hf/README.md)): it publishes `torch-ext/szl_block_kv`
to the `main` and `v1` branches and verifies the served bytes through `get_kernel`.
The card loads the stable channel with `version=1`; a reachable Hub repo alone does
not establish that a given build matches a given source commit.

Set `SZL_BLOCK_KV_HF_REVISION` to the immutable **first-class Kernel Hub** commit
from a verified publication of [`kernels/SZLHOLDINGS/szl-block-kv`](https://huggingface.co/kernels/SZLHOLDINGS/szl-block-kv). Use the `kernels`
client version qualified with that publication (for example the `v1` branch head,
whose `SZL_KERNEL_SOURCE.json` names its GitHub source commit). The GitHub source commit,
model-type mirror commit, and Kernel Hub commit are separate identities.
An observed head, a branch name, or a successful import does not qualify a release.

`trust_remote_code=True` permits execution of the selected repository's Python.
Review that exact revision, its provenance and publication evidence before enabling it.
The format check below only rejects missing or mutable revision inputs; it does not
verify hashes, publisher authorization or compatibility. If that evidence is unavailable,
stop the Hub load and use separately reviewed local source for development.

```python
from szl_block_kv import InvariantBundle, InvariantKeyedBlockTable, ReceiptChain

permissive = InvariantBundle(doctrine="v11", policy_class="default-permissive",
                            receipts_required=True, verifier_budget=0)
strict = permissive.derive(policy_class="default-strict", verifier_budget=3)

chain = ReceiptChain()
table = InvariantKeyedBlockTable(num_blocks=1024, chain=chain)
run = [15496, 11, 995, 13]

table.lookup(run, permissive)      # (None, "miss_cold")
physical = table.admit(run, permissive)
table.lookup(run, permissive)      # (physical, "hit")
table.lookup(run, strict)          # (None, "miss_cross_regime")  <- containment
chain.verify()                     # (True, 4, -1)
```

A cross-regime miss is reported distinctly from a cold miss, because the two mean
different things operationally: a cold miss is capacity or novelty, a cross-regime
miss is governance doing its job. `table.audit()` asserts structurally that no
physical block serves two regimes, and every lookup, admission, rejection, and
eviction is appended to the same SHA3-256 receipt chain as `paged_attn`.

Self-check: `from szl_block_kv import selfcheck_invariant; selfcheck_invariant()`

| Thing | Label | Method / what-NOT |
|---|---|---|
| Cross-regime containment | **MEASURED** | 14 tests in `tests/test_invariant.py`, verified 2026-08-30. Covers canonical bundle ids, domain separation against boundary confusion, hit vs cold-miss vs cross-regime-miss, refusal to rebind a physical block across regimes, no-block-serves-two-regimes under 4 regimes x 3 runs, auditability across FIFO eviction, and receipt-chain depth. What-NOT: not a proof about attention arithmetic; no tokens/s; no joules. |
| Reuse fidelity under one regime | **MEASURED** | `test_reuse_under_the_same_regime_is_numerically_exact`: a served hit is `torch.equal` to recompute, and both match contiguous-KV SDPA within atol/rtol 1e-5 on float32. What-NOT: no speedup claim. |
| Eviction quality | **UNAVAILABLE** | v0 eviction is FIFO. No eviction-quality or hit-rate claim is made. |
| Cost of keying | **UNAVAILABLE** | The hit-rate cost of narrowing the keyspace by bundle is not measured here. Measure it on your own traffic before promotion. |

### Synthetic CPU cache-contract exercise

From a reviewed Git checkout with Python, PyTorch and pytest already installed:

```sh
python scripts/bench_cache_contract.py --requests 10000 --unique-runs 128 --capacities 32 128 --seeds 0 1 2 3 4
python -m pytest tests/test_cache_contract_bench.py -q
```

The script prints JSON with the exact local Git revision and dirty-source flag.
It drives the real `InvariantKeyedBlockTable` through seeded lookup/admission and
SHA3 receipt-chain verification. A deliberately unsafe **token-only toy FIFO**
counts stale cross-regime hits on the same trace; it is not vLLM or a deployed
cache and is not a like-for-like speed baseline. A separate CPU probe maps
shuffled physical pages under two synthetic regimes and compares **explicitly
noncausal** float32 paged gather with contiguous PyTorch SDPA at `1e-5`.
The changed KV values are a counterexample, not a claim that every real policy
change alters attention values.

The emitted elapsed time covers Python table lookup/admission/receipt emission
only. It does not time KV computation, real traffic, GPU kernels, model serving,
tokens/s, joules, or the cost of keying in production. Synthetic hit rates are
not promotion evidence. No novelty or speedup is claimed.

**No speedup claim. Λ = Conjecture 1 OPEN.**

## Load

```python
import os
import re

hf_revision = os.environ.get("SZL_BLOCK_KV_HF_REVISION", "")
if re.fullmatch(r"[0-9a-f]{40}", hf_revision) is None:
    raise ValueError("A verified immutable Kernel Hub revision is required")

from kernels import get_kernel

kv = get_kernel("SZLHOLDINGS/szl-block-kv", revision=hf_revision, trust_remote_code=True)
print(kv.selfcheck())
```

## Source-only development

Review [`torch-ext/szl_block_kv/`](https://github.com/szl-holdings/szl-block-kv/tree/dd91c1ca2431b7d1ef65dbbb261b8b402605f111/torch-ext/szl_block_kv)
at that immutable GitHub source revision, separately from any Hub release.
With the source's dependencies already available, run from the reviewed checkout root:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("torch-ext").resolve()))
import szl_block_kv as local_kernel
```

This selects local Python source rather than calling the Hub loader. Importing local
source also executes Python. This documentation check does not run that import,
install dependencies, qualify a runtime or establish a Hub publication.

Local API example:

```python
from szl_block_kv import PagedCache, paged_attn, reshape_and_cache, selfcheck
print(selfcheck())
```

Correctness (documented): **noncausal** paged gather matches contiguous KV
SDPA within atol/rtol `1e-5` on float32. Call
`paged_attn(..., causal=False)` explicitly. The existing `causal=True` default
and explicit causal requests now raise `NotImplementedError` rather than
silently return noncausal attention. This is a deliberate fail-closed API
break, not a causal implementation. Skip CUDA Triton — that kernel is not in v0.

## FlexAttention-style BlockMask and score_mod (absorb lane)

> **STATUS: flex import-LIVE** on CPU torch via `selfcheck_flex` (materialized matmul path `flex_torch_matmul`). Compiled/fused flex kernel **UNAVAILABLE**. **No speedup claim.**

Leader: [PyTorch FlexAttention](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html) — block-granular key sparsity (`BlockMask`), an elementwise predicate (`mask_mod`) and an attention-score modification callback (`score_mod`). Absorbed as an **original SZL silhouette** on top of the paged gather: the leader's API shape only. NOT a port of the compiled torch kernel, no torch source copied.

```python
from szl_block_kv import BlockMask, causal_block_mask, causal_mask_mod, flex_paged_attn

mask = causal_block_mask(kv_len=16, q_len=16, BLOCK_SIZE=4)
y = flex_paged_attn(q, cache, block_tables, context_lens,
                    block_mask=mask, mask_mod=causal_mask_mod)
```

Fail-closed contract (every refusal raises; nothing is coerced):

- `BlockMask` rows carry ascending active indices and a `-1` sentinel; entries at or beyond `kv_num_blocks` must be the sentinel, active entries must be non-negative and unique per row.
- A mask that keeps key blocks beyond a row's context length is refused.
- Query-side sparsity is **UNAVAILABLE** in v0: a mask that does not cover every query block raises `NotImplementedError`.
- Head-dependent `mask_mod` is **UNAVAILABLE** in v0 (head-independent predicates only).
- A fully masked query row raises `ValueError` — never a silent zero or NaN row.
- `score_mod` output must match the scores' shape, dtype and device.
- `BlockMask.from_dense_mask` encodes only row-uniform key-block structure; a row-varying dense mask is refused rather than widened to a union superset (pass it as `mask_mod` instead).
- A `BlockMask` alone is **noncausal** over its kept blocks, exactly like `paged_attn(causal=False)`; causality is expressed by `mask_mod` (e.g. `causal_mask_mod`). The mask's `BLOCK_SIZE` is the attention block size and is independent of the cache page size.

Differential correctness gate (measured, CPU torch, atol/rtol `1e-5` on float32): full mask matches `paged_attn` SDPA; block-sparse, `score_mod`, causal (`causal_block_mask` + `causal_mask_mod`) and combined configurations each match an independently formulated dense reference; `causal_block_mask` + `causal_mask_mod` matches SDPA `is_causal=True`. `selfcheck_flex()` re-measures the combined configuration on every call.

Receipts: `flex_paged_attn` emits `op=flex_paged_attn`, `path=flex_torch_matmul`, counter and shape fields, `mask`/`mask_mod`/`score_mod` labels and `lambda=Conjecture 1` on the same SHA3-256 chain. No raw tensors in receipts.

What-NOT: no fused kernel, no compiled kernel, no tokens/s, no joules, no query-side sparsity, no head-dependent `mask_mod`, no speedup claim. Λ = Conjecture 1 OPEN.

Apache-2.0. Copyright 2026 SZL Holdings.

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org.

## FA4/TK-style portability reference (absorb lane)

Leader row: FlashAttention-4 (arXiv 2603.05451 - portability across GPU generations via explicit, MEASURED capability declarations rather than hand-tuned assumptions) + ThunderKittens 2.0 tile DSL + DeepGEMM baseline. Absorb 5, additive-only: `torch-ext/szl_block_kv/_portability.py` + `tests/test_portability.py`, no existing behavior touched.

- `probe_backend()` returns the MEASURED backend profile (`szl.block-kv.portability/v1`): torch version, CUDA availability, device name, live flex-symbol presence, compiled-kernel availability. Every flag is a real probe on this machine; absent capability reports honestly UNAVAILABLE.
- `sign_benchmark_receipt(...)` signs a benchmark receipt (`szl.block-kv.benchmark-receipt/v1`) on the same SHA3-256 chain scheme as `ReceiptChain` (genesis prev, gapless seq, whole-record digest). The receipt binds the live-measured profile + workload + a CORRECTNESS verdict vs the caller's independently formulated dense reference; PASS above tolerance `CORRECTNESS_TOL` (1e-5) is refused (no manufactured green), FAIL is always allowed (honest failure records).
- Timing is optional, labeled REPORTED, and structurally unable to influence any verdict: never speed-as-correctness (the row contract).
- `verify_receipts(...)` verifies anywhere: a receipt signed on one backend verifies on every other backend (portability). `strict_load_receipts` refuses duplicate JSON keys and NaN/Infinity on read.
- Capability flags describe PORTABILITY only: what the backend can run, never a correctness input.

What-NOT: no kernel launches, no benchmarking of its own, no speedup claim, no fused/compiled kernel (the probe reports it honestly per machine), no cross-GPU performance table. Lambda = Conjecture 1 OPEN.

## What this is NOT

- It is not a rehost of vLLM or kernels-community/paged-attention, and it is distinct from a11oy MODELED H2O eviction.
- It does not provide an available GPU/Triton page kernel; v0 is a labeled torch gather over a block table.
- It makes no speedup, tokens/s, or joules claim.
- It does not establish uniqueness: Λ = Conjecture 1 is OPEN and advisory.
- It does not treat a reachable Kernel Hub repository as proof that a build matches a source commit, and it claims no immutable-pin rerun of the historical Hub load.

## License

Apache-2.0 — see [LICENSE](LICENSE).
