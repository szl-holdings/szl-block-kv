
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-3 candidate: pure-torch CPU paged_attn (c3-torch-paged-attn-v1).

An explicitly restructured, bit-exact-by-construction implementation of the
v0 noncausal paged-attention path, judged by the C-1 differential-equivalence
gate in candidate mode (see docs/candidate-mode.md and
docs/candidates/c3_torch_paged_attn_v1.md).

Scope: paged_attn ONLY. Cache construction and slot mapping reuse the pinned
reference setup (PagedCache + reshape_and_cache) unchanged; reshape_and_cache
is NOT candidate coverage (r8 ruling). The attention core deliberately uses
the SAME torch primitive as the reference: F.scaled_dot_product_attention
with byte-identical inputs (same q, same contiguous gathered K/V, same bool
mask construction, same arguments). Substituting a different formulation
(einsum, batched-GEMM, fused alternatives, wider accumulation) would change
the reduction order and void bit-exactness; this candidate refuses that. The
restructure is the explicit per-request block gather and validation walk -
arithmetic-neutral (copies only, no float math in the gather).

Bit-exactness argument (construction, verified by the gate at atol=rtol=0):
identical cache setup -> byte-identical contiguous K/V gather -> identical
mask tensor -> the same SDPA invocation in the same process and pinned
environment -> bit-identical output. If any case ever fails that argument,
the honest answer is STOP and report, never a tolerance change.

No-claims (binding): no Triton kernel, no GPU kernel, no kernel promotion,
no production readiness, no performance/latency/throughput/memory claim, no
equivalence claim outside the exercised CPU dtypes, shapes, layouts and the
causal=False domain. Propose-only: merging requires a named owner directive.
This candidate exists to exercise candidate mode end to end and to serve as
a bit-exact correctness oracle, nothing more.

This module never imports Triton and never calls the reference
szl_block_kv.paged_attn (or its private gather helper) in its execution path.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve()
# the gate CLI inserts torch-ext itself; the candidate bootstraps the same
# path so it also loads standalone (tests, direct imports) without a second
# calling convention
_TORCH_EXT = _THIS_DIR.parent.parent / "torch-ext"
if str(_TORCH_EXT) not in sys.path:
    sys.path.insert(0, str(_TORCH_EXT))

from szl_block_kv import PagedCache, reshape_and_cache  # noqa: E402

CANDIDATE_ID = "c3-torch-paged-attn-v1"

_STR_TO_DTYPE = {
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
}

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _validate_index_tensor(indices: torch.Tensor, name: str, ndim: int) -> None:
    """Fail-closed index validation, same rejection semantics as the public
    reference contract (reimplemented locally so the candidate stands alone
    and is auditable end to end)."""
    if (
        not isinstance(indices, torch.Tensor)
        or indices.dtype not in _INTEGER_DTYPES
        or indices.layout != torch.strided
        or indices.ndim != ndim
    ):
        raise ValueError(f"{name} must be a rank-{ndim} dense integer tensor")


def _gather_kv_per_request(cache: PagedCache, block_tables: torch.Tensor,
                           context_lens: torch.Tensor):
    """Explicit per-request block gather (restructured; arithmetic-neutral).

    Produces byte-identical contiguous K/V [B, H, Tmax, D] to the reference
    gather: same zero initialization, same shape, same layout, same per-block
    copy slices. Where the reference walks the batch inside one loop after a
    vectorized active-page pre-pass, this candidate validates and copies
    block by block, request by request. Only exact copies happen here - no
    float arithmetic - so the gather cannot drift from the reference bytes.
    """
    _validate_index_tensor(block_tables, "block_tables", 2)
    _validate_index_tensor(context_lens, "context_lens", 1)
    b, max_blocks = block_tables.shape
    bs = cache.block_size
    if bs <= 0 or context_lens.shape[0] != b:
        raise ValueError(
            "context_lens must match the table batch and cache.block_size must be positive"
        )
    contexts = context_lens.to(device=block_tables.device, dtype=torch.int64)
    if torch.any((contexts < 0) | (contexts > max_blocks * bs)).item():
        raise ValueError("context_lens contains a length outside the block-table capacity")
    h, d = cache.k.shape[2], cache.k.shape[3]
    tmax = max_blocks * bs
    k_out = torch.zeros(b, h, tmax, d, device=cache.k.device, dtype=cache.k.dtype)
    v_out = torch.zeros_like(k_out)
    for bi in range(b):
        clen = int(contexts[bi].item())
        nblk = (clen + bs - 1) // bs
        for j in range(nblk):
            blk = int(block_tables[bi, j].item())
            if blk < 0 or blk >= cache.k.shape[0]:
                raise ValueError("block_tables contains an out-of-range active cache page")
            start = j * bs
            end = min(start + bs, clen)
            take = end - start
            k_out[bi, :, start:end] = cache.k[blk, :take].transpose(0, 1)
            v_out[bi, :, start:end] = cache.v[blk, :take].transpose(0, 1)
    return k_out, v_out


def candidate_paged_attn(q: torch.Tensor, cache: PagedCache,
                         block_tables: torch.Tensor, context_lens: torch.Tensor,
                         *, causal: bool = True, scale=None) -> torch.Tensor:
    """Noncausal paged attention, candidate path (bit-exact vs the reference).

    Fails closed on causal exactly like the v0 public contract, including the
    fail-closed DEFAULT causal=True (causal query positions are not defined
    by this API; only causal=False is the defined path). The reduction itself is the SAME
    F.scaled_dot_product_attention call the reference makes, fed byte-identical
    inputs - the only construction that guarantees the identical operation
    sequence the C-1 gate demands at atol=rtol=0.
    """
    if causal is not False:
        raise NotImplementedError(
            "causal paged attention is unavailable in v0; "
            "pass causal=False only for noncausal attention"
        )
    k, v = _gather_kv_per_request(cache, block_tables, context_lens)
    b, h, tq, d = q.shape
    tmax = k.shape[2]
    idx = torch.arange(tmax, device=q.device)[None, :]
    key_mask = idx < context_lens.to(q.device)[:, None]
    attn_mask = key_mask[:, None, None, :].expand(b, 1, tq, tmax)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scale
    )


def build_candidate_adapter():
    """Zero-argument factory for scripts/run_diffeq_gate.py candidate mode.

    Returns an adapter with the exact reference_adapter contract:
    adapter(case) -> {"out": tensor}, same dtype and shape as the reference,
    no extra keys, no missing keys (e1c913b fail-closed output-name rule).
    Cache setup reuses the pinned reference PagedCache + reshape_and_cache
    (allowed setup, not candidate coverage); the attention is the candidate.
    """
    def adapter(case):
        p = case.params
        dtype = _STR_TO_DTYPE.get(p["dtype"], torch.float32)
        cache = PagedCache(
            num_blocks=int(p["num_blocks"]),
            block_size=int(p["block_size"]),
            n_heads=int(p["n_heads"]),
            d_head=int(p["d_head"]),
            device="cpu",
            dtype=dtype,
        )
        reshape_and_cache(
            case.inputs["k"], case.inputs["v"], cache, case.inputs["slot_mapping"]
        )
        out = candidate_paged_attn(
            case.inputs["q"],
            cache,
            case.inputs["block_tables"],
            case.inputs["context_lens"],
            causal=False,
        )
        return {"out": out}

    return adapter


def candidate_source_digest(path=None) -> str:
    """sha256 over the candidate module's raw source bytes.

    Always MEASURED, never hard-coded: record the value in receipts and pass
    it to the gate via --candidate-digest (provenance field of the receipt).
    """
    target = Path(path) if path is not None else _THIS_DIR
    return hashlib.sha256(target.read_bytes()).hexdigest()
