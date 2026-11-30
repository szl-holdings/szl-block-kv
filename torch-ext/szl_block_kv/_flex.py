# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""FlexAttention-style BlockMask, mask_mod and score_mod over the paged cache.

Absorb-lane silhouette of the PyTorch FlexAttention programming surface
(https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html):
block-granular key sparsity (``BlockMask``), an elementwise predicate
(``mask_mod``) and an attention-score modification callback (``score_mod``),
applied on top of the paged KV gather. NOT a port of the compiled torch
kernel: v0 materializes the score tensor with plain torch matmuls.
No fused kernel. No speedup claim. Triton flex kernel UNAVAILABLE.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from ._chain import ReceiptChain
from ._ops import PagedCache, _gather_kv, _validate_index_tensor, reshape_and_cache

_SENTINEL = -1


def _validated_rows(indices: torch.Tensor, num_blocks: torch.Tensor, name: str) -> tuple:
    """Structural contract for one mask side: sentinel-padded unique row indices."""
    _validate_index_tensor(indices, name + "_indices", 2)
    _validate_index_tensor(num_blocks, name + "_num_blocks", 1)
    b, max_blocks = indices.shape
    if num_blocks.shape[0] != b:
        raise ValueError(name + "_num_blocks must match the " + name + "_indices batch")
    n = num_blocks.to(dtype=torch.int64)
    if bool(torch.any((n < 0) | (n > max_blocks)).item()):
        raise ValueError(name + "_num_blocks values must lie within the " + name + "_indices capacity")
    idx = indices.to(dtype=torch.int64)
    cols = torch.arange(max_blocks, device=idx.device)[None, :]
    active = cols < n[:, None]
    if bool(torch.any(idx[~active] != _SENTINEL).item()):
        raise ValueError(name + "_indices entries at or beyond " + name + "_num_blocks must be the -1 sentinel")
    if bool(torch.any(idx[active] < 0).item()):
        raise ValueError("active " + name + "_indices entries must be non-negative")
    for bi in range(b):
        vals = idx[bi, : int(n[bi].item())]
        if vals.numel() != torch.unique(vals).numel():
            raise ValueError("active " + name + "_indices entries must be unique per row")
    return idx, n


class BlockMask:
    """Block-granular sparsity over the logical (gathered) key sequence.

    ``kv_indices[b, j]`` for ``j < kv_num_blocks[b]`` are active logical key
    blocks in ascending order; entries at or beyond ``kv_num_blocks[b]`` must
    be the ``-1`` sentinel. Active indices must be non-negative and unique per
    row. ``BLOCK_SIZE`` is the attention block size and is deliberately
    independent of the cache's physical page size. The same contract applies
    to the optional query side; ``q_indices=None`` means every query block is
    valid. Not a port of torch's BlockMask internals: original SZL
    construction carrying the leader's API shape only.
    """

    def __init__(self, kv_indices, kv_num_blocks, BLOCK_SIZE, q_indices=None, q_num_blocks=None):
        if isinstance(BLOCK_SIZE, bool) or not isinstance(BLOCK_SIZE, int) or BLOCK_SIZE <= 0:
            raise ValueError("BLOCK_SIZE must be a positive int (booleans rejected)")
        self.BLOCK_SIZE = BLOCK_SIZE
        self.kv_indices, self.kv_num_blocks = _validated_rows(kv_indices, kv_num_blocks, "kv")
        if q_indices is None:
            if q_num_blocks is not None:
                raise ValueError("q_num_blocks requires q_indices")
            self.q_indices = None
            self.q_num_blocks = None
        else:
            self.q_indices, self.q_num_blocks = _validated_rows(q_indices, q_num_blocks, "q")

    @property
    def batch(self) -> int:
        return int(self.kv_indices.shape[0])

    def kept_kv_blocks(self) -> int:
        return int(self.kv_num_blocks.sum().item())

    @classmethod
    def from_dense_mask(cls, dense, BLOCK_SIZE) -> "BlockMask":
        """Encode a row-uniform dense bool mask's key-block structure.

        A key block is kept iff it contains at least one attendable position.
        Query-side sparsity is unavailable in v0 (it fails closed at attention
        time), so only the key side is encoded. The dense mask must have the
        same key-block structure for every query row; a row-varying mask is
        refused rather than silently widened to a union superset — pass the
        exact dense predicate as ``mask_mod`` instead.
        """
        if (not isinstance(dense, torch.Tensor) or dense.layout != torch.strided
                or dense.dtype != torch.bool or dense.ndim not in (2, 3)):
            raise ValueError("dense must be a dense bool tensor of rank 2 [Tq, Tk] or 3 [B, Tq, Tk]")
        if isinstance(BLOCK_SIZE, bool) or not isinstance(BLOCK_SIZE, int) or BLOCK_SIZE <= 0:
            raise ValueError("BLOCK_SIZE must be a positive int (booleans rejected)")
        if dense.ndim == 2:
            dense = dense[None]
        b, tq, tk = dense.shape
        nqb = (tq + BLOCK_SIZE - 1) // BLOCK_SIZE
        nkb = (tk + BLOCK_SIZE - 1) // BLOCK_SIZE
        padq = nqb * BLOCK_SIZE - tq
        padk = nkb * BLOCK_SIZE - tk
        if padq or padk:
            dense = F.pad(dense, (0, padk, 0, padq))
        grid = dense.reshape(b, nqb, BLOCK_SIZE, nkb, BLOCK_SIZE)
        blocks = grid.sum(dim=(2, 4)) > 0  # [B, nqb, nkb]
        if bool(torch.any(blocks != blocks[:, :1]).item()):
            raise ValueError(
                "row-varying dense masks are not expressible as a v0 BlockMask; "
                "pass the dense predicate as mask_mod instead"
            )
        row_kept = blocks.any(dim=1)  # [B, nkb]
        device = dense.device
        ar = torch.arange(nkb, device=device)
        sentinel = torch.full_like(ar[None, :].expand(b, nkb), _SENTINEL)
        kv_indices = torch.where(row_kept, ar[None, :].expand(b, nkb), sentinel)
        kv_num_blocks = row_kept.sum(dim=1)
        return cls(kv_indices, kv_num_blocks, BLOCK_SIZE)

    @classmethod
    def causal_block_mask(cls, kv_len, q_len=None, BLOCK_SIZE=16, batch_size=1, device=None) -> "BlockMask":
        """Causal block pattern: key block c kept iff some query position in scope attends it.

        Within-block causality is NOT expressible by a block mask alone; pair
        with ``causal_mask_mod`` (or the caller's own predicate) at attention
        time. Without a mask_mod the result is noncausal over the kept blocks.
        """
        if q_len is None:
            q_len = kv_len
        for name, value in (("kv_len", kv_len), ("q_len", q_len), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(name + " must be a positive int (booleans rejected)")
        if isinstance(BLOCK_SIZE, bool) or not isinstance(BLOCK_SIZE, int) or BLOCK_SIZE <= 0:
            raise ValueError("BLOCK_SIZE must be a positive int (booleans rejected)")
        nkb = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        nqb = (q_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        r = torch.arange(nqb, device=device)
        q_hi = torch.minimum((r + 1) * BLOCK_SIZE - 1, torch.full_like(r, q_len - 1))
        last = int(torch.minimum(q_hi, torch.full_like(r, kv_len - 1)).max().item()) // BLOCK_SIZE
        ar = torch.arange(nkb, device=device)
        kv_indices = torch.where(ar <= last, ar, torch.full_like(ar, _SENTINEL))[None, :].expand(batch_size, nkb).contiguous()
        kv_num_blocks = torch.full((batch_size,), last + 1, dtype=torch.int64, device=device)
        aq = torch.arange(nqb, device=device)
        q_indices = aq[None, :].expand(batch_size, nqb).contiguous()
        q_num_blocks = torch.full((batch_size,), nqb, dtype=torch.int64, device=device)
        return cls(kv_indices, kv_num_blocks, BLOCK_SIZE, q_indices, q_num_blocks)


def causal_block_mask(kv_len, q_len=None, BLOCK_SIZE=16, batch_size=1, device=None) -> "BlockMask":
    """Module-level shorthand for ``BlockMask.causal_block_mask``."""
    return BlockMask.causal_block_mask(kv_len, q_len=q_len, BLOCK_SIZE=BLOCK_SIZE,
                                       batch_size=batch_size, device=device)


def causal_mask_mod(b, h, q_idx, kv_idx) -> torch.Tensor:
    """Elementwise causal predicate: key position t attends query position p iff t <= p."""
    return q_idx >= kv_idx


def linear_decay_bias(score, b, h, q_idx, kv_idx) -> torch.Tensor:
    """ALiBi-style distance bias: score - 0.05 * (q_idx - kv_idx + Tk - 1)."""
    return score - 0.05 * (q_idx - kv_idx + (kv_idx.shape[-1] - 1))


def _callable_name(fn) -> str:
    return str(getattr(fn, "__name__", "anonymous"))


def flex_paged_attn(q, cache: PagedCache, block_tables, context_lens, *,
                    block_mask: Optional[BlockMask] = None,
                    mask_mod: Optional[Callable] = None,
                    score_mod: Optional[Callable] = None,
                    scale: Optional[float] = None,
                    chain: Optional[ReceiptChain] = None) -> torch.Tensor:
    """Materialized FlexAttention-style attention over the paged cache.

    ``block_mask`` carries block-granular key sparsity over the logical key
    sequence; ``mask_mod`` an elementwise bool predicate; ``score_mod`` an
    arbitrary score modification. Causality must be expressed by ``mask_mod``
    (e.g. ``causal_mask_mod``): a BlockMask alone is noncausal over its kept
    blocks, exactly like ``paged_attn(causal=False)``. Fully masked query rows
    raise ``ValueError`` instead of silently returning zeros or NaN. Scores
    are materialized; this is not a fused kernel and makes no speedup claim.
    """
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or not torch.is_floating_point(q):
        raise ValueError("q must be a rank-4 floating tensor [B, H, Tq, D]")
    b, h, tq, d = q.shape
    if (not isinstance(cache.k, torch.Tensor) or cache.k.ndim != 4
            or cache.k.shape[2] != h or cache.k.shape[3] != d):
        raise ValueError("cache must hold rank-4 K/V matching q's heads and head dim")
    k, v = _gather_kv(cache, block_tables, context_lens)
    tmax = int(k.shape[2])
    lens = context_lens.to(device=q.device, dtype=torch.int64)
    attendable = lens[:, None] > torch.arange(tmax, device=q.device)[None, :]  # [B, Tkv]
    if block_mask is not None:
        if not isinstance(block_mask, BlockMask):
            raise ValueError("block_mask must be a BlockMask")
        if block_mask.batch != b:
            raise ValueError("block_mask batch must match q")
        bs_m = block_mask.BLOCK_SIZE
        nb_m = (tmax + bs_m - 1) // bs_m
        idx = block_mask.kv_indices.to(device=q.device)
        n = block_mask.kv_num_blocks.to(device=q.device)
        cols = torch.arange(idx.shape[1], device=q.device)[None, :]
        active = cols < n[:, None]
        rows = torch.arange(b, device=q.device)[:, None].expand(b, idx.shape[1])
        jvals = idx[active]
        if bool(torch.any(jvals * bs_m >= lens[rows[active]]).item()):
            raise ValueError("block_mask keeps key blocks beyond a row's context length")
        kept_blocks = torch.zeros(b, nb_m, dtype=torch.bool, device=q.device)
        kept_blocks[rows[active], jvals] = True
        pos_block = torch.arange(tmax, device=q.device) // bs_m
        attendable = attendable & kept_blocks[:, pos_block]
        if block_mask.q_indices is not None:
            nqb_needed = (tq + bs_m - 1) // bs_m
            qidx = block_mask.q_indices.to(device=q.device)
            qn = block_mask.q_num_blocks.to(device=q.device)
            expected = torch.arange(nqb_needed, device=q.device)[None, :].expand(b, nqb_needed)
            if (qn.shape[0] != b or bool(torch.any(qn != nqb_needed).item())
                    or qidx.shape[1] < nqb_needed
                    or bool(torch.any(qidx[:, :nqb_needed] != expected).item())):
                raise NotImplementedError(
                    "query-side sparsity is unavailable in v0; the mask must cover every query block (fails closed)"
                )
    if mask_mod is not None:
        b_idx = torch.arange(b, device=q.device)[None, None, None, None]
        h_idx = torch.arange(h, device=q.device)[None, :, None, None]
        q_idx = torch.arange(tq, device=q.device)[None, None, :, None]
        kv_idx = torch.arange(tmax, device=q.device)[None, None, None, :]
        mod = mask_mod(b_idx, h_idx, q_idx, kv_idx)
        if not isinstance(mod, torch.Tensor) or mod.dtype != torch.bool:
            raise ValueError("mask_mod must return a bool tensor")
        try:
            mod = torch.broadcast_to(mod, (b, 1, tq, tmax))
        except RuntimeError:
            raise NotImplementedError(
                "head-dependent mask_mod is unavailable in v0; return a head-independent predicate (fails closed)"
            ) from None
        attendable = attendable[:, None, :] & mod[:, 0]  # [B, Tq, Tkv]
    else:
        attendable = attendable[:, None, :].expand(b, tq, tmax)
    if bool(torch.any(~attendable.any(dim=-1)).item()):
        raise ValueError("fully masked query row: flex_paged_attn refuses silent zero/NaN output")
    # Scores are materialized in float32 regardless of q's dtype; the output is
    # cast back to q.dtype. This is not a fused kernel and makes no speedup claim.
    scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2))
    scores = scores * (1.0 / math.sqrt(d) if scale is None else float(scale))
    if score_mod is not None:
        b_idx = torch.arange(b, device=q.device)[None, None, None, None]
        h_idx = torch.arange(h, device=q.device)[None, :, None, None]
        q_idx = torch.arange(tq, device=q.device)[None, None, :, None]
        kv_idx = torch.arange(tmax, device=q.device)[None, None, None, :]
        out = score_mod(scores, b_idx, h_idx, q_idx, kv_idx)
        if (not isinstance(out, torch.Tensor) or out.shape != scores.shape
                or out.dtype != scores.dtype or out.device != scores.device):
            raise ValueError("score_mod must return a tensor matching the scores' shape, dtype and device")
        scores = out
    att = attendable[:, None, :, :]
    scores = scores.masked_fill(~att, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    y = torch.matmul(probs, v.to(torch.float32))
    if y.dtype != q.dtype:
        y = y.to(dtype=q.dtype)
    if chain is not None:
        chain.emit({
            "op": "flex_paged_attn",
            "path": "flex_torch_matmul",
            "num_blocks": int(cache.k.shape[0]),
            "q_shape": [int(x) for x in q.shape],
            "block_mask": "block_mask" if block_mask is not None else "none",
            "kept_kv_blocks": block_mask.kept_kv_blocks() if block_mask is not None else 0,
            "mask_mod": _callable_name(mask_mod) if mask_mod is not None else "none",
            "score_mod": _callable_name(score_mod) if score_mod is not None else "none",
            "lambda": "Conjecture 1",
        })
    return y


def selfcheck_flex() -> dict:
    """Differential self-check: causal block mask + mask_mod + score_mod vs a dense reference."""
    torch.manual_seed(20260828)
    b, h, t, d, bs = 1, 2, 16, 16, 4
    q = torch.randn(b, h, t, d)
    k = torch.randn(t, h, d)
    v = torch.randn(t, h, d)
    cache = PagedCache(num_blocks=4, block_size=bs, n_heads=h, d_head=d)
    reshape_and_cache(k, v, cache, torch.arange(t))
    tables = torch.tensor([[0, 1, 2, 3]])
    lens = torch.tensor([t])
    mask = BlockMask.causal_block_mask(kv_len=t, q_len=t, BLOCK_SIZE=bs, batch_size=b)
    chain = ReceiptChain()
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask,
                        mask_mod=causal_mask_mod, score_mod=linear_decay_bias, chain=chain)
    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    scores = torch.matmul(q, k_ref.transpose(-1, -2)) / math.sqrt(d)
    dist = torch.arange(t)[:, None].to(torch.float32) - torch.arange(t)[None, :].to(torch.float32)
    scores = scores + (-0.05 * (dist + (t - 1)))[None, None]
    causal = torch.arange(t)[None, :] <= torch.arange(t)[:, None]
    scores = scores.masked_fill(~causal[None, None], float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_ref)
    err = float((y - ref).abs().max().item())
    ok_c, depth, _ = chain.verify()
    ok = bool(err < 1e-5 and ok_c and depth == 1)
    return {
        "ok": ok,
        "max_abs_vs_dense_reference": err,
        "chain_ok": ok_c,
        "chain_depth": depth,
        "path": "flex_torch_matmul",
        "mask": "causal_block_mask+causal_mask_mod",
        "score_mod": "linear_decay_bias",
        "lambda": "Conjecture 1",
        "note": "materialized torch matmul; NOT the torch flex compiled kernel; no fused kernel; "
                "Triton flex kernel UNAVAILABLE; no speedup claim",
    }
