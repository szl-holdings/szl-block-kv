# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""FlexAttention-style absorb lane: differential correctness gate.

Every flex_paged_attn configuration is measured against an independently
formulated dense reference. No fused kernel is claimed; the path is a
materialized torch matmul. No speedup claim.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

import math

import pytest
import torch
import torch.nn.functional as F

from szl_block_kv import (
    BlockMask,
    PagedCache,
    causal_block_mask,
    causal_mask_mod,
    flex_paged_attn,
    linear_decay_bias,
    paged_attn,
    reshape_and_cache,
    selfcheck_flex,
)


def _fixture(t=16, d=16, h=2, bs=4, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(1, h, t, d)
    k = torch.randn(t, h, d)
    v = torch.randn(t, h, d)
    cache = PagedCache(num_blocks=(t + bs - 1) // bs, block_size=bs, n_heads=h, d_head=d)
    reshape_and_cache(k, v, cache, torch.arange(t))
    tables = torch.tensor([list(range((t + bs - 1) // bs))])
    lens = torch.tensor([t])
    return q, k, v, cache, tables, lens


def _dense_reference(q, k, v, t, d, bias=None, position_mask=None):
    """Independent formulation: explicit score, optional bias, optional mask."""
    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    scores = torch.matmul(q, k_ref.transpose(-1, -2)) / math.sqrt(d)
    if bias is not None:
        scores = scores + bias[None, None]
    if position_mask is not None:
        scores = scores.masked_fill(~position_mask[None, None], float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v_ref)


def test_flex_full_mask_matches_paged_attn_sdpa():
    q, k, v, cache, tables, lens = _fixture()
    y = flex_paged_attn(q, cache, tables, lens)
    y_sdpa = paged_attn(q, cache, tables, lens, causal=False)
    assert torch.allclose(y, y_sdpa, atol=1e-5, rtol=1e-5)


def test_flex_block_sparse_matches_dense_reference():
    q, k, v, cache, tables, lens = _fixture(seed=1)
    t = q.shape[2]
    bs_m = 4
    # drop logical key blocks 1 and 3 entirely (keep 0 and 2)
    mask = BlockMask(
        kv_indices=torch.tensor([[0, 2, -1, -1]]),
        kv_num_blocks=torch.tensor([2]),
        BLOCK_SIZE=bs_m,
    )
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask)
    pos_mask = torch.zeros(t, t, dtype=torch.bool)
    pos_mask[:, 0 * bs_m:1 * bs_m] = True
    pos_mask[:, 2 * bs_m:3 * bs_m] = True
    ref = _dense_reference(q, k, v, t, q.shape[3], position_mask=pos_mask)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_flex_score_mod_matches_dense_reference():
    q, k, v, cache, tables, lens = _fixture(seed=2)
    t = q.shape[2]
    y = flex_paged_attn(q, cache, tables, lens, score_mod=linear_decay_bias)
    dist = torch.arange(t)[None, :].to(torch.float32) - torch.arange(t)[:, None].to(torch.float32)
    bias = -0.05 * (dist + (t - 1))
    ref = _dense_reference(q, k, v, t, q.shape[3], bias=bias)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_flex_causal_block_mask_and_mask_mod_match_is_causal_sdpa():
    q, k, v, cache, tables, lens = _fixture(seed=3)
    t = q.shape[2]
    mask = causal_block_mask(kv_len=t, q_len=t, BLOCK_SIZE=4)
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask, mask_mod=causal_mask_mod)
    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    ref = F.scaled_dot_product_attention(q, k_ref, v_ref, dropout_p=0.0, is_causal=True)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_flex_mask_plus_score_mod_matches_dense_reference():
    q, k, v, cache, tables, lens = _fixture(seed=4)
    t = q.shape[2]
    bs_m = 4
    mask = BlockMask(kv_indices=torch.tensor([[0, 2, -1, -1]]), kv_num_blocks=torch.tensor([2]), BLOCK_SIZE=bs_m)
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask, score_mod=linear_decay_bias)
    dist = torch.arange(t)[None, :].to(torch.float32) - torch.arange(t)[:, None].to(torch.float32)
    bias = -0.05 * (dist + (t - 1))
    pos_mask = torch.zeros(t, t, dtype=torch.bool)
    pos_mask[:, 0:bs_m] = True
    pos_mask[:, 2 * bs_m:3 * bs_m] = True
    ref = _dense_reference(q, k, v, t, q.shape[3], bias=bias, position_mask=pos_mask)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_flex_mask_block_size_independent_of_cache_page_size():
    q, k, v, cache, tables, lens = _fixture(seed=5)
    t = q.shape[2]
    mask = causal_block_mask(kv_len=t, q_len=t, BLOCK_SIZE=8)  # != cache page size 4
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask, mask_mod=causal_mask_mod)
    k_ref = k.permute(1, 0, 2).unsqueeze(0)
    v_ref = v.permute(1, 0, 2).unsqueeze(0)
    ref = F.scaled_dot_product_attention(q, k_ref, v_ref, dropout_p=0.0, is_causal=True)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_flex_from_dense_mask_matches_dense_reference():
    q, k, v, cache, tables, lens = _fixture(seed=6)
    t = q.shape[2]
    bs_m = 4
    pos_mask = torch.zeros(t, t, dtype=torch.bool)
    pos_mask[:, 0:2 * bs_m] = True  # keep only the first two key blocks
    mask = BlockMask.from_dense_mask(pos_mask, BLOCK_SIZE=bs_m)
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask)
    ref = _dense_reference(q, k, v, t, q.shape[3], position_mask=pos_mask)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_from_dense_mask_refuses_row_varying_structure():
    t = 16
    pos_mask = torch.zeros(t, t, dtype=torch.bool)
    pos_mask[0, 0:4] = True   # query row 0 attends only key block 0
    pos_mask[1, 8:12] = True  # query row 1 attends only key block 2
    with pytest.raises(ValueError, match="row-varying"):
        BlockMask.from_dense_mask(pos_mask, BLOCK_SIZE=4)


def test_blockmask_sentinel_and_uniqueness_fail_closed():
    with pytest.raises(ValueError, match="sentinel"):
        BlockMask(kv_indices=torch.tensor([[0, 1], [0, 2]]), kv_num_blocks=torch.tensor([1, 1]), BLOCK_SIZE=4)
    with pytest.raises(ValueError, match="unique"):
        BlockMask(kv_indices=torch.tensor([[0, 0, -1]]), kv_num_blocks=torch.tensor([2]), BLOCK_SIZE=4)
    with pytest.raises(ValueError, match="non-negative"):
        BlockMask(kv_indices=torch.tensor([[-3, -1]]), kv_num_blocks=torch.tensor([1]), BLOCK_SIZE=4)


def test_flex_rejects_blocks_beyond_context():
    q, k, v, cache, tables, lens = _fixture(seed=7, t=8)
    mask = BlockMask(kv_indices=torch.tensor([[2, -1]]), kv_num_blocks=torch.tensor([1]), BLOCK_SIZE=4)
    with pytest.raises(ValueError, match="beyond a row's context length"):
        flex_paged_attn(q, cache, tables, lens, block_mask=mask)


def test_flex_query_side_sparsity_fails_closed():
    q, k, v, cache, tables, lens = _fixture(seed=8)
    t = q.shape[2]
    nqb = t // 4
    q_indices = torch.tensor([list(range(nqb - 1)) + [-1]])
    q_num_blocks = torch.tensor([nqb - 1])
    mask = BlockMask(
        kv_indices=torch.tensor([list(range(nqb)) + [-1] * (t // 4 - nqb)]),
        kv_num_blocks=torch.tensor([nqb]),
        BLOCK_SIZE=4,
        q_indices=q_indices,
        q_num_blocks=q_num_blocks,
    )
    with pytest.raises(NotImplementedError, match="query-side sparsity"):
        flex_paged_attn(q, cache, tables, lens, block_mask=mask)


def test_flex_fully_masked_row_fails_closed_before_receipt():
    q, k, v, cache, tables, lens = _fixture(seed=9)
    from szl_block_kv import ReceiptChain

    chain = ReceiptChain()
    with pytest.raises(ValueError, match="fully masked query row"):
        flex_paged_attn(
            q, cache, tables, lens,
            block_mask=BlockMask(kv_indices=torch.tensor([[-1, -1]]), kv_num_blocks=torch.tensor([0]), BLOCK_SIZE=4),
            chain=chain,
        )
    assert len(chain) == 0


def test_flex_head_dependent_mask_mod_fails_closed():
    q, k, v, cache, tables, lens = _fixture(seed=10)

    def per_head(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx + h  # varies across the head grid axis

    with pytest.raises((NotImplementedError, ValueError)):
        flex_paged_attn(q, cache, tables, lens, mask_mod=per_head)


def test_flex_score_mod_contract_fail_closed():
    q, k, v, cache, tables, lens = _fixture(seed=11)

    def bad_shape(score, b, h, q_idx, kv_idx):
        return score[..., :4]

    def bad_dtype(score, b, h, q_idx, kv_idx):
        return score.to(torch.float64)

    with pytest.raises(ValueError, match="score_mod"):
        flex_paged_attn(q, cache, tables, lens, score_mod=bad_shape)
    with pytest.raises(ValueError, match="score_mod"):
        flex_paged_attn(q, cache, tables, lens, score_mod=bad_dtype)


def test_flex_receipt_chain_counters_only():
    from szl_block_kv import ReceiptChain

    q, k, v, cache, tables, lens = _fixture(seed=12)
    t = q.shape[2]
    chain = ReceiptChain()
    mask = causal_block_mask(kv_len=t, q_len=t, BLOCK_SIZE=4)
    y = flex_paged_attn(q, cache, tables, lens, block_mask=mask, mask_mod=causal_mask_mod,
                        score_mod=linear_decay_bias, chain=chain)
    assert y.shape == q.shape
    ok, depth, brk = chain.verify()
    assert ok and depth == 1 and brk == -1
    row = chain.head()
    assert row is not None and len(row) == 64
    # the receipt is re-derived from the emitted payload: counters, no raw tensors
    import szl_block_kv._chain as _chain_mod

    rows = getattr(chain, "_rows")
    payload = {kk: vv for kk, vv in rows[0].items() if kk != "digest"}
    assert payload["op"] == "flex_paged_attn"
    assert payload["path"] == "flex_torch_matmul"
    assert payload["block_mask"] == "block_mask"
    assert payload["mask_mod"] == "causal_mask_mod"
    assert payload["score_mod"] == "linear_decay_bias"
    assert payload["lambda"] == "Conjecture 1"
    assert _chain_mod._sha3(_chain_mod._canon(payload)) == row


def test_flex_q_validation_fail_closed():
    q, k, v, cache, tables, lens = _fixture(seed=13)
    with pytest.raises(ValueError, match="rank-4"):
        flex_paged_attn(q[0], cache, tables, lens)
    with pytest.raises(ValueError, match="rank-4"):
        flex_paged_attn(q.to(torch.int32), cache, tables, lens)


def test_selfcheck_flex_honest_labels():
    r = selfcheck_flex()
    assert r["ok"] is True
    assert r["path"] == "flex_torch_matmul"
    assert r["lambda"] == "Conjecture 1"
    assert r["chain_ok"] is True and r["chain_depth"] == 1
    note = r["note"]
    assert "NOT the torch flex compiled kernel" in note
    assert "no fused kernel" in note
    assert "no speedup claim" in note
    assert "UNAVAILABLE" in note
