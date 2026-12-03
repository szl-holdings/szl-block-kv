#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 adversarial correctness catalog for szl-block-kv (bench, not gate).

Design source: Kimi Pro adjudication rounds r7/r7b (2026-12-02), receipts in
the estate lane. 13 case categories (seeds 4201-4213) expand to concrete
probes; each probe is deterministic, self-contained, and CPU-only.

HONESTY CONTRACT
- Every expectation here is pinned by MEASUREMENT against the pinned CPU
  reference (calibration 2026-12-02, device betterwithage) or by reading the
  package source contract; nothing is invented. Calibration facts banked:
  * zero-length query (Tq=0) is accepted end-to-end (empty output);
  * noncontiguous and storage-offset views of q/k/v are accepted;
  * non-power-of-two block_size (e.g. 3) is valid;
  * an int32 cache succeeds at reshape_and_cache but fails closed at
    paged_attn (dtype mismatch) - the error is at the attention stage;
  * block_size=0 fails at reshape_and_cache shape validation; negative
    block_size fails at cache construction (torch zeros dimension check);
  * _diffeq_vectors.materialize cannot express an empty slot mapping
    (min() of an empty tensor raises), so the zero-query probe calls the
    public API directly (disclosed adaptation).
- No performance claims of any kind are made or implied by this catalog.
- This module never reads or writes the C-1 golden set.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "torch-ext"))

import torch

from szl_block_kv import PagedCache, paged_attn, reshape_and_cache
from szl_block_kv._diffeq_vectors import _case, materialize, reference_adapter

Outputs = Dict[str, torch.Tensor]
CaseObj = Any


class Probe:
    """One concrete adversarial probe.

    execute() runs the full chain (build case, then run case) and either
    returns an outputs dict or raises. The runner (run.py) keeps the
    reference side and the candidate side separate; a probe never compares
    anything itself.
    """

    def __init__(
        self,
        probe_id: str,
        category: str,
        seed: int,
        rationale: str,
        *,
        expected_status: str = "PASS",
        expected_error: Optional[str] = None,
        allows_nan: bool = False,
        mutation: bool = False,
        build_case: Optional[Callable[[], CaseObj]] = None,
        run_case: Optional[Callable[[CaseObj], Outputs]] = None,
        mutate: Optional[Callable[[Outputs], Outputs]] = None,
    ) -> None:
        self.probe_id = probe_id
        self.category = category
        self.seed = seed
        self.rationale = rationale
        self.expected_status = expected_status
        self.expected_error = expected_error
        self.allows_nan = allows_nan
        self.mutation = mutation
        self.build_case = build_case
        self.run_case = run_case
        self.mutate = mutate

    def run_reference(self) -> Outputs:
        """The pinned reference path, never mutated, never a candidate."""
        runner = self.run_case if self.run_case is not None else reference_adapter
        case_obj = self.build_case() if self.build_case is not None else None
        return runner(case_obj)

    def run_candidate_input(self) -> CaseObj:
        """A fresh, byte-identical case for an injected candidate adapter."""
        return self.build_case() if self.build_case is not None else None

    def execute(self) -> Outputs:
        return self.run_reference()


def _std(
    probe_id: str,
    category: str,
    seed: int,
    spec: Dict[str, Any],
    rationale: str,
    *,
    transform=None,
    allows_nan: bool = False,
) -> Probe:
    """Standard probe: materialize(spec) -> optional transform -> reference."""

    def build_case() -> CaseObj:
        case = materialize(spec)
        if transform is not None:
            transform(case, seed)
        return case

    return Probe(
        probe_id,
        category,
        seed,
        rationale,
        allows_nan=allows_nan,
        build_case=build_case,
        run_case=reference_adapter,
    )


# ---------------------------------------------------------------------------
# input transforms (deterministic, seeded from the probe seed)
# ---------------------------------------------------------------------------

def _noncontig_kv(case: CaseObj, seed: int) -> None:
    """Replace k/v with genuinely noncontiguous strided views (measured OK)."""
    t = case.inputs["k"].shape[0]
    h = int(case.params["n_heads"])
    d = int(case.params["d_head"])
    dt = case.inputs["k"].dtype
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(t, 2 * h, d, generator=gen, dtype=torch.float32).to(dt)
    case.inputs["k"] = base[:, 0:h, :]
    case.inputs["v"] = base[:, h : 2 * h, :]


def _offset_kv(case: CaseObj, seed: int) -> None:
    """Replace k/v with storage-offset contiguous views (measured OK)."""
    t = case.inputs["k"].shape[0]
    h = int(case.params["n_heads"])
    d = int(case.params["d_head"])
    n = t * h * d
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(2 * n + 8, generator=gen)
    case.inputs["k"] = base[2 : 2 + n].view(t, h, d)
    case.inputs["v"] = base[3 + n : 3 + n + n].view(t, h, d)


def _noncontig_q(case: CaseObj, seed: int) -> None:
    """Replace q with a noncontiguous strided view (measured OK)."""
    b, h, tq, d = case.inputs["q"].shape
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(b, 2 * h, tq, d, generator=gen)
    case.inputs["q"] = base[:, 0:1, :, :]


def _offset_q(case: CaseObj, seed: int) -> None:
    """Replace q with a storage-offset contiguous view (measured OK)."""
    b, h, tq, d = case.inputs["q"].shape
    n = b * h * tq * d
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(n + 6, generator=gen)
    case.inputs["q"] = base[3 : 3 + n].view(b, h, tq, d)


def _nan_k(case: CaseObj, seed: int) -> None:
    k = case.inputs["k"].clone()
    k[0, 0, 0] = float("nan")
    case.inputs["k"] = k


def _inf_k(case: CaseObj, seed: int) -> None:
    k = case.inputs["k"].clone()
    k[0, 0, 0] = float("inf")
    case.inputs["k"] = k


def _subnormal_kv(case: CaseObj, seed: int) -> None:
    tiny = torch.finfo(case.inputs["k"].dtype).tiny
    k = case.inputs["k"].clone()
    v = case.inputs["v"].clone()
    k[0, 0, 0] = tiny / 8.0
    v[0, 0, 0] = tiny / 8.0
    case.inputs["k"] = k
    case.inputs["v"] = v


def _nan_q(case: CaseObj, seed: int) -> None:
    q = case.inputs["q"].clone()
    q[0, 0, 0, 0] = float("nan")
    case.inputs["q"] = q


# ---------------------------------------------------------------------------
# direct-API probes (cannot be expressed through materialize)
# ---------------------------------------------------------------------------

def _zero_query_run(seed: int) -> Callable[[CaseObj], Outputs]:
    def run(_case_obj: CaseObj = None) -> Outputs:
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(1, 1, 0, 2, generator=gen)
        cache = PagedCache(
            num_blocks=1, block_size=4, n_heads=1, d_head=2,
            device="cpu", dtype=torch.float32,
        )
        reshape_and_cache(
            torch.zeros(0, 1, 2), torch.zeros(0, 1, 2),
            cache, torch.zeros(0, dtype=torch.long),
        )
        tables = torch.full((1, 1), -1, dtype=torch.long)
        lens = torch.zeros(1, dtype=torch.long)
        out = paged_attn(q, cache, tables, lens, causal=False)
        return {"out": out}

    return run


def _int32_run(seed: int) -> Callable[[CaseObj], Outputs]:
    """int32 cache: reshape_and_cache succeeds, paged_attn fails closed."""

    def run(_case_obj: CaseObj = None) -> Outputs:
        gen = torch.Generator().manual_seed(seed)
        cache = PagedCache(
            num_blocks=1, block_size=2, n_heads=1, d_head=2,
            device="cpu", dtype=torch.int32,
        )
        k = torch.randint(-4, 4, (2, 1, 2), generator=gen, dtype=torch.int32)
        v = torch.randint(-4, 4, (2, 1, 2), generator=gen, dtype=torch.int32)
        reshape_and_cache(k, v, cache, torch.tensor([0, 1], dtype=torch.long))
        q = torch.randn(1, 1, 1, 2, generator=gen)
        out = paged_attn(
            q, cache,
            torch.tensor([[0]], dtype=torch.long),
            torch.tensor([2], dtype=torch.long),
            causal=False,
        )
        return {"out": out}

    return run


def _k_dtype_mismatch_run(seed: int) -> Callable[[CaseObj], Outputs]:
    def run(_case_obj: CaseObj = None) -> Outputs:
        gen = torch.Generator().manual_seed(seed)
        cache = PagedCache(
            num_blocks=1, block_size=2, n_heads=1, d_head=2,
            device="cpu", dtype=torch.float64,
        )
        k = torch.randn(2, 1, 2, generator=gen)
        v = torch.randn(2, 1, 2, generator=gen).to(torch.float64)
        reshape_and_cache(k, v, cache, torch.tensor([0, 1], dtype=torch.long))
        return {"out": torch.zeros(1)}

    return run


def _bs_zero_run(seed: int) -> Callable[[CaseObj], Outputs]:
    def run(_case_obj: CaseObj = None) -> Outputs:
        gen = torch.Generator().manual_seed(seed)
        cache = PagedCache(
            num_blocks=1, block_size=0, n_heads=1, d_head=2,
            device="cpu", dtype=torch.float32,
        )
        k = torch.randn(2, 1, 2, generator=gen)
        v = torch.randn(2, 1, 2, generator=gen)
        reshape_and_cache(k, v, cache, torch.tensor([0, 1], dtype=torch.long))
        return {"out": torch.zeros(1)}

    return run


def _bs_negative_run(seed: int) -> Callable[[CaseObj], Outputs]:
    def run(_case_obj: CaseObj = None) -> Outputs:
        PagedCache(
            num_blocks=1, block_size=-4, n_heads=1, d_head=2,
            device="cpu", dtype=torch.float32,
        )
        return {"out": torch.zeros(1)}

    return run


# ---------------------------------------------------------------------------
# mutation transforms (c13: prove the harness detects tampering)
# ---------------------------------------------------------------------------

def _mutate_flip(outs: Outputs) -> Outputs:
    out = {"out": outs["out"].clone()}
    out["out"][0, 0, 0, 0] = out["out"][0, 0, 0, 0] + 1.0
    return out


def _mutate_cast(outs: Outputs) -> Outputs:
    return {"out": outs["out"].to(torch.float64)}


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------

def build_catalog() -> List[Probe]:
    probes: List[Probe] = []

    # c01 batch sizes (seed 4201)
    for b in (1, 2, 3, 8, 16, 17):
        probes.append(
            _std(
                "c01-batch-%03d" % b,
                "c01-batch-sizes",
                4201,
                _case(
                    "c01-batch-%03d" % b,
                    num_blocks=b, block_size=4, n_heads=2, d_head=2,
                    n_seqs=b, query_len=1, past_lens=[0] * b,
                    tables=[[s] for s in range(b)], seed=4201,
                    note="batch dimension boundary walk",
                ),
                "batch size %d (power-of-two boundaries included)" % b,
            )
        )

    # c02 ragged batch and sequence (seed 4202)
    probes.append(
        _std(
            "c02-ragged-batch",
            "c02-ragged-batch-sequence",
            4202,
            _case(
                "c02-ragged-batch",
                num_blocks=5, block_size=4, n_heads=2, d_head=4,
                n_seqs=4, query_len=1, past_lens=[0, 1, 3, 4],
                tables=[[0], [1], [2], [3, 4]], seed=4202,
                note="unequal contexts incl. zero-length and page edge",
            ),
            "ragged batch: contexts 1, 2, 4, 5 across a page boundary",
        )
    )

    # c03 dtype layout matrix (seed 4203)
    for dt, name in (
        (torch.float32, "f32"),
        (torch.float64, "f64"),
        (torch.float16, "f16"),
        (torch.bfloat16, "bf16"),
    ):
        probes.append(
            _std(
                "c03-dtype-%s" % name,
                "c03-dtype-layout-matrix",
                4203,
                _case(
                    "c03-dtype-%s" % name,
                    num_blocks=6, block_size=4, n_heads=2, d_head=4,
                    n_seqs=2, query_len=3, past_lens=[0, 2],
                    tables=[[0], [1, 2]], dtype=dt, seed=4203,
                    note="dtype matrix entry %s" % name,
                ),
                "supported dtype %s (positive matrix entry)" % name,
            )
        )
    probes.append(
        Probe(
            "c03-int32-cache-attn",
            "c03-dtype-layout-matrix",
            4203,
            "int32 cache: reshape succeeds, attention fails closed (measured)",
            expected_status="ERROR",
            expected_error="same dtype",
            run_case=_int32_run(4203),
        )
    )
    probes.append(
        Probe(
            "c03-k-dtype-mismatch",
            "c03-dtype-layout-matrix",
            4203,
            "float32 k written into a float64 cache must fail closed (measured)",
            expected_status="ERROR",
            expected_error="must match its cache dtype",
            run_case=_k_dtype_mismatch_run(4203),
        )
    )

    # c04 noncontiguous / strided views (seed 4204)
    probes.append(
        _std(
            "c04-noncontig-kv",
            "c04-noncontig-offset-strided-views",
            4204,
            _case(
                "c04-noncontig-kv",
                num_blocks=2, block_size=4, n_heads=2, d_head=4,
                n_seqs=1, query_len=2, past_lens=[2], tables=[[0]], seed=4204,
                note="k/v replaced by noncontiguous strided views",
            ),
            "noncontiguous k/v strided views are accepted (measured)",
            transform=_noncontig_kv,
        )
    )
    probes.append(
        _std(
            "c04-noncontig-q",
            "c04-noncontig-offset-strided-views",
            4204,
            _case(
                "c04-noncontig-q",
                num_blocks=1, block_size=4, n_heads=1, d_head=4,
                n_seqs=1, query_len=2, past_lens=[2], tables=[[0]], seed=4204,
                note="q replaced by a noncontiguous strided view",
            ),
            "noncontiguous q strided view is accepted (measured)",
            transform=_noncontig_q,
        )
    )

    # c05 page-boundary / partial pages (seed 4205)
    for ctx in (3, 4, 5, 7, 8, 9):
        nblocks = -(-ctx // 4)
        probes.append(
            _std(
                "c05-ctx-%02d" % ctx,
                "c05-page-boundary-partial-pages",
                4205,
                _case(
                    "c05-ctx-%02d" % ctx,
                    num_blocks=nblocks, block_size=4, n_heads=1, d_head=4,
                    n_seqs=1, query_len=1, past_lens=[ctx - 1],
                    tables=[[j for j in range(nblocks)]], seed=4205,
                    note="context %d vs page 4" % ctx,
                ),
                "context %d: partial pages, boundary crossing, exact fills"
                % ctx,
            )
        )

    # c06 zero / one / just-over-page (seed 4206)
    probes.append(
        Probe(
            "c06-zero-query",
            "c06-sequence-zero-one-just-over-page",
            4206,
            "zero-length query accepted end-to-end (measured); materialize "
            "cannot express empty slot mappings, so the public API is used "
            "directly (disclosed adaptation)",
            run_case=_zero_query_run(4206),
        )
    )
    probes.append(
        _std(
            "c06-ctx0-tq1",
            "c06-sequence-zero-one-just-over-page",
            4206,
            _case(
                "c06-ctx0-tq1",
                num_blocks=1, block_size=4, n_heads=1, d_head=4,
                n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=4206,
                note="empty past, single query token",
            ),
            "empty past with one query token (measured OK)",
        )
    )
    probes.append(
        _std(
            "c06-just-over-page",
            "c06-sequence-zero-one-just-over-page",
            4206,
            _case(
                "c06-just-over-page",
                num_blocks=2, block_size=4, n_heads=1, d_head=4,
                n_seqs=1, query_len=1, past_lens=[4], tables=[[0, 1]],
                seed=4206,
                note="context exactly one past the page boundary",
            ),
            "context 5 with page 4: first token of the second page",
        )
    )

    # c07 block_size extremes and invalid (seed 4207)
    for bs, tq, past, blocks in (
        (1, 2, 1, 3),
        (2, 2, 2, 2),
        (3, 2, 4, 2),
        (64, 1, 64, 2),
    ):
        probes.append(
            _std(
                "c07-bs-%d" % bs,
                "c07-block-size-extremes-and-invalid",
                4207,
                _case(
                    "c07-bs-%d" % bs,
                    num_blocks=blocks, block_size=bs, n_heads=1, d_head=4,
                    n_seqs=1, query_len=tq, past_lens=[past],
                    tables=[[j for j in range(blocks)]], seed=4207,
                    note="block_size %d" % bs,
                ),
                "block_size %d valid (non-power-of-two measured valid)" % bs,
            )
        )
    probes.append(
        Probe(
            "c07-bs-zero",
            "c07-block-size-extremes-and-invalid",
            4207,
            "block_size=0 must fail closed at reshape_and_cache with "
            "'cache.block_size must be positive' (measured; an earlier calibration variant surfaced the shape-validation path only because its slot count was inconsistent with k; the corrected probe pins the real block_size validation)",
            expected_status="ERROR",
            expected_error="must be positive",
            run_case=_bs_zero_run(4207),
        )
    )
    probes.append(
        Probe(
            "c07-bs-negative",
            "c07-block-size-extremes-and-invalid",
            4207,
            "block_size=-4 must fail closed at cache construction (measured: "
            "torch zeros dimension check)",
            expected_status="ERROR",
            expected_error="non-negative",
            run_case=_bs_negative_run(4207),
        )
    )

    # c08 power-of-two boundaries (seed 4208)
    for ctx in (15, 16, 17, 31, 32, 33, 63, 64, 65):
        nblocks = -(-ctx // 8)
        probes.append(
            _std(
                "c08-ctx-%02d" % ctx,
                "c08-power-of-two-boundaries",
                4208,
                _case(
                    "c08-ctx-%02d" % ctx,
                    num_blocks=nblocks, block_size=8, n_heads=1, d_head=4,
                    n_seqs=1, query_len=1, past_lens=[ctx - 1],
                    tables=[[j for j in range(nblocks)]], seed=4208,
                    note="context %d vs page 8" % ctx,
                ),
                "context %d across the 16/32/64 boundaries (page 8)" % ctx,
            )
        )

    # c09 alignment / pointer offsets (seed 4209)
    probes.append(
        _std(
            "c09-offset-kv",
            "c09-alignment-and-pointer-offsets",
            4209,
            _case(
                "c09-offset-kv",
                num_blocks=1, block_size=4, n_heads=1, d_head=4,
                n_seqs=1, query_len=2, past_lens=[2], tables=[[0]], seed=4209,
                note="k/v replaced by storage-offset contiguous views",
            ),
            "storage-offset contiguous k/v views accepted (measured)",
            transform=_offset_kv,
        )
    )
    probes.append(
        _std(
            "c09-offset-q",
            "c09-alignment-and-pointer-offsets",
            4209,
            _case(
                "c09-offset-q",
                num_blocks=1, block_size=4, n_heads=1, d_head=4,
                n_seqs=1, query_len=2, past_lens=[2], tables=[[0]], seed=4209,
                note="q replaced by a storage-offset contiguous view",
            ),
            "storage-offset contiguous q view accepted (measured)",
            transform=_offset_q,
        )
    )

    # c10 NaN / Inf / subnormal extremes (seed 4210)
    def _spec10(cid: str, note: str) -> Dict[str, Any]:
        return _case(
            cid,
            num_blocks=1, block_size=4, n_heads=1, d_head=4,
            n_seqs=1, query_len=2, past_lens=[2], tables=[[0]], seed=4210,
            note=note,
        )

    probes.append(
        _std(
            "c10-nan-k",
            "c10-nan-inf-subnormal-extremes",
            4210,
            _spec10("c10-nan-k", "finite inputs, NaN injected into k"),
            "NaN injected into k; output equality under allows_nan (the "
            "reference propagates NaN; both sides identical)",
            transform=_nan_k,
            allows_nan=True,
        )
    )
    probes.append(
        _std(
            "c10-inf-k",
            "c10-nan-inf-subnormal-extremes",
            4210,
            _spec10("c10-inf-k", "finite inputs, +Inf injected into k"),
            "+Inf injected into k; output equality under allows_nan (both "
            "sides identical)",
            transform=_inf_k,
            allows_nan=True,
        )
    )
    probes.append(
        _std(
            "c10-subnormal-kv",
            "c10-nan-inf-subnormal-extremes",
            4210,
            _spec10("c10-subnormal-kv", "subnormal values in k and v"),
            "subnormal values in k/v must compare bit-exactly "
            "(allows_nan=False)",
            transform=_subnormal_kv,
        )
    )
    probes.append(
        _std(
            "c10-nan-q",
            "c10-nan-inf-subnormal-extremes",
            4210,
            _spec10("c10-nan-q", "finite inputs, NaN injected into q"),
            "NaN injected into q; output equality under allows_nan (both "
            "sides identical)",
            transform=_nan_q,
            allows_nan=True,
        )
    )

    # c11 determinism / repeat (seed 4211)
    probes.append(
        _std(
            "c11-fresh-cache-repeat",
            "c11-determinism-repeat-and-stream",
            4211,
            _case(
                "c11-fresh-cache-repeat",
                num_blocks=4, block_size=4, n_heads=2, d_head=8,
                n_seqs=2, query_len=3, past_lens=[3, 1],
                tables=[[0, 1], [2]], seed=4211,
                note="fresh cache per execution; runner repeats bitwise",
            ),
            "fresh cache per call; the runner double-runs every probe and "
            "requires byte-identical candidate outputs",
        )
    )

    # c12 capacity / fail-closed (seed 4212)
    probes.append(
        Probe(
            "c12-capacity-overflow",
            "c12-capacity-and-oom-fail-closed",
            4212,
            "a table referencing a physical block beyond capacity must fail "
            "closed in materialize (source-read pin: 'slot out of range'); "
            "allocation-failure paths fail closed by exception construction "
            "- no silent catch exists in the package",
            expected_status="ERROR",
            expected_error="slot out of range",
            build_case=lambda: materialize(
                _case(
                    "c12-capacity-overflow",
                    num_blocks=1, block_size=2, n_heads=1, d_head=2,
                    n_seqs=1, query_len=1, past_lens=[1], tables=[[1]],
                    seed=4212,
                    note="tables reference block 1 but capacity is 1 block",
                )
            ),
            run_case=reference_adapter,
        )
    )

    # c13 reference-oracle mutation detection (seed 4213)
    spec13 = _case(
        "c13-tiny",
        num_blocks=1, block_size=2, n_heads=1, d_head=2,
        n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=4213,
        note="tiny case for mutation-detection probes",
    )
    probes.append(
        Probe(
            "c13-mutation-flip",
            "c13-reference-oracle-mutation",
            4213,
            "one output element flipped on the candidate side: the harness "
            "MUST detect it (this is how the bench proves its compare path "
            "is real)",
            mutation=True,
            build_case=lambda: materialize(dict(spec13)),
            run_case=reference_adapter,
            mutate=_mutate_flip,
        )
    )
    probes.append(
        Probe(
            "c13-mutation-cast",
            "c13-reference-oracle-mutation",
            4213,
            "candidate output silently cast to float64: the harness MUST "
            "detect the dtype change (no cross-dtype casting to pass)",
            mutation=True,
            build_case=lambda: materialize(dict(spec13)),
            run_case=reference_adapter,
            mutate=_mutate_cast,
        )
    )

    return probes


CATEGORIES = 13
NO_CLAIMS = [
    "no performance claims of any kind",
    "no parity claims against any other implementation",
    "no merge recommendation",
    "no hardware coverage claims",
    "timings are observational wall-clock only, never a methodology",
    "no silent skips: every skip is disclosed with a reason",
    "reference-vs-reference unless a candidate adapter is injected; no real "
    "candidate kernel exists yet",
    "the C-1 golden set is never read or written by this bench",
    "nothing here merges or unblocks PR #63",
]
