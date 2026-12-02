"""szl-block-kv C-1 golden-vector generator + reference adapter (offline).

The golden set is produced ONLY by the pinned CPU reference implementation
(this package's own PagedCache / reshape_and_cache / paged_attn at the pinned
commit). Generation is deterministic: every random tensor comes from a
per-case torch.Generator(device="cpu"); the global RNG is never used or
mutated. Regenerating at the same reference commit MUST reproduce identical
bytes; the manifest records every hash so drift is detectable.

REFERENCE-CHANGE DISCIPLINE: generate_vectors refuses to overwrite an
existing golden set unless the caller passes approve_reference_change=True -
a reference change is an estate-level event, not a local convenience.

No-claims: this module never imports Triton. v0 has no Triton kernel; the
golden set is reference-only by construction.
"""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import torch

from szl_block_kv import PagedCache, paged_attn, reshape_and_cache
from szl_block_kv._diffeq import (
    GOLDEN_FORMAT_VERSION,
    DiffEqError,
    canonical_case_sha256,
)

#: The pinned szl-block-kv reference commit this golden set is generated against.
DEFAULT_REFERENCE_DIGEST = "b7804eaf77f0c076ec6407adce365f1362c3ccd5"

_STR_TO_DTYPE = {
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
}


def _case(
    case_id: str,
    *,
    num_blocks: int,
    block_size: int,
    n_heads: int,
    d_head: int,
    n_seqs: int,
    query_len: int,
    past_lens: List[int],
    tables: List[List[int]],
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    note: str = "",
) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "n_heads": n_heads,
        "d_head": d_head,
        "n_seqs": n_seqs,
        "query_len": query_len,
        "past_lens": list(past_lens),
        "tables": [list(row) for row in tables],
        "dtype": dtype,
        "seed": seed,
        "note": note,
    }


def build_case_specs() -> List[Dict[str, Any]]:
    """The review-pinned case matrix (v1), per the C-1 design.

    Coverage: minimal/single-element caches, single-page, page-boundary
    crossings, multi-page walks, repeated logical block indices (incl. one
    intentional double-write, pinned honestly), noncontiguous physical pages,
    shuffled pages (mirrors the repo's own contract test), shared physical
    blocks across sequence tables (entry beyond active context), unequal
    multi-sequence batches, multiple head counts, and CPU dtypes float32 /
    float64 / float16 / bfloat16 (every dtype entry of the gate policy has a
    case; complex is deliberately absent as untested). All cases are noncausal:
    the v0 public API defines
    causal positions not at all, so causal=True fails closed and causal=False
    is the only defined path (used by every golden case and by the repo's own
    tests).
    """
    return [
        _case("s01-min-single-element", num_blocks=1, block_size=1, n_heads=1, d_head=1,
              n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=101,
              note="smallest legal cache, single element"),
        _case("s02-tiny", num_blocks=2, block_size=2, n_heads=1, d_head=2,
              n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=102,
              note="tiny single page"),
        _case("s03-single-page", num_blocks=4, block_size=8, n_heads=2, d_head=4,
              n_seqs=2, query_len=3, past_lens=[0, 0], tables=[[0], [1]], seed=103,
              note="two sequences, one page each, within-page"),
        _case("s04-page-boundary-cross", num_blocks=8, block_size=8, n_heads=2, d_head=4,
              n_seqs=1, query_len=4, past_lens=[7], tables=[[0, 1]], seed=104,
              note="context crosses the page boundary at token 8"),
        _case("s05-multi-page", num_blocks=16, block_size=4, n_heads=2, d_head=4,
              n_seqs=1, query_len=2, past_lens=[10], tables=[[0, 1, 2]], seed=105,
              note="context spans three pages exactly"),
        _case("s06-repeated-block-indices", num_blocks=4, block_size=4, n_heads=2, d_head=4,
              n_seqs=1, query_len=2, past_lens=[4], tables=[[0, 0]], seed=106,
              note="logical block 1 repeats physical block 0; slots 0,1 are "
                   "written twice (last write wins) - pinned honestly"),
        _case("s07-noncontiguous-blocks", num_blocks=4, block_size=4, n_heads=1, d_head=4,
              n_seqs=1, query_len=3, past_lens=[5], tables=[[0, 2]], seed=107,
              note="physical page 1 skipped; logical blocks noncontiguous"),
        _case("s08-multi-seq-unequal", num_blocks=12, block_size=4, n_heads=4, d_head=8,
              n_seqs=3, query_len=2, past_lens=[0, 4, 8],
              tables=[[0], [1, 2], [3, 4, 5]], seed=108,
              note="unequal context lengths across the batch"),
        _case("s09-float64", num_blocks=6, block_size=4, n_heads=2, d_head=4,
              n_seqs=2, query_len=3, past_lens=[0, 2], tables=[[0], [1, 2]],
              dtype=torch.float64, seed=109, note="float64 regime"),
        _case("s10-float16", num_blocks=6, block_size=4, n_heads=2, d_head=4,
              n_seqs=2, query_len=3, past_lens=[0, 2], tables=[[0], [1, 2]],
              dtype=torch.float16, seed=110, note="float16 regime"),
        _case("s11-random-multipage", num_blocks=24, block_size=8, n_heads=3, d_head=8,
              n_seqs=2, query_len=5, past_lens=[13, 3], tables=[[0, 1, 2], [3]], seed=111,
              note="larger seeded regime, boundary crossings"),
        _case("s12-wide-heads-deep-cache", num_blocks=32, block_size=4, n_heads=4, d_head=16,
              n_seqs=1, query_len=6, past_lens=[17],
              tables=[[0, 1, 2, 3, 4, 5]], seed=112,
              note="wide heads, six-page deep cache"),
        _case("s13-shuffled-pages", num_blocks=4, block_size=4, n_heads=2, d_head=16,
              n_seqs=1, query_len=8, past_lens=[0], tables=[[2, 0]], seed=113,
              note="physical pages read in shuffled order (mirrors the repo "
                   "shuffled-pages contract test)"),
        _case("s14-shared-block-across-seqs", num_blocks=4, block_size=4, n_heads=1, d_head=4,
              n_seqs=2, query_len=1, past_lens=[0, 0],
              tables=[[0, -1], [1, 0]], seed=114,
              note="block 0 appears in both tables; seq 1's entry sits beyond "
                   "its active context (context_len 1 reads logical block 0 = "
                   "physical 1 only)"),
        _case("s15-bfloat16", num_blocks=6, block_size=4, n_heads=2, d_head=4,
              n_seqs=2, query_len=3, past_lens=[0, 2], tables=[[0], [1, 2]],
              dtype=torch.bfloat16, seed=115,
              note="bfloat16 regime (covers every dtype entry of the gate policy)"),
    ]


def materialize(spec: Dict[str, Any]) -> SimpleNamespace:
    """Turn a case spec into concrete CPU tensors deterministically.

    Every random tensor is drawn from a per-case torch.Generator seeded from
    the spec; the global RNG is never touched.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(spec["seed"]))
    b = int(spec["n_seqs"])
    h = int(spec["n_heads"])
    d = int(spec["d_head"])
    tq = int(spec["query_len"])
    bs = int(spec["block_size"])
    dtype = spec["dtype"]
    past = [int(x) for x in spec["past_lens"]]
    ctx = [p + tq for p in past]
    q = torch.randn(b, h, tq, d, generator=gen, dtype=torch.float32).to(dtype)
    total_kv = sum(ctx)
    k = torch.randn(total_kv, h, d, generator=gen, dtype=torch.float32).to(dtype)
    v = torch.randn(total_kv, h, d, generator=gen, dtype=torch.float32).to(dtype)
    # slot plan: token t of sequence s lands in table[s][t // bs], offset t % bs
    width = max(len(row) for row in spec["tables"])
    block_tables = torch.full((b, width), -1, dtype=torch.long)
    for s, row in enumerate(spec["tables"]):
        for j, blk in enumerate(row):
            block_tables[s, j] = int(blk)
    # fail-closed guard: no -1 padding entry may ever be READ within the
    # active context of its sequence (paddings beyond context are inert)
    for s in range(b):
        for t in range(ctx[s]):
            if int(block_tables[s, t // bs].item()) < 0:
                raise DiffEqError(
                    "case %s reads a -1 padding entry within its active context "
                    "(seq %d, token %d)" % (spec["case_id"], s, t)
                )
    slots: List[int] = []
    double_writes = 0
    seen_slots: set = set()
    for s in range(b):
        for t in range(ctx[s]):
            blk = int(block_tables[s, t // bs].item())
            slot = blk * bs + (t % bs)
            if slot in seen_slots:
                double_writes += 1
            seen_slots.add(slot)
            slots.append(slot)
    slot_mapping = torch.tensor(slots, dtype=torch.long)
    context_lens = torch.tensor(ctx, dtype=torch.long)
    if int(slot_mapping.min().item()) < 0:
        raise DiffEqError("case %s produced a negative slot" % spec["case_id"])
    if int(slot_mapping.max().item()) >= int(spec["num_blocks"]) * bs:
        raise DiffEqError("case %s slot out of range" % spec["case_id"])
    return SimpleNamespace(
        case_id=spec["case_id"],
        inputs={
            "q": q,
            "k": k,
            "v": v,
            "slot_mapping": slot_mapping,
            "block_tables": block_tables,
            "context_lens": context_lens,
        },
        params={
            "case_id": spec["case_id"],
            "num_blocks": int(spec["num_blocks"]),
            "block_size": bs,
            "n_heads": h,
            "d_head": d,
            "n_seqs": b,
            "query_len": tq,
            "past_lens": past,
            "dtype": str(dtype),
            "seed": int(spec["seed"]),
            "double_writes": double_writes,
            "note": spec.get("note", ""),
        },
        allows_nan=False,
    )


def reference_adapter(case: Any) -> Dict[str, torch.Tensor]:
    """Execute the pinned CPU reference implementation for one golden case.

    Uses ONLY the package's public API: PagedCache, reshape_and_cache,
    paged_attn (causal=False, the defined v0 path). Never Triton.
    """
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
    reshape_and_cache(case.inputs["k"], case.inputs["v"], cache, case.inputs["slot_mapping"])
    # defense in depth: refuse to execute if any padding entry would be read
    bs = int(p["block_size"])
    tables = case.inputs["block_tables"]
    lens = case.inputs["context_lens"]
    for s in range(tables.shape[0]):
        for t in range(int(lens[s].item())):
            if int(tables[s, t // bs].item()) < 0:
                raise DiffEqError(
                    "case %s would read a -1 padding entry within context"
                    % case.params.get("case_id")
                )
    out = paged_attn(
        case.inputs["q"],
        cache,
        case.inputs["block_tables"],
        case.inputs["context_lens"],
        causal=False,
    )
    return {"out": out}


def generate_vectors(
    *,
    reference: Callable[[Any], Dict[str, torch.Tensor]],
    reference_digest: str,
    output_dir: str,
    approve_reference_change: bool = False,
) -> Dict[str, Any]:
    """Generate the golden set with the injected reference adapter.

    Writes output_dir/manifest.json + output_dir/vectors.pt. Refuses to
    overwrite an existing golden set unless approve_reference_change=True.
    Returns the manifest dict (including all hashes) for receipts.
    """
    target = os.path.abspath(output_dir)
    manifest_path = os.path.join(target, "manifest.json")
    if os.path.isfile(manifest_path) and not approve_reference_change:
        raise DiffEqError(
            "golden set already exists at %s; pass approve_reference_change=True "
            "(an approved reference change) to regenerate" % target
        )
    os.makedirs(target, exist_ok=True)
    cases_payload: List[Dict[str, Any]] = []
    cases_meta: Dict[str, Any] = {}
    for spec in build_case_specs():
        case = materialize(spec)
        expected = reference(case)
        if not expected:
            raise DiffEqError("case %s produced no expected outputs" % spec["case_id"])
        case_sha = canonical_case_sha256(case.case_id, case.inputs, case.params, expected)
        cases_meta[case.case_id] = {
            "case_sha256": case_sha,
            "input_names": sorted(case.inputs.keys()),
            "output_names": sorted(expected.keys()),
            "dtypes": {
                **{name: str(t.dtype) for name, t in case.inputs.items()},
                **{name: str(t.dtype) for name, t in expected.items()},
            },
            "shapes": {
                **{name: list(t.shape) for name, t in case.inputs.items()},
                **{name: list(t.shape) for name, t in expected.items()},
            },
            "params": case.params,
            "allows_nan": case.allows_nan,
        }
        cases_payload.append(
            {
                "case_id": case.case_id,
                "inputs": case.inputs,
                "expected": expected,
                "allows_nan": case.allows_nan,
                "params": case.params,
            }
        )
    # canonical stream over params + inputs + expected, spec order, sorted names
    from szl_block_kv._diffeq import canonical_tensor_bytes, _params_json

    stream = hashlib.sha256()
    for payload in cases_payload:
        stream.update(_params_json(payload["params"]))
        for name in sorted(payload["inputs"].keys()):
            stream.update(canonical_tensor_bytes(payload["case_id"], name, payload["inputs"][name]))
        for name in sorted(payload["expected"].keys()):
            stream.update(canonical_tensor_bytes(payload["case_id"], name, payload["expected"][name]))
    blob = {
        "reference_digest": reference_digest,
        "cases": cases_payload,
    }
    os.makedirs(target, exist_ok=True)
    vectors_path = os.path.join(target, "vectors.pt")
    with open(vectors_path, "wb") as fh:
        torch.save(blob, fh)
    with open(vectors_path, "rb") as fh:
        vectors_bytes = fh.read()
    vectors_sha = hashlib.sha256(vectors_bytes).hexdigest()
    manifest = {
        "schema": "szl.diffeq.golden.manifest.v1",
        "format_version": GOLDEN_FORMAT_VERSION,
        "reference_digest": reference_digest,
        "torch_version": str(torch.__version__),
        "generator": "szl_block_kv._diffeq_vectors.generate_vectors",
        "case_count": len(cases_payload),
        "vectors_sha256": vectors_sha,
        "canonical_stream_sha256": stream.hexdigest(),
        "cases": cases_meta,
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return manifest
