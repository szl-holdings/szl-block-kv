
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-3 candidate unit + differential tests (torch_paged_attn_v1).

Per the r8 design: the candidate must satisfy the exact adapter contract,
be bit-exact against the LIVE pinned CPU reference for every golden case
and dtype, fail closed exactly like the public contract (causal, malformed
inputs, out-of-range indices), never mutate its inputs, carry no Triton
import / new dependency / reference-paged_attn call / forbidden
substitution in its execution path, and be deterministic under repeated
invocation. The golden case matrix already covers empty/minimal context
lengths, partial final blocks, multi-page walks, noncontiguous and shuffled
physical pages, repeated block indices, shared blocks across sequences,
unequal batches and head-count boundaries across float32/float64/float16/
bfloat16, so bit-exactness is pinned over exactly that measured domain.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "torch-ext"))

from szl_block_kv._diffeq import compare_tensor  # noqa: E402
from szl_block_kv._diffeq_vectors import (  # noqa: E402
    build_case_specs,
    materialize,
    reference_adapter,
)

CANDIDATE_PATH = REPO / "candidates" / "torch_paged_attn_v1.py"
DOC_PATH = REPO / "docs" / "candidates" / "c3_torch_paged_attn_v1.md"


def _load_candidate():
    """Load the candidate module exactly the way the gate CLI loads it."""
    spec = importlib.util.spec_from_file_location("torch_paged_attn_v1", CANDIDATE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cand():
    return _load_candidate()


@pytest.fixture(scope="module")
def adapter(cand):
    return cand.build_candidate_adapter()


@pytest.mark.parametrize("spec", build_case_specs(), ids=lambda s: s["case_id"])
def test_adapter_contract_and_bit_exact_vs_live_reference(adapter, spec):
    case = materialize(spec)
    out = adapter(case)
    # exact output-name contract: exactly one key "out" (e1c913b fail-closed
    # rule: no extra, no renamed, no missing keys)
    assert isinstance(out, dict), "adapter must return a Mapping"
    assert sorted(out.keys()) == ["out"], "adapter outputs must be exactly ['out']"
    ref = reference_adapter(case)
    got = out["out"]
    want = ref["out"]
    assert isinstance(got, torch.Tensor), "adapter output must be a tensor"
    assert got.dtype == want.dtype, "output dtype must match the reference exactly"
    assert got.shape == want.shape, "output shape must match the reference exactly"
    assert got.device.type == want.device.type
    ok, max_abs, mismatch_count, detail = compare_tensor(got, want, allows_nan=case.allows_nan)
    assert ok, "case %s not bit-exact vs live reference: %s" % (spec["case_id"], detail)
    assert max_abs == 0.0, "bit-exact means max_abs exactly 0.0, got %r" % max_abs
    assert mismatch_count == 0


def test_repeated_invocation_bit_identical(adapter):
    for spec in build_case_specs():
        case = materialize(spec)
        first = adapter(case)["out"]
        second = adapter(case)["out"]
        ok, max_abs, _mc, detail = compare_tensor(first, second)
        assert ok and max_abs == 0.0, (
            "same-process nondeterminism in case %s: %s" % (spec["case_id"], detail)
        )


def _tiny_case(cand):
    spec = {
        "case_id": "c3-tiny", "num_blocks": 2, "block_size": 2, "n_heads": 1,
        "d_head": 2, "n_seqs": 1, "query_len": 1, "past_lens": [0],
        "tables": [[0]], "dtype": torch.float32, "seed": 4201, "note": "probe",
    }
    return materialize(spec)


def test_causal_fails_closed_like_public_contract(adapter, cand):
    case = _tiny_case(cand)
    cache = cand.PagedCache(num_blocks=2, block_size=2, n_heads=1, d_head=2)
    cand.reshape_and_cache(case.inputs["k"], case.inputs["v"], cache, case.inputs["slot_mapping"])
    q = case.inputs["q"]
    tables = case.inputs["block_tables"]
    lens = case.inputs["context_lens"]
    from szl_block_kv import paged_attn as reference_paged_attn

    # the reference default (causal=True) fails closed...
    with pytest.raises(NotImplementedError):
        reference_paged_attn(q, cache, tables, lens)
    # ...and the candidate mirrors both the default and the explicit form
    with pytest.raises(NotImplementedError):
        cand.candidate_paged_attn(q, cache, tables, lens)
    with pytest.raises(NotImplementedError):
        cand.candidate_paged_attn(q, cache, tables, lens, causal=True)
    # and the defined path still works
    out = cand.candidate_paged_attn(q, cache, tables, lens, causal=False)
    ref = reference_paged_attn(q, cache, tables, lens, causal=False)
    ok, max_abs, _mc, _det = compare_tensor(out, ref)
    assert ok and max_abs == 0.0


@pytest.mark.parametrize(
    "variant", [
        "float_block_tables", "wrong_context_batch", "context_beyond_capacity",
        "negative_context", "page_out_of_range", "negative_active_page",
        "rank1_block_tables",
    ],
)
def test_fail_closed_mirrors_reference_validation(adapter, cand, variant):
    case = _tiny_case(cand)
    q = case.inputs["q"]
    tables = case.inputs["block_tables"]
    lens = case.inputs["context_lens"]
    cache = cand.PagedCache(num_blocks=2, block_size=2, n_heads=1, d_head=2)
    cand.reshape_and_cache(case.inputs["k"], case.inputs["v"], cache, case.inputs["slot_mapping"])
    from szl_block_kv import paged_attn as reference_paged_attn

    bad = {
        "float_block_tables": (q, cache, tables.to(torch.float32), lens),
        "wrong_context_batch": (q, cache, tables, torch.tensor([1, 1])),
        "context_beyond_capacity": (q, cache, torch.tensor([[0, 1, 2]]), torch.tensor([7])),
        "negative_context": (q, cache, tables, torch.tensor([-1])),
        "page_out_of_range": (q, cache, torch.tensor([[5]]), torch.tensor([1])),
        "negative_active_page": (q, cache, torch.tensor([[-1]]), torch.tensor([1])),
        "rank1_block_tables": (q, cache, torch.tensor([0]), lens),
    }[variant]
    with pytest.raises(ValueError):
        reference_paged_attn(*bad, causal=False)
    with pytest.raises(ValueError):
        cand.candidate_paged_attn(*bad, causal=False)


def test_candidate_never_mutates_inputs(adapter):
    for spec in build_case_specs():
        case = materialize(spec)
        before = {name: t.clone() for name, t in case.inputs.items()}
        adapter(case)
        for name, snapshot in before.items():
            ok, _ma, _mc, _det = compare_tensor(case.inputs[name], snapshot)
            assert ok, "candidate mutated input %s in case %s" % (name, spec["case_id"])


def test_source_hygiene_no_forbidden_ops_or_reference_calls(cand):
    src = CANDIDATE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported_modules.add(node.module or "")
    for name in imported_modules:
        assert "triton" not in name.lower(), "candidate must never import Triton"
    szl_imports = {
        node for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "szl_block_kv"
    }
    assert szl_imports, "candidate must import the pinned reference setup"
    imported_names = set()
    for node in szl_imports:
        imported_names.update(alias.name for alias in node.names)
    # only the allowed setup: never the reference attention itself
    assert imported_names == {"PagedCache", "reshape_and_cache"}
    sdpa_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        attr = getattr(func, "attr", None) or (func.id if isinstance(func, ast.Name) else None)
        assert attr not in ("einsum", "bmm", "matmul", "double"), (
            "forbidden substitution in candidate execution path: %s" % attr
        )
        assert attr != "paged_attn", "candidate must not call the reference paged_attn"
        assert attr not in ("_gather_kv",), "candidate must not call the reference private gather"
        if attr == "scaled_dot_product_attention":
            sdpa_calls += 1
    assert sdpa_calls == 1, (
        "the candidate must make exactly one attention call - the SAME "
        "F.scaled_dot_product_attention primitive as the reference (the r8 "
        "escape clause: identical operation sequence, verified bit-exact)"
    )


BANNED_CLAIM_TERMS = ["faster", "speedup", "speed-up", "speed up", "outperform", "outperforms"]


def test_candidate_sources_carry_no_claim_language(cand):
    for path in (CANDIDATE_PATH, DOC_PATH):
        text = path.read_text(encoding="utf-8").lower()
        for banned in BANNED_CLAIM_TERMS:
            assert banned not in text, "%s contains banned term %r" % (path.name, banned)


def test_candidate_doc_is_present_and_honest(cand):
    text = DOC_PATH.read_text(encoding="utf-8")
    assert cand.CANDIDATE_ID in text, "doc must name the candidate id"
    assert "build_candidate_adapter" in text, "doc must name the factory"
    assert "--candidate-digest" in text, "doc must instruct digest measurement"
    assert "propose-only" in text.lower(), "doc must state the propose-only policy"
    assert "PR #64" in text, "doc must disclose the stacked dependency on PR #64"
    assert "bit-exact" in text.lower()
