# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-1 differential-equivalence gate tests.

Covers the gate itself: self-differential must be PASS with max_abs exactly
0.0, wrong candidates must FAIL (never relabeled), contract violations and
golden tampering must be ERROR (fail-closed), and the committed golden set
must load and self-verify.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

import pytest
import torch

from szl_block_kv._diffeq import (
    CANDIDATE_SELF_REFERENCE,
    RECEIPT_SCHEMA as DIFFEQ_RECEIPT_SCHEMA,
    DiffEqError,
    compare_tensor,
    load_golden,
    run_differential,
    self_differential,
    write_receipt,
)
from szl_block_kv._diffeq_vectors import (
    DEFAULT_REFERENCE_DIGEST,
    generate_vectors,
    reference_adapter,
)

COMMITTED_GOLDEN = Path(__file__).resolve().parents[1] / "tests" / "golden" / "diffeq" / "v1"


@pytest.fixture(scope="module")
def fresh_golden(tmp_path_factory):
    out = tmp_path_factory.mktemp("diffeq-golden") / "v1"
    manifest = generate_vectors(
        reference=reference_adapter,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_dir=str(out),
    )
    return out, manifest


def test_self_reference_pass_exact_zero(fresh_golden):
    out, _manifest = fresh_golden
    result = self_differential(str(out), output_receipt=str(out / "self-receipt.json"))
    assert result.status == "PASS"
    assert result.receipt["candidate_id"] == CANDIDATE_SELF_REFERENCE
    for case in result.receipt["case_results"]:
        assert case["status"] == "PASS"
        assert case["max_abs"] == 0.0
        assert case["mismatch_count"] == 0


def test_committed_golden_loads_and_self_passes():
    assert COMMITTED_GOLDEN.is_dir(), "committed golden set must exist at tests/golden/diffeq/v1"
    golden = load_golden(str(COMMITTED_GOLDEN))
    assert golden.reference_digest == DEFAULT_REFERENCE_DIGEST
    assert golden.manifest["format_version"] == 1
    assert len(golden.cases) >= 10
    result = self_differential(str(COMMITTED_GOLDEN))
    assert result.status == "PASS"
    assert all(c["max_abs"] == 0.0 for c in result.receipt["case_results"])


def test_generation_deterministic(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    m1 = generate_vectors(reference=reference_adapter, reference_digest=DEFAULT_REFERENCE_DIGEST, output_dir=str(a))
    m2 = generate_vectors(reference=reference_adapter, reference_digest=DEFAULT_REFERENCE_DIGEST, output_dir=str(b))
    assert m1 == m2
    assert m1["vectors_sha256"] == m2["vectors_sha256"]
    assert m1["canonical_stream_sha256"] == m2["canonical_stream_sha256"]


def test_generator_refuses_overwrite(tmp_path):
    out = tmp_path / "v1"
    generate_vectors(reference=reference_adapter, reference_digest=DEFAULT_REFERENCE_DIGEST, output_dir=str(out))
    with pytest.raises(DiffEqError):
        generate_vectors(reference=reference_adapter, reference_digest=DEFAULT_REFERENCE_DIGEST, output_dir=str(out))
    # explicit approval regenerates (reference-change discipline is opt-in)
    m = generate_vectors(
        reference=reference_adapter,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_dir=str(out),
        approve_reference_change=True,
    )
    assert m["case_count"] >= 10


def test_wrong_candidate_fails_and_is_not_relabeled(fresh_golden, tmp_path):
    out, _manifest = fresh_golden
    receipt_path = tmp_path / "fail-receipt.json"

    def wrong(case):
        outputs = reference_adapter(case)
        out_t = outputs["out"]
        bad = out_t.clone()
        bad = bad.float()
        bad[..., 0] = bad[..., 0] + 1e-3
        return {"out": bad.to(out_t.dtype)}

    result = run_differential(
        wrong,
        golden_path=str(out),
        candidate_id="wrong-epsilon",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_receipt=str(receipt_path),
    )
    assert result.status == "FAIL"
    assert result.receipt["status"] == "FAIL"  # measured, never relabeled
    assert result.receipt["mismatch_count_total"] >= 1
    failing = [c for c in result.receipt["case_results"] if c["status"] == "FAIL"]
    assert failing, "an epsilon-perturbed candidate must fail at least one case"
    import json

    on_disk = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert on_disk["status"] == "FAIL"  # persisted verdict is the measured one


def test_raising_candidate_is_error(fresh_golden):
    out, _manifest = fresh_golden

    def boom(case):
        raise RuntimeError("candidate exploded")

    result = run_differential(
        boom,
        golden_path=str(out),
        candidate_id="raising",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"
    assert result.receipt["status"] == "ERROR"
    assert all(c["status"] == "ERROR" for c in result.receipt["case_results"])


def test_candidate_missing_output_name_is_error(fresh_golden):
    out, _manifest = fresh_golden

    def incomplete(case):
        reference_adapter(case)
        return {}

    result = run_differential(
        incomplete,
        golden_path=str(out),
        candidate_id="missing-output",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"


def test_candidate_extra_output_name_is_error(fresh_golden):
    out, _manifest = fresh_golden

    def extra(case):
        outputs = reference_adapter(case)
        outputs["stray"] = torch.zeros(1)
        return outputs

    result = run_differential(
        extra,
        golden_path=str(out),
        candidate_id="extra-output",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"


def test_no_cross_dtype_casting_to_pass(fresh_golden):
    out, _manifest = fresh_golden

    def upcast(case):
        outputs = reference_adapter(case)
        return {"out": outputs["out"].to(torch.float64)}

    result = run_differential(
        upcast,
        golden_path=str(out),
        candidate_id="upcast",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "FAIL"


def test_wrong_reference_digest_is_error(fresh_golden):
    out, _manifest = fresh_golden
    result = run_differential(
        reference_adapter,
        golden_path=str(out),
        candidate_id="digest-mismatch",
        candidate_digest=None,
        reference_digest="0" * 40,
    )
    assert result.status == "ERROR"
    assert "reference digest mismatch" in result.receipt["error"]


def test_missing_golden_is_error(tmp_path):
    result = run_differential(
        reference_adapter,
        golden_path=str(tmp_path / "nope"),
        candidate_id="missing-golden",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"


def test_tampered_vectors_file_is_error(fresh_golden, tmp_path):
    out, _manifest = fresh_golden
    import shutil

    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    vectors = tampered / "vectors.pt"
    raw = bytearray(vectors.read_bytes())
    raw[-1] ^= 0x01
    vectors.write_bytes(bytes(raw))
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))
    result = run_differential(
        reference_adapter,
        golden_path=str(tampered),
        candidate_id="tampered-vectors",
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"


def test_tampered_manifest_case_sha_is_error(fresh_golden, tmp_path):
    out, manifest = fresh_golden
    import json as _json
    import shutil

    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    first = sorted(m["cases"].keys())[0]
    m["cases"][first]["case_sha256"] = "0" * 64
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_tampered_canonical_stream_is_error(fresh_golden, tmp_path):
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    m["canonical_stream_sha256"] = "f" * 64
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_golden_format_version_guard(fresh_golden, tmp_path):
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    m["format_version"] = 99
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


# ---------------------------------------------------------------------------
# compare_tensor unit coverage
# ---------------------------------------------------------------------------

def test_compare_identical_floats():
    t = torch.randn(3, 4)
    ok, max_abs, mismatches, detail = compare_tensor(t, t.clone())
    assert ok and max_abs == 0.0 and mismatches == 0


def test_compare_single_ulp_fails():
    t = torch.randn(8, dtype=torch.float32)
    u = t.clone()
    u[3] = torch.nextafter(u[3], torch.tensor(float("inf"), dtype=torch.float32))
    ok, max_abs, mismatches, detail = compare_tensor(u, t)
    assert not ok
    assert mismatches == 1
    assert max_abs > 0.0


def test_compare_integers_exact():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([1, 2, 3])
    ok, _, _, _ = compare_tensor(a, b)
    assert ok
    b2 = torch.tensor([1, 2, 4])
    ok, _, mismatches, _ = compare_tensor(a, b2)
    assert not ok and mismatches == 1


def test_compare_nan_rules():
    nan = torch.tensor(float("nan"))
    ok, _, _, _ = compare_tensor(nan, nan.clone(), allows_nan=True)
    assert ok
    ok, _, _, _ = compare_tensor(nan, nan.clone(), allows_nan=False)
    assert not ok
    one = torch.tensor(1.0)
    ok, _, _, _ = compare_tensor(nan, one)
    assert not ok  # NaN vs number never equal


def test_compare_infinities():
    inf = torch.tensor(float("inf"))
    ok, _, _, _ = compare_tensor(inf, inf.clone())
    assert ok  # same-sign infinities are equal
    neg = torch.tensor(float("-inf"))
    ok, _, mismatches, _ = compare_tensor(inf, neg)
    assert not ok and mismatches == 1


def test_compare_shape_and_dtype_mismatch():
    a = torch.zeros(2, 2)
    b = torch.zeros(4)
    ok, _, _, detail = compare_tensor(a, b)
    assert not ok and "shape" in detail
    c = torch.zeros(2, 2, dtype=torch.float64)
    ok, _, _, detail = compare_tensor(a, c)
    assert not ok and "dtype" in detail


def test_compare_empty_tensors():
    ok, max_abs, _, _ = compare_tensor(torch.zeros(0), torch.zeros(0))
    assert ok and max_abs == 0.0


def test_receipt_atomic_no_tmp_left(fresh_golden, tmp_path):
    out, _manifest = fresh_golden
    receipt = {"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS", "x": 1}
    write_receipt(receipt, str(tmp_path / "r.json"))
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
