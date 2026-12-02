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
    # r6: the gating comparison target is the LIVE pinned reference on
    # this machine; stored expected bytes are provenance, compared only
    # informationally (a cross-machine mismatch never gates the verdict)
    assert result.receipt["comparison_target"] == "live_pinned_cpu_reference"
    stamp = result.receipt["environment_stamp"]
    assert stamp["torch_version"]
    assert stamp["torch_build_config"]
    assert stamp["golden_vectors_sha256"] == golden.vectors_sha256
    lv = result.receipt["live_vs_stored"]
    assert lv["gating"] is False
    assert lv["status"] in ("match", "mismatch")
    assert result.receipt["environment_stamp_gating"] is False
    ri = result.receipt["reference_identity"]
    assert ri["reference_digest"] == DEFAULT_REFERENCE_DIGEST
    assert ri["reference_id"] == "szl_block_kv._diffeq_vectors.reference_adapter"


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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
        reference_factory=lambda: reference_adapter,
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
    ok, _, mismatches, detail = compare_tensor(a, b)
    assert not ok and "shape" in detail
    assert mismatches is None  # incomparable: documented sentinel, never a fabricated count
    c = torch.zeros(2, 2, dtype=torch.float64)
    ok, _, mismatches, detail = compare_tensor(a, c)
    assert not ok and "dtype" in detail
    assert mismatches is None


def test_compare_empty_tensors():
    ok, max_abs, _, _ = compare_tensor(torch.zeros(0), torch.zeros(0))
    assert ok and max_abs == 0.0


def test_receipt_atomic_no_tmp_left(fresh_golden, tmp_path):
    out, _manifest = fresh_golden
    receipt = {"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS", "x": 1}
    write_receipt(receipt, str(tmp_path / "r.json"))
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# adjudication round-2 regressions (Kimi diff review 2026-12-01)
# ---------------------------------------------------------------------------

def test_nan_allowed_does_not_excuse_finite_mismatch():
    """Defect 1 regression: matching the NaN pattern never excuses differing
    finite values on an allows_nan case."""
    a = torch.tensor([float("nan"), 1.0, 2.0])
    e = torch.tensor([float("nan"), 1.0, 9.0])
    ok, _, mismatches, _detail = compare_tensor(a, e, allows_nan=True)
    assert not ok and mismatches >= 1
    # identical finite values still pass
    ok, max_abs, mismatches, _detail = compare_tensor(a, a.clone(), allows_nan=True)
    assert ok and max_abs == 0.0 and mismatches == 0


def test_severity_monotone_error_not_downgraded(fresh_golden):
    """Defect 2 regression: an early ERROR is never downgraded by a later
    FAIL (and a FAIL is never downgraded by a later PASS)."""
    out, _manifest = fresh_golden
    seen = {"n": 0}

    def flaky(case):
        seen["n"] += 1
        if seen["n"] == 1:
            raise RuntimeError("first case explodes")
        outputs = reference_adapter(case)
        bad = outputs["out"].clone().float()
        bad[..., 0] = bad[..., 0] + 1e-3
        return {"out": bad.to(outputs["out"].dtype)}

    result = run_differential(
        flaky,
        golden_path=str(out),
        candidate_id="error-then-fail",
        reference_factory=lambda: reference_adapter,
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"
    statuses = [c["status"] for c in result.receipt["case_results"]]
    assert statuses[0] == "ERROR"
    assert "FAIL" in statuses or "PASS" in statuses


def test_candidate_mapping_accepted(fresh_golden):
    """Defect 3: the contract says Mapping; a non-dict Mapping of tensors is
    valid candidate output (materialized to dict internally)."""
    import types

    out, _manifest = fresh_golden

    def mapping_candidate(case):
        return types.MappingProxyType(reference_adapter(case))

    result = run_differential(
        mapping_candidate,
        golden_path=str(out),
        candidate_id="mapping-candidate",
        reference_factory=lambda: reference_adapter,
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "PASS"


def test_integer_true_mismatch_count():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([1, 2, 4])
    ok, _, mismatches, _detail = compare_tensor(a, b)
    assert not ok and mismatches == 1
    c = torch.tensor([9, 9, 9])
    ok, _, mismatches, _detail = compare_tensor(a, c)
    assert not ok and mismatches == 3


def test_input_tamper_detected(fresh_golden, tmp_path):
    """Defect 5 regression: mutating an INPUT tensor and re-forging the
    manifest file hash is still caught by the per-case canonical hash
    (params + inputs + expected)."""
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    vectors = tampered / "vectors.pt"
    blob = torch.load(vectors, map_location="cpu", weights_only=True)
    blob["cases"][0]["inputs"]["q"] = blob["cases"][0]["inputs"]["q"] + 0.125
    torch.save(blob, vectors)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    import hashlib as _h

    m["vectors_sha256"] = _h.sha256(vectors.read_bytes()).hexdigest()
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_case_count_drift_detected(fresh_golden, tmp_path):
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    m["case_count"] = m["case_count"] + 1
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_manifest_extra_case_entry_detected(fresh_golden, tmp_path):
    """Defect 6 regression: manifest/vectors case-id SET equality is enforced;
    a stale extra manifest entry is a hard error."""
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    m["cases"]["s99-ghost"] = dict(m["cases"][sorted(m["cases"])[0]])
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_write_receipt_refuses_overwrite(tmp_path):
    """Defect 14 regression: receipts are promotion evidence; a second write
    to the same path is refused, never a silent clobber."""
    path = tmp_path / "r.json"
    write_receipt({"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS"}, str(path))
    with pytest.raises(DiffEqError):
        write_receipt({"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "FAIL"}, str(path))
    import json

    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "PASS"


def test_self_differential_missing_golden_is_error_receipt(tmp_path):
    """Defect 4 regression: no failure path escapes as an uncaught exception;
    a missing golden yields an ERROR GateResult with a receipt."""
    result = self_differential(str(tmp_path / "absent"), output_receipt=str(tmp_path / "err.json"))
    assert result.status == "ERROR"
    assert result.receipt["status"] == "ERROR"
    import json

    on_disk = json.loads((tmp_path / "err.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "ERROR"




def test_simultaneous_failure_categories_all_counted():
    """Round-2 amendment: no early exit hides simultaneous failures - NaN
    pattern, infinity sign, and finite mismatches each contribute their
    count in a single comparison."""
    a = torch.tensor([float("nan"), float("inf"), 1.0])
    e = torch.tensor([1.0, float("-inf"), 2.0])
    ok, _, mismatches, detail = compare_tensor(a, e)
    assert not ok
    assert mismatches == 3  # NaN pattern + inf sign + finite tolerance
    assert "NaN pattern" in detail and "infinity sign" in detail and "finite" in detail


def test_input_metadata_tamper_detected(fresh_golden, tmp_path):
    """Round-2 amendment: manifest input metadata (dtype/shape) is checked
    against the actual tensors even when the canonical hashes still match
    (the hashes cover tensor bytes; the manifest meta is checked separately)."""
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    first = sorted(m["cases"])[0]
    m["cases"][first]["dtypes"]["q"] = "torch.float64"  # forge metadata only
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_params_metadata_tamper_detected(fresh_golden, tmp_path):
    import json as _json
    import shutil

    out, _manifest = fresh_golden
    tampered = tmp_path / "v1"
    shutil.copytree(out, tampered)
    mpath = tampered / "manifest.json"
    m = _json.loads(mpath.read_text(encoding="utf-8"))
    first = sorted(m["cases"])[0]
    m["cases"][first]["params"] = dict(m["cases"][first]["params"], seed=99999)
    mpath.write_text(_json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DiffEqError):
        load_golden(str(tampered))


def test_malformed_manifest_is_diffeq_error_not_traceback(tmp_path):
    """Round-2 amendment: any load failure (malformed JSON, unreadable file)
    is normalized to DiffEqError - the gate never escapes with a raw
    traceback, and self_differential turns it into an ERROR receipt."""
    gdir = tmp_path / "broken"
    gdir.mkdir()
    (gdir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    (gdir / "vectors.pt").write_bytes(b"garbage")
    with pytest.raises(DiffEqError):
        load_golden(str(gdir))
    result = self_differential(str(gdir), output_receipt=str(tmp_path / "err.json"))
    assert result.status == "ERROR"
    assert result.receipt["status"] == "ERROR"




def test_finite_vs_nan_inf_counted_exactly_once():
    """Round-3 amendment: element categories are disjoint - one-sided NaN and
    one-sided infinity are counted ONCE (pattern category), never again as
    finite mismatches."""
    a = torch.tensor([1.0, 2.0])
    e = torch.tensor([float("nan"), float("inf")])
    ok, _, mismatches, detail = compare_tensor(a, e)
    assert not ok
    assert mismatches == 2  # each failing element counted exactly once
    assert "NaN pattern" in detail and "infinity pattern" in detail


def test_identical_infinities_pass_with_zero_diagnostic():
    """Round-3 amendment: matching same-sign infinities are equal and never
    produce NaN diagnostics (both-inf elements are excluded from the finite
    comparison by the disjoint mask)."""
    inf = torch.tensor([float("inf"), 1.0])
    ok, max_abs, mismatches, _detail = compare_tensor(inf, inf.clone())
    assert ok and max_abs == 0.0 and mismatches == 0


def test_write_receipt_fails_closed_without_link(monkeypatch, tmp_path):
    """Round-3 amendment: when atomic no-clobber publication is unavailable
    (os.link unsupported), the gate fails closed - no partial target file,
    no fallback direct write, no stray .tmp."""
    import os as _os

    def _no_link(src, dst):
        raise OSError("link not supported")

    monkeypatch.setattr(_os, "link", _no_link)
    target = tmp_path / "r.json"
    with pytest.raises(DiffEqError):
        write_receipt({"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS"}, str(target))
    assert not target.exists()
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_bfloat16_case_in_committed_golden():
    """Defect 10 regression: every dtype policy entry is exercised by a
    committed golden case (bfloat16 included)."""
    golden = load_golden(str(COMMITTED_GOLDEN))
    ids = {c.case_id for c in golden.cases}
    assert "s15-bfloat16" in ids
    dtypes = {str(c.expected["out"].dtype) for c in golden.cases}
    assert dtypes >= {"torch.float32", "torch.float64", "torch.float16", "torch.bfloat16"}




# ---------------------------------------------------------------------------
# adjudication round-6 regressions (Kimi r6 2026-12-02: live pinned reference)
# ---------------------------------------------------------------------------

def test_stored_mismatch_never_gates_candidate_equals_live(tmp_path):
    """r6: when stored expected bytes come from a different environment
    (simulated drift), a candidate equal to the LIVE reference still PASSES
    and the receipt discloses live_vs_stored=mismatch, gating False."""
    out = tmp_path / "v1"

    def drifted_reference(case):
        outputs = reference_adapter(case)
        bad = outputs["out"].clone().float()
        bad[..., 0] = bad[..., 0] + 1e-3
        return {"out": bad.to(outputs["out"].dtype)}

    generate_vectors(
        reference=drifted_reference,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_dir=str(out),
    )
    result = run_differential(
        reference_adapter,
        golden_path=str(out),
        candidate_id="cross-env-candidate",
        candidate_digest=None,
        reference_factory=lambda: reference_adapter,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "PASS"
    lv = result.receipt["live_vs_stored"]
    assert lv["status"] == "mismatch"
    assert lv["gating"] is False
    assert lv["first_mismatch_case_id"] is not None


def test_candidate_drift_fails_even_when_live_matches_stored(fresh_golden):
    """r6: a candidate that differs from the LIVE reference FAILS even when
    live_vs_stored reads match (same-machine golden)."""
    out, _manifest = fresh_golden

    def wrong(case):
        outputs = reference_adapter(case)
        bad = outputs["out"].clone().float()
        bad[..., 0] = bad[..., 0] + 1e-3
        return {"out": bad.to(outputs["out"].dtype)}

    result = run_differential(
        wrong,
        golden_path=str(out),
        candidate_id="live-drift",
        candidate_digest=None,
        reference_factory=lambda: reference_adapter,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "FAIL"
    assert result.receipt["live_vs_stored"]["status"] == "match"


def test_same_machine_reference_nondeterminism_fails(fresh_golden):
    """r6: the live reference must be deterministic on its own machine; two
    executions that disagree fail the gate closed."""
    out, _manifest = fresh_golden
    calls = {"n": 0}

    def flaky_reference(case):
        outputs = reference_adapter(case)
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            bad = outputs["out"].clone().float()
            bad[..., 0] = bad[..., 0] + 1e-3
            return {"out": bad.to(outputs["out"].dtype)}
        return outputs

    result = run_differential(
        flaky_reference,
        golden_path=str(out),
        candidate_id="nondeterministic-reference",
        candidate_digest=None,
        reference_factory=lambda: flaky_reference,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "FAIL"


def test_reference_factory_failure_is_error(fresh_golden):
    """r6: a reference factory that cannot produce the pinned reference
    fails closed (ERROR), never falls back to stored expected bytes."""
    out, _manifest = fresh_golden

    def broken_factory():
        raise RuntimeError("reference unavailable")

    result = run_differential(
        reference_adapter,
        golden_path=str(out),
        candidate_id="broken-reference-factory",
        candidate_digest=None,
        reference_factory=broken_factory,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
    )
    assert result.status == "ERROR"
    assert all(c["status"] == "ERROR" for c in result.receipt["case_results"])


def test_self_differential_repeat_detects_nondeterminism(fresh_golden, tmp_path):
    """r6: self_differential(repeat=3) executes the pinned reference three
    times per case; any disagreement is fail-closed."""
    out, _manifest = fresh_golden
    calls = {"n": 0}

    def flaky(case):
        outputs = reference_adapter(case)
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            bad = outputs["out"].clone().float()
            bad[..., 0] = bad[..., 0] + 1e-3
            return {"out": bad.to(outputs["out"].dtype)}
        return outputs

    result = self_differential(
        str(out),
        output_receipt=str(tmp_path / "nondet.json"),
        reference_factory=lambda: flaky,
        repeat=3,
    )
    assert result.status in ("FAIL", "ERROR")
