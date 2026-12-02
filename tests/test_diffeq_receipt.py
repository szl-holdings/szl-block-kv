# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-1 gate receipt-discipline tests.

The diffeq receipt is a first-class artifact: schema fields, strict parse
discipline (duplicate JSON keys refused), and ReceiptChain emission with
genesis-anchored digests (SHA3-256, gapless seq, prev links).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

import pytest

from szl_block_kv import ReceiptChain, strict_load_receipts
from szl_block_kv._diffeq import (
    RECEIPT_SCHEMA as DIFFEQ_RECEIPT_SCHEMA,
    GOLDEN_FORMAT_VERSION,
    self_differential,
    write_receipt,
)
from szl_block_kv._diffeq_vectors import DEFAULT_REFERENCE_DIGEST

COMMITTED_GOLDEN = Path(__file__).resolve().parents[1] / "tests" / "golden" / "diffeq" / "v1"


def test_receipt_schema_fields(tmp_path):
    receipt_path = tmp_path / "receipt.json"
    result = self_differential(str(COMMITTED_GOLDEN), output_receipt=str(receipt_path))
    assert result.status == "PASS"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == DIFFEQ_RECEIPT_SCHEMA == "szl.diffeq.receipt.v1"
    assert receipt["status"] == "PASS"
    assert receipt["golden_reference_digest"] == DEFAULT_REFERENCE_DIGEST
    assert receipt["golden_case_count"] >= 10
    assert receipt["golden_vectors_sha256"]
    assert receipt["golden_canonical_stream_sha256"]
    assert receipt["candidate_id"] == "self-reference"
    # r6: live-comparison receipt fields
    assert receipt["comparison_target"] == "live_pinned_cpu_reference"
    assert receipt["environment_stamp"]["torch_version"]
    assert (
        receipt["environment_stamp"]["golden_vectors_sha256"]
        == receipt["golden_vectors_sha256"]
    )
    assert receipt["live_vs_stored"]["status"] in ("match", "mismatch")
    assert receipt["live_vs_stored"]["gating"] is False
    assert receipt["environment_stamp_gating"] is False
    assert receipt["reference_identity"]["reference_digest"] == DEFAULT_REFERENCE_DIGEST
    assert len(receipt["case_results"]) == receipt["golden_case_count"]
    # when_utc parses as ISO-8601
    import datetime

    datetime.datetime.fromisoformat(receipt["when_utc"])


def test_write_receipt_roundtrip(tmp_path):
    receipt = {"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "FAIL", "mismatch_count_total": 3}
    path = tmp_path / "r.json"
    write_receipt(receipt, str(path))
    expected = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode("utf-8")
    assert path.read_bytes() == expected
    assert json.loads(path.read_text(encoding="utf-8")) == receipt


def test_strict_load_refuses_duplicate_keys():
    text = '{"a": 1, "a": 2}'
    with pytest.raises(ValueError):
        strict_load_receipts(text)


def test_strict_load_refuses_nan_constant():
    with pytest.raises(ValueError):
        strict_load_receipts('{"a": NaN}')


def test_strict_load_accepts_clean_record():
    records = strict_load_receipts('{"schema": "%s", "status": "PASS"}' % DIFFEQ_RECEIPT_SCHEMA)
    assert records == [{"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS"}]


def test_receipt_chain_emission_and_verify():
    chain = ReceiptChain()
    assert chain.head() is None
    payload_a = {"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "PASS", "run": 1}
    digest_a = chain.emit(payload_a)
    assert len(digest_a) == 64
    assert chain.head() == digest_a
    payload_b = {"schema": DIFFEQ_RECEIPT_SCHEMA, "status": "FAIL", "run": 2}
    digest_b = chain.emit(payload_b)
    assert digest_b != digest_a
    ok, depth, break_at = chain.verify()
    assert ok is True and depth == 2 and break_at == -1
    # tampering with a row breaks verification (fail-closed detection)
    chain._rows[0]["status"] = "FAIL"
    ok, depth, break_at = chain.verify()
    assert ok is False and break_at == 0


def test_gate_receipt_into_chain(tmp_path):
    receipt_path = tmp_path / "receipt.json"
    result = self_differential(str(COMMITTED_GOLDEN), output_receipt=str(receipt_path))
    assert result.status == "PASS"
    chain = ReceiptChain()
    serialized = json.dumps(result.receipt, sort_keys=True)
    assert "live_pinned_cpu_reference" in serialized
    assert "environment_stamp" in serialized
    digest = chain.emit(result.receipt)
    assert len(digest) == 64
    ok, depth, _break = chain.verify()
    assert ok and depth == 1


def test_format_version_constant():
    assert GOLDEN_FORMAT_VERSION == 1


def test_fail_receipt_strict_json_roundtrip(tmp_path):
    """Defect 8 regression: receipts must be strict-JSON-clean (no Infinity
    or NaN literals) and parse through the estate strict loader."""
    from szl_block_kv._diffeq import run_differential
    from szl_block_kv._diffeq_vectors import reference_adapter

    def wrong(case):
        outputs = reference_adapter(case)
        bad = outputs["out"].clone().float()
        bad[..., 0] = bad[..., 0] + 1e-3
        return {"out": bad.to(outputs["out"].dtype)}

    path = tmp_path / "fail.json"
    result = run_differential(
        wrong,
        golden_path=str(COMMITTED_GOLDEN),
        candidate_id="strict-json-fail",
        reference_factory=lambda: reference_adapter,
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_receipt=str(path),
    )
    assert result.status == "FAIL"
    text = path.read_text(encoding="utf-8")
    assert "Infinity" not in text and "-Infinity" not in text and "NaN" not in text
    records = strict_load_receipts(text)
    assert records[0]["status"] == "FAIL"
    assert records[0]["mismatch_count_total"] >= 1


def test_error_receipt_strict_json(tmp_path):
    """Defect 8 regression: an ERROR receipt (non-finite diagnostics) is
    strict-JSON-clean and round-trips through the strict loader."""
    from szl_block_kv._diffeq import run_differential
    from szl_block_kv._diffeq_vectors import reference_adapter

    def boom(case):
        raise RuntimeError("boom")

    result = run_differential(
        boom,
        golden_path=str(COMMITTED_GOLDEN),
        candidate_id="strict-json-error",
        reference_factory=lambda: reference_adapter,
        candidate_digest=None,
        reference_digest=DEFAULT_REFERENCE_DIGEST,
        output_receipt=str(tmp_path / "err.json"),
    )
    assert result.status == "ERROR"
    text = (tmp_path / "err.json").read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    records = strict_load_receipts(text)
    assert records[0]["status"] == "ERROR"

