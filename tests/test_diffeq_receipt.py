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
    DiffEqError,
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
    digest = chain.emit(result.receipt)
    assert len(digest) == 64
    ok, depth, _break = chain.verify()
    assert ok and depth == 1


def test_format_version_constant():
    assert GOLDEN_FORMAT_VERSION == 1
