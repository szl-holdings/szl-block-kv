# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 adversarial bench correctness tests.

The full catalog must run and every probe must meet its pinned expectation
(measured, never invented). Negative probes must raise their pinned errors;
mutation probes must be DETECTED.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "torch-ext"))
sys.path.insert(0, str(REPO / "benchmarks" / "adversarial"))

import pytest

import cases as adv_cases
import run as adv_run

EXPECTED_PROBES = 49
EXPECTED_CATEGORIES = 13


def test_catalog_shape():
    catalog = adv_cases.build_catalog()
    assert len(catalog) == EXPECTED_PROBES
    categories = {p.category for p in catalog}
    assert len(categories) == EXPECTED_CATEGORIES
    ids = [p.probe_id for p in catalog]
    assert len(set(ids)) == len(ids), "probe ids must be unique"
    seeds = {p.seed for p in catalog}
    assert seeds == set(range(4201, 4214))


def test_full_catalog_passes():
    report = adv_run.run_all()
    assert report["all_pass"] is True
    assert report["statuses"]["FAIL"] == 0
    assert report["probe_count"] == EXPECTED_PROBES
    assert report["category_count"] == EXPECTED_CATEGORIES


def test_error_probes_raise_pinned_messages():
    error_probes = [p for p in adv_cases.build_catalog() if p.expected_status == "ERROR"]
    assert error_probes, "catalog must contain negative probes"
    for probe in error_probes:
        assert probe.expected_error, "ERROR probes must pin a message substring"
        with pytest.raises(Exception) as excinfo:
            probe.execute()
        assert probe.expected_error.lower() in str(excinfo.value).lower(), probe.probe_id


def test_mutation_probes_detected():
    report = adv_run.run_all()
    mutation_records = [r for r in report["probes"] if r["mutation_probe"]]
    assert len(mutation_records) == 2
    for record in mutation_records:
        assert record["observed"] == "PASS", record["probe_id"]
        assert record["mutation_detected"] is True, record["probe_id"]


def test_passive_negative_never_relabeled():
    """A PASS probe whose candidate output differs must FAIL, not ERROR."""
    catalog = adv_cases.build_catalog()
    tiny = adv_cases._case(
        "t-relabeled",
        num_blocks=1, block_size=2, n_heads=1, d_head=2,
        n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=4242,
    )
    bad = adv_cases.Probe(
        "zz-relabeled-check",
        "zz-test-only",
        4242,
        "test-only probe: candidate differs from reference by construction",
        build_case=lambda: adv_cases.materialize(tiny),
        mutate=lambda outs: {"out": outs["out"] + 1.0},
    )
    report = adv_run.run_all(catalog=catalog + [bad])
    assert report["all_pass"] is False
    record = next(r for r in report["probes"] if r["probe_id"] == "zz-relabeled-check")
    assert record["observed"] == "FAIL", "a real difference is FAIL, never ERROR"
    assert record["ok"] is False
