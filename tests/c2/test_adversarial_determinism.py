# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 adversarial determinism tests.

Every probe is deterministic: repeated full runs must produce byte-identical
reference digests, and the runner's built-in double-run must confirm bitwise
candidate identity.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "torch-ext"))
sys.path.insert(0, str(REPO / "benchmarks" / "adversarial"))

import run as adv_run


def test_digests_stable_across_runs():
    first = adv_run.run_all()
    second = adv_run.run_all()
    d1 = {p["probe_id"]: p["ref_sha256"] for p in first["probes"]}
    d2 = {p["probe_id"]: p["ref_sha256"] for p in second["probes"]}
    assert d1 == d2


def test_candidate_repeat_bitwise_identical():
    report = adv_run.run_all()
    for record in report["probes"]:
        if record["expected_status"] == "PASS":
            assert record["determinism_ok"] is True, record["probe_id"]
