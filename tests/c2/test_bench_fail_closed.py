# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 bench fail-closed tests.

A failing probe must produce a nonzero exit and a written report; the C-1
golden set must be byte-identical before and after any bench run (the bench
never touches it).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "torch-ext"))
sys.path.insert(0, str(REPO / "benchmarks" / "adversarial"))

import cases as adv_cases
import run as adv_run

GOLDEN_FILES = [
    "tests/golden/diffeq/v1/manifest.json",
    "tests/golden/diffeq/v1/vectors.pt",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _injected_bad_probe():
    tiny = adv_cases._case(
        "t-failclosed",
        num_blocks=1, block_size=2, n_heads=1, d_head=2,
        n_seqs=1, query_len=1, past_lens=[0], tables=[[0]], seed=4243,
    )
    return adv_cases.Probe(
        "zz-injected-fail",
        "zz-test-only",
        4243,
        "test-only probe: candidate differs from reference by construction",
        build_case=lambda: adv_cases.materialize(tiny),
        mutate=lambda outs: {"out": outs["out"] + 1.0},
    )


def test_injected_failure_is_nonzero_and_reported():
    report = adv_run.run_all(catalog=adv_cases.build_catalog() + [_injected_bad_probe()])
    assert report["all_pass"] is False
    assert report["statuses"]["FAIL"] >= 1
    record = next(r for r in report["probes"] if r["probe_id"] == "zz-injected-fail")
    assert record["observed"] == "FAIL"
    assert record["error"], "the failure reason must be recorded, never silent"


def test_cli_writes_report_and_exits_zero(tmp_path):
    out = tmp_path / "bench.json"
    rc = adv_run.main(["--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["all_pass"] is True
    assert data["probe_count"] == 49


def test_cli_failure_writes_report_and_exits_nonzero(tmp_path):
    out = tmp_path / "bench-fail.json"
    original = adv_run.run_all

    def _failing_run_all(**kwargs):
        report = original(**kwargs)
        report["all_pass"] = False
        report["statuses"]["FAIL"] = report["statuses"].get("FAIL", 0) + 1
        report["probes"][0]["observed"] = "FAIL"
        report["probes"][0]["ok"] = False
        return report

    adv_run.run_all = _failing_run_all
    try:
        rc = adv_run.main(["--out", str(out)])
    finally:
        adv_run.run_all = original
    assert rc == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["all_pass"] is False


def test_golden_set_untouched_by_bench():
    before = {rel: _sha(REPO / rel) for rel in GOLDEN_FILES}
    adv_run.run_all()
    after = {rel: _sha(REPO / rel) for rel in GOLDEN_FILES}
    assert before == after


def test_candidate_output_names_must_match_reference(monkeypatch):
    # Synthetic scalars isolate mapping admission from the tensor comparator.
    monkeypatch.setattr(adv_run, "_digest", lambda _id, values: repr(sorted(values.items())))
    monkeypatch.setattr(
        adv_run, "compare_tensor",
        lambda a, b, **_kw: (a == b, 0.0 if a == b else 1.0, int(a != b), None),
    )
    probe = adv_cases.Probe(
        "names", "test-only", 1, "synthetic output mapping",
        build_case=lambda: None, run_case=lambda _: {"out": 1},
    )
    exact = {"out": 1}
    extra = {"out": 1, "unexpected": 2}
    missing = {}
    for first, second in ((exact, exact), (extra, extra), (extra, exact),
                          (exact, extra), (missing, exact), (exact, missing)):
        outputs = iter((first, second))
        record = adv_run._run_probe(probe, lambda _: next(outputs))
        expected = first == exact and second == exact
        assert record["ok"] is expected
        if not expected:
            assert record["error"] == "candidate output names do not match the pinned reference"
