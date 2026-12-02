# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 no-claims lint tests.

The bench and candidate-mode docs must contain no performance-claim
language, and the rendered report must carry the mandatory caveat header
with no timing ratios anywhere.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "torch-ext"))
sys.path.insert(0, str(REPO / "benchmarks" / "adversarial"))

import report as adv_report
import run as adv_run

BANNED_SUBSTRINGS = [
    "faster",
    "speedup",
    "speed-up",
    "speed up",
    "outperform",
    "outperforms",
]

SCAN_TARGETS = sorted(
    [p for p in (REPO / "benchmarks" / "adversarial").glob("*") if p.suffix in (".py", ".md")]
    + [REPO / "docs" / "candidate-mode.md"]
)


def test_no_claim_language_in_bench_sources():
    assert SCAN_TARGETS, "scan targets must resolve"
    for path in SCAN_TARGETS:
        text = path.read_text(encoding="utf-8").lower()
        for banned in BANNED_SUBSTRINGS:
            assert banned not in text, "%s contains banned term %r" % (path.name, banned)


def test_report_carries_mandatory_caveat_header():
    markdown = adv_report.render(adv_run.run_all())
    assert "CAVEAT" in markdown
    assert "observational" in markdown.lower()
    assert "not comparable across runs or machines" in markdown


def test_report_contains_no_timing_ratios():
    markdown = adv_report.render(adv_run.run_all())
    assert "ratio" not in markdown.lower()
    assert not re.search(r"\b\d+(?:\.\d+)?x\b", markdown), (
        "no Nx-style multiplier may appear in a bench report"
    )


def test_no_claims_block_present_in_report():
    report = adv_run.run_all()
    assert report["no_claims"], "the binding non-claims block must be present"
    joined = " ".join(report["no_claims"]).lower()
    assert "no performance claims" in joined
    assert "observational" in joined
