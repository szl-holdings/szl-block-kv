# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Guards the relocation of the C-3 lane naming/scope gate.

test_c3_branch_name_and_scope lives in lane_gates/c3/ (outside tests/, so the
general runs never collect it) and is run by .github/workflows/c3-lane-gate.yml
on c-3-* lane PRs only. Same pattern and guarantees as
tests/test_lane_gate_wiring.py for the C-2 lane.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LANE_TEST = REPO / "lane_gates" / "c3" / "test_branch_name_is_c3.py"
LANE_WORKFLOW = REPO / ".github" / "workflows" / "c3-lane-gate.yml"
OLD_HOME = REPO / "tests" / "test_c3_diffeq_gate_candidate.py"


def _run_lane_gate(head_ref):
    env = dict(os.environ)
    env["GITHUB_HEAD_REF"] = head_ref
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(LANE_TEST)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120,
    )


def test_c3_lane_gate_lives_outside_tests_dir():
    assert LANE_TEST.is_file()
    assert "tests" not in LANE_TEST.relative_to(REPO).parts
    assert "def test_c3_branch_name_and_scope" in LANE_TEST.read_text(encoding="utf-8")
    assert "def test_c3_branch_name_and_scope" not in OLD_HOME.read_text(encoding="utf-8")


def test_c3_lane_gate_still_fails_for_head_ref_outside_lane():
    for bad in ("main", "fix/anything", "c-2-lane", "c3-missing-dash"):
        result = _run_lane_gate(bad)
        assert result.returncode != 0, (bad, result.stdout)
        assert "1 failed" in result.stdout, (bad, result.stdout)


def test_c3_lane_gate_accepts_c3_head_ref():
    result = _run_lane_gate("c-3-some-lane")
    assert result.returncode == 0, result.stdout
    assert "1 failed" not in result.stdout, result.stdout


def test_c3_lane_gate_is_not_softened():
    src = LANE_TEST.read_text(encoding="utf-8")
    assert 'assert head_ref.startswith("c-3-"), head_ref' in src
    assert 'assert name.startswith("c-3-"), name' in src
    assert not re.search(r"@pytest\.mark\.(skip|skipif|xfail)", src)
    assert "pytest.xfail" not in src


def test_c3_lane_workflow_runs_gate_only_on_c3_lane_and_hard_fails():
    wf = LANE_WORKFLOW.read_text(encoding="utf-8")
    assert "if: startsWith(github.head_ref, 'c-3-')" in wf
    assert "pytest lane_gates/c3 " in wf
    for softener in ("continue-on-error", "|| true", "--deselect", "-k ", "xfail", "--co"):
        assert softener not in wf, softener
