# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-3 lane naming and scope gate (runs only on c-3-* lane PRs).

Moved verbatim from tests/test_c3_diffeq_gate_candidate.py
(test_c3_branch_name_and_scope). It asserts that a C-3 lane PR's head ref
starts with ``c-3-`` and that the lane only changes its disclosed scope. That
is a property of lane PRs, so it can never hold on main and must not be
collected by the general ``pytest tests/`` runs. It is run by the
c3-lane-gate job in .github/workflows/c2-lane-gate.yml (gated on a c-3-*
head ref) and guarded by tests/test_lane_gate_wiring.py. It stays
hard-failing: no skip or xfail markers added, assertions unchanged.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
C3_ALLOWED_PREFIXES = (
    "candidates/",
    "docs/candidates/",
    "tests/test_c3_",
)


def _git(args):
    return subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True)


def test_c3_branch_name_and_scope():
    head_ref = os.environ.get("GITHUB_HEAD_REF")
    if head_ref:
        assert head_ref.startswith("c-3-"), head_ref
    else:
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
        name = branch.stdout.strip() if branch.returncode == 0 else ""
        if name == "HEAD":
            pytest.skip("detached HEAD without GITHUB_HEAD_REF")
        assert name.startswith("c-3-"), name
    ref = _git(["rev-parse", "--verify", "origin/c-2-adversarial-docs"])
    if ref.returncode != 0:
        pytest.skip(
            "origin/c-2-adversarial-docs unavailable (shallow CI checkout); "
            "the C-1 file-hash pins are still enforced by test_c1_core_file_pins_preserved"
        )
    diff = _git(["diff", "--name-only", "origin/c-2-adversarial-docs"])
    assert diff.returncode == 0
    changed = [line for line in diff.stdout.splitlines() if line]
    untracked = _git(["ls-files", "--others", "--exclude-standard"])
    assert untracked.returncode == 0
    changed += [line for line in untracked.stdout.splitlines() if line]
    assert changed, "C-3 must change at least its own files"
    for path in changed:
        allowed = any(path.startswith(prefix) for prefix in C3_ALLOWED_PREFIXES) or path == "tests/c2/test_branch_scope.py"
        assert allowed, "out-of-scope change on the C-3 lane: %s" % path
