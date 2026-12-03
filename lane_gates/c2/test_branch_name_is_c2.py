# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 lane naming gate (runs only on c-2-* lane PRs).

Moved verbatim from tests/c2/test_branch_scope.py. It asserts that a C-2 lane
PR's head ref starts with ``c-2-``. That is a property of lane PRs, so it can
never hold on main (or on any non-lane PR) and must not be collected by the
general ``pytest tests/`` runs (kernel-smoke, base-python-ci). It is run by
.github/workflows/c2-lane-gate.yml, which is gated on a c-2-* head ref, and
guarded by tests/test_lane_gate_wiring.py. It stays hard-failing: no skip or
xfail markers, and the assertions are unchanged.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _git(args, **kwargs):
    return subprocess.run(
        ["git"] + args, cwd=str(REPO), capture_output=True, text=True, **kwargs
    )


def test_branch_name_is_c2():
    head_ref = os.environ.get("GITHUB_HEAD_REF")
    if head_ref:
        assert head_ref.startswith("c-2-"), head_ref
        return
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    assert branch.returncode == 0
    name = branch.stdout.strip()
    if name == "HEAD":
        pytest.skip("detached HEAD (CI merge checkout) without GITHUB_HEAD_REF")
    assert name.startswith("c-2-"), name
