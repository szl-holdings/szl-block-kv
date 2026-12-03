# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 branch-scope tests (stacked-lane honesty).

C-2 is a stacked lane on top of c-1-diffeq-gate: the C-1 core files and the
golden set must be byte-identical to the C-1 head (pinned sha256 below,
cross-checked against the golden manifest), and every changed path must stay
inside the disclosed C-2 scope. Git-based checks are skipped with a printed
reason when the checkout is too shallow to answer them (CI fetch-depth 1);
the file-hash pins are always enforced.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "torch-ext"))
sys.path.insert(0, str(REPO / "benchmarks" / "adversarial"))

import pytest

# Byte-exact pins of the C-1 head (50ccc20da17c9a152fc8490fccb8d3717e83ec11).
# The manifest pin is the exact committed LF blob, verified against CI.
# The vectors.pt pin equals the golden manifest's vectors_sha256
# (6df94671cf0fbe07d1cb7a83a6e037c6174e076467715c9a5cabb79c467730d5).
C1_FILE_PINS = {
    "torch-ext/szl_block_kv/_diffeq.py":
        "698536be33614abd9d63c897479726c3aeab0cbfb60b68a24faea8ee66a018e4",
    "torch-ext/szl_block_kv/_diffeq_vectors.py":
        "aee1e53ff23023abe3a40a5bd517786a8a57cf5e66f9b7b18cb0ce35be7cb16e",
    "scripts/run_diffeq_gate.py":
        "40080088c65f024bafc9ffb82f8fc9daf11f68946c97092ec81e4b1ef558a9c6",
    "scripts/generate_diffeq_vectors.py":
        "cfb6e67d958ef8506f864e191fc6a314155b971fcecd88c730d8537e76ae41e3",
    "tests/test_diffeq_gate.py":
        "2ee587a76d65465cb999911bc8f260d27ce13242c140f5d7df8ced438e6051dc",
    "tests/test_diffeq_receipt.py":
        "1cea58e5804d4553136c411fdf46b3a496ed45e557dcec944cfce6c0e1441f0e",
    "tests/golden/diffeq/v1/manifest.json":
        "010cd0708e68b6abcfcb84667ccaebaef0f78f4247c17b3230ed26f569b18645",
    "tests/golden/diffeq/v1/vectors.pt":
        "6df94671cf0fbe07d1cb7a83a6e037c6174e076467715c9a5cabb79c467730d5",
    ".github/workflows/diffeq-gate.yml":
        "0e0a944a7171f24f8b58d66e3730d649b73f41444580bc6019d16cff73f22b67",
}

ALLOWED_CHANGES = (
    "docs/candidate-mode.md",
    "benchmarks/adversarial/",
    "tests/c2/",
)


def _sha(path: Path) -> str:
    # Byte-exact: never normalize either text or binary fixtures.
    # Use a byte-preserving (core.autocrlf=false) checkout on Windows.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args, **kwargs):
    return subprocess.run(
        ["git"] + args, cwd=str(REPO), capture_output=True, text=True, **kwargs
    )


def test_c1_core_files_unmodified():
    for rel, want in C1_FILE_PINS.items():
        path = REPO / rel
        assert path.is_file(), "C-1 core file missing: %s" % rel
        got = _sha(path)
        assert got == want, "C-1 core file modified (zero-stomp rule): %s" % rel


@pytest.mark.parametrize("rel,original", [
    ("tests/golden/diffeq/v1/manifest.json", b'{"synthetic":true}\n'),
    ("tests/golden/diffeq/v1/vectors.pt", b"\x00\xff\n\x01"),
])
@pytest.mark.parametrize("variant", ["crlf", "content", "missing"])
def test_zero_stomp_rejects_changed_bytes(tmp_path, monkeypatch, rel, original, variant):
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    monkeypatch.setitem(globals(), "C1_FILE_PINS", {
        rel: hashlib.sha256(original).hexdigest(),
    })
    test_c1_core_files_unmodified()
    if variant == "missing":
        path.unlink()
        message = "C-1 core file missing"
    else:
        path.write_bytes(original.replace(b"\n", b"\r\n") if variant == "crlf"
                         else original + b"!")
        message = "C-1 core file modified"
    with pytest.raises(AssertionError, match=message):
        test_c1_core_files_unmodified()


def test_c2_changes_within_scope():
    ref = _git(["rev-parse", "--verify", "origin/c-1-diffeq-gate"])
    if ref.returncode != 0:
        pytest.skip(
            "origin/c-1-diffeq-gate unavailable (shallow CI checkout); "
            "C-1 file-hash pins are still enforced by test_c1_core_files_unmodified"
        )
    diff = _git(["diff", "--name-only", "origin/c-1-diffeq-gate"])
    assert diff.returncode == 0
    changed = [line for line in diff.stdout.splitlines() if line]
    untracked = _git(["ls-files", "--others", "--exclude-standard"])
    assert untracked.returncode == 0
    changed += [line for line in untracked.stdout.splitlines() if line]
    assert changed, "C-2 must change at least its own files"
    for path in changed:
        allowed = path == ALLOWED_CHANGES[0] or any(
            path.startswith(prefix) for prefix in ALLOWED_CHANGES[1:]
        )
        assert allowed, "out-of-scope change: %s" % path


DEFAULT_BRANCH = "main"  # repository default branch; update consciously if it ever changes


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
    if name == DEFAULT_BRANCH:
        # Merged state: the C-2 lane content now lives on the default branch,
        # so the propose-phase branch-name check no longer applies there.
        # Any other non-c-2 branch name still fails closed below.
        pytest.skip(
            "lane merged to the repository default branch (%s); "
            "propose-phase branch-name check does not apply" % DEFAULT_BRANCH
        )
    assert name.startswith("c-2-"), name
