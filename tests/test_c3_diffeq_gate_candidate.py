

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-3 end-to-end candidate-mode gate tests (the real CLI + real factory).

Per the r8 design: the committed CLI must load the committed candidate,
run all 15 golden cases against the LIVE pinned CPU reference at
atol=rtol=0 and PASS bit-exact; the candidate digest is measured and
provenance-pinned in the receipt; every corruption of the candidate
contract (output mutation, NaN, wrong dtype, wrong shape, extra/renamed
output names, raising candidates, missing module/factory) must fail closed
with a nonzero exit and an honest verdict; candidate mode must never touch
the golden set; the reference-vs-reference control stays green; the C-1
core file pins (zero-stomp, raw byte pins per d2d22a7) and the C-2 lane
scope stay intact; and this lane's own branch scope is enforced.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "torch-ext"))

from szl_block_kv._diffeq import self_differential  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "diffeq" / "v1"
CANDIDATE = REPO / "candidates" / "torch_paged_attn_v1.py"
CLI = REPO / "scripts" / "run_diffeq_gate.py"
C3_ALLOWED_PREFIXES = (
    "candidates/",
    "docs/candidates/",
    "tests/test_c3_",
)


def _load_candidate():
    spec = importlib.util.spec_from_file_location("torch_paged_attn_v1", CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_cli(extra, receipt, env=None):
    cmd = [sys.executable, str(CLI), "--golden", str(GOLDEN)] + list(extra) + ["--receipt", str(receipt)]
    merged = dict(os.environ)
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), env=merged)
    payload = None
    if receipt.is_file():
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    return proc, payload


def test_cli_candidate_mode_passes_bit_exact(tmp_path):
    cand = _load_candidate()
    measured = cand.candidate_source_digest()
    receipt = tmp_path / "c3-positive.json"
    proc, payload = _run_cli(
        [
            "--candidate-module", str(CANDIDATE),
            "--candidate-factory", "build_candidate_adapter",
            "--candidate-id", cand.CANDIDATE_ID,
            "--candidate-digest", measured,
        ],
        receipt,
    )
    assert proc.returncode == 0, "candidate mode must exit 0 iff PASS; stdout: %s" % proc.stdout[-2000:]
    assert payload is not None
    assert payload["status"] == "PASS"
    assert payload["candidate_id"] == "c3-torch-paged-attn-v1"
    assert payload["candidate_digest"] == measured, "receipt must pin the MEASURED digest"
    assert payload["comparison_target"] == "live_pinned_cpu_reference"
    assert payload["golden_case_count"] == 15
    assert payload["max_abs"] == 0.0, "bit-exact means max_abs exactly 0.0"
    assert payload["mismatch_count_total"] == 0
    case_results = payload["case_results"]
    assert len(case_results) == 15
    for entry in case_results:
        assert entry["status"] == "PASS", "case %s not PASS: %s" % (entry.get("case_id"), entry)
        assert entry["max_abs"] == 0.0
        assert entry["mismatch_count"] == 0


def test_cli_candidate_mode_never_touches_golden(tmp_path):
    def golden_state():
        return {
            name: hashlib.sha256((GOLDEN / name).read_bytes()).hexdigest()
            for name in ("manifest.json", "vectors.pt")
        }
    before = golden_state()
    before_names = sorted(p.name for p in GOLDEN.iterdir())
    receipt = tmp_path / "c3-golden-untouched.json"
    proc, _payload = _run_cli(
        [
            "--candidate-module", str(CANDIDATE),
            "--candidate-factory", "build_candidate_adapter",
            "--candidate-id", "c3-torch-paged-attn-v1",
        ],
        receipt,
    )
    assert proc.returncode == 0
    assert golden_state() == before, "candidate mode must never alter golden bytes"
    assert sorted(p.name for p in GOLDEN.iterdir()) == before_names


MUTATION_MODULE = '''
import importlib.util as _iu
import os as _os
import torch as _torch
_spec = _iu.spec_from_file_location("real_c3_candidate", r"{candidate}")
_m = _iu.module_from_spec(_spec)
_spec.loader.exec_module(_m)


def build_candidate_adapter():
    inner = _m.build_candidate_adapter()

    def adapter(case):
        out = inner(case)
        t = out["out"]
        mode = _os.environ.get("SZL_C3_MUTATION", "mutate")
        if mode == "mutate":
            t = t.clone()
            t = t.reshape(-1)
            t[0] = t[0] + 1.0
            return {{"out": t.reshape(out["out"].shape)}}
        if mode == "extra_key":
            return {{"out": t, "extra": t}}
        if mode == "renamed_key":
            return {{"output": t}}
        if mode == "nan":
            t = t.clone().reshape(-1)
            t[0] = float("nan")
            return {{"out": t.reshape(out["out"].shape)}}
        if mode == "wrong_dtype":
            return {{"out": t.to(_torch.float64)}}
        if mode == "wrong_shape":
            return {{"out": t[..., 0]}}
        if mode == "raise":
            raise RuntimeError("injected candidate failure")
        raise AssertionError("unknown mutation mode")

    return adapter
'''


def _write_mutant(tmp_path):
    text = (
        MUTATION_MODULE
        .replace("{candidate}", str(CANDIDATE))
        .replace("{{", "{")
        .replace("}}", "}")
    )
    mutant = tmp_path / "mutant_candidate.py"
    mutant.write_text(text, encoding="utf-8")
    return mutant


@pytest.mark.parametrize("mode,expected_status,expected_mismatch", [
    ("mutate", "FAIL", "count"),
    ("nan", "FAIL", "count"),
    # dtype/shape corruption is structurally incomparable: the gate reports
    # the documented None sentinel, never a fabricated integer count
    ("wrong_dtype", "FAIL", "structural_none"),
    ("wrong_shape", "FAIL", "structural_none"),
    ("extra_key", "ERROR", "any"),
    ("renamed_key", "ERROR", "any"),
    ("raise", "ERROR", "any"),
])
def test_corrupted_candidates_fail_closed(tmp_path, mode, expected_status, expected_mismatch):
    mutant = _write_mutant(tmp_path)
    receipt = tmp_path / ("c3-mut-%s.json" % mode)
    proc, payload = _run_cli(
        [
            "--candidate-module", str(mutant),
            "--candidate-factory", "build_candidate_adapter",
            "--candidate-id", "c3-mutant",
        ],
        receipt,
        env={"SZL_C3_MUTATION": mode},
    )
    assert proc.returncode != 0, "mode %s must not exit 0" % mode
    assert payload is not None, "every failure path must emit a receipt"
    assert payload["status"] == expected_status, (
        "mode %s must be %s (got %s; verdicts are measured, never relabeled)"
        % (mode, expected_status, payload["status"])
    )
    if expected_status == "FAIL":
        if expected_mismatch == "count":
            assert payload["mismatch_count_total"] >= 1, "counted mismatches expected"
        else:
            assert payload["mismatch_count_total"] is None, (
                "structural incomparability must report the None sentinel"
            )


def test_missing_candidate_module_fails_closed(tmp_path):
    receipt = tmp_path / "c3-missing-module.json"
    proc, payload = _run_cli(
        ["--candidate-module", str(tmp_path / "does_not_exist.py"),
         "--candidate-factory", "build_candidate_adapter"],
        receipt,
    )
    assert proc.returncode != 0
    assert payload is not None and payload["status"] == "ERROR"


def test_missing_factory_fails_closed(tmp_path):
    receipt = tmp_path / "c3-missing-factory.json"
    proc, payload = _run_cli(
        ["--candidate-module", str(CANDIDATE), "--candidate-factory", "no_such_factory"],
        receipt,
    )
    assert proc.returncode != 0
    assert payload is not None and payload["status"] == "ERROR"


def test_reference_vs_reference_control_stays_green():
    result = self_differential(str(GOLDEN))
    assert result.status == "PASS", "self-differential control must stay PASS: %s" % result.receipt.get("error")


def test_candidate_digest_measured_stable_and_source_sensitive(tmp_path):
    cand = _load_candidate()
    first = cand.candidate_source_digest()
    second = cand.candidate_source_digest()
    assert first == second, "digest must be stable for identical source"
    copy = tmp_path / "copy.py"
    copy.write_bytes(CANDIDATE.read_bytes() + b"# touched\n")
    assert cand.candidate_source_digest(copy) != first, (
        "digest must change when the candidate source changes"
    )


def _load_c2_branch_scope():
    spec = importlib.util.spec_from_file_location(
        "c2_branch_scope", REPO / "tests" / "c2" / "test_branch_scope.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_c1_core_file_pins_preserved():
    """Zero-stomp + raw byte pins (d2d22a7) must hold on this lane too."""
    scope = _load_c2_branch_scope()
    scope.test_c1_core_files_unmodified()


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
