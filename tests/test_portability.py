# SPDX-License-Identifier: Apache-2.0
"""FA4/TK-style portability reference tests. Pytest style, CPU torch.

Fail-closed is asserted, never assumed: every validation rule has a negative
test, tamper detection is whole-record, and speed-as-correctness is
structurally refused.
"""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch-ext"))

from szl_block_kv import _portability as port  # noqa: E402


def _cpu_profile():
    profile = port.probe_backend()
    assert profile["cuda_available"] is False  # CPU CI contract for these tests
    return profile


def _workload():
    return {
        "kernel": "paged_attn",
        "shape": {"b": 2, "h": 2, "t": 32, "d": 16, "bs": 8},
        "dtype": "float32",
        "device": "cpu",
    }


def _correctness(max_abs=0.0, verdict="PASS"):
    return {
        "max_abs_vs_dense_reference": max_abs,
        "verdict": verdict,
        "reference": "dense sdpa reference, pytest double-formulation",
    }


def _sign(**overrides):
    args = {
        "profile": _cpu_profile(),
        "workload": _workload(),
        "correctness": _correctness(),
    }
    args.update(overrides)
    return port.sign_benchmark_receipt(**args)


class TestProbe:
    def test_probe_backend_measured(self):
        profile = port.probe_backend()
        assert profile["schema"] == port.PROFILE_SCHEMA
        assert profile["torch_version"] == torch.__version__
        assert profile["device_name"] == "cpu"
        assert isinstance(profile["cuda_available"], bool)
        assert isinstance(profile["flex_symbols_live"], bool)
        assert isinstance(profile["compiled_kernel_available"], bool)

    def test_profile_unknown_key_refused(self):
        bad = _cpu_profile()
        bad["overclock"] = True
        with pytest.raises(ValueError):
            port.validate_profile(bad)

    def test_profile_missing_key_refused(self):
        bad = _cpu_profile()
        del bad["compiled_kernel_available"]
        with pytest.raises(ValueError):
            port.validate_profile(bad)

    def test_profile_wrong_type_refused(self):
        bad = _cpu_profile()
        bad["cuda_available"] = "no"
        with pytest.raises(ValueError):
            port.validate_profile(bad)

    def test_probe_honesty_claimed_cuda_refused_on_cpu(self):
        fabricated = _cpu_profile()
        fabricated["cuda_available"] = True
        with pytest.raises(ValueError):
            port.validate_profile_against_live(fabricated)

    def test_probe_honesty_device_name_refused(self):
        fabricated = _cpu_profile()
        fabricated["device_name"] = "NVIDIA RTX 9999"
        with pytest.raises(ValueError):
            port.validate_profile_against_live(fabricated)


class TestWorkload:
    def test_workload_valid_passes(self):
        clean = port.validate_workload(_workload())
        assert clean["kernel"] == "paged_attn"

    def test_workload_unknown_kernel_refused(self):
        bad = _workload()
        bad["kernel"] = "cosmic_attn"
        with pytest.raises(ValueError):
            port.validate_workload(bad)

    def test_workload_bad_shape_refused(self):
        bad = _workload()
        bad["shape"]["t"] = 0
        with pytest.raises(ValueError):
            port.validate_workload(bad)
        bad2 = _workload()
        bad2["shape"]["t"] = True  # bool is not a positive int
        with pytest.raises(ValueError):
            port.validate_workload(bad2)

    def test_workload_unknown_key_refused(self):
        bad = _workload()
        bad["seed"] = 1701
        with pytest.raises(ValueError):
            port.validate_workload(bad)

    def test_workload_wrong_dtype_or_device_refused(self):
        bad = _workload()
        bad["dtype"] = "bfloat16"
        with pytest.raises(ValueError):
            port.validate_workload(bad)
        bad2 = _workload()
        bad2["device"] = "tpu"
        with pytest.raises(ValueError):
            port.validate_workload(bad2)


class TestCorrectness:
    def test_pass_within_tolerance_ok(self):
        clean = port.validate_correctness(_correctness(max_abs=port.CORRECTNESS_TOL))
        assert clean["verdict"] == "PASS"

    def test_pass_above_tolerance_refused_no_manufactured_green(self):
        with pytest.raises(ValueError):
            port.validate_correctness(_correctness(max_abs=1.0))

    def test_fail_verdict_allowed_honest_failure(self):
        clean = port.validate_correctness(_correctness(max_abs=0.9, verdict="FAIL"))
        assert clean["verdict"] == "FAIL"

    def test_nonfinite_max_abs_refused(self):
        with pytest.raises(ValueError):
            port.validate_correctness(_correctness(max_abs=float("nan")))
        with pytest.raises(ValueError):
            port.validate_correctness(_correctness(max_abs=float("inf")))

    def test_bad_verdict_or_empty_reference_refused(self):
        with pytest.raises(ValueError):
            port.validate_correctness(_correctness(verdict="MAYBE"))
        bad = _correctness()
        bad["reference"] = ""
        with pytest.raises(ValueError):
            port.validate_correctness(bad)


class TestReceipts:
    def test_sign_green_path_and_verify(self):
        receipt = _sign()
        assert len(receipt["digest"]) == 64
        assert receipt["seq"] == 0
        assert receipt["prev"] == port.GENESIS
        assert "timing" not in receipt
        port.verify_receipts([receipt])

    def test_chain_continuity(self):
        first = _sign()
        second = _sign(prev=first["digest"], seq=1)
        assert second["prev"] == first["digest"]
        port.verify_receipts([first, second])

    def test_seq_gap_refused(self):
        first = _sign()
        second = _sign(prev=first["digest"], seq=2)
        with pytest.raises(ValueError):
            port.verify_receipts([first, second])

    def test_tamper_detected_whole_record(self):
        receipt = _sign()
        tampered = copy.deepcopy(receipt)
        tampered["correctness"]["max_abs_vs_dense_reference"] = 0.5
        with pytest.raises(ValueError):
            port.verify_receipts([tampered])

    def test_unknown_receipt_key_refused(self):
        receipt = _sign()
        receipt["overclock"] = True
        with pytest.raises(ValueError):
            port.verify_receipts([receipt])

    def test_cuda_workload_on_cpu_profile_refused(self):
        wl = _workload()
        wl["device"] = "cuda"
        with pytest.raises(ValueError):
            _sign(workload=wl)

    def test_speed_as_correctness_guard_timing_never_substitutes(self):
        # A receipt with timing but NO correctness verdict must be refused:
        # speed can never stand in for correctness.
        with pytest.raises(ValueError):
            _sign(correctness=None, timing={"wall_ms": 1.0})
        with pytest.raises(ValueError):
            port.validate_correctness({})

    def test_timing_marked_reported_and_not_gating(self):
        receipt = _sign(timing={"wall_ms": 12.5})
        assert receipt["timing_status"] == "REPORTED"
        assert receipt["timing"]["wall_ms"] == 12.5
        assert receipt["correctness"]["verdict"] == "PASS"
        port.verify_receipts([receipt])
        # timing tamper still breaks the digest (whole-record integrity)
        tampered = copy.deepcopy(receipt)
        tampered["timing"]["wall_ms"] = 0.001
        with pytest.raises(ValueError):
            port.verify_receipts([tampered])

    def test_timing_status_missing_refused_on_verify(self):
        receipt = _sign(timing={"wall_ms": 12.5})
        del receipt["timing_status"]
        receipt.pop("digest")
        receipt["digest"] = port._sha3(port._canon(receipt))
        with pytest.raises(ValueError):
            port.verify_receipts([receipt])

    def test_verify_needs_no_live_backend(self):
        # Portability: a receipt signed on the (CPU) measuring machine must
        # verify later even if the local profile were different — verify
        # validates shape + chain, never the local machine.
        receipt = _sign()
        receipt["profile"]["device_name"] = "some-future-gpu"
        # re-digest the mutated profile so only the shape+chain rules run
        receipt.pop("digest")
        receipt["digest"] = port._sha3(port._canon(receipt))
        port.verify_receipts([receipt])

    def test_bad_prev_refused(self):
        with pytest.raises(ValueError):
            _sign(prev="0" * 63)

    def test_sign_refuses_forged_workload(self):
        # Kimi review point: no forged workload descriptor may reach a receipt.
        forged = _workload()
        forged["kernel"] = "evil_attn"
        with pytest.raises(ValueError):
            _sign(workload=forged)

    def test_strict_load_refuses_duplicate_json_keys(self):
        receipt = _sign()
        import json as _json

        line = _json.dumps(receipt, sort_keys=True, separators=(",", ":"))
        dup = line[:-1] + ',"seq":99}'
        with pytest.raises(ValueError):
            port.strict_load_receipts(dup)

    def test_strict_load_refuses_nan_constants(self):
        with pytest.raises(ValueError):
            port.strict_load_receipts('{"x": NaN}')
        with pytest.raises(ValueError):
            port.strict_load_receipts('{"x": Infinity}')

    def test_strict_load_parses_valid_receipt(self):
        receipt = _sign()
        import json as _json

        line = _json.dumps(receipt, sort_keys=True, separators=(",", ":"))
        loaded = port.strict_load_receipts(line)
        assert loaded == [receipt]
