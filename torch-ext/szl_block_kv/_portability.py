# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""FA4/TK-style portability reference + signed benchmark receipts (absorb 5).

Absorbs, at source-contract level only, the portability doctrine of the
per-repo leader row (FlashAttention-4, arXiv 2603.05451: near-peak kernels
across GPU generations via EXPLICIT, MEASURED capability declarations rather
than hand-tuned assumptions; ThunderKittens 2.0 tile DSL; DeepGEMM
baseline). The estate absorb action is a portability REFERENCE plus SIGNED
benchmark receipts, and — per the row contract — never speed-as-correctness:
a receipt's verdict is bound to correctness against an independently
formulated dense reference; timing is optional, REPORTED, and structurally
unable to influence any verdict.

Design boundaries (honest, fail-closed):
- ``probe_backend()`` MEASURES the live backend: every capability flag is
  the result of a real import/attribute probe on this machine. A backend
  that lacks something reports UNAVAILABLE, never a guess.
- ``sign_benchmark_receipt`` refuses to stamp PASS above the correctness
  tolerance (no manufactured green) and re-measures the live backend at
  signing time: receipts are bound to the machine that measured them.
- ``verify_receipts`` verifies anywhere (no live probe): portability means
  a receipt signed on one backend verifies on every other backend.
- Receipts chain via the same SHA3-256 canonical-JSON scheme as
  ``_chain.ReceiptChain`` (genesis prev, gapless seq, digest over the exact
  record), so tamper detection is whole-record, not per-field.
- Capability flags (``flex_symbols_live``, ``compiled_kernel_available``)
  describe PORTABILITY ONLY: they say what the backend can run, and are
  never inputs to any correctness verdict; correctness comes solely from
  the caller's dense-reference comparison.

This module touches no existing behavior: it performs no kernel launches,
no network calls, and no benchmarking of its own (the harness in
``benchmarks/benchmark.py`` keeps its role; receipts here are the signed
envelope its callers may emit).
"""
from __future__ import annotations

import json
import math

from ._chain import GENESIS, _canon, _sha3

PROFILE_SCHEMA = "szl.block-kv.portability/v1"
RECEIPT_SCHEMA = "szl.block-kv.benchmark-receipt/v1"

# Capability flags the reference knows about. Unknown flags fail closed.
PROFILE_KEYS = (
    "schema",
    "torch_version",
    "cuda_available",
    "device_name",
    "flex_symbols_live",
    "compiled_kernel_available",
)
PROBE_STATUS = "MEASURED"
TIMING_STATUS = "REPORTED"

# Workloads the reference can sign receipts for (the in-tree kernels).
KERNELS = ("paged_attn", "flex_paged_attn")
WORKLOAD_KEYS = ("kernel", "shape", "dtype", "device")
DTYPES = ("float32",)
DEVICES = ("cpu", "cuda")

# Correctness verdicts are bound to a tolerance: PASS above tolerance is
# refused (no manufactured green); FAIL is always allowed (honest failures).
CORRECTNESS_KEYS = ("max_abs_vs_dense_reference", "verdict", "reference")
VERDICTS = ("PASS", "FAIL")
CORRECTNESS_TOL = 1e-5

TIMING_KEYS = ("wall_ms",)

# Exact key set of a signed receipt (timing is the one optional member pair).
RECEIPT_KEYS = (
    "schema",
    "profile",
    "workload",
    "correctness",
    "timing",
    "timing_status",
    "seq",
    "prev",
    "digest",
)


def probe_backend() -> dict:
    """MEASURED backend profile for this machine. No guessing, no caching."""
    import torch

    try:
        cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False
    if cuda:
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda = False
            device_name = "cpu"
    else:
        device_name = "cpu"
    try:
        from . import _flex as _flex_module

        flex_live = all(
            hasattr(_flex_module, name)
            for name in (
                "BlockMask",
                "causal_block_mask",
                "causal_mask_mod",
                "flex_paged_attn",
                "linear_decay_bias",
                "selfcheck_flex",
            )
        )
    except Exception:
        flex_live = False
    try:
        op = getattr(torch.ops.szl_block_kv, "paged_attn")
        compiled = callable(op)
    except Exception:
        compiled = False
    return {
        "schema": PROFILE_SCHEMA,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda,
        "device_name": device_name,
        "flex_symbols_live": bool(flex_live),
        "compiled_kernel_available": bool(compiled),
    }


def validate_profile(profile: dict) -> None:
    """Fail-closed shape validation of a backend profile."""
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    unknown = sorted(set(profile) - set(PROFILE_KEYS))
    missing = sorted(set(PROFILE_KEYS) - set(profile))
    if missing:
        raise ValueError(f"profile missing required keys: {missing}")
    if unknown:
        raise ValueError(f"profile carries unknown keys (schema is the whole truth): {unknown}")
    if profile["schema"] != PROFILE_SCHEMA:
        raise ValueError(f"profile schema must be {PROFILE_SCHEMA!r}")
    if not isinstance(profile["torch_version"], str) or not profile["torch_version"]:
        raise ValueError("torch_version must be a non-empty string")
    for flag in ("cuda_available", "flex_symbols_live", "compiled_kernel_available"):
        if not isinstance(profile[flag], bool):
            raise ValueError(f"profile field {flag!r} must be bool")
    if not isinstance(profile["device_name"], str) or not profile["device_name"]:
        raise ValueError("device_name must be a non-empty string")


def validate_profile_against_live(profile: dict) -> None:
    """Probe honesty: a profile may not claim what the live backend lacks.

    Signing machines are bound to their measurements; a profile stamped with
    cuda_available=True on a CPU-only box is a fabricated capability and is
    refused here.
    """
    validate_profile(profile)
    live = probe_backend()
    for flag in ("cuda_available", "flex_symbols_live", "compiled_kernel_available"):
        if profile[flag] != live[flag]:
            raise ValueError(
                f"profile claims {flag}={profile[flag]!r} but the live backend measured "
                f"{flag}={live[flag]!r}; receipts bind to the machine that measured"
            )
    if profile["device_name"] != live["device_name"]:
        raise ValueError(
            f"profile claims device_name {profile['device_name']!r} but the live backend "
            f"measured {live['device_name']!r}"
        )


def validate_workload(workload: dict) -> dict:
    """Fail-closed validation of a workload descriptor; returns a clean copy."""
    if not isinstance(workload, dict):
        raise ValueError("workload must be a dict")
    unknown = sorted(set(workload) - set(WORKLOAD_KEYS))
    missing = sorted(set(WORKLOAD_KEYS) - set(workload))
    if missing:
        raise ValueError(f"workload missing required keys: {missing}")
    if unknown:
        raise ValueError(f"workload carries unknown keys: {unknown}")
    if workload["kernel"] not in KERNELS:
        raise ValueError(f"workload kernel must be one of {KERNELS}, got {workload['kernel']!r}")
    shape = workload["shape"]
    if not isinstance(shape, dict) or not shape:
        raise ValueError("workload shape must be a non-empty dict of positive ints")
    for key, value in shape.items():
        if not isinstance(key, str) or not key:
            raise ValueError("shape keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"shape value {key!r} must be a positive int, got {value!r}")
    if workload["dtype"] not in DTYPES:
        raise ValueError(f"workload dtype must be one of {DTYPES}, got {workload['dtype']!r}")
    if workload["device"] not in DEVICES:
        raise ValueError(f"workload device must be one of {DEVICES}, got {workload['device']!r}")
    return dict(workload)


def validate_correctness(correctness: dict) -> dict:
    """Fail-closed validation of a correctness verdict vs a dense reference.

    PASS above CORRECTNESS_TOL is refused (no manufactured green); FAIL is
    always allowed (honest failure records are part of the contract).
    """
    if not isinstance(correctness, dict):
        raise ValueError("correctness must be a dict")
    unknown = sorted(set(correctness) - set(CORRECTNESS_KEYS))
    missing = sorted(set(CORRECTNESS_KEYS) - set(correctness))
    if missing:
        raise ValueError(f"correctness missing required keys: {missing} (timing can never substitute for correctness)")
    if unknown:
        raise ValueError(f"correctness carries unknown keys: {unknown}")
    max_abs = correctness["max_abs_vs_dense_reference"]
    if isinstance(max_abs, bool) or not isinstance(max_abs, (int, float)):
        raise ValueError("max_abs_vs_dense_reference must be a number")
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("max_abs_vs_dense_reference must be finite and >= 0")
    verdict = correctness["verdict"]
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    if verdict == "PASS" and max_abs > CORRECTNESS_TOL:
        raise ValueError(
            f"refusing to stamp PASS with max_abs_vs_dense_reference {max_abs!r} above "
            f"tolerance {CORRECTNESS_TOL!r}; no manufactured green"
        )
    if not isinstance(correctness["reference"], str) or not correctness["reference"]:
        raise ValueError("reference must be a non-empty string naming the dense reference method")
    return dict(correctness)


def validate_timing(timing: dict) -> dict:
    """Timing is optional, size-bounded, and REPORTED — it never gates."""
    if not isinstance(timing, dict):
        raise ValueError("timing must be a dict")
    unknown = sorted(set(timing) - set(TIMING_KEYS))
    if unknown:
        raise ValueError(f"timing carries unknown keys: {unknown}")
    missing = sorted(set(TIMING_KEYS) - set(timing))
    if missing:
        raise ValueError(f"timing missing required keys: {missing}")
    wall_ms = timing["wall_ms"]
    if isinstance(wall_ms, bool) or not isinstance(wall_ms, (int, float)):
        raise ValueError("timing wall_ms must be a number")
    if not math.isfinite(wall_ms) or wall_ms < 0:
        raise ValueError("timing wall_ms must be finite and >= 0")
    return dict(timing)


def sign_benchmark_receipt(
    profile: dict,
    workload: dict,
    correctness: dict,
    timing: dict | None = None,
    prev: str = GENESIS,
    seq: int = 0,
) -> dict:
    """Sign one benchmark receipt bound to the LIVE backend that measured it.

    Fail-closed: the profile is validated AND re-measured against the live
    backend, the workload and correctness verdict are validated, and the
    receipt is chained (prev = previous digest, seq = position). Timing, if
    supplied, is recorded with status REPORTED and is structurally unable to
    influence the verdict (speed-as-correctness is forbidden by the schema).
    """
    validate_profile_against_live(profile)
    clean_workload = validate_workload(workload)
    if clean_workload["device"] == "cuda" and not profile["cuda_available"]:
        raise ValueError("workload declares device cuda but the profile measures cuda_available=False")
    clean_correctness = validate_correctness(correctness)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError("seq must be a non-negative int")
    if not isinstance(prev, str) or len(prev) != 64:
        raise ValueError("prev must be a 64-hex digest (or GENESIS)")
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "profile": dict(profile),
        "workload": clean_workload,
        "correctness": clean_correctness,
    }
    if timing is not None:
        receipt["timing"] = validate_timing(timing)
        receipt["timing_status"] = TIMING_STATUS
    receipt["seq"] = seq
    receipt["prev"] = prev
    body = {k: v for k, v in receipt.items() if k != "digest"}
    receipt["digest"] = _sha3(_canon(body))
    return receipt


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key {key!r} refused")
        seen[key] = value
    return seen


def _no_constants(const):
    raise ValueError(f"non-finite JSON constant {const!r} refused")


def strict_load_receipts(text: str) -> list:
    """Parse receipt records fail-closed: duplicate JSON keys and
    NaN/Infinity constants are refused, never silently coerced."""
    records = json.loads(
        "[" + text + "]",
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_no_constants,
    )
    if not isinstance(records, list):
        raise ValueError("receipt file must parse to a list of records")
    return records


def verify_receipts(receipts: list) -> None:
    """Verify a receipt chain anywhere (no live probe needed).

    Portability contract: a receipt signed on one backend verifies on every
    other backend. Whole-record tamper detection via the SHA3-256 digest,
    gapless seq, and genesis-anchored prev links; per-field validation runs
    on profile/workload/correctness/timing shape (not against the local
    machine, which may legitimately differ).
    """
    if not isinstance(receipts, list):
        raise ValueError("receipts must be a list")
    expected_prev = GENESIS
    for position, receipt in enumerate(receipts):
        if not isinstance(receipt, dict):
            raise ValueError(f"receipt {position} must be a dict")
        unknown = sorted(set(receipt) - set(RECEIPT_KEYS))
        if unknown:
            raise ValueError(f"receipt {position} carries unknown keys: {unknown}")
        if receipt.get("schema") != RECEIPT_SCHEMA:
            raise ValueError(f"receipt {position} schema must be {RECEIPT_SCHEMA!r}")
        if receipt.get("seq") != position:
            raise ValueError(
                f"receipt {position}: seq broken (expected {position}, got {receipt.get('seq')}); "
                f"gapless strictly-increasing seq required"
            )
        if receipt.get("prev") != expected_prev:
            raise ValueError(f"receipt {position}: chain link broken (prev mismatch)")
        body = {k: v for k, v in receipt.items() if k != "digest"}
        if _sha3(_canon(body)) != receipt.get("digest"):
            raise ValueError(f"receipt {position}: digest mismatch (tampered)")
        validate_profile(receipt["profile"])
        validate_workload(receipt["workload"])
        validate_correctness(receipt["correctness"])
        if "timing" in receipt:
            if receipt.get("timing_status") != TIMING_STATUS:
                raise ValueError(f"receipt {position}: timing present but timing_status must be {TIMING_STATUS!r}")
            validate_timing(receipt["timing"])
        expected_prev = receipt["digest"]
