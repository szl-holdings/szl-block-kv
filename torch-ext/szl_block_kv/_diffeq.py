"""szl-block-kv C-1 differential-equivalence gate (fail-closed).

Gate contract (STATE-MAP invariant): any future kernel (Triton or otherwise)
must demonstrate bit-exact differential equivalence against the pinned CPU
reference on review-pinned golden vectors BEFORE promotion. This module is
the gate itself: it loads a golden set (fully hash-verified - inputs, params,
and expected outputs - BEFORE any candidate executes), executes a candidate
adapter, compares per-dtype with zero tolerance (bit-exact), and emits a
receipt that is strict-JSON-clean and never overwritten.

Verdicts are severity-monotone: ERROR > FAIL > PASS; an earlier severe verdict
is never downgraded by a later case. Failed results are immutable and never
relabeled (NO-FAKED-GREEN). Status is measured, not asserted (DOC-TRUTH).

No-claims: this module NEVER imports Triton (module scope or anywhere).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

GOLDEN_FORMAT_VERSION = 1
RECEIPT_SCHEMA = "szl.diffeq.receipt.v1"
CANDIDATE_SELF_REFERENCE = "self-reference"

#: Per-dtype (atol, rtol). All zeros: the C-1 gate is bit-exact by design.
#: Supported CPU dtypes are exactly the ones the golden case matrix covers
#: (see szl_block_kv._diffeq_vectors.build_case_specs); complex tensors are
#: NOT part of the v0 public contract and are deliberately absent.
DTYPE_POLICY: Dict[str, Tuple[float, float]] = {
    "torch.float64": (0.0, 0.0),
    "torch.float32": (0.0, 0.0),
    "torch.float16": (0.0, 0.0),
    "torch.bfloat16": (0.0, 0.0),
}

_STATUS_RANK = {"PASS": 0, "FAIL": 1, "ERROR": 2}


class DiffEqError(RuntimeError):
    """Fail-closed error: golden integrity, adapter contract, or receipt I/O.

    A DiffEqError NEVER coexists with a PASS verdict. Callers must treat it
    as a hard stop (ERROR), not as a soft skip.
    """


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    status: str  # "PASS" | "FAIL" | "ERROR"
    max_abs: float  # float64 diagnostic; exactly 0.0 on self-differential PASS
    mismatch_count: Optional[int]  # None = structurally incomparable (documented sentinel)
    detail: str


@dataclass(frozen=True)
class GateResult:
    status: str  # "PASS" | "FAIL" | "ERROR"
    receipt: Dict[str, Any]
    results: Tuple[CaseResult, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# canonical byte stream + hashing
# ---------------------------------------------------------------------------

def _metadata_json(case_id: str, tensor_name: str, tensor: torch.Tensor) -> bytes:
    meta = {
        "case_id": case_id,
        "tensor_name": tensor_name,
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
    }
    return json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_tensor_bytes(case_id: str, tensor_name: str, tensor: torch.Tensor) -> bytes:
    """Canonical byte stream for one tensor: metadata JSON || contiguous bytes."""
    if not isinstance(tensor, torch.Tensor):
        raise DiffEqError(
            "case %s tensor %r is not a torch.Tensor (got %s)"
            % (case_id, tensor_name, type(tensor).__name__)
        )
    contiguous = tensor.detach().to("cpu").contiguous()
    # raw little-endian byte stream, dtype-agnostic (bfloat16 has no numpy
    # dtype) and numpy-FREE (torch CI images may ship without the numpy
    # bridge): view as uint8 and materialize bytes directly from torch -
    # byte-identical to numpy tobytes() for every numpy-supported dtype
    raw = bytes(contiguous.reshape(-1).view(torch.uint8).tolist())
    return _metadata_json(case_id, tensor_name, contiguous) + raw


def _params_json(params: Dict[str, Any]) -> bytes:
    return json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_case_sha256(
    case_id: str,
    inputs: Dict[str, torch.Tensor],
    params: Dict[str, Any],
    expected: Dict[str, torch.Tensor],
) -> str:
    """SHA-256 over the FULL canonical stream of a case: params JSON, then
    every input tensor and every expected output tensor in sorted name order.
    Inputs are part of the pinned golden: tampering with what a candidate is
    fed is detectable exactly like tampering with expected outputs."""
    stream = hashlib.sha256()
    stream.update(_params_json(params))
    for name in sorted(inputs.keys()):
        stream.update(canonical_tensor_bytes(case_id, name, inputs[name]))
    for name in sorted(expected.keys()):
        stream.update(canonical_tensor_bytes(case_id, name, expected[name]))
    return stream.hexdigest()


def _finite_or_none(value: float) -> Optional[float]:
    """Strict-JSON-clean serialization: non-finite floats become None."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


# ---------------------------------------------------------------------------
# golden loading (fail-closed, fully hash-verified before any candidate runs)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    inputs: Dict[str, torch.Tensor]
    expected: Dict[str, torch.Tensor]
    allows_nan: bool
    params: Dict[str, Any]


@dataclass(frozen=True)
class GoldenSet:
    path: str
    reference_digest: str
    vectors_sha256: str
    manifest: Dict[str, Any]
    cases: Tuple[GoldenCase, ...]


def load_golden(path: str) -> GoldenSet:
    """Load and fully verify a golden set (any unexpected failure is
    normalized to DiffEqError: the gate never escapes with a raw traceback)."""
    try:
        return _load_golden_impl(path)
    except DiffEqError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize JSON/OS/structure errors
        raise DiffEqError("golden load failed (unexpected error): %s" % exc) from exc


def _load_golden_impl(path: str) -> GoldenSet:
    """Load and fully verify a golden set.

    Every failure raises DiffEqError (fail-closed): missing files, file hash
    mismatch, duplicate or unknown case ids, case-count drift, manifest
    metadata disagreement (output names / dtypes / shapes), per-case hash
    mismatch (params + inputs + expected), canonical-stream mismatch, or a
    golden produced against a different reference digest.
    """
    gdir = os.path.abspath(path)
    manifest_path = os.path.join(gdir, "manifest.json")
    vectors_path = os.path.join(gdir, "vectors.pt")
    if not os.path.isfile(manifest_path) or not os.path.isfile(vectors_path):
        raise DiffEqError("golden set not found at %s (need manifest.json + vectors.pt)" % gdir)
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("format_version") != GOLDEN_FORMAT_VERSION:
        raise DiffEqError(
            "golden format version %r != supported %d"
            % (manifest.get("format_version"), GOLDEN_FORMAT_VERSION)
        )
    vectors_sha = _sha256(_read_bytes(vectors_path))
    if manifest.get("vectors_sha256") != vectors_sha:
        raise DiffEqError(
            "vectors.pt sha256 mismatch: manifest %r != actual %s"
            % (manifest.get("vectors_sha256"), vectors_sha)
        )
    try:
        blob = torch.load(vectors_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - fail-closed on any load error
        raise DiffEqError("vectors.pt failed weights_only load: %s" % exc) from exc
    if not isinstance(blob, dict) or "cases" not in blob or "reference_digest" not in blob:
        raise DiffEqError("vectors.pt payload malformed (need cases + reference_digest)")
    reference_digest = blob["reference_digest"]
    if manifest.get("reference_digest") != reference_digest:
        raise DiffEqError("reference_digest disagrees between manifest and vectors.pt")
    raw_cases = blob["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise DiffEqError("golden set contains no cases")
    manifest_cases = manifest.get("cases")
    if not isinstance(manifest_cases, dict):
        raise DiffEqError("manifest cases section missing")
    if manifest.get("case_count") != len(raw_cases):
        raise DiffEqError(
            "case_count drift: manifest %r != %d cases in vectors.pt"
            % (manifest.get("case_count"), len(raw_cases))
        )
    vector_ids = set()
    seen: set = set()
    parsed: List[GoldenCase] = []
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise DiffEqError("golden case entry is not a mapping")
        case_id = raw.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise DiffEqError("golden case has missing/invalid case_id")
        if case_id in seen:
            raise DiffEqError("duplicate golden case_id %r" % case_id)
        seen.add(case_id)
        vector_ids.add(case_id)
        inputs = raw.get("inputs")
        expected = raw.get("expected")
        if not isinstance(inputs, dict) or not inputs or not isinstance(expected, dict) or not expected:
            raise DiffEqError("golden case %s missing inputs/expected tensors" % case_id)
        for mapping, label in ((inputs, "inputs"), (expected, "expected")):
            for name, tensor in mapping.items():
                if not isinstance(tensor, torch.Tensor):
                    raise DiffEqError("case %s %s[%r] is not a tensor" % (case_id, label, name))
        params = raw.get("params")
        if not isinstance(params, dict):
            raise DiffEqError("golden case %s has no params mapping" % case_id)
        recorded = manifest_cases.get(case_id)
        if not isinstance(recorded, dict):
            raise DiffEqError("manifest has no recorded entry for case %r" % case_id)
        actual_sha = canonical_case_sha256(case_id, inputs, params, expected)
        if recorded.get("case_sha256") != actual_sha:
            raise DiffEqError(
                "case %s canonical sha256 mismatch (params+inputs+expected): "
                "manifest %r != actual %s" % (case_id, recorded.get("case_sha256"), actual_sha)
            )
        if sorted(recorded.get("output_names", [])) != sorted(expected.keys()):
            raise DiffEqError("case %s manifest output_names disagree with vectors.pt" % case_id)
        if sorted(recorded.get("input_names", [])) != sorted(inputs.keys()):
            raise DiffEqError("case %s manifest input_names disagree with vectors.pt" % case_id)
        for label, mapping in (("input", inputs), ("output", expected)):
            for name, tensor in mapping.items():
                if recorded.get("dtypes", {}).get(name) != str(tensor.dtype):
                    raise DiffEqError(
                        "case %s %s %s dtype disagrees with manifest" % (case_id, label, name)
                    )
                if list(recorded.get("shapes", {}).get(name, [])) != list(tensor.shape):
                    raise DiffEqError(
                        "case %s %s %s shape disagrees with manifest" % (case_id, label, name)
                    )
        if recorded.get("params") != params:
            raise DiffEqError("case %s recorded params disagree with vectors.pt params" % case_id)
        if bool(recorded.get("allows_nan", False)) != bool(raw.get("allows_nan", False)):
            raise DiffEqError("case %s recorded allows_nan disagrees with vectors.pt" % case_id)
        parsed.append(
            GoldenCase(
                case_id=case_id,
                inputs=inputs,
                expected=expected,
                allows_nan=bool(raw.get("allows_nan", False)),
                params=params,
            )
        )
    if vector_ids != set(manifest_cases.keys()):
        extra = sorted(set(manifest_cases.keys()) - vector_ids)
        missing = sorted(vector_ids - set(manifest_cases.keys()))
        raise DiffEqError(
            "case-id set mismatch between manifest and vectors.pt: extra=%s missing=%s"
            % (extra, missing)
        )
    stream_sha = manifest.get("canonical_stream_sha256")
    recomputed = _sha256(
        b"".join(
            _params_json(c.params)
            + b"".join(canonical_tensor_bytes(c.case_id, n, c.inputs[n]) for n in sorted(c.inputs))
            + b"".join(canonical_tensor_bytes(c.case_id, n, c.expected[n]) for n in sorted(c.expected))
            for c in parsed
        )
    )
    if stream_sha != recomputed:
        raise DiffEqError(
            "canonical stream sha256 mismatch: manifest %r != actual %s" % (stream_sha, recomputed)
        )
    return GoldenSet(
        path=gdir,
        reference_digest=reference_digest,
        vectors_sha256=vectors_sha,
        manifest=manifest,
        cases=tuple(parsed),
    )


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# equality predicate (per-dtype, bit-exact)
# ---------------------------------------------------------------------------

def compare_tensor(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    dtype_policy: Optional[Dict[str, Tuple[float, float]]] = None,
    allows_nan: bool = False,
) -> Tuple[bool, float, int, str]:
    """Compare actual vs expected. Returns (ok, max_abs, mismatch_count, detail).

    Ordering of checks (fail-closed):
      1. both are tensors; identical dtype and shape (NO cross-dtype casting
         to pass, ever);
      2. integers / booleans: exact element-wise comparison with the TRUE
         count of differing elements;
      3. floats per-dtype atol/rtol from DTYPE_POLICY (all 0.0: bit-exact);
         NaN counts as equal only if the case sets allows_nan - and even
         then every FINITE element must still match within tolerance;
         infinities must match exactly including sign;
      4. mismatch_count = number of failing elements; max_abs is a float64
         diagnostic ONLY, never a pass criterion.
    """
    policy = DTYPE_POLICY if dtype_policy is None else dtype_policy
    # structurally incomparable cases report mismatch_count None (a
    # documented sentinel: no meaningful element count exists), never a
    # fabricated integer
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return (False, float("inf"), None, "non-tensor operand")
    if actual.dtype != expected.dtype:
        return (False, float("inf"), None, "dtype mismatch %s vs %s" % (actual.dtype, expected.dtype))
    if actual.shape != expected.shape:
        return (False, float("inf"), None, "shape mismatch %s vs %s" % (tuple(actual.shape), tuple(expected.shape)))
    if actual.numel() == 0:
        return (True, 0.0, 0, "empty")
    if not (actual.dtype.is_floating_point or actual.dtype.is_complex):
        # integers and booleans: exact element-wise, real mismatch count
        differing = int((actual != expected).sum())
        ok = differing == 0
        return (
            ok,
            0.0 if ok else float("inf"),
            differing,
            "" if ok else "%d element(s) differ (integer/bool exact match)" % differing,
        )
    key = str(actual.dtype)
    if key not in policy:
        return (False, float("inf"), actual.numel(), "no dtype policy for %s" % key)
    atol, rtol = policy[key]
    a = actual.detach().to("cpu")
    e = expected.detach().to("cpu")
    # accumulate EVERY failing category before returning: no early exit
    # hides simultaneous failures
    details: List[str] = []
    total_mismatches = 0
    a_nan = torch.isnan(a)
    e_nan = torch.isnan(e)
    nan_pattern_bad = int((a_nan ^ e_nan).sum())
    if nan_pattern_bad:
        total_mismatches += nan_pattern_bad
        details.append("NaN pattern mismatch on %d element(s)" % nan_pattern_bad)
    both_nan = a_nan & e_nan
    if bool(both_nan.any()) and not allows_nan:
        # only elements where BOTH are NaN and the case forbids NaN;
        # pattern-mismatch NaNs are already counted above (no double count)
        disallowed = int(both_nan.sum())
        total_mismatches += disallowed
        details.append("NaN on %d element(s) but case does not allow NaN" % disallowed)
    a_inf = torch.isinf(a)
    e_inf = torch.isinf(e)
    inf_pattern_bad = int((a_inf != e_inf).sum())
    if inf_pattern_bad:
        total_mismatches += inf_pattern_bad
        details.append("infinity pattern mismatch on %d element(s)" % inf_pattern_bad)
    sign_bad = int((a_inf & e_inf & (torch.sign(a.double()) != torch.sign(e.double()))).sum())
    if sign_bad:
        total_mismatches += sign_bad
        details.append("infinity sign mismatch on %d element(s)" % sign_bad)
    # compare entries where BOTH operands are finite against tolerance
    # (NaN-allowed cases too: matching the NaN pattern never excuses
    # differing finite values). Element categories are DISJOINT - each
    # element is counted in exactly one category, never twice: one-sided
    # NaN is nan-pattern, both-NaN is the allows_nan rule, one-sided inf is
    # inf-pattern, both-inf is the sign rule, both-finite is tolerance.
    finite = ~(a_nan | a_inf | e_nan | e_inf)
    max_abs = 0.0
    if bool(finite.any()):
        af = a[finite].double()
        ef = e[finite].double()
        diff = (af - ef).abs()
        max_abs = float(diff.max())
        elem_ok = diff <= (atol + rtol * ef.abs())
        finite_bad = int((~elem_ok).sum())
        if finite_bad:
            total_mismatches += finite_bad
            details.append("%d finite element(s) differ beyond tolerance" % finite_bad)
    ok = total_mismatches == 0
    return (ok, max_abs, total_mismatches, "" if ok else "; ".join(details))


# ---------------------------------------------------------------------------
# receipts (atomic, append-only, strict-JSON-clean, never overwritten)
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _torch_version() -> str:
    return str(torch.__version__)


def _case_results_payload(results: List[CaseResult]) -> List[Dict[str, Any]]:
    return [
        {
            "case_id": r.case_id,
            "status": r.status,
            "max_abs": _finite_or_none(r.max_abs),
            "mismatch_count": r.mismatch_count,
            "detail": r.detail,
        }
        for r in results
    ]


def build_receipt(
    *,
    status: str,
    golden: GoldenSet,
    candidate_id: str,
    candidate_digest: Optional[str],
    reference_digest: str,
    results: List[CaseResult],
) -> Dict[str, Any]:
    if reference_digest != golden.reference_digest:
        raise DiffEqError(
            "reference digest mismatch: requested %s but golden pins %s"
            % (reference_digest, golden.reference_digest)
        )
    finite_max = [r.max_abs for r in results if isinstance(r.max_abs, float) and math.isfinite(r.max_abs)]
    counts = [r.mismatch_count for r in results]
    mismatch_total: Optional[int] = None if any(c is None for c in counts) else sum(counts)
    receipt: Dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "when_utc": _utc_now(),
        "status": status,
        "torch_version": _torch_version(),
        "golden_path": golden.path,
        "golden_vectors_sha256": golden.vectors_sha256,
        "golden_canonical_stream_sha256": golden.manifest.get("canonical_stream_sha256"),
        "golden_case_count": len(golden.cases),
        "golden_reference_digest": golden.reference_digest,
        "candidate_id": candidate_id,
        "candidate_digest": candidate_digest,
        "case_results": _case_results_payload(results),
        "mismatch_count_total": mismatch_total,
        "max_abs": max(finite_max) if finite_max else None,
    }
    return receipt


def write_receipt(receipt: Dict[str, Any], path: str) -> None:
    """Atomically persist a receipt and REFUSE to overwrite an existing file.

    Receipts are promotion evidence: clobbering a previous run's receipt at
    the same path is refused (append-only discipline). Each run names its own
    receipt path. tempfile in the target directory + fsync + os.replace; a
    crash never leaves a partial receipt or a stray .tmp behind.
    """
    target = os.path.abspath(path)
    directory = os.path.dirname(target) or "."
    if os.path.exists(target):
        raise DiffEqError(
            "refusing to overwrite existing receipt %s (append-only discipline; "
            "each run writes a new receipt path)" % target
        )
    os.makedirs(directory, exist_ok=True)
    payload = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    fd, tmp_path = tempfile.mkstemp(prefix=".diffeq-receipt-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        # atomic no-clobber publication: os.link fails with FileExistsError if
        # a concurrent run created the target between the check and now
        # (no TOCTOU window); the content is already fully written + fsynced
        try:
            os.link(tmp_path, target)
        except FileExistsError:
            raise DiffEqError(
                "refusing to overwrite existing receipt %s (concurrent create "
                "detected; append-only discipline)" % target
            )
        except OSError as exc:
            # NO direct-write fallback: a non-atomic target write could
            # expose a partial receipt or leave a truncated file after a
            # crash. Fail closed instead.
            raise DiffEqError(
                "no atomic no-clobber publication available for %s (%s); "
                "failing closed rather than writing non-atomically" % (target, exc)
            )
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                # a leftover .tmp is acceptable; a cleanup failure must never
                # mask a successful publication or flip a published verdict
                pass


# ---------------------------------------------------------------------------
# gate runners
# ---------------------------------------------------------------------------

def _worse(current: str, candidate: str) -> str:
    return candidate if _STATUS_RANK[candidate] > _STATUS_RANK[current] else current


def _error_receipt(
    message: str,
    *,
    golden_path: Optional[str],
    candidate_id: str,
    candidate_digest: Optional[str],
    reference_digest: Optional[str],
    output_receipt: Optional[str] = None,
) -> GateResult:
    receipt: Dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "when_utc": _utc_now(),
        "status": "ERROR",
        "torch_version": _torch_version(),
        "error": message,
        "golden_path": os.path.abspath(golden_path) if golden_path else None,
        "candidate_id": candidate_id,
        "candidate_digest": candidate_digest,
        "reference_digest": reference_digest,
    }
    if output_receipt:
        try:
            write_receipt(receipt, output_receipt)
        except Exception:  # noqa: BLE001 - never mask the original failure
            pass  # with a receipt-write failure; the result still carries it
    return GateResult(status="ERROR", receipt=receipt, results=())


def run_differential(
    candidate: Callable[[GoldenCase], Dict[str, torch.Tensor]],
    *,
    golden_path: str,
    candidate_id: str,
    candidate_digest: Optional[str] = None,
    reference_digest: str,
    output_receipt: Optional[str] = None,
) -> GateResult:
    """Execute the candidate on every golden case and compare bit-exactly.

    Verdicts (severity-monotone; an earlier severe verdict is never
    downgraded by a later case):
      PASS  - every case compared equal under the dtype policy;
      FAIL  - at least one comparison mismatched (measured, immutable);
      ERROR - golden integrity failure, reference-digest mismatch, or
              candidate contract violation (exception, non-Mapping output,
              missing/extra output names). ERROR outranks FAIL.
    """
    try:
        golden = load_golden(golden_path)
    except Exception as exc:  # noqa: BLE001 - load_golden normalizes, be safe anyway
        return _error_receipt(
            "golden load failed: %s" % exc,
            golden_path=golden_path,
            candidate_id=candidate_id,
            candidate_digest=candidate_digest,
            reference_digest=reference_digest,
            output_receipt=output_receipt,
        )
    if reference_digest != golden.reference_digest:
        return _error_receipt(
            "reference digest mismatch: requested %s but golden pins %s"
            % (reference_digest, golden.reference_digest),
            golden_path=golden_path,
            candidate_id=candidate_id,
            candidate_digest=candidate_digest,
            reference_digest=reference_digest,
            output_receipt=output_receipt,
        )
    results: List[CaseResult] = []
    status = "PASS"
    for case in golden.cases:
        try:
            outputs = candidate(case)
            if isinstance(outputs, Mapping):
                outputs = dict(outputs)
            if not isinstance(outputs, dict):
                raise DiffEqError(
                    "candidate returned %s, expected Mapping of tensors"
                    % type(outputs).__name__
                )
            missing = sorted(set(case.expected.keys()) - set(outputs.keys()))
            extra = sorted(set(outputs.keys()) - set(case.expected.keys()))
            if missing or extra:
                raise DiffEqError(
                    "case %s output names mismatch: missing=%s extra=%s"
                    % (case.case_id, missing, extra)
                )
            case_status = "PASS"
            case_max = 0.0
            case_mismatch: Optional[int] = 0
            details: List[str] = []
            for name in sorted(case.expected.keys()):
                ok, max_abs, mismatch_count, detail = compare_tensor(
                    outputs[name], case.expected[name], allows_nan=case.allows_nan
                )
                if isinstance(max_abs, float) and math.isfinite(max_abs):
                    case_max = max(case_max, max_abs)
                if mismatch_count is None:
                    case_mismatch = None  # incomparable: no meaningful count
                elif case_mismatch is not None:
                    case_mismatch += mismatch_count
                if not ok:
                    details.append("%s: %s" % (name, detail))
            if details:
                case_status = "FAIL"
            else:
                case_status = "PASS"
            status = _worse(status, case_status)
            results.append(
                CaseResult(case.case_id, case_status, case_max, case_mismatch, "; ".join(details))
            )
        except Exception as exc:  # noqa: BLE001 - any candidate failure is ERROR
            status = _worse(status, "ERROR")
            results.append(
                CaseResult(case.case_id, "ERROR", float("inf"), 0, "candidate raised: %s" % exc)
            )
    receipt = build_receipt(
        status=status,
        golden=golden,
        candidate_id=candidate_id,
        candidate_digest=candidate_digest,
        reference_digest=reference_digest,
        results=results,
    )
    if output_receipt:
        try:
            write_receipt(receipt, output_receipt)
        except Exception as exc:  # noqa: BLE001 - receipt I/O failure is ERROR
            return _error_receipt(
                "receipt write failed: %s" % exc,
                golden_path=golden_path,
                candidate_id=candidate_id,
                candidate_digest=candidate_digest,
                reference_digest=reference_digest,
                output_receipt=None,  # never retry/clobber the same path
            )
    return GateResult(status=status, receipt=receipt, results=tuple(results))


def self_differential(golden_path: str, output_receipt: Optional[str] = None) -> GateResult:
    """The gate must pass itself: the reference adapter vs its own golden
    vectors must be PASS with max_abs exactly 0.0 on every case. Any failure
    path (including a missing or corrupt golden) yields status ERROR with a
    receipt, never an uncaught exception. A nonzero max_abs on a PASS
    self-differential is itself a defect and is recorded as FAIL."""
    from szl_block_kv._diffeq_vectors import reference_adapter  # stdlib+torch only

    try:
        reference_digest = golden_reference_digest_of(golden_path)
    except Exception as exc:  # noqa: BLE001 - ANY failure is an ERROR receipt
        return _error_receipt(
            "self-differential digest read failed: %s" % exc,
            golden_path=golden_path,
            candidate_id=CANDIDATE_SELF_REFERENCE,
            candidate_digest=None,
            reference_digest=None,
            output_receipt=output_receipt,
        )
    try:
        return _self_differential_run(reference_adapter, golden_path, reference_digest, output_receipt)
    except Exception as exc:  # noqa: BLE001 - the gate NEVER escapes with a raw traceback
        return _error_receipt(
            "self-differential crashed: %s" % exc,
            golden_path=golden_path,
            candidate_id=CANDIDATE_SELF_REFERENCE,
            candidate_digest=None,
            reference_digest=reference_digest,
            output_receipt=output_receipt,
        )


def _self_differential_run(
    reference_adapter,
    golden_path: str,
    reference_digest: str,
    output_receipt: Optional[str],
) -> GateResult:
    result = run_differential(
        reference_adapter,
        golden_path=golden_path,
        candidate_id=CANDIDATE_SELF_REFERENCE,
        candidate_digest=None,
        reference_digest=reference_digest,
        output_receipt=None,  # single receipt write below, after the zero-check
    )
    if result.status == "PASS":
        not_zero = [r for r in result.results if r.max_abs != 0.0]
        if not_zero:
            receipt = dict(result.receipt)
            receipt["status"] = "FAIL"
            receipt["error"] = "self-differential PASS requires max_abs exactly 0.0; got %s" % [
                (r.case_id, r.max_abs) for r in not_zero
            ]
            result = GateResult(status="FAIL", receipt=receipt, results=result.results)
    if output_receipt:
        try:
            write_receipt(result.receipt, output_receipt)
        except Exception as exc:  # noqa: BLE001 - receipt I/O failure is ERROR,
            return _error_receipt(  # never a traceback, never a same-path retry
                "receipt write failed: %s" % exc,
                golden_path=golden_path,
                candidate_id=CANDIDATE_SELF_REFERENCE,
                candidate_digest=None,
                reference_digest=reference_digest,
                output_receipt=None,
            )
    return result


def golden_reference_digest_of(golden_path: str) -> str:
    """Read the pinned reference digest from the manifest without executing
    anything (used so callers cannot pass a different digest by accident)."""
    manifest_path = os.path.join(os.path.abspath(golden_path), "manifest.json")
    if not os.path.isfile(manifest_path):
        raise DiffEqError("manifest.json not found at %s" % manifest_path)
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:  # noqa: BLE001 - fail-closed on any read/parse error
        raise DiffEqError("manifest unreadable/malformed at %s: %s" % (manifest_path, exc)) from exc
    digest = manifest.get("reference_digest")
    if not isinstance(digest, str) or not digest:
        raise DiffEqError("manifest has no reference_digest")
    return digest
