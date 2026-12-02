"""szl-block-kv C-1 differential-equivalence gate (fail-closed).

Gate contract (STATE-MAP invariant): any future kernel (Triton or otherwise)
must demonstrate bit-exact differential equivalence against the pinned CPU
reference on review-pinned golden vectors BEFORE promotion. This module is
the gate itself: it loads a golden set, executes a candidate adapter, compares
per-dtype with zero tolerance (bit-exact), and emits an immutable receipt.

No-claims: this module NEVER imports Triton at module scope (or anywhere).
The candidate is injected as a callable; the gate measures, it does not
assert (DOC-TRUTH). Failed comparisons are never relabeled (NO-FAKED-GREEN).
Receipts are append-only artifacts written atomically (RECEIPT-UNIQUENESS).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

GOLDEN_FORMAT_VERSION = 1
RECEIPT_SCHEMA = "szl.diffeq.receipt.v1"
CANDIDATE_SELF_REFERENCE = "self-reference"

#: Per-dtype (atol, rtol). All zeros: the C-1 gate is bit-exact by design.
#: No cross-dtype casting is ever performed to make a comparison pass.
DTYPE_POLICY: Dict[str, Tuple[float, float]] = {
    "torch.float64": (0.0, 0.0),
    "torch.float32": (0.0, 0.0),
    "torch.float16": (0.0, 0.0),
    "torch.bfloat16": (0.0, 0.0),
    "torch.complex64": (0.0, 0.0),
    "torch.complex128": (0.0, 0.0),
}

#: Integer / boolean tensors use torch.equal (exact match), no tolerance.


class DiffEqError(RuntimeError):
    """Fail-closed error: golden integrity, adapter contract, or receipt I/O.

    A DiffEqError NEVER coexists with a PASS verdict. Callers must treat it
    as a hard stop (ERROR), not as a soft skip.
    """


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    status: str  # "PASS" | "FAIL" | "ERROR"
    max_abs: float  # float64 diagnostic; exact 0.0 on self-differential PASS
    mismatch_count: int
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
    """Canonical byte stream: metadata JSON || contiguous raw bytes."""
    if not isinstance(tensor, torch.Tensor):
        raise DiffEqError(
            "case %s tensor %r is not a torch.Tensor (got %s)"
            % (case_id, tensor_name, type(tensor).__name__)
        )
    contiguous = tensor.detach().to("cpu").contiguous()
    return _metadata_json(case_id, tensor_name, contiguous) + contiguous.numpy().tobytes()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_case_sha256(case_id: str, tensors: Dict[str, torch.Tensor]) -> str:
    """SHA-256 over the canonical stream of a case: metadata+bytes per output
    tensor, hashed in sorted tensor-name order (ORDER-INDEPENDENCE for
    writers; the reader verifies the same construction)."""
    stream = hashlib.sha256()
    for name in sorted(tensors.keys()):
        stream.update(canonical_tensor_bytes(case_id, name, tensors[name]))
    return stream.hexdigest()


# ---------------------------------------------------------------------------
# golden loading (fail-closed)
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
    """Load and fully verify a golden set before any candidate executes.

    Every integrity failure raises DiffEqError (fail-closed): missing files,
    hash mismatch, duplicate case ids, malformed manifest, or a golden
    produced against a different reference digest.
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
        inputs = raw.get("inputs")
        expected = raw.get("expected")
        if not isinstance(inputs, dict) or not isinstance(expected, dict) or not expected:
            raise DiffEqError("golden case %s missing inputs/expected tensors" % case_id)
        for mapping, label in ((inputs, "inputs"), (expected, "expected")):
            for name, tensor in mapping.items():
                if not isinstance(tensor, torch.Tensor):
                    raise DiffEqError("case %s %s[%r] is not a tensor" % (case_id, label, name))
        recorded = manifest_cases.get(case_id)
        if not isinstance(recorded, dict):
            raise DiffEqError("manifest has no recorded entry for case %r" % case_id)
        actual_sha = canonical_case_sha256(case_id, expected)
        if recorded.get("case_sha256") != actual_sha:
            raise DiffEqError(
                "case %s expected-tensor sha256 mismatch: manifest %r != actual %s"
                % (case_id, recorded.get("case_sha256"), actual_sha)
            )
        parsed.append(
            GoldenCase(
                case_id=case_id,
                inputs=inputs,
                expected=expected,
                allows_nan=bool(raw.get("allows_nan", False)),
                params=dict(raw.get("params", {})),
            )
        )
    stream_sha = manifest.get("canonical_stream_sha256")
    recomputed = _sha256(
        b"".join(
            canonical_tensor_bytes(c.case_id, name, c.expected[name])
            for c in parsed
            for name in sorted(c.expected.keys())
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
      1. both are tensors; identical keys handled by the caller;
      2. identical dtype and shape (no cross-dtype casting to pass);
      3. integers / booleans: torch.equal (exact);
      4. floats/complex per-dtype atol/rtol from DTYPE_POLICY (all 0.0:
         bit-exact); NaN counts as equal only if the case sets allows_nan;
         infinities must match exactly including sign;
      5. mismatch_count = number of failing elements; max_abs is a
         float64 diagnostic ONLY, never a pass criterion.
    """
    policy = DTYPE_POLICY if dtype_policy is None else dtype_policy
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return (False, float("inf"), 1, "non-tensor operand")
    if actual.dtype != expected.dtype:
        return (False, float("inf"), max(1, actual.numel()), "dtype mismatch %s vs %s" % (actual.dtype, expected.dtype))
    if actual.shape != expected.shape:
        return (False, float("inf"), max(1, actual.numel()), "shape mismatch %s vs %s" % (tuple(actual.shape), tuple(expected.shape)))
    if actual.numel() == 0:
        return (True, 0.0, 0, "empty")
    if not (actual.dtype.is_floating_point or actual.dtype.is_complex):
        # integers and booleans: exact torch.equal, no tolerance
        ok = bool(torch.equal(actual, expected))
        return (ok, 0.0 if ok else float("inf"), 0 if ok else 1, "integer/bool torch.equal=%s" % ok)
    key = str(actual.dtype)
    if key not in policy:
        return (False, float("inf"), actual.numel(), "no dtype policy for %s" % key)
    atol, rtol = policy[key]
    a = actual.detach().to("cpu")
    e = expected.detach().to("cpu")
    a_nan = torch.isnan(a)
    e_nan = torch.isnan(e)
    if bool((a_nan ^ e_nan).any()):
        return (False, float("inf"), int((a_nan ^ e_nan).sum()), "NaN pattern mismatch")
    if bool(a_nan.any()):
        if not allows_nan:
            return (False, float("inf"), int(a_nan.sum()), "NaN present but case does not allow NaN")
        finite_mask = ~a_nan
        diff = (a[finite_mask].double() - e[finite_mask].double()).abs()
        max_abs = float(diff.max()) if diff.numel() else 0.0
        return (True, max_abs, 0, "NaN pattern equal and case allows NaN")
    a_inf = torch.isinf(a)
    e_inf = torch.isinf(e)
    if bool((a_inf != e_inf).any()):
        return (False, float("inf"), int((a_inf != e_inf).sum()), "infinity pattern mismatch")
    if bool((a_inf & (torch.sign(a.double()) != torch.sign(e.double()))).any()):
        bad = int((a_inf & (torch.sign(a.double()) != torch.sign(e.double()))).sum())
        return (False, float("inf"), bad, "infinity sign mismatch")
    # compare only finite entries; matching infinities (same sign) are equal
    finite = ~(a_nan | a_inf)
    if bool(finite.any()):
        af = a[finite].double()
        ef = e[finite].double()
        diff = (af - ef).abs()
        max_abs = float(diff.max())
        elem_ok = diff <= (atol + rtol * ef.abs())
        mismatch_count = int((~elem_ok).sum())
    else:
        max_abs = 0.0
        mismatch_count = 0
    ok = mismatch_count == 0
    return (ok, max_abs, mismatch_count, "" if ok else "%d element(s) differ beyond tolerance" % mismatch_count)


# ---------------------------------------------------------------------------
# receipts (atomic, append-only, immutable)
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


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
    receipt: Dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "when_utc": _utc_now(),
        "status": status,
        "golden_path": golden.path,
        "golden_vectors_sha256": golden.vectors_sha256,
        "golden_canonical_stream_sha256": golden.manifest.get("canonical_stream_sha256"),
        "golden_case_count": len(golden.cases),
        "golden_reference_digest": golden.reference_digest,
        "candidate_id": candidate_id,
        "candidate_digest": candidate_digest,
        "case_results": [
            {
                "case_id": r.case_id,
                "status": r.status,
                "max_abs": r.max_abs,
                "mismatch_count": r.mismatch_count,
                "detail": r.detail,
            }
            for r in results
        ],
    }
    if status == "PASS":
        receipt["max_abs"] = max((r.max_abs for r in results), default=0.0)
        receipt["mismatch_count_total"] = sum(r.mismatch_count for r in results)
    else:
        receipt["max_abs"] = max(
            (r.max_abs for r in results if r.max_abs != float("inf")), default=float("inf")
        )
        receipt["mismatch_count_total"] = sum(r.mismatch_count for r in results)
    return receipt


def write_receipt(receipt: Dict[str, Any], path: str) -> None:
    """Atomically persist a receipt: tempfile in the target directory, fsync,
    os.replace. The receipt on disk is immutable once written; re-running the
    gate writes a NEW file (or overwrites only when the caller names the same
    path for a fresh measurement - the content always reflects the measured
    run, never an edited verdict)."""
    target = os.path.abspath(path)
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    payload = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    fd, tmp_path = tempfile.mkstemp(prefix=".diffeq-receipt-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# ---------------------------------------------------------------------------
# gate runners
# ---------------------------------------------------------------------------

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

    Verdicts:
      PASS  - every case compared equal under the dtype policy;
      FAIL  - at least one comparison mismatched (measured, immutable);
      ERROR - golden integrity failure or candidate contract violation
              (exception, missing/extra output names). ERROR is fail-closed:
              it is never downgraded to PASS.
    """
    try:
        golden = load_golden(golden_path)
    except DiffEqError as exc:
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "when_utc": _utc_now(),
            "status": "ERROR",
            "error": "golden load failed: %s" % exc,
            "golden_path": os.path.abspath(golden_path),
            "candidate_id": candidate_id,
            "candidate_digest": candidate_digest,
            "reference_digest": reference_digest,
        }
        if output_receipt:
            write_receipt(receipt, output_receipt)
        return GateResult(status="ERROR", receipt=receipt, results=())

    if reference_digest != golden.reference_digest:
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "when_utc": _utc_now(),
            "status": "ERROR",
            "error": "reference digest mismatch: requested %s but golden pins %s"
            % (reference_digest, golden.reference_digest),
            "golden_path": golden.path,
            "candidate_id": candidate_id,
            "candidate_digest": candidate_digest,
            "reference_digest": reference_digest,
        }
        if output_receipt:
            write_receipt(receipt, output_receipt)
        return GateResult(status="ERROR", receipt=receipt, results=())
    results: List[CaseResult] = []
    status = "PASS"
    for case in golden.cases:
        try:
            outputs = candidate(case)
            if not isinstance(outputs, dict):
                raise DiffEqError("candidate returned %s, expected Mapping" % type(outputs).__name__)
            missing = sorted(set(case.expected.keys()) - set(outputs.keys()))
            extra = sorted(set(outputs.keys()) - set(case.expected.keys()))
            if missing or extra:
                raise DiffEqError(
                    "case %s output names mismatch: missing=%s extra=%s"
                    % (case.case_id, missing, extra)
                )
            case_ok = True
            case_max = 0.0
            case_mismatch = 0
            details: List[str] = []
            for name in sorted(case.expected.keys()):
                ok, max_abs, mismatch_count, detail = compare_tensor(
                    outputs[name], case.expected[name], allows_nan=case.allows_nan
                )
                case_max = max(case_max, max_abs) if max_abs != float("inf") else float("inf")
                case_mismatch += mismatch_count
                if not ok:
                    case_ok = False
                    details.append("%s: %s" % (name, detail))
            if case_ok:
                results.append(CaseResult(case.case_id, "PASS", case_max, 0, ""))
            else:
                status = "FAIL"
                results.append(
                    CaseResult(case.case_id, "FAIL", case_max, case_mismatch, "; ".join(details))
                )
        except Exception as exc:  # noqa: BLE001 - any candidate failure is ERROR
            status = "ERROR"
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
        write_receipt(receipt, output_receipt)
    return GateResult(status=status, receipt=receipt, results=tuple(results))


def self_differential(golden_path: str, output_receipt: Optional[str] = None) -> GateResult:
    """The gate must pass itself: the reference adapter vs its own golden
    vectors must be PASS with max_abs exactly 0.0 on every case. Any other
    outcome is a defect of the gate or the golden set, never a candidate's
    fault, and is recorded honestly."""
    from szl_block_kv._diffeq_vectors import reference_adapter  # stdlib+torch only

    result = run_differential(
        reference_adapter,
        golden_path=golden_path,
        candidate_id=CANDIDATE_SELF_REFERENCE,
        candidate_digest=None,
        reference_digest=golden_reference_digest_of(golden_path),
        output_receipt=output_receipt,
    )
    if result.status == "PASS":
        not_zero = [r for r in result.results if r.max_abs != 0.0]
        if not_zero:
            receipt = dict(result.receipt)
            receipt["status"] = "FAIL"
            receipt["error"] = "self-differential PASS requires max_abs exactly 0.0; got %s" % [
                (r.case_id, r.max_abs) for r in not_zero
            ]
            if output_receipt:
                write_receipt(receipt, output_receipt)
            return GateResult(status="FAIL", receipt=receipt, results=result.results)
    return result


def golden_reference_digest_of(golden_path: str) -> str:
    """Read the pinned reference digest from the manifest without executing
    anything (used so callers cannot pass a different digest by accident)."""
    manifest_path = os.path.join(os.path.abspath(golden_path), "manifest.json")
    if not os.path.isfile(manifest_path):
        raise DiffEqError("manifest.json not found at %s" % manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    digest = manifest.get("reference_digest")
    if not isinstance(digest, str) or not digest:
        raise DiffEqError("manifest has no reference_digest")
    return digest
