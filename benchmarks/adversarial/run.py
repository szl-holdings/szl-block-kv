#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""C-2 adversarial bench runner (bench, not gate).

Runs the adversarial catalog (cases.py) with the pinned CPU reference on the
reference side and - optionally - an injected candidate adapter on the
candidate side, in the same machine and process. Compares via the C-1 gate's
own compare_tensor (bit-exact policy, NaN rules included). Produces a strict
JSON report; exits 0 iff every probe meets its pinned expectation. FAIL and
unexpected exceptions are recorded per probe, never crash the run, and still
write the report (fail-closed: report written, nonzero exit).

NON-CLAIMS (binding): no performance claims of any kind; wall-clock timings
are recorded as observational diagnostics ONLY and are never compared,
aggregated into a figure of merit, or used in any verdict. This runner never
reads or writes the C-1 golden set.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "torch-ext"))

from szl_block_kv._diffeq import (
    _environment_stamp,
    canonical_tensor_bytes,
    compare_tensor,
)

import cases as adv_cases

SCHEMA = "szl.adversarial.bench.v1"


def _digest(probe_id: str, outputs: Dict[str, Any]) -> str:
    stream = hashlib.sha256()
    for name in sorted(outputs.keys()):
        stream.update(canonical_tensor_bytes(probe_id, name, outputs[name]))
    return stream.hexdigest()


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return value if abs(value) != float("inf") and value == value else None


def _load_candidate(module_path: str, factory_name: str) -> Callable[[Any], Dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("szl_adversarial_candidate", module_path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot build import spec for %s" % module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise ValueError("candidate module has no callable factory %r" % factory_name)
    adapter = factory()
    if not callable(adapter):
        raise ValueError("candidate factory did not return a callable adapter")
    return adapter


def _run_probe(probe: adv_cases.Probe, candidate: Optional[Callable[..., Dict[str, Any]]]) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "probe_id": probe.probe_id,
        "category": probe.category,
        "seed": probe.seed,
        "rationale": probe.rationale,
        "expected_status": probe.expected_status,
        "expected_error": probe.expected_error,
        "allows_nan": probe.allows_nan,
        "mutation_probe": probe.mutation,
        "observed": "FAIL",
        "ok": False,
        "determinism_ok": None,
        "mutation_detected": None,
        "ref_sha256": None,
        "cand_sha256": None,
        "max_abs": None,
        "mismatch_count": None,
        "detail": None,
        "error": None,
        "observed_error": None,
        "ref_ms": None,
        "cand_ms": None,
    }
    try:
        if probe.expected_status == "ERROR":
            try:
                probe.execute()
            except Exception as exc:  # noqa: BLE001 - the pinned contract IS the exception
                message = str(exc)
                record["observed_error"] = "%s: %s" % (type(exc).__name__, message[:200])
                if probe.expected_error and probe.expected_error.lower() in message.lower():
                    record["observed"] = "PASS"
                    record["ok"] = True
                    record["detail"] = "error contract honored: " + message[:200]
                else:
                    record["error"] = (
                        "raised without the pinned message %r" % probe.expected_error
                    )
            else:
                record["error"] = "expected a pinned error (%r) but the probe completed" % (
                    probe.expected_error,
                )
            return record

        # PASS path: reference side (pinned, never mutated)
        t0 = time.perf_counter()
        ref = probe.run_reference()
        t1 = time.perf_counter()
        record["ref_ms"] = (t1 - t0) * 1000.0
        record["ref_sha256"] = _digest(probe.probe_id, ref)

        def _candidate_once() -> Dict[str, Any]:
            if candidate is not None and probe.build_case is not None:
                return candidate(probe.run_candidate_input())
            return probe.run_reference()

        t2 = time.perf_counter()
        c1 = _candidate_once()
        t3 = time.perf_counter()
        c2 = _candidate_once()
        t4 = time.perf_counter()
        record["cand_ms"] = ((t3 - t2) + (t4 - t3)) / 2.0 * 1000.0
        # Validate both candidate runs before mutation controls or tensor comparison.
        if any(not isinstance(outputs, dict) or set(outputs) != set(ref)
               for outputs in (c1, c2)):
            record["error"] = "candidate output names do not match the pinned reference"
            return record
        if probe.mutate is not None:
            c1 = probe.mutate(c1)
            c2 = probe.mutate(c2)
        d1 = _digest(probe.probe_id, c1)
        d2 = _digest(probe.probe_id, c2)
        record["cand_sha256"] = d1
        record["determinism_ok"] = d1 == d2

        compare_ok = True
        max_abs = 0.0
        mismatch_total: Optional[int] = 0
        details: List[str] = []
        for name in sorted(ref.keys()):
            ok_n, max_abs_n, mismatch_n, detail_n = compare_tensor(
                c1[name], ref[name], allows_nan=probe.allows_nan
            )
            compare_ok = compare_ok and ok_n
            max_abs = max(max_abs, max_abs_n)
            if mismatch_n is None:
                mismatch_total = None
            elif mismatch_total is not None:
                mismatch_total += mismatch_n
            if detail_n:
                details.append("%s: %s" % (name, detail_n))
        record["max_abs"] = _finite_or_none(max_abs)
        record["mismatch_count"] = mismatch_total
        record["detail"] = "; ".join(details)[:400] or None

        if probe.mutation:
            record["mutation_detected"] = not compare_ok
            record["observed"] = "PASS" if (not compare_ok and record["determinism_ok"]) else "FAIL"
            record["ok"] = record["observed"] == "PASS"
            if compare_ok:
                record["error"] = "mutation probe was NOT detected: compare passed"
        else:
            record["observed"] = (
                "PASS" if (compare_ok and record["determinism_ok"]) else "FAIL"
            )
            record["ok"] = record["observed"] == "PASS"
            if not record["determinism_ok"]:
                record["error"] = "candidate outputs differ across repeat runs"
            elif not compare_ok:
                record["error"] = "candidate differs from the pinned reference"
        return record
    except Exception as exc:  # noqa: BLE001 - fail-closed per probe, never a crash
        record["observed"] = "FAIL"
        record["ok"] = False
        record["error"] = "probe raised %s: %s" % (type(exc).__name__, str(exc)[:300])
        return record


def run_all(
    candidate: Optional[Callable[..., Dict[str, Any]]] = None,
    catalog: Optional[List[adv_cases.Probe]] = None,
) -> Dict[str, Any]:
    probes = list(catalog) if catalog is not None else adv_cases.build_catalog()
    records = [_run_probe(p, candidate) for p in probes]
    statuses = {
        "PASS": sum(1 for r in records if r["observed"] == "PASS"),
        "FAIL": sum(1 for r in records if r["observed"] == "FAIL"),
    }
    try:
        environment = _environment_stamp(None)
    except Exception as exc:  # noqa: BLE001 - stamp failure is recorded, not hidden
        environment = {"stamp_error": "%s: %s" % (type(exc).__name__, exc)}
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment,
        "candidate": None,
        "probe_count": len(records),
        "category_count": len({r["category"] for r in records}),
        "statuses": statuses,
        "all_pass": statuses["FAIL"] == 0 and statuses["PASS"] == len(records),
        "no_claims": list(adv_cases.NO_CLAIMS),
        "adaptation_notes": [
            "candidate injection applies to materializable probes only; "
            "direct-API probes stay reference-vs-reference in candidate mode",
            "no real candidate kernel exists yet; without --candidate flags "
            "this bench is reference-vs-reference plus mutation detection",
            "the C-1 golden set is never read or written by this bench",
        ],
        "probes": records,
    }
    return report


def _candidate_block(args: argparse.Namespace) -> Optional[Callable[..., Dict[str, Any]]]:
    if not args.candidate_module and not args.candidate_factory:
        return None
    if not args.candidate_module or not args.candidate_factory:
        raise ValueError("--candidate-module and --candidate-factory must be given together")
    return _load_candidate(args.candidate_module, args.candidate_factory)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="path for the strict-JSON bench report")
    parser.add_argument("--report", help="optional path for a markdown rendering of the report")
    parser.add_argument("--candidate-module", help="path to a candidate module file")
    parser.add_argument("--candidate-factory", help="factory callable in the candidate module")
    parser.add_argument("--candidate-id", help="human-readable candidate identifier")
    parser.add_argument("--candidate-digest", help="hex digest of the candidate artifact (provenance)")
    args = parser.parse_args(argv)

    try:
        candidate = _candidate_block(args)
    except Exception as exc:  # noqa: BLE001 - fail-closed, never a traceback
        print("candidate load failed (fail-closed): %s" % exc)
        return 1

    report = run_all(candidate=candidate)
    report["candidate"] = (
        {
            "module": args.candidate_module,
            "factory": args.candidate_factory,
            "id": args.candidate_id,
            "digest": args.candidate_digest,
        }
        if candidate is not None
        else None
    )

    try:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
    except Exception as exc:  # noqa: BLE001 - report write failure is a hard failure
        print("report write failed: %s" % exc)
        return 2

    if args.report:
        try:
            import report as adv_report

            with open(args.report, "w", encoding="utf-8") as handle:
                handle.write(adv_report.render(report))
        except Exception as exc:  # noqa: BLE001
            print("markdown report write failed: %s" % exc)
            return 2

    print(
        "adversarial bench: %d/%d probes PASS, %d FAIL (report: %s)"
        % (
            report["statuses"]["PASS"],
            report["probe_count"],
            report["statuses"]["FAIL"],
            args.out,
        )
    )
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
