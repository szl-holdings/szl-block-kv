#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Run the C-1 differential-equivalence gate from the command line.

Modes (mutually exclusive):
  --self-reference                    the reference adapter vs its own golden
  --candidate-module + factory flags  an injected candidate implementation

Ordering (fail-closed): in candidate mode the golden set is fully verified
(hashes + reference digest) BEFORE any candidate code is imported or
executed. Exit code 0 iff the verdict is PASS; FAIL and ERROR are nonzero.
Every failure path emits an ERROR receipt when --receipt is given; no
failure escapes as an uncaught traceback.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

from szl_block_kv._diffeq import (
    RECEIPT_SCHEMA,
    DiffEqError,
    load_golden,
    run_differential,
    self_differential,
    write_receipt,
)
from szl_block_kv._diffeq_vectors import DEFAULT_REFERENCE_DIGEST, reference_adapter


def load_candidate_factory(module_path: str, factory_name: str) -> Callable:
    spec = importlib.util.spec_from_file_location("diffeq_candidate_module", module_path)
    if spec is None or spec.loader is None:
        raise DiffEqError("cannot load candidate module %s" % module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise DiffEqError("candidate module has no callable %r" % factory_name)
    return factory()


def _error_exit(message: str, args, receipt_written: bool = False) -> int:
    import datetime

    import torch

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "status": "ERROR",
        "when_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "torch_version": str(torch.__version__),
        "error": message,
        "golden_path": args.golden,
        "candidate_id": getattr(args, "candidate_id", None) or "self-reference",
        "reference_digest": args.reference_digest,
    }
    if args.receipt and not receipt_written:
        try:
            write_receipt(receipt, args.receipt)
        except Exception:  # noqa: BLE001 - never mask the original failure
            pass  # with a receipt-write failure
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", required=True, help="golden set directory (manifest.json + vectors.pt)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-reference", action="store_true")
    mode.add_argument("--candidate-module", help="path to a candidate module file")
    parser.add_argument("--candidate-factory", help="factory callable in the candidate module returning the adapter")
    parser.add_argument("--candidate-id", help="human-readable candidate identifier for the receipt")
    parser.add_argument("--candidate-digest", help="hex digest of the candidate artifact (optional provenance)")
    parser.add_argument("--reference-digest", default=DEFAULT_REFERENCE_DIGEST)
    parser.add_argument("--receipt", help="write the gate receipt JSON to this path")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except Exception as exc:  # noqa: BLE001 - absolute last resort: still emit
        return _error_exit("unexpected gate failure: %s" % exc, args)


def _run(args) -> int:
    if args.self_reference:
        # self_differential never raises: every failure is an ERROR GateResult;
        # this except belt is the last-resort boundary (e.g. receipt I/O)
        try:
            result = self_differential(args.golden, output_receipt=args.receipt)
        except Exception as exc:  # noqa: BLE001 - fail-closed, never a traceback
            # the runner owns the receipt path; never retry/clobber it
            return _error_exit(
                "self-reference mode crashed: %s" % exc, args, receipt_written=bool(args.receipt)
            )
        print(json.dumps(result.receipt, indent=2, sort_keys=True))
        return 0 if result.status == "PASS" else 1

    if not args.candidate_module or not args.candidate_factory:
        return _error_exit(
            "--candidate-module and --candidate-factory are required for candidate mode", args
        )

    # 1. verify golden integrity BEFORE any candidate code executes
    try:
        golden = load_golden(args.golden)
        if args.reference_digest != golden.reference_digest:
            raise DiffEqError(
                "reference digest mismatch: requested %s but golden pins %s"
                % (args.reference_digest, golden.reference_digest)
            )
    except DiffEqError as exc:
        return _error_exit("golden pre-verification failed: %s" % exc, args)

    # 2. only now import and execute candidate code (ANY import/factory
    #    failure - ImportError, RuntimeError, syntax error - is ERROR)
    try:
        candidate = load_candidate_factory(args.candidate_module, args.candidate_factory)
    except Exception as exc:  # noqa: BLE001 - candidate code, never a traceback
        return _error_exit("candidate load failed: %s" % exc, args)

    # 3. run the gate
    try:
        result = run_differential(
            candidate,
            golden_path=args.golden,
            candidate_id=args.candidate_id or args.candidate_module,
            candidate_digest=args.candidate_digest,
            # r6: the GATING comparison target is the pinned CPU
            # reference recomputed LIVE on this machine; stored expected
            # bytes are provenance (informational live_vs_stored)
            reference_factory=lambda: reference_adapter,
            reference_id="szl_block_kv._diffeq_vectors.reference_adapter",
            reference_digest=args.reference_digest,
            output_receipt=args.receipt,
        )
    except Exception as exc:  # noqa: BLE001 - gate crash is ERROR, receipt kept
        return _error_exit("gate run crashed: %s" % exc, args)
    print(json.dumps(result.receipt, indent=2, sort_keys=True))
    return 0 if result.status == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DiffEqError as exc:
        print("diffeq-gate: fail-closed error: %s" % exc, file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:  # noqa: BLE001 - absolute last resort
        print("diffeq-gate: unexpected failure: %s" % exc, file=sys.stderr)
        raise SystemExit(1)
