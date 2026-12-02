#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Run the C-1 differential-equivalence gate from the command line.

Modes (mutually exclusive):
  --self-reference                    the reference adapter vs its own golden
  --candidate-module + factory flags  an injected candidate implementation

Exit code 0 iff the verdict is PASS. FAIL and ERROR are nonzero (fail-closed):
a red gate never promotes a kernel.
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
    DiffEqError,
    run_differential,
    self_differential,
)
from szl_block_kv._diffeq_vectors import DEFAULT_REFERENCE_DIGEST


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

    if args.self_reference:
        result = self_differential(args.golden, output_receipt=args.receipt)
    else:
        if not args.candidate_module or not args.candidate_factory:
            parser.error("--candidate-module and --candidate-factory are required for candidate mode")
        candidate = load_candidate_factory(args.candidate_module, args.candidate_factory)
        result = run_differential(
            candidate,
            golden_path=args.golden,
            candidate_id=args.candidate_id or args.candidate_module,
            candidate_digest=args.candidate_digest,
            reference_digest=args.reference_digest,
            output_receipt=args.receipt,
        )
    print(json.dumps(result.receipt, indent=2, sort_keys=True))
    return 0 if result.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
