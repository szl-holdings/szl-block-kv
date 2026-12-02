#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Regenerate the C-1 golden vector set from the pinned CPU reference.

Refuses to overwrite an existing golden set unless --approve-reference-change
is passed: a reference change is an estate-level event, not a convenience.
The printed manifest hashes are the receipt of what was produced.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

from szl_block_kv._diffeq_vectors import (
    DEFAULT_REFERENCE_DIGEST,
    generate_vectors,
    reference_adapter,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "tests" / "golden" / "diffeq" / "v1"),
    )
    parser.add_argument(
        "--reference-digest",
        default=DEFAULT_REFERENCE_DIGEST,
        help="pinned reference commit the vectors are generated against",
    )
    parser.add_argument(
        "--approve-reference-change",
        action="store_true",
        help="explicitly approve regenerating an existing golden set",
    )
    args = parser.parse_args(argv)

    manifest = generate_vectors(
        reference=reference_adapter,
        reference_digest=args.reference_digest,
        output_dir=args.output_dir,
        approve_reference_change=args.approve_reference_change,
    )
    print(json.dumps({
        "generated": args.output_dir,
        "reference_digest": manifest["reference_digest"],
        "case_count": manifest["case_count"],
        "vectors_sha256": manifest["vectors_sha256"],
        "canonical_stream_sha256": manifest["canonical_stream_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
