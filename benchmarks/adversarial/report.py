#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Render a C-2 adversarial bench JSON report as markdown.

The caveat header is MANDATORY and is emitted by construction. This renderer
never computes, prints, or implies any ratio between recorded timings: the
timings are observational diagnostics only.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "%.3f" % value
    return str(value).replace("|", "/")


def render(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# szl-block-kv adversarial bench report")
    lines.append("")
    lines.append("CAVEAT: observational only, single machine, single run.")
    lines.append(
        "CAVEAT: wall-clock timings are diagnostics, not a benchmark "
        "methodology, and are not comparable across runs or machines."
    )
    lines.append(
        "CAVEAT: no performance, parity, hardware-coverage, or merge "
        "recommendation is made or implied by this report."
    )
    lines.append("")
    lines.append("schema: %s" % report.get("schema"))
    lines.append("generated: %s" % report.get("generated"))
    lines.append("probes: %d | categories: %d" % (report.get("probe_count", 0), report.get("category_count", 0)))
    lines.append(
        "verdict: %s (PASS %d, FAIL %d)"
        % (
            "ALL-PASS" if report.get("all_pass") else "NOT-ALL-PASS",
            report.get("statuses", {}).get("PASS", 0),
            report.get("statuses", {}).get("FAIL", 0),
        )
    )
    candidate = report.get("candidate")
    lines.append(
        "candidate: %s"
        % ("none (reference-vs-reference)" if not candidate else str(candidate))
    )
    lines.append("")
    lines.append("## Non-claims (binding)")
    for claim in report.get("no_claims", []):
        lines.append("- %s" % claim)
    lines.append("")
    lines.append("## Probes")
    lines.append("")
    lines.append(
        "| probe | category | expected | observed | max_abs | mismatches | "
        "ref_ms | cand_ms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for probe in report.get("probes", []):
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                _cell(probe.get("probe_id")),
                _cell(probe.get("category")),
                _cell(probe.get("expected_status")),
                _cell(probe.get("observed")),
                _cell(probe.get("max_abs")),
                _cell(probe.get("mismatch_count")),
                _cell(probe.get("ref_ms")),
                _cell(probe.get("cand_ms")),
            )
        )
    lines.append("")
    lines.append("## Adaptation notes")
    for note in report.get("adaptation_notes", []):
        lines.append("- %s" % note)
    lines.append("")
    return "\n".join(lines)
