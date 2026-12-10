# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""F2-T1: content-addressed KV block identity.

Additive module (zero-stomp, torch-free): identity and admission policy only.
Honesty notes: no speedup claim, no kernel claim, no dedupe of anything that
is not an exact identity match; ambiguity is fail-closed (raise), never a
silent hit.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Tuple

BLOCKID_VERSION = "szl_block_kv/blockid/v1"

IDENTITY_FIELDS = (
    "tenant_policy",
    "model_hash",
    "adapter_hash",
    "layer",
    "token_range_hash",
    "rope_position",
    "dtype",
    "kernel_version",
)

DTYPE_ALIASES = {
    "float16": "fp16",
    "fp16": "fp16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "fp32",
    "fp32": "fp32",
}


class AmbiguousIdentityError(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason + (": " + detail if detail else ""))
        self.reason = reason
        self.detail = detail


def normalize_dtype(dtype: Any) -> str:
    if not isinstance(dtype, str) or not dtype.strip():
        raise AmbiguousIdentityError("UNKNOWN_DTYPE", repr(dtype))
    key = dtype.strip().lower()
    if key not in DTYPE_ALIASES:
        raise AmbiguousIdentityError("UNKNOWN_DTYPE", repr(dtype))
    return DTYPE_ALIASES[key]


def _hex64(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        c not in "0123456789abcdef" for c in value
    ):
        raise AmbiguousIdentityError("BAD_HEX64", field)
    return value


def _nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise AmbiguousIdentityError("MISSING_FIELD", field)
    return value


def _nonneg_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AmbiguousIdentityError("BAD_FIELD", field)
    return value


def block_key(
    tenant_policy: str,
    model_hash: str,
    adapter_hash: str,
    layer: int,
    token_range_hash: str,
    rope_position: int,
    dtype: str,
    kernel_version: str,
) -> str:
    """Exact identity key = sha256 over canonical JSON of all 8 fields."""
    identity = {
        "adapter_hash": _hex64(adapter_hash, "adapter_hash"),
        "dtype": normalize_dtype(dtype),
        "kernel_version": _nonempty_str(kernel_version, "kernel_version"),
        "layer": _nonneg_int(layer, "layer"),
        "model_hash": _hex64(model_hash, "model_hash"),
        "rope_position": _nonneg_int(rope_position, "rope_position"),
        "tenant_policy": _nonempty_str(tenant_policy, "tenant_policy"),
        "token_range_hash": _hex64(token_range_hash, "token_range_hash"),
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def token_range_hash(tokens) -> str:
    """Content hash of the token range: bind identity to exact contents."""
    canonical = json.dumps(list(tokens), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class BlockAdmissionCache:
    """Dedupe on exact identity only. Ambiguity raises; nothing partial hits."""

    def __init__(self) -> None:
        self._blocks: Dict[str, Any] = {}

    def admit(self, block: Mapping[str, Any]) -> Tuple[str, str]:
        if not isinstance(block, Mapping):
            raise AmbiguousIdentityError("BAD_BLOCK", "not a mapping")
        missing = [f for f in IDENTITY_FIELDS if f not in block or block[f] is None]
        if missing:
            raise AmbiguousIdentityError("AMBIGUOUS_IDENTITY", ",".join(missing))
        key = block_key(
            block["tenant_policy"], block["model_hash"], block["adapter_hash"],
            block["layer"], block["token_range_hash"], block["rope_position"],
            block["dtype"], block["kernel_version"],
        )
        if key in self._blocks:
            return key, "DEDUPED"
        self._blocks[key] = dict(block)
        return key, "ADMITTED"

    def __len__(self) -> int:
        return len(self._blocks)


def selfcheck() -> Dict[str, Any]:
    cache = BlockAdmissionCache()
    block = {
        "tenant_policy": "estate-default",
        "model_hash": "a" * 64,
        "adapter_hash": "b" * 64,
        "layer": 3,
        "token_range_hash": token_range_hash([1, 2, 3]),
        "rope_position": 128,
        "dtype": "float16",
        "kernel_version": "v1",
    }
    k1, s1 = cache.admit(block)
    k2, s2 = cache.admit(block)
    if s1 != "ADMITTED" or s2 != "DEDUPED" or k1 != k2:
        return {"ok": False, "module": BLOCKID_VERSION}
    return {"ok": True, "module": BLOCKID_VERSION, "head_key": k1}
