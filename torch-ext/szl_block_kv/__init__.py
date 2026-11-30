# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
from ._chain import ReceiptChain
from ._flex import (
    BlockMask,
    causal_block_mask,
    causal_mask_mod,
    flex_paged_attn,
    linear_decay_bias,
    selfcheck_flex,
)
from ._invariant import (
    CrossRegimeError,
    InvariantBundle,
    InvariantKeyedBlockTable,
    block_key,
    selfcheck_invariant,
)
from ._ops import PagedCache, paged_attn, reshape_and_cache, selfcheck
from ._portability import (
    CORRECTNESS_TOL,
    GENESIS,
    PROFILE_SCHEMA,
    RECEIPT_SCHEMA,
    probe_backend,
    sign_benchmark_receipt,
    strict_load_receipts,
    verify_receipts,
)

__all__ = [
    "ReceiptChain",
    "PagedCache",
    "paged_attn",
    "reshape_and_cache",
    "selfcheck",
    "InvariantBundle",
    "InvariantKeyedBlockTable",
    "CrossRegimeError",
    "block_key",
    "selfcheck_invariant",
    "BlockMask",
    "causal_block_mask",
    "causal_mask_mod",
    "flex_paged_attn",
    "linear_decay_bias",
    "selfcheck_flex",
    "probe_backend",
    "sign_benchmark_receipt",
    "verify_receipts",
    "strict_load_receipts",
    "CORRECTNESS_TOL",
    "GENESIS",
    "PROFILE_SCHEMA",
    "RECEIPT_SCHEMA",
]
__version__ = "0.1.0"
