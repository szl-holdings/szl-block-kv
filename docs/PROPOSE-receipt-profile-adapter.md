# PROPOSE: szl-governed-receipt-profile/v1 adapter design

- **Status:** PROPOSE-ONLY design document. No runtime code, schema, or verifier changes in this PR. Stays OPEN for owner adjudication.
- **Profile:** szl-governed-receipt-profile/v1, hosted at governed-receipt-spec docs/szl-receipt-v1-profile.md (PR #66, squash tip 126a16e370447cd43828c424cfc51f011f4f38a0).
- **Design provenance:** OUROBOROS lane-C Kimi advisory nonces DPASSC1-DESIGN-7a4e19 (unified design), DPASSC2R-RECONCILE-4d9f2a (reconciliation ruling: profile over format), DPASSC3-ADAPTERS-8c21e7 (this adapter design). Receipts in SZLHOLDINGS/wave-logs mesh/2026-12-04/ouroboros/lane-c-*/.
- **No deployment witness:** nothing here claims this adapter is deployed, signed, trusted, or executed. Qualification, when it exists, is replay of the complete pinned fixture matrix per profile section 10.

## Adapter scope

Propose-only payload-reference adapter for torch-ext/szl_block_kv/_chain.py, documenting NaN/Inf and three defects without claiming fixes.

## Non-goals

- No runtime change to paged_attn, admission, ReceiptChain, or KV-cache behavior.
- No new hash semantics for block payloads and no re-derivation of runtime digest (3,11).
- No claim that the three known defects are repaired by this design document.
- No process-local chain state presented as a distributed witness or deployment attestation (0,11).

## Design (proposed)

- Define reference_for_block(block_ref,payload_bytes)->{block_ref,payload_sha256,bytes_len}; hash exact resolved bytes with SHA-256 (4,11).
- Define bind_append(chain_entry,payload_ref) and verify_reference(entry,resolved_bytes); payload references add no alternate digest ownership (3,11).
- Treat current NaN/Inf acceptance as a legacy defect boundary: new adapter-owned JSON rejects them, while legacy verification reports a explicit compatibility result (9.4).
- Specify a future paged_attn validation boundary requiring q shape, dtype, device, and layout checks before use; this PR supplies no implementation.
- Specify a future admit conflict check: conflicting physical index yields denied admission and an auditable reason, never silent overwrite.
- Specify ReceiptChain as process-local mutable state; external verification needs exported entries and cannot infer global ordering or persistence (3,11).
- For exported chains check prev, genesis zeros, and seq; payload references verify independently without changing signed bytes (3).
- Evidence from observed payload hashing is MEASURED; caller block metadata is CALLER_DECLARED; unresolved payloads are UNAVAILABLE, never zero-filled (9.1).
- Optional freshness binds source_tip and recomputed artifact_sha256; unresolved or mismatched block bytes yield STALE or UNAVAILABLE (9.2).
- Any future repair is versioned and receipted old-to-new; unknown state versions fail closed and no migration silently rehashes legacy payloads (4,9.3).

## Test plan (proposed conformance vectors)

- Fixture: exact block bytes match payload_sha256; mutation, wrong length, and unresolved references fail or become UNAVAILABLE as specified (9.1).
- Fixture: NaN and Infinity are rejected by new adapter ingestion; legacy vectors are labeled compatibility-only, never silently rewritten (9.4).
- Design conformance vectors for invalid q shape, dtype, device, and layout, explicitly marked proposed until an owner-approved implementation exists.
- Design admission vectors where conflicting physical indexes are denied and identical idempotent retries are handled explicitly.
- Export process-local chains and test bad prev, bad seq, reordering, and filtered-subset rejection without asserting distributed consensus (3,12).
- Test mixed signed and unsigned receipts with integrity-only, signature-verified, and SKIP outcomes under the pinned verifier (5,10).

## Migration note

Legacy chains and payload bytes remain verifiable as-is; stricter non-finite handling and defect repairs require separate versioned, receipted migrations (4,9.3,9.4).

## Cross-repo note

All five designs are PROPOSE-ONLY under section 11: owner adjudication is required, no runtime changes or deployment witnesses are claimed, and qualification uses only the complete pinned offline fixture replay (10).
