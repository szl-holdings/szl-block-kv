# FP8/NVFP4 KV-Quantization Receipt Axis for szl-block-kv — 2026-12-09 Estate Frontier Labor

- Provenance: owner directive 'do all your recommendations... make it do manual labour we orchestrate'.
- Manual labor: Kimi K3.1 Pro (kimi-k3.1-pro:cloud) on the device ollama rail 127.0.0.1:11434, work order nonce SZL-KIMI-LABOR1209-KV9 (echoed EXACT). Orchestration, review, and publication by the Vibe orchestrator seat.
- Doctrine: MODEL OUTPUT IS ADVISORY LABOR, NON-GATING. This is a study plan, NOT an implementation claim; no kernel code was changed. Fail-closed, no fabricated claims, never print secrets, zero-spend, zero-stomp (additive file only).
- Scope: FP8-e4m3 vs NVFP4 tradeoffs, kv_quant receipt schema extension, seven-step plan, degradation-honest benchmark protocol.
- Receipt home: SZLHOLDINGS/salad-flagship54-v1/receipts/2026-12-09-frontier-labor/

---

SZL-KIMI-LABOR1209-KV9

1. **Quantization options**
   - **FP8 E4M3:** 1 byte/K-or-V element plus scales. Tag the exact variant, e.g. `fp8_e4m3fn`; do not treat E4M3 variants as interchangeable. Support per-tensor, per-head/channel, and per-token/head scaling. Finer scales reduce clipping and outlier damage but increase scale traffic and kernel complexity. Expected to be safer than NVFP4, not universally lossless.
   - **NVFP4:** packed E2M1 values, normally two per byte; conventional NVFP4 uses 16-element blocks with E4M3 block scales and a tensor/global scale. Record the actual recipe rather than inferring it from `nvfp4`.
   - Ignoring padding and global metadata, 16-element NVFP4 costs `0.5 + 1/16 = 0.5625` bytes/element: 4.5 effective bits, versus 8 bits for FP8 before FP8 scale overhead. Real savings also include alignment, partial pages, scale pages, and fragmentation.
   - Define scale blocks in **logical** `[token, kv_head, channel]` coordinates before physical packing. Never silently cross K/V, token, head, or page boundaries.
   - Quantize K and V independently; their outlier behavior differs. Keep Q unquantized initially. Specify dequantization and attention accumulation dtypes separatelyâNVFP4 storage does not imply FP4 accumulation.

2. **Receipt schema extension**
   ```text
   kv_quant: {
     schema_version,
     status: accepted_quantized | degraded_fallback | rejected,
     requested_format, effective_format,
     source_dtype, dequant_dtype, accum_dtype,
     logical_axis_order, logical_shape,
     page_block_shape, stored_layout, stored_strides,
     k: QuantAxis,
     v: QuantAxis,
     block_table_root, logical_token_span, block_sequence,
     parent_receipt,
     calibration_digest, quant_recipe_digest, kernel_build_digest,
     degradation: null | {
       reason, failed_check, fallback_format,
       fallback_receipt, affected_token_span
     }
   }

   QuantAxis: {
     format_tag,
     scale_scope, scale_block_shape, scale_dtype,
     global_scale_bits | null,
     scale_shape, scale_strides,
     payload_length, payload_sha3_256,
     scale_length, scale_sha3_256,
     packing_order, bit_order, padding_rule,
     rounding_mode, saturation_rule,
     dequantization_order
   }
   ```
   - Hash the **exact stored payload and scale bytes**, including specified padding. Content-address scale blobs; unavailable scales are a verification failure.
   - Compute `receipt_id = SHA3-256(domain_separator || canonical_encoding(all fields except receipt_id))`. Fix integer widths, float-bit encoding, endianness, and canonical serialization.
   - Bind the existing physical block ID, logical token span, block-table root, and mutation sequence. Hash values alone must not permit stale or reordered block acceptance.
   - Reject unsupported versions/tags, missing fields, nonfinite or nonpositive scales, impossible shapes/strides, length overflow, digest mismatch, and broken receipt chains.
   - A permitted recompute or BF16 fallback receives `degraded_fallback`; it must not retain `accepted_quantized` or be counted as quantized savings.

3. **Seven-step implementation plan**
   1. Freeze logical layouts, supported format tags, scale recipes, canonical encoding, domain separators, and acceptance states.
   2. Implement reference quantize/dequantize/verify code; calibrate K and V separately on representative traces disjoint from evaluation data.
   3. Extend paged allocation for packed payloads, scale storage, alignment, strides, and partial blocks. Publish data, scales, and receipt atomically under a new block sequence.
   4. Extend Triton attention loads and scale application. Validate metadata before kernel launch; make native and dequantize-to-BF16/FP16 paths explicit.
   5. Emit receipts for sealed blocks and every mutable-block revision. Bind payload, scales, block-table root, calibration, recipe, and parent receipt.
   6. Build an offline verifier with strict schema, bounds, digest, chain, and scale checks. Add corruption, truncation, replay, reorder, and unknown-version tests.
   7. Shadow-run against the unquantized cache, collect benchmarks, enforce preregistered quality/performance gates, then stage rollout with explicit fallback telemetry and rollback.

4. **Honest risks**
   - **Accuracy:** long-context retrieval, copying, rare-token generation, and deep reasoning may degrade before average perplexity moves. NVFP4 block scaling handles local range, not lost mantissa precision. K-only, V-only, and layer-specific sensitivity may differ.
   - **Performance:** reduced HBM traffic and larger cache capacity can be offset by packing, scale gathers, dequantization, transposes, and poor Triton codegen. Small-batch or compute-bound decoding may become slower.
   - **Capacity:** nominal 2Ã FP8-to-NVFP4 payload compression is not end-to-end savings. Scale storage, partial pages, duplicated metadata, and fallback blocks reduce it.
   - **Receipts:** SHA3 hashing and persistence can consume meaningful CPU/GPU time and bandwidth. Unverified blocks may be used only under an explicitly measured policy; they cannot be reported accepted.
   - **Security/availability:** hashes provide integrity only when the trusted root is protected; they do not alone provide authenticity. Fail-closed behavior can reduce cache hits and availability, while fallback can increase memory and latency.

5. **Benchmark protocol**
   - **Configurations:** same model revision and serving path for BF16/FP16 baseline, each FP8 scale scope, and NVFP4-16. Run all primary configurations with identical receipts; use no-receipt runs only to isolate hashing overhead.
   - **Workloads:** disjoint calibration/evaluation sets; short and long contexts, multiple needle depths, multi-needle retrieval, QA, summarization, code, and ordinary generation. Fix decoding seeds/settings and report per model, context length, layer pattern, and concurrency.
   - **Recall:** report gold evidence/needle recall and exact-match retrieval. As a diagnostic, report attention top-k agreement  
     `R@k = |TopK_baseline â© TopK_quantized| / k`,  
     by layer/head where practical; do not present this as task-quality recall.
   - **Quality:** report task score delta `Qq â Q0`, relative loss for higher-is-better metrics, perplexity ratio, and worst-workload results with confidence intervals. Do not hide regressions in a single average.
   - **Bytes:** measure allocated K/V payload + scales + alignment + quantization metadata for identical logical tokens. Report block tables and receipts separately and in the end-to-end total:  
     `KV_bytes_saved = 1 â B_quantized / B_baseline`.  
     Also report bytes/token, maximum tokens at fixed memory, fragmentation, and actual bytes by effective format. Exclude fallback capacity from quantized savings claims.
   - **Serving cost:** TTFT, TPOT, end-to-end p50/p95/p99 latency, prefill/decode throughput, peak memory, quant/dequant kernel time, scale traffic, SHA3 time, verification latency, and fallback rate. Compare at fixed batch/concurrency and at equal memory capacity.
   - **Acceptance tests:** offline-verify accepted blocks; inject payload/scale bit flips, wrong format tags, stale block-table roots, truncation, duplication, and replay. All must fail closed and produce accurate rejection/degradation receipts.
   - Publish the recall/quality-versus-bytes-saved Pareto frontier, including negative results. A configuration passes only if its preregistered quality, recall, latency, and fail-closed gates all pass.

