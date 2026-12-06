# ds4-kernel-oracle

A tiny C harness that `#include`s `refs/ds4/ds4.c`, so its `static` CPU kernels are reachable, runs them on seeded random inputs and prints the results as JSON. `ds4-engine`'s Rust quant kernels are replayed against that JSON (`crates/ds4-engine/tests/fixtures/kernels.json`) with no C needed at test time.

## Regenerate

```sh
tools/ds4-kernel-oracle/gen.sh
```

Needs `cc` and the `refs/ds4` submodule. Everything is built in a temp directory (never inside `refs/ds4`); only `kernels.json` is written. Output is deterministic (fixed xorshift64* seed), so a rerun must leave the file unchanged.

## How it links

`ds4.c` has no `main` but references symbols from its sibling CPU-core sources. `gen.sh` compiles exactly the Makefile's `CPU_CORE_OBJS` siblings (`ds4_image`, `ds4_distributed`, `ds4_tp`, `ds4_ssd`, `ds4_layer_pack`) with `-DDS4_NO_GPU` into the temp dir and links them with the harness (`-lm -pthread`).

## Numeric policy

Compiled `-O2 -ffp-contract=off`, no `-ffast-math`. `-U__ARM_NEON -U__ARM_FEATURE_DOTPROD` select the portable scalar branch of every kernel, so the oracle is identical on arm64 and x86 and has a well defined float reduction order. The production C builds `-O3 -ffast-math` (and NEON/dotprod on Apple silicon), which may reassociate float sums: compare integer results exactly, final f32 results by bit pattern only where the Rust reproduces the scalar order, otherwise within relative `1e-5`.

Floats are stored as u32 bit patterns, raw bytes as lowercase hex (little-endian struct layouts). Denormal-only activation vectors are deliberately not generated: the C computes `1/scale` which overflows to inf and `lrintf(inf)` is implementation-defined. `tiny_magnitude` (about 1e-36) and `denormal_mix` cover the small end instead.

## Fixture families

Top level: `{"seed", "generator", "policy", "families": {<name>: {"c_function", "notes", "cases": [...]}}}`. Line numbers refer to `refs/ds4/ds4.c` at the pinned commit.

| family | cases | C function wrapped | fields per case |
|---|---|---|---|
| `f16_to_f32` | 1 | `f16_to_f32` (3842) | `result[65536]`: f32 bits for every f16 pattern |
| `q8_0_quantize` | 84 | `quantize_q8_0_activation` (9570), the activation quantizer behind `matvec_q8_0_*` and `cpu_decode_quantize_q8_0` (10054) | `kind`, `n`, `x`, `xq` (hex int8), `scales` (f32 bits per 32-block). The C keeps `qs` and scales in separate arrays |
| `q8_k_quantize` | 79 | `ds4_quantize_row_q8_K` (4058) | `kind`, `n`, `x`, `blocks` (hex `block_q8_K`, 292 B: f32 d, 256 i8, 16 i16 bsums) |
| `q8_0_dot` | 99 | `dot_q8_0_row` (9333; calls `dot_i8_32`, 9319), n in 32/64/160/512/5120 | `n`, `row` (hex `block_q8_0`, 34 B), `x`, `xq`, `scales`, `result` |
| `q2_k_dot_q8_k` | 71 | `ds4_vec_dot_q2_K_q8_K` (4098), n in 256/512/1024/2304/5120 | `n`, `row` (hex `block_q2_K`, 84 B), `x`, `xq` (hex `block_q8_K`), `result` |
| `q2_k_value` | 8 | `q2_k_value_f32` (4218) | `row` (2 blocks hex), `values[512]` f32 bits |
| `iq2_xxs_dot_q8_k` | 71 | `ds4_vec_dot_iq2_xxs_q8_K` (4655), what `matvec_iq2_xxs_*` call (directly, or twice through `ds4_vec_dot_iq2_xxs_pair_q8_K`, 4744) | `n`, `row` (hex `block_iq2_xxs`, 66 B), `x`, `xq`, `result` |
| `iq2_xxs_dot_f32` | 71 | `ds4_vec_dot_iq2_xxs_f32` (4560) | `n`, `row`, `x`, `result` |
| `f16_dot` | 99 | `dot_f16_row` (9183), n in 1/7/32/64/5120 | `n`, `row` (hex f16), `x`, `result` |

The Q8_0 dot's `xq`/`scales` are the quantizer's output over `x`, so the dot can be replayed from `xq`/`scales` alone, or end to end from `x`.

## Milestone 2b families

`rms_norm` (ds4.c:9147/9156/9165), `sigmoid_stable` (12812), `hc_split_sinkhorn` (12111),
`hc_sum_post` (`hc_weighted_sum_one` 12192, `hc_post_one` 12291, output-head weights 16395),
`rope_tail` (`rope_tail_layer_inplace` 12685, run under the V4.1 shape). Norms and the
hyper-connection sums are bit-exact; functions calling libm (`expf`, `cosf`, `sinf`, `powf`,
`logf`) are compared with a few-ulp tolerance, RoPE with an absolute 5e-7 because the C fuses
`cosf`/`sinf` into one sincos call.

## Milestone 2c-2 families

`f32_to_f16` (`f32_to_f16` 3877), `kv_quant` (`dsv4_fp8_kv_quantize_row_inplace_cpu` 3963, `dsv4_indexer_qat_row_inplace_cpu` 4044), `swa_decode` (the KV half of `layer_attention_raw_swa_one` 15455: rope, fp8, `kv_cache_push_raw`, then `layer_attention_rows_one`; a replicated loop because the real function needs a whole layer's tensors), `compressor_state` (`compressor_pool_decode_state` 14845, `compressor_finish_prefill_state_cpu` 14800), `compressor_decode` (`compressor_decode_one` 14900, real call, plus `kv_cache_push_comp`), `indexer_allowed` (`indexer_allowed_decode_one` 15329, real call) and `mixed_attention` (`layer_attention_mixed_one` 15086, real call). Bulk f32 arrays in these families are little-endian hex. Compressor and indexer cases use ratios 1, 2 and 4 (the C's overlapped two-lane path is `ratio == 4`; V4.1's own layout only has 0/2/1).

## Milestone 2d families (`moe.json`)

`oracle moe` (run by `gen.sh` after the default mode) writes `tests/fixtures/moe.json`, so `kernels.json` is untouched. Families: `router_probs` (`softplus_stable` 12943, `layer_router_probs_one` 13107), `router_select` (`layer_topk_selected_experts_from_probs` 13189, `layer_hash_selected_experts` 13086, `layer_hash_router_weights_from_probs` 13120; real 384/6 geometry), `routed_moe` (real `layer_routed_moe_one` 13216) and `ffn_layer` (real `layer_ffn_one` 13956 without steering). Routed and layer cases use a small fake shape (n_embd 256/512, n_ff_exp 256) because real tensors would not fit; only the experts the C selected are stored. Real n_embd (5120) is covered by the kernel fixtures, not here.

## Milestone 2e families (`engram.json`)

`oracle engram` writes `tests/fixtures/engram.json`. Families: `layout_valid` (`ds4_engram_layout_valid`), `hash` (`ds4_engram_hash`, history carried across chunks, masks, rejected inputs), `row_read` (`ds4_engram_table_open`/`ds4_engram_read`/`ds4_engram_read_batch` on temp files, every valid E4M3 code and E8M0 scale, NaN and overflow refusals), `engram_add` and `pipeline`. The C has no CPU version of the gate and injection (the graph runs `kernel_dsv41_engram_add` on the GPU), so `engram_add` is a C transcription of the Metal kernel (`eg_add`, SIMD sum as lane partial sums added in lane order); the pipeline case chains the real hash, real row reads, the real `dot_f16_row` projection and that transcription. Tables are random bytes generated by the harness, never the real tensor.
