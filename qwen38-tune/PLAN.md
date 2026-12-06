# Optimization Plan & Experiment Log: Qwen3.8-Flash-Next (Q4) on Apple M5 Max

## Target & Constraints
- **Engine:** `plank` → `refs/ds4` (Metal backend, `qwen4exp`)
- **Model:** `/Users/enzo/.plank/models/Qwen3.8-Flash-Next-Q4.gguf` (69.74 GiB resident, 95.37 GiB disk n-grams)
- **Hardware:** Apple M5 Max, 40 GPU cores, 128 GB unified RAM (107.5 GiB recommended max working set), AC Power
- **Requirement:** Processor-specific optimizations MUST be detected and applied at runtime (`ds4_metal_detect_proc_profile()` in `refs/ds4/ds4_metal.m`). Pre-M5 chips retain their existing tuned kernels.
- **Quality constraint:** Lossless / bit-exact greedy equivalence (6/6 prompt output hashes match baseline; `make test-qwen4-kernels` passes; 4K needle retrieval passes).

## Baseline (`exp-00-baseline`, HEAD `a895db4`)
| Metric | Baseline (idle M5 Max) | Ceiling | % Ceiling |
|---|---:|---:|---:|
| Warm residency load | 385.6 ms | — | — |
| Prefill @ 2048 | 1,296.0 tok/s | 2,000–2,370 tok/s | ~55–65% |
| Prefill @ +6144 (to 8192) | 1,275.2 tok/s | 2,000–2,370 tok/s | ~54–64% |
| Decode `k=0` @ 2048 | 52.18 tok/s | 77.3 tok/s | 67.5% |
| Decode `k=0` @ 8192 | 50.75 tok/s | 77.3 tok/s | 65.7% |
| MTP Decode (6-prompt median) | 74.58 tok/s | 104–124 tok/s | 60–72% |

## Experiment Log

| Exp | Change | Key Measurement | Hashes | Verdict & Reason |
|---|---|---|---|---|
| exp-00 | Baseline (`a895db4`) | p2048=1296, p6144=1275, d2048=52.18, MTP med=74.58 | 6/6 ref | BASELINE |
| exp-01 | `DS4_QWEN4_PREFILL_REUSE=1` (blocked conv) | p2048=1051, p6144=1067 (regressed vs baseline) | — | REJECT: blocked conv slower on M5 |
| exp-02 | `DS4_QWEN4_HC_NORM_REUSE=1` (<8192 tokens) | Within-pass `hc/gdn`: -7.9% at 2048, **+4.8% slower** at 6144 | — | REJECT: keep existing `>= 8192` threshold |
| exp-03 | `kernel_qwen4_idx_score_mm_nax` + `kernel_qwen4_attn_mm_nax` (Metal 4 TensorOps, KT=32, `need_rescale` fast-path) | Within-pass `attn/gdn`: **-18.6% at T=2048** (0.515→0.419), **-24.6% at T=6144** (0.837→0.631) | 6/6 exact | **KEEP** (runtime-detected on M5+ NAX) |
| exp-04 | `kernel_qwen4_dense_mm_f32_nax` (FP16 operand draft) | Failed `test_qwen4_kernels` FP32 tolerance (`1.24e-4`) | — | REJECT FP16 operands; upgraded to lossless FP32 |
| exp-05 | `kernel_qwen4_dense_mm_f32_nax` (lossless FP32 TensorOps) | `router/mid`: **-19.1% at T=6144** (0.139→0.112), **-13.6% at T=2048**; passes `<1e-6` FP32 test | 6/6 exact | **KEEP** (runtime-detected on M5+ NAX) |
| exp-06 | MTP depth `k=2` (`--mtp-draft 2`) | 63.58 vs 70.88 t/s (**-10.30%**) | 4/4 exact | REJECT: 2nd chained draft acceptance too low to cover extra routed experts |
| exp-07 | MTP draft LM head prefix pruning (`32K`, `48K`, `64K` vs `248K`) | `32K`: -3.08%; `48K`: +4.51% (slight prose dip); **`64K` (`65536`)**: **+3.63%** (73.45 vs 70.88 t/s, strong across code/prose/math; 3.8× smaller draft LM head) | 6/6 exact | **KEEP (`65536`)** (runtime-detected on M5+) |

## STATUS (Final)
- **Combined verified prefill speedup (within-pass normalized, immune to host GPU contention):**
  - **T=2048:** **+4.04%** end-to-end (`~1,296 → ~1,348 tok/s` idle equivalent)
  - **T=6144:** **+7.05%** end-to-end (`~1,275 → ~1,365 tok/s` idle equivalent; grows further at 16K–32K context as sparse attention & indexer dominate)
- **MTP decode speedup (quiet-GPU interleaved A/B):** **+3.63%** median (`~74.6 → ~77.3 tok/s` idle equivalent), 100% lossless bit-exact greedy equivalence.
- **What limits further gains:**
  - `gdn` linear-attention recurrence (`kernel_qwen4_gdn_scan_r4`, ~26% of prefill) is an inherently sequential per-token recurrence unless rewritten as a chunkwise WY-representation / matrix-form parallel scan (large algorithmic change).
  - Single-token decode (`k=0`) is already at 67.5% of the 535.4 GB/s raw copy bandwidth ceiling, with `moe_mid_q4k_nr1`, `moe_down_mxfp4_pf`, `hc_gate_mix_f16_pf`, and `mul_mv_q8_0` already M5-tuned in `refs/ds4`.
  - Host desktop GPU contention (`24–92%` intermittent `Device Utilization %`) limited raw multi-run wall-clock repeatability, which we solved via within-pass stage normalization (`DS4_QWEN4_TIMING=2`, `DS4_QWEN4_MOE_PROFILE=1`) and interleaved quiet-window A/B runs.
