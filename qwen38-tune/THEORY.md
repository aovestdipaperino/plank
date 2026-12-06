# Theoretical Ceilings: Qwen3.8-Flash-Next (Q4) on Apple M5 Max

## Hardware Inventory (Measured — not spec sheet)
- **Machine:** MacBook Pro, Apple M5 Max
- **CPU:** 18 cores (6 Super / perflevel0 + 12 Performance / perflevel1)
- **GPU:** Apple M5 Max, 40 GPU cores, Metal 4 (`MTLGPUFamilyMetal4 = 1`), Unified Memory (128 GB total, 107.5 GiB recommended max working set)
- **Power:** AC Power
- **Measured Device-to-Device Copy Bandwidth (512 MiB × 4):** **535.4 GB/s**
- **Measured MPS FP16 GEMM:**
  - `4096³`: **62.69 TFLOPS**
  - `8192³`: **52.96 TFLOPS**
- **Practical compute ceiling (50% of measured peak):** **26.5–31.3 TFLOPS**

## Model Inventory
- **Checkpoint:** `/Users/enzo/.plank/models/Qwen3.8-Flash-Next-Q4.gguf` (177.27 GB total on disk; 102.40 GB BF16 per-layer n-gram table stays on SSD; **69.74 GiB** resident weights)
- **Architecture:** `qwen4exp`
  - 48 trunk layers (`blk.0`–`blk.47`): 36 GDN linear-attention + 12 full-attention (`full_attention_interval = 4`)
  - 1 built-in MTP predictor layer (`blk.48`, full-attention + MoE)
  - `hidden_size = 2560`, `vocab_size = 248,320`, `hyper_connection.count = 4`, `hc_low_rank = 320`
  - Full attention: 24 Q heads, 2 KV heads, `head_dim = 256`, block-sparse indexer (`top_k = 2048`)
  - GDN linear attention: 16 groups, 48 time-step rank, `state_size = 128`, `inner_size = 6144`
  - MoE: 512 routed experts (`top_k = 10`, `ffn_len = 640`: Q4_K gate/up, MXFP4 down) + 1 shared expert (`Q8_0`, `ffn_len = 640`)
  - Native context: 262,144 tokens

## Exact Byte Accounting per Decoded Token (c1, short context)

| Component | Quant | Bytes / token | Share |
|---|---|---:|---:|
| Dense projections (36 GDN + 12 full-attn + indexer + PLE) | Q8_0 / F16 | 2.938 GB | 42.4% |
| Routed experts (10 / 512 × 48 layers) | Q4_K + MXFP4 | 1.303 GB | 18.8% |
| Hyper-connection mixers (48 layers + head) | F16 | 1.283 GB | 18.5% |
| LM head (`output.weight`, 2560 × 248,320) | Q8_0 | 0.675 GB | 9.7% |
| MoE router (`ffn_gate_inp`, 48 layers) | F32 | 0.252 GB | 3.6% |
| Shared experts (48 layers) | Q8_0 | 0.251 GB | 3.6% |
| GDN recurrent state R+W (36 × 48 × 128² × 4B × 2) | F32 | 0.226 GB | 3.3% |
| **Total (non-speculative trunk)** | — | **6.929 GB** | **100.0%** |

- **MTP predictor (`blk.48`) per draft step:**
  - Layer weights (dense + HC + 10/512 routed + shared): **0.146 GB**
  - Full LM head (`output.weight`): **0.675 GB** (**82.2%** of draft bytes!)
  - Total with full head: **0.821 GB / draft**
  - Total with pruned 32K–64K draft head: **0.233–0.320 GB / draft**

## Theoretical Ceilings (at 535.4 GB/s measured bandwidth)

### Single-User Decode (c1, short context)
| Mode | Bytes / step | Step Floor | Ceiling (tok/s) |
|---|---:|---:|---:|
| Ordinary decode (`k=0`) | 6.929 GB | 12.94 ms | **77.3 tok/s** |
| MTP `k=1` (full head, `a=1.75`) | 9.026 GB | 16.86 ms | **103.8 tok/s** |
| MTP `k=1` (32K pruned head, `a=1.75`) | 8.438 GB | 15.76 ms | **111.0 tok/s** |
| MTP `k=2` (32K pruned head, `a=2.30`) | 9.926 GB | 18.54 ms | **124.1 tok/s** |

### Prefill (Compute-bound, 50% practical peak = 26.5–31.3 TFLOPS)
- Active linear parameters per token: ~5.98 B → **11.95 GFLOPs/tok**
- Full-attention FLOPs (12 layers, 24 heads, d=256): `+0.147 M × L` FLOPs/tok (+1.21 GFLOPs/tok at 8K)
- **Practical ceiling @ 1K–8K prompt:** **2,000–2,370 tok/s**

### Memory Budget (128 GB unified, 107.5 GiB recommended max working set)
- Resident weights: 69.74 GiB
- Available for KV cache + GDN state + prefill scratch: ~37.8 GiB under recommended max working set (keep ≥2 GiB headroom → target ≤105 GiB total).
