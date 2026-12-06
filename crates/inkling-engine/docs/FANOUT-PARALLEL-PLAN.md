# Plan: Single-Session Concurrent Sub-Agents (Batched Decode + Parallel Tools)

## Goal

Enable a single session to run **$N$ concurrent sub-agents** (target $N = 2\text{–}8$, e.g., `plank`'s `fanout` tool) with:
1. **Batched GPU decode** across all currently-generating sub-agents (amortizing dense/LM-head weight reads and MoE expert union for **~2.3×–3.1× aggregate tok/s** on Apple M5 Max).
2. **Zero-copy shared prefix KV** across all sub-agents forked from the same parent context (no paged-KV allocator or radix tree needed).
3. **True CPU-parallel tool execution**, so sub-agents running bash/grep/file/test tools execute on background CPU threads while the remaining sub-agents keep decoding on the GPU without stalling.
4. **Zero regression for single-agent turns**: once `fanout` joins, the parent session immediately resumes `B = 1` with DSpark speculative decoding (~95 tok/s).

---

## Architecture Overview

```mermaid
flowchart LR
    P["Parent Session (B=1, DSpark)"] -->|"fanout(N subtasks)"| F["Fork N Slots over Shared Prefix [0..P)"]
    F --> S["In-Process Fanout Scheduler"]
    S -->|"Active Generating Slots (B <= N)"| G["Single Batched GPU Step (step_batch)"]
    G -->|"Next tokens"| S
    S -->|"Tool Call emitted by slot i"| T["CPU Worker Thread Pool (Parallel Tools)"]
    T -->|"Tool output delta"| PF["Prefill Slot i Suffix"]
    PF --> S
    S -->|"All N slots Done"| J["Deterministic Join (0..N order)"]
    J --> P
```

### Why Two-Tier KV Instead of Full Paged Attention
All sub-agents in a `fanout` share the exact same prefix `[0..P)` (system prompt + parent context). Splitting KV into two flat buffers eliminates page tables, eviction, and fragmentation:
- **Shared read-only prefix `[0..P)`**: already resident in the parent session's KV cache — zero copy.
- **Per-subagent suffix `[0..S_i)`**: small private KV buffer per slot (e.g., `S_cap = 8192` tokens → ~256 MB global KV + 168 MB sliding KV + **1.3 MB** for the 4 `kernel_size=4` short-conv ring buffers across 48 visits ≈ **~425 MB/slot**, or **~3.4 GB for 8 concurrent sub-agents** out of ~68 GiB headroom).

---

## Phased Implementation

### Phase 1 — Two-Tier KV & Per-Slot Conv State
**Where:** `inkling-work/src/engine.rs` (prototype) and/or `plank/crates/inkling-engine/src/{session.rs, state.rs, metalbackend.rs}` (production)

- Split mutable sequence state from `VisitCache`:
  - Keep the parent's `k_cache` / `v_cache` as the immutable prefix `[0..P)` during fan-out, and snapshot the parent's 4 short-conv states (`k_conv`, `v_conv`, `a_conv`, `m_conv` — 1.3 MB total across 48 visits) at position `P`.
  - Introduce `SlotCache` (allocated per active sub-agent for the duration of the fan-out):
    - `k_suffix`, `v_suffix`: `[suffix_cap, 8, 128]` FP16 for the 8 global visits; `[SLIDING_KV_CAP, 8, 128]` FP16 for the 40 sliding visits (seeded with the last `min(P, 1024)` tokens of the parent's sliding window).
    - `k_conv`, `v_conv`, `a_conv`, `m_conv`: initialized from the parent's conv snapshot at `P`.
    - `suffix_len: usize` (logical position is `P + suffix_len`).
- Add a clean `release_slots()` teardown so all private slot buffers are freed immediately when `fanout` completes.

### Phase 2 — Batched Multi-Slot Metal Kernels
**Where:** `inkling-work/src/shaders.metal` (and `plank/crates/inkling-engine/src/kernels.metal`)

Every compute-heavy batched kernel is **already sequence-agnostic** and reusable as-is on `[B, D]` ragged batches:
- `embed_q8_0_norm_batch`, `rms_norm_batch`, `depth_attention_batch`, `loop_gate_*_batch*`
- `q8_0_matmul_batch` & `q8_0_matmul_mma` (`B >= 16`)
- `moe_route_top8_batch`, `moe_group_experts`, `moe_gate_up_situ_grouped` / `mma`, `moe_down_grouped` / `mma`, `moe_reduce_8`
- `argmax_batch`

Add only **2 new Metal kernel variants** (plus a tiny KV-append variant):
1. **`short_conv_static_slots` & `short_conv_dynamic_slots`**
   - Input: `[B, C]` activations, `slot_ids[B]`, and a flat `[N_SLOTS, 3, C]` conv-state buffer.
   - Each thread `(b, c)` reads/updates `conv_state[slot_ids[b]]` independently (no cross-batch dependency during decode).
2. **`clip_qkr_vnorm_kv_slots`**
   - Writes each batch item `b`'s normalized `K`/`V` into `slot_suffix[slot_ids[b]][pos[b]]` (for sliding visits, into `slot_sliding[slot_ids[b]][(P + pos[b]) % SLIDING_KV_CAP]`).
3. **`inkling2_attn_decode_slots`**
   - For global visits: attends over two contiguous ranges — shared prefix `[0..P)` in `prefix_kv` followed by private suffix `[0..pos[b]]` in `slot_suffix[slot_ids[b]]` — using the same online-softmax + QK-clip + sink + relative-bias math as `inkling2_attn_decode_v2`.
   - For sliding visits: attends over the slot's own sliding ring buffer of length `min(P + pos[b] + 1, 1024)`.

### Phase 3 — Engine Batch API
**Where:** `inkling-work/src/engine.rs` (and `plank/crates/inkling-engine/src/api.rs` / `session.rs`)

Expose a minimal, self-contained batching surface:
- `fork_slots(&mut self, n: usize, suffix_cap: usize) -> Result<Vec<SlotId>>`
- `prefill_slot(&mut self, slot: SlotId, tokens: &[u32]) -> Result<u32>` — prefills a single slot's task prompt or tool-output delta using existing batched prefill kernels (attending over shared prefix + slot suffix).
- `step_batch(&mut self, active: &[(SlotId, u32)]) -> Result<Vec<u32>>` — advances all currently-generating slots by 1 token in a single GPU command buffer.
- `drop_slots(&mut self)` — frees all temporary slot allocations and restores parent `B = 1` mode.

> **Tip:** When `active.len() == 1` (e.g., all other sub-agents are busy running tools and only 1 is decoding), `step_batch` can route through the existing `B = 1` decode fast-path (or DSpark) so tail latency when 1 slow sub-agent remains is as fast as single-agent mode.

### Phase 4 — `plank` `run_fanout_tool` Parallel State Machine
**Where:** `plank/src/ui.rs` (`run_fanout_tool`, lines 5035–5065) and `plank/src/inklingengine.rs`

Replace the serial `for st in parsed.iter()` loop with a single-session state machine:
- Maintain `Vec<SubAgentState>` of size $N$ (capped at e.g. `MAX_FANOUT_CONCURRENCY = 8`), each in one of:
  - `NeedsPrefill(Vec<u32>)` — initial task prompt or returned tool output.
  - `Generating { last_tok: u32, ... }` — eligible for `step_batch`.
  - `RunningTool(JoinHandle<String>)` — executing bash/file/grep/test tools on a background CPU thread.
  - `Done(String)` — finished with final report.
- Main loop on the GPU thread:
  1. Poll completed `RunningTool` handles → format tool results → transition to `NeedsPrefill`.
  2. Prefill any `NeedsPrefill` slots (in Phase 5, optionally chunked).
  3. Collect all `Generating` slots → call `step_batch` once → stream/parse tokens, detect stop tokens or tool calls → spawn new `RunningTool` threads immediately.
  4. If no slots are `Generating`/`NeedsPrefill` and some are `RunningTool`, wait on a channel until the next tool finishes.
- When all $N$ slots reach `Done`, concatenate `reports[0..N]` in deterministic index order and call `drop_slots()`.

### Phase 5 — (Optional) Chunked-Prefill + Decode Mixing
If profiling shows large tool outputs (2K–8K tokens) causing noticeable pauses for sibling sub-agents:
- Allow `step_batch` to pack a ragged batch of `B_decode` decode tokens + 1 chunk (e.g. 128–256 tokens) of a `NeedsPrefill` slot so decode tokens piggyback on prefill weight reads with zero head-of-line blocking.

---

## Verification & Acceptance Gates

1. **Exact Greedy Equivalence (Correctness Gate):**
   - Run $N = 4$ identical prompts through `step_batch` → output must be **token-for-token identical** to `B = 1, k = 0`.
   - Run $N = 4$ *distinct* prompts (including divergent lengths and tool-output prefills) through `step_batch` → every slot's output must match running that prompt alone with `B = 1, k = 0`.
2. **Cross-Slot Isolation (Needle Gate):**
   - Put a shared fact in prefix `[0..P)` and distinct per-slot secrets in each sub-agent's suffix → verify every slot retrieves both the shared fact and its own secret with zero cross-slot KV or conv contamination.
3. **Throughput & Wall-Clock Benchmark (Idle GPU):**
   - Benchmark `N = 1, 2, 4, 8` on an idle M5 Max GPU and log in `ledger.jsonl`:
     - Target decode aggregate: **~140–160 tok/s at `N = 4`** (≥2.2× vs `B = 1` AR) and **~170–190 tok/s at `N = 8`** (≥2.7× vs `B = 1` AR).
     - Benchmark a realistic 4-subagent `fanout` with shell/file tools to measure end-to-end wall-clock speedup.
4. **Memory & Post-Fanout Regression Gate:**
   - Verify GPU allocation returns to baseline after `drop_slots()` and parent session resumes `B = 1` DSpark (~95 tok/s) with identical greedy output.

---

## Open Decision Before Starting

- **Where to build first?**
  - **Option A (Recommended):** Prototype Phases 1–3 + correctness/throughput benchmarks in `/Users/enzo/Code/inkling-work` first (fast compile/bench loop, direct Metal shader iteration), then port the proven kernels + API into `plank/crates/inkling-engine` and wire Phase 4 in `plank/src/ui.rs`.
  - **Option B:** Implement directly in `/Users/enzo/Code/plank` (`crates/inkling-engine` + `src/ui.rs`).
