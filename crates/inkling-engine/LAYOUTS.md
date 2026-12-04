# Inkling-2-Mini GGUF layouts and the layer-0 checks

Two GGUF files of the same Inkling-2-Mini model exist, and this crate reads
both. This note records how they differ, what the layer-0 checks measured
against llama.cpp and between the files, how to regenerate and rerun all of
it, and the Spec B forward pass, its tolerances and its speed.

## The two layouts

Both files hold 24 physical layers (`blk.0` to `blk.23`) with a 12-layer
core (layers 6 to 17, `loop end` 18 exclusive) that runs 3 times. Every
tensor the two files share has the same shape; they differ in the names
and types below.

| | Mainline (ggml-org `Inkling-2-Mini-Q8_0.gguf`) | Unsloth (`Inkling-2-Mini-UD-Q8_K_XL.gguf`) |
|---|---|---|
| `general.architecture` (and key prefix) | `inkling2_loop` | `inkling2` |
| `block_count` | 24 (physical layers) | 48 = 24 physical + 2 extra passes over the 12-layer core |
| Loop keys | `loop.start` 6, `loop.end` 18, `loop.count` 3, `loop.gate_rank` 64, `loop.varying` false | `loop.core_start` 6, `loop.core_end` 18, `num_loops` 3, `loop.gate_rank` 64 |
| Per-layer loop tensors (core layers) | `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`, `loop_msg_query` `[2304, 4]`, all F32 | `loop_{attn,k,v,mlp}_{down,gain,forget}`, BF16; no per-layer message query |
| Global loop tensors | none | `loop_res_query`, `loop_kv_res_query`, both `[2304, 24]` F32 |
| Embedding, output, attention projections (`attn_q/k/v/output/gate/rel/sink_proj`) | `Q8_0` (ggml type 8) | BF16 (type 30) |
| Experts (`ffn_gate_up_exps`, `ffn_down_exps`) | `Q8_0` | NVFP4 (type 40) in layers 0 to 19, BF16 (type 30) in layers 20 to 23 |
| Expert `.scale` tensors | none | `ffn_gate_up_exps.scale`, `ffn_down_exps.scale`, `[128]` F32, one multiplier per expert |
| Norms, conv taps, router (`ffn_gate_inp`), `exp_probs_b`, residual queries, relative tables | F32 | F32 |

`config::InklingConfig::from_header` picks the layout from
`general.architecture` and derives the physical layer count from
`block_count` (for unsloth, `block_count - (passes - 1) * core`, which must
add back up exactly). `layout::name` returns the same name in both layouts
for every tensor Spec A reads (it ignores its layout argument); the loop
tensors that differ are Spec B's.

`Weights::check` validates the globals, the per-layer attention, router and
expert tensors, and (through `expected_extra`) the loop tensors, unsloth's two
global message-query tensors and the per-expert `.scale` tensors of NVFP4
experts. `Weights::unmapped` lists every tensor in the file that no table
maps, and is empty for both real files; `open` does not enforce that, only the
ignored real-file test does, so the spec's "every tensor in the file is
mapped" acceptance is a test, not a load-time refusal.

llama.cpp at 46f4da2 rejects the unsloth file: the arch name `inkling2`
selects its plain 48-layer loader, which then misses `blk.24.attn_q.weight`.

### The expert `.scale` semantics

flint-engine reads `<prefix>.scale` as a per-expert multiplier on the
dequantized NVFP4 values (`NvWeight::dequant`), and `GgufSource` uses that
path for NVFP4 experts. Task 8 confirmed it against the mainline file: for
experts 0, 37 and 127 of both expert tensors in layer 0, the unsloth matrix
(NVFP4 times its scale) and the mainline `Q8_0` matrix correlate at 0.99998,
their norms agree to 0.9988 to 1.0009, and their `rel_rms` is 6.0e-3 to
6.1e-3, the size of `Q8_0` rounding itself. The scales are around 4e-5 to
1.1e-4, so a scale that was dropped, inverted or taken from the wrong expert
would be off by orders of magnitude, not by a percent.

## Deviations from the spec (Spec A, the layer-0 path)

These describe `metal.rs` and `layer0_metal`, Spec A's layer-0 oracle. Spec B
(below) replaced the Metal scope and the unsloth-on-Metal points: it has its
own kernels (`kernels.rs`, flint's NVFP4 kernels for the unsloth experts), runs
the router top-k and the experts on the device, and runs the unsloth file
through Metal (`decode_oracle.rs`, `session_oracle.rs`).

- **Tolerance method.** The gates are 1.5x the reference's own measured error
  (about 2x for the emulated, Metal and unsloth gates), justified by the
  `Q8_0` emulation that explains the gap, instead of the spec's
  two-thread-count noise measurement.
- **Metal scope.** All dense weights are uploaded as F32 on every call; the
  router top-k and the expert matmuls run on the host; there is no custom
  kernel and no flint NVFP4 kernel.
- **Unsloth on Metal.** The unsloth file is never run through `layer0_metal`,
  only through the scalar reference.
- **Reference modules.** The scalar reference ships as the public modules
  `reflayer0` and `refops` rather than test-only code.
- **Unsloth metric.** The unsloth-against-mainline comparison reports
  `rel_rms` plus the correlation and norm ratio, instead of cosine and max
  relative error.

## Measured tolerances

All figures are `rel_rms` (root of the summed squared difference over the
root of the summed squared reference) over the oracle prompt's 16 tokens.
The fixtures come from llama.cpp **46f4da2**, CPU, on the mainline file.

### Task 6: scalar reference against llama.cpp

Plain f32 reference (gate `TOL`, 1.5x measured):

| stage | measured | gate |
|---|---|---|
| `inp_embd`, `tok_norm_out` | 0 | 1e-6 |
| `Qcur-0` / `Kcur-0` / `Vcur-0` / `Rcur-0` | 6.73e-3 / 5.96e-3 / 3.92e-3 / 2.15e-3 | 1.1e-2 / 9.0e-3 / 6.0e-3 / 3.3e-3 |
| `kq_b-0` all live cells / causal cells | 1.58e-3 / 1.74e-3 | 2.4e-3 / 2.7e-3 |
| `attn_out-0` = `ffn_inp-0` | 5.20e-3 | 8.0e-3 |
| `ffn_out-0` | 8.70e-3 | 1.4e-2 |
| `l_out-0` | 6.79e-3 | 1.1e-2 |
| `ffn_out-0` from llama.cpp's `ffn_inp` | 6.89e-3 | 1.1e-2 |

With llama.cpp's CPU roundings emulated (`Emulate`: `Q8_0` activations
before every `Q8_0` matmul, f16 K, V and attention bias; gate
`TOL_EMULATED`, about 2x measured): every stage up to `attn_out` lands at
1.25e-7 to 1.58e-7; `ffn_out` 2.67e-5, `l_out` 1.98e-5, and `ffn_out` from
llama.cpp's own `ffn_inp` 2.67e-5. Attention alone, fed llama.cpp's own
`Qcur`/`Kcur`/`Vcur`/`Rcur`: 6.80e-7 fully emulated (gate 1.4e-6). The clip
counts match llama.cpp exactly (Q 0, K 0, relative 264 rows).

#### Task 6, forward pass: rung 2 gating decision and near-ties

Rung 2 is 64 greedy tokens against llama.cpp 46f4da2, teacher-forced. The
gate is the plain f32 scalar path with EXACT token match on all 64 steps
(`sixty_four_greedy_tokens_match_teacher_forced`), as in the spec's wording;
nothing was loosened (per-slot and logits tolerances are as measured). The
Q8_0 activation-emulated path is NOT a gate: it is a recorded measurement
(`sixty_four_greedy_tokens_emulated_recorded_measurement`), which asserts
only what was observed: step 0 argmax 149879, exactly one flip, at step 41.
Emulation is bit-close only at slot 0 (1.6e-7; 2.7e-3 by slot 1, and from
slot 6 on indistinguishable from plain), so it does not make the token
check safer; it is the path that flipped (decision by the project owner).

Fragility: plain f32 passes 64/64, but not by a safe margin. This is a
measured fact about this model, prompt and implementation, not a robust
bound. Metal (Task 15 onward) is held to the same exact-token rule against
the scalar path; a flip there is reported, never absorbed by loosening.

Near-ties (teacher-forced; margin = top-1 minus top-2 logit; max_abs = worst
of the top-32 logit errors at that step):

| step | llama.cpp margin | plain: margin / max_abs / token | emulated: margin / max_abs / token |
|---|---|---|---|
| 8 | 0.2572 | 0.3441 / 0.240 / match | 0.2788 / 0.102 / match |
| 16 | 0.1524 | 0.0749 / 0.142 / match | 0.2976 / 0.201 / match |
| 41 | 0.0807 | 0.0253 / 0.230 / match | -0.0147 / 0.108 / FLIP (156316, want 220) |
| 49 | 0.0764 | 0.0270 / 0.205 / match | 0.0975 / 0.135 / match |
| 50 | 0.0841 | 0.0288 / 0.468 / match | 0.0619 / 0.266 / match |

Margin error over all 64 steps: plain median 0.070, worst 0.86 (step 60);
emulated median 0.060, worst 0.43 (step 26). Top-32 max_abs: plain median
0.34, worst 1.80 (step 19); emulated median 0.22, worst 1.02 (step 36). The
full per-step table (both paths) is printed by the tests with `--nocapture`.

The per-slot depth fixtures (the `l_out` files alone about 7 MB, the whole
directory about 9 MB, every slot's `ffn_moe_topk` included) are not committed. Generate them into a
scratch directory and point `INKLING_DEPTH_FIXTURES` at it:

```sh
ORACLE_FULL_LOUT=1 LLAMA_COMMIT=46f4da2 <llama.cpp>/build/bin/oracle_dump \
  $SCRATCH/oracle-model/Inkling-2-Mini-Q8_0.gguf $SCRATCH/depth
```

Without them the two depth-forced tests
(`every_slot_matches_llama_cpp_on_its_own_inputs` and its `_emulated`
variant) panic with a message naming `INKLING_DEPTH_FIXTURES`, so the standard
run cannot pass green without them. `INKLING_SKIP_DEPTH=1` skips them
explicitly (a loud `SKIPPED:` line on stderr).

The plain depth-forced test also pins the router flips per token: the
`(slot, token)` pairs above 1.5e-2 must be exactly (7,15) (8,4) (15,10)
(23,6) (30,0) (37,2) (47,8), which must be exactly the pairs where our routed
experts differ from llama.cpp's `ffn_moe_topk`; every other token is held to
a per-slot bound of about 2x its measured worst (slots 12 and 15, at 1.04e-2
and 1.31e-2, sit near the 1.5e-2 cap).

### Task 7: Metal against the scalar reference

Both plain f32; they differ only in accumulation order and width (gate
`TOL_METAL_VS_SCALAR`, about 2x measured, identical over five runs on one
M-series GPU): `tok_rms` 9.24e-8, `x` 1.05e-7, `qcur` 8.21e-7, `kcur`
8.09e-7, `vcur` 5.77e-7, `rcur` 5.71e-7, `kq_b` 7.23e-7, `attn_out` 1.06e-6,
`ffn_out` 1.17e-6, `l_out` 9.85e-7; clip counts equal. Metal against
llama.cpp reproduces the scalar figures above to 4 digits and is gated by
the same `TOL` table.

### Task 8: the unsloth file against the mainline file

Both through the plain f32 scalar reference (gate `UNSLOTH_TOL` 0.042,
twice the worst stage):

| stage | measured |
|---|---|
| `attn_out` = `ffn_inp` | 4.53e-3 |
| `ffn_out` | 2.060e-2 |
| `l_out` | 1.537e-2 |
| unsloth FFN fed the mainline `x` and `ffn_inp` | 4.98e-3 (gate 1.0e-2) |

Router agreement (experts shared out of 8), per token:

- each file on its own inputs: 8 on 14 tokens, 7 on tokens 6 and 9;
- the unsloth router fed the mainline FFN input: 8 on every token.

The two flips come from the attention half's BF16-against-`Q8_0` difference
(4.5e-3) moving the router input, not from the experts. They account for the
`ffn_out` tail: tokens 6 and 9 differ by 6.9e-2 and 3.9e-2, token 7 by
1.9e-2 (token 6's flip carried by the post conv), every other token by 3e-3
to 1.3e-2. The test asserts the same-input router agrees fully and that no
token loses more than one expert.

### Spec B Task 7: the unsloth message queries

The unsloth file has no per-layer `loop_msg_query`. For core layer `c`
(physical layer minus 6), Q is `loop_res_query[:, 2c]`, K is
`loop_kv_res_query[:, 2c]`, V is `loop_kv_res_query[:, 2c+1]` and FFN is
`loop_res_query[:, 2c+1]` (`loops::message_queries`).

**The proof is the column test**
(`forward_oracle.rs::unsloth_loop_tensors_equal_mainline_bit_for_bit`).
On all 12 core layers, the 48 queries and the 144 control tensors are
bit-identical to mainline's. Each mainline query column also matches
exactly one of the 48 unsloth columns, and no two queries of a layer are
equal.

The logits gates (`unsloth_logits_agree_with_mainline`) are consistency
checks, not the proof. Both files run through the plain f32 scalar pass:

- **Agreement:** with the derived mapping, the unsloth logits are within
  about 2x measured of mainline's at every one of the 16 prompt positions
  (2.6e-3 at position 0 up to 5.96e-2 at position 14; 3.181e-2 at the
  last, 2.640e-2 from llama.cpp), and argmax agrees on all 16.
- **Discrimination:** over positions 0..=5 only, as one `rel_rms` of the
  concatenated rows, the right mapping is 6.171e-3 (gate 1.25e-2). Each of
  three wrong mappings must land at least 1.5x above that gate. Measured:
  K/V swapped 3.113e-2 (2.49x), Q/FFN swapped 3.433e-2 (2.75x), shifted
  one layer 3.226e-2 (2.58x).

The discrimination is limited on purpose. From position 6 on, router
near-tie flips dominate the right mapping's own error and hide a wrong one:
the K/V swap is 0.96x the right mapping at position 6 and 1.37x at the
last. Taken one position at a time, the early positions also overlap: Q/FFN
swapped is 0.85x the per-position gate at position 1, and the one-layer
shift 0.84x at position 0. The aggregate statistic was therefore chosen
after seeing the per-position data. It is not a general bound on how far a
wrong mapping lands.

### Spec B Task 14: the prefill against the scalar reference

The candle prefill (`prefill.rs`) multiplies `Q8_0` dense weights with this
crate's f32 `ik_mv_q8_0` kernel, not candle's `QMatMul`. In candle 0.9.2,
`QMatMul` has three problems:

- Its multi-token Metal matmul (`kernel_mul_mm_q8_0_f32`) dequantizes the
  weights to half: 2.6e-5 per product on a synthetic matrix, against 4.8e-8
  one token at a time.
- The same kernel ignores the input layout's start offset.
- Its CPU path quantizes the activations to `Q8_0`.

With the half-rounded weights, the real-file prefill sat at 1.5e-4 to
2.6e-4 per slot K/V against the scalar pass, with spikes at slot 22 (1.5e-3,
token 7) and slot 23 (6.0e-4), and its logits were 9.9e-5 off. With f32
weights (2026-11-27, M-series GPU):

| measurement | result |
|---|---|
| logits vs scalar | 6.5e-7 |
| logits vs `result_output` | 2.980e-2 |
| worst token K/V vs scalar | 2.35e-6 (every slot at most 1.1e-6) |
| router picks | identical to the scalar pass on every `(slot, token)`; smallest 8th-to-9th score gap 6.9e-6 |
| `DenseMode::F32` (host-dequantized) vs native | 2.3e-6 |

Only the mainline file is run (`tests/session_oracle.rs`). The unsloth BF16
prefill path is covered by a synthetic unit test there; Task 15's
`decode_oracle.rs` runs it on the real file as the first step of its
unsloth run.

### Spec B Task 15: the decode graph

`MetalBackend` runs chunks of two or more tokens through the candle
prefill and single tokens through `decode::DecodeGraph`: all 48 slots in
one command buffer with one serial encoder, the router top-k on the GPU,
the logits the only readback. A step is failure-atomic (the graph
advances a spare conv history and swaps it in only after the command
buffer succeeded), so `Session` skips its per-token undo snapshot for this
backend. On both files the weights bound to the whole-file no-copy Metal
buffer.

The unsloth file's experts are not all NVFP4: layers 20 to 23 hold BF16
`ffn_gate_up_exps` and `ffn_down_exps` (type 30); Task 15 added
`ik_moe_bf16_gate_up`/`ik_moe_bf16_down` for them.

`tests/decode_oracle.rs` (2026-11-27, M5 Max, release build): the 16-token
prompt through the prefill, then 63 greedy tokens through the graph.

| measurement | mainline | unsloth |
|---|---|---|
| greedy tokens equal to llama.cpp's 64 | 64/64 | 64/64 (not gated) |
| worst step logits vs the scalar pass | 1.735e-6 | 1.397e-6 |
| worst slot K/V/conv vs the scalar pass | 3.315e-6 | 2.508e-6 |
| top-32 vs llama.cpp, worst step | 9.822e-2 (step 19, as the scalar) | n/a |
| truncate(70), replay, 9 graph steps vs uninterrupted | 6.760e-7 | n/a |
| decode speed (not a gate; both real-file tests ran in one process, so not comparable with the other speed figures) | 31.5 tok/s | 13.9 tok/s |

## Regenerating the fixtures

The fixtures in `tests/fixtures/` come from `tools/oracle_dump.cpp`, built
against a llama.cpp checkout whose `build/bin` holds its shared libraries
(`libllama`, `libllama-common`, `libggml`, `libggml-base`):

```sh
cd crates/inkling-engine
sh tools/build_oracle_dump.sh <llama.cpp checkout>
LLAMA_COMMIT=$(git -C <llama.cpp checkout> rev-parse --short HEAD) \
  <llama.cpp checkout>/build/bin/oracle_dump <path>/Inkling-2-Mini-Q8_0.gguf tests/fixtures
LLAMA_COMMIT=$(git -C <llama.cpp checkout> rev-parse --short HEAD) \
  <llama.cpp checkout>/build/bin/oracle_generate <path>/Inkling-2-Mini-Q8_0.gguf tests/fixtures/generate.json
```

`oracle_dump` also writes the last prompt token's `l_out` of slots 1 to 47 and the Q/K/V rows of slots 5 and 24 (`*.last.f32`); `oracle_generate` writes 64 greedy tokens with their top-32 logits and margins (`generate.json`).

The depth-forced tests of `tests/forward_oracle.rs` need every slot's
`l_out` for all 16 tokens and its `ffn_moe_topk` (the `l_out` files alone about
7 MB, the whole directory about 9 MB, not committed). Write them to a
directory of their own and point `INKLING_DEPTH_FIXTURES` at it:

```sh
ORACLE_FULL_LOUT=1 LLAMA_COMMIT=$(git -C <llama.cpp checkout> rev-parse --short HEAD) \
  <llama.cpp checkout>/build/bin/oracle_dump <path>/Inkling-2-Mini-Q8_0.gguf <depth dir>
```

The dump runs on the CPU (no GPU layers) and takes about 10 s. It refuses to
run without `LLAMA_COMMIT`, which it records in `manifest.json`.
`ORACLE_DEBUG_NAMES=1` prints every graph node name and writes nothing; it
still requires `LLAMA_COMMIT`. `result_output.f32` is read by Spec B's end-to-end logits check, `tests/forward_oracle.rs`.
Fixtures from another commit or another CPU architecture can move the
emulated gates (see below); the plain gates should hold.

## Running every test

Model-free (unit tests, the fixture self-check, the synthetic Metal/CPU
device tests). The library is candle-free, but `cargo test -p inkling-engine`
still compiles candle, because the dev-dependency `flint-engine` with
`testgguf` enables flint's candle:

```sh
cargo test -p inkling-engine
cargo test -p inkling-engine --features candle
```

Every ignored test (`real_files.rs`, `layer0_oracle.rs` and
`forward_oracle.rs`; a debug build takes about 30 s per layer-0 oracle test,
`--release` a few seconds; `forward_oracle.rs` is release-only in practice,
about 40 s per prompt test and 3 minutes per 64-step test, and its two
depth-forced tests also need `INKLING_DEPTH_FIXTURES` and fail without it,
above; its emulated
64-step test is a recorded measurement, not a gate, see Task 6 above):

```sh
INKLING_MAINLINE_GGUF=<path>/Inkling-2-Mini-Q8_0.gguf \
INKLING_UNSLOTH_GGUF=<path>/Inkling-2-Mini-UD-Q8_K_XL.gguf \
INKLING_DEPTH_FIXTURES=<depth dir> \
  cargo test --release -p inkling-engine --features candle -- --ignored --nocapture
```

`decode_oracle.rs` (about 6 minutes for mainline, 4 for unsloth, mostly
the scalar pass) and `session_oracle.rs` need a Metal device too.
`metal_layer0_matches_scalar` also needs a Metal device and prints a
`SKIPPED` line without one. The two `unsloth_*` oracle tests need both
variables; each `real_files` test needs only the variable of its file.

## Spec B: the full forward pass and Metal decode

### Slots and schedule

The 24 physical layers become 48 cache slots: layers 0 to 5 (prelude) take
slots 0 to 5, the 12-layer core (layers 6 to 17) runs three times and takes
slots 6 to 41 (one slot per layer per pass, each pass with its own KV and
conv state), and layers 18 to 23 (tail) take slots 42 to 47. The residual
blocks pushed along the way form the block bank, read by the depth mix with
`attn_res_query`. A looped pass reads a message bank made of the previous
pass's blocks after the first core block (the prelude's blocks, then the one
the first core layer pushed), mixed by the four per-layer message queries
into the `control()` gain and forget terms. That is the previous pass's blocks
from the first core block's successor on, followed by that pass's output
(`refmodel::pass_bank`, `decode.rs`); with one prelude block and a two-block
core it is the second core block plus the output. The block bank and the
message bank are per token and never persist; a session carries only KV and conv
history.

### Unsloth loop tensors

The unsloth file has no per-layer `loop_msg_query`; its two global tensors
hold the same queries. For core layer `c` the Q and FFN queries come from
`loop_res_query` (columns `2c` and `2c+1`), and K and V from
`loop_kv_res_query` (columns `2c` and `2c+1`). This was pinned by an exact
match against mainline: all 48 columns and all 144 control tensors are equal
bit for bit
(`forward_oracle.rs::unsloth_loop_tensors_equal_mainline_bit_for_bit`). The
logits gate is only a consistency check: unsloth against mainline through the
scalar pass is within the per-position bounds in Task 7 above (worst 5.96e-2
at position 14, 3.181e-2 at the last position, argmax equal on all 16).

### Measured tolerances

Every figure is `rel_rms` against the stated reference, measured on one
Apple GPU (M5 Max) in release builds, on 2026-11-26 and 2026-11-27, against
fixtures from llama.cpp **46f4da2**. Gates are about 2x the measured value
and are recorded, not tuned. Kernel rows are model-free tests against the
scalar host reference.

Scalar reference against llama.cpp (Task 6, see its tables above for the
per-stage figures):

| comparison | measured | gate |
|---|---|---|
| `result_output`, plain f32 | 2.980e-2 | 6.0e-2 |
| `result_output`, emulated | 2.951e-2 | 6.0e-2 |
| worst slot `l_out`, free-running (slot 14) | 1.925e-1 | 3.9e-1 (per slot `TOL_SLOT_FREE`) |
| depth-forced `l_out` per slot | 3e-3 to 9e-3, except 7 router-flip slots (worst slot 15, 2.36e-2) | per slot `TOL_SLOT_FORCED` |
| top-32 logits over 64 teacher-forced steps, worst (step 19) | 9.822e-2 | 2.0e-1 |
| 64 greedy tokens, plain f32 | 64/64 equal; smallest own top-2 margin at most 0.0253 (step 41, of the five near-ties tabulated above; llama.cpp's smallest is 0.0764 at step 49) | exact |
| 64 greedy tokens, emulated | one flip at step 41 | recorded, not a gate |

Unsloth against mainline (scalar pass): logits per position up to 5.96e-2,
gated per position (`UNSLOTH_LOGITS_TOL`); the early-position discrimination
of the loop mapping is 6.171e-3 against a 1.25e-2 gate with wrong mappings
at 2.49x to 2.75x that gate.

Kernels against the scalar host reference:

| kernel | measured | gate |
|---|---|---|
| matvec `Q8_0` / BF16 / F32 | 5.077e-8 / 6.087e-8 / 5.396e-8 | 1.0e-7 / 1.2e-7 / 1.1e-7 |
| rms norm / clip / conv / elementwise | 8.462e-8 / 8.596e-8 / 6.648e-8 / 4.612e-8 | 1.7e-7 / 1.7e-7 / 1.4e-7 / 1.0e-7 |
| decode attention (hd 260) / huge logits | 3.526e-7 / 3.255e-7 | 7.0e-7 / 6.5e-7 |
| block-bank mix, mild / sharp / huge scores | 1.951e-6 / 7.208e-6 / 1.085e-7 | 4.0e-6 / 1.5e-5 / 2.2e-7 |
| mix against an f64 mix, mild / sharp | 2.183e-7 / 2.836e-6 | 4.5e-7 / 6.0e-6 |
| `control()` | 1.932e-6 | 4.0e-6 |
| router weights (ids exact) | 7.498e-8 | 1.5e-7 |
| per-slot MoE `Q8_0` / NVFP4 / F32 / BF16 | 4.828e-7 / 3.496e-7 / 2.385e-7 / 1.528e-7 | 1.0e-6 / 7.0e-7 / 5.0e-7 / 3.0e-7 |
| per-slot MoE, inputs x 8000: `Q8_0` / NVFP4 / F32 / BF16 | 5.805e-8 / 3.806e-7 / 4.383e-6 / 7.756e-8 | 1.2e-7 / 8.0e-7 / 9.0e-6 / 1.6e-7 |
| grouped MoE `Q8_0` / NVFP4 (worst shape) | 3.212e-7 / 4.021e-7 | 6.5e-7 / 8.0e-7 |
| grouped MoE, inputs x 8000: `Q8_0` / NVFP4 | 6.150e-8 / 1.548e-7 | 1.2e-7 / 3.1e-7 |
| grouped against per-slot NVFP4 (`ys` worst) | 1.637e-7 | 3.3e-7 |

The grouped `Q8_0` kernels are bit-equal to the per-slot ones. The grouped
NVFP4 kernels are not (the fast-math build may contract sums differently),
they agree within the gated 3.3e-7. Flint's own tiled f16 grouped kernel
measured 3.660e-5 on gate/up and, on the unsloth file, moved the logits
1.3e-2 from the scalar pass and flipped a greedy token, which is why the
grouped NVFP4 kernels are our own f32 ones.

Prefill against the scalar pass (Task 14, mainline, 16 tokens):

| comparison | measured | gate |
|---|---|---|
| last-token logits | 6.501e-7 | 1.3e-6 |
| worst token K/V (slot 44, token 14) | 2.349e-6 | 5.0e-6 |
| F32-dense counter-run, logits / K/V | 1.006e-6 / 2.266e-6 | 2.0e-6 / 4.5e-6 |
| last-token logits against `result_output` | 2.980e-2 | 6.0e-2 |
| tiny `Q8_0` model, CPU / Metal (grouped experts) | 9.28e-7 / 1.665e-6 | 2.2e-6 |
| chunked against another chunking | 1.033e-6 | 2.1e-6 |
| tiny `Q8_0` experts, Metal grouped / CPU host | 3.856e-6 / 1.349e-6 | 8e-6 |

Decode graph against the scalar pass (Task 15, `decode_oracle.rs`):

| measurement | mainline | gate | unsloth | gate |
|---|---|---|---|---|
| worst step logits | 1.735e-6 (step 19) | 3.5e-6 | 1.397e-6 (step 22) | 2.8e-6 |
| worst slot K/V/conv | 3.315e-6 (slot 41) | 6.7e-6 | 2.508e-6 (slot 31) | 5.0e-6 |
| truncate(70), replay, 9 steps | 6.760e-7 | 1.4e-6 | n/a | n/a |
| tiny F32 file through the graph | 5.576e-6 logits, 5.882e-6 state | 1.2e-5 | n/a | n/a |
| tiny `Q8_0` file through the graph | 1.268e-6 logits, 7.741e-7 state | 2.5e-6 | n/a | n/a |

Metal session against llama.cpp and the scalar pass (Task 16,
`session_oracle.rs`):

| measurement | mainline | gate | unsloth | gate |
|---|---|---|---|---|
| 64 greedy tokens against llama.cpp | 64/64, top-32 worst 9.822e-2 (step 19) | 2.0e-1 | 64/64 (not gated) | n/a |
| Metal against the scalar pass, worst step | as decode graph | 3.5e-6 | 1.397e-6 | 2.8e-6 |
| truncate 37 / 64 / 70 against uninterrupted | 3.935e-7 / 0 / 2.290e-7 | 8.0e-7 | 6.856e-7 / 0 / 6.603e-7 | 1.4e-6 |

### Speed baseline

Not tuned. Apple M5 Max, 128 GiB (`hw.memsize` 137438953472), 2026-11-27,
release build, `bench` with a 512-token prompt (the oracle prompt and its
greedy continuation, repeated) and 64 greedy decode steps, one session, the
second of two runs (the first warms the page cache). Wall time of the
`prefill` call and the `decode_step` loop only.

| layout | prefill (512 tokens) | decode (64 tokens) |
|---|---|---|
| mainline `Q8_0` | 83.3 tok/s | 28.35 tok/s |
| unsloth `UD-Q8_K_XL` | 110.4 tok/s | 23.53 tok/s |

The first mainline run measured 29.4 tok/s prefill (cold page cache) and 28.40
tok/s decode; the first unsloth run 108.4 and 23.51. llama.cpp's own decode
figure on this machine was about 28 tok/s (Spec A), so the mainline decode
graph is at parity with it, and this is a single-GPU measurement, not a gate.
Three decode figures exist per file, from three different workloads:

| workload | mainline | unsloth |
|---|---|---|
| Task 15 (`decode_oracle.rs`): 16-token prompt, both real-file tests in one process | 31.5 tok/s | 13.9 tok/s |
| Task 17 (`session_oracle.rs`, `--test-threads 1`): 16-token prompt, 64 steps, fresh session | 27.84 ms = 35.9 tok/s | 35.32 ms = 28.3 tok/s |
| Task 18 (`bench`): 512-token prompt, warm second run | 28.35 tok/s | 23.53 tok/s |

The Task 15 figures were taken with both real-file tests in one process (the
timed loop may have shared the GPU, or read a cold mapping) and are not
comparable with the others. The matched pair is rows two and three, which
differ by prompt length: both files lose about a fifth going from under 80
keys to over 512 (0.79x and 0.83x), the attention kernel's known cost at
longer context. The decode graph did not change between Task 15 and
now (no line of `decode.rs` or of the Metal kernel sources was removed or edited), and that Task 15 run matched the scalar pass on every token, so this
affects speed only. The matched figures are in
`.superpowers/sdd/task-17-report.md` (untracked). Prefill is measured through
`Session`, which feeds 64-token chunks (`PREFILL_CHUNK`'s 256 is reachable only
from direct `PrefillModel` calls), so the prefill rates are 64-token-chunk
figures. This is a single-GPU measurement, not a gate.

### Deviations and open points

- Every slot keeps all KV rows (no 1024-row ring for sliding-window slots),
  so truncation is exact anywhere; memory is `48 * 2 * 1024 * 4` bytes per
  position (393 KB) at f32.
- A conv snapshot is 3,833,856 bytes (the spec estimated about 1.3 MB), one
  per 64 positions.
- `truncate(p)` at a positive multiple of 64 restores `p - 64` and replays 64
  tokens, so the logits of token `p - 1` are recomputed.
- Rung 4 (truncate and continue) is bit-exact on the scalar backend; on Metal
  it is gated by tolerance and equal greedy tokens, because a replayed chunk
  may take other kernels.
- `tau` (1 below position 8191), the 1024 window and the relative-extent pad
  row are exercised only by synthetic tests, never by the 80-token oracle.
- The candle prefill uploads the dense weights per session.
- flint-engine gained a public `kernels` module and a `MOE_ACT` hook
  (default SiLU).
- Near-ties: the plain scalar path passes 64/64 greedy steps, its own
  smallest top-2 margin being at most 0.0253 (step 41; llama.cpp's smallest
  is 0.0764 at step 49); Metal sits about 1e-6 from
  the scalar and kept every token. The emulated path flips once, at step 41
  (margin 0.0807 in llama.cpp). Metal and the unsloth file agree on every
  step, though the unsloth run is not gated against llama.cpp.
- Spec A's open points remain: the 2.7e-5 `ffn_out` residual under emulation
  (concentrated on token 6 and carried by the post conv, probably another
  `Q8_0` near-tie flip, not chased), the one-GPU gates, and the
  platform-specific emulated gates (an ARM CPU build of llama.cpp 46f4da2;
  on x86, another GPU family or new fixtures re-measure, do not widen).
- The grouped kernels hard-code 16 slots per tile; a compile-time assert ties
  that to flint's `MOE_TT`. `moe_grouped` leaves `h` unwritten for an
  out-of-range expert id, which prefill's router cannot produce.

### Running everything

Model-free: `cargo test -p inkling-engine` and
`cargo test -p inkling-engine --features candle`. The real-file suites need
the files and fixtures from the sections above:

```sh
INKLING_MAINLINE_GGUF=<path>/Inkling-2-Mini-Q8_0.gguf \
INKLING_UNSLOTH_GGUF=<path>/Inkling-2-Mini-UD-Q8_K_XL.gguf \
INKLING_DEPTH_FIXTURES=<depth dir> \
  cargo test --release -p inkling-engine --features candle -- --ignored --nocapture
```

That runs `real_files`, `layer0_oracle`, `forward_oracle`, `decode_oracle`
(about 6 minutes mainline, 4 unsloth) and `session_oracle`; select one with
`--test forward_oracle`, `--test decode_oracle` or `--test session_oracle`.
The decode and session suites need a Metal device. The speed baseline:

```sh
cargo run --release -p inkling-engine --features candle --example bench -- \
  <model.gguf> [prompt_tokens=512] [decode_tokens=64]
```

## Chat example

`examples/chat.rs` is a small interactive chat on Metal (macOS, `--features
candle`, like `bench`). It reads the tokenizer and chat markers from the
GGUF itself, so either file works:

```sh
# interactive: type a prompt, /reset starts over, /quit (or EOF) leaves
cargo run --release -p inkling-engine --features candle --example chat -- \
  <model.gguf> [--ctx 8192] [--max-new 1024] [--effort none] [--hide-thinking] \
  [--system TEXT] [--temp 0] [--top-k 0] [--top-p 1] [--seed 0]
# one fixed prompt, then exit (works piped)
cargo run --release -p inkling-engine --features candle --example chat -- \
  <model.gguf> --bench [--prompt TEXT]
# a scripted chat
printf 'What is the capital of France?\nAnd its population?\n' | \
  cargo run --release -p inkling-engine --features candle --example chat -- <model.gguf>
```

`--ctx` sizes the K/V cache up front (393,216 bytes per position: 3.2 GB
for the default 8192), plus about 3.8 MB of host conv checkpoints per 64
positions; a context the device cannot hold is refused at start.

The tokenizer (`src/tokenizer.rs`, behind `candle`) is byte-level BPE over
the file's tokens and merges with the GPT-4o (o200k) pre-tokenizer, which
llama.cpp selects for `tokenizer.ggml.pre = "inkling2"`; no BOS. Its ignored
test `tests/tokenizer_real.rs` checks it against llama.cpp on the oracle
prompt (46f4da2's tokens in `generate.json`) and on sixteen mixed-script,
code and whitespace strings (`tests/fixtures/tokenize.json`, from the
unslothai fork at 8832860, whose `llama-server` loads the unsloth file).

The turn format (`src/chat.rs`) is the text-only part of the file's
`tokenizer.chat_template`: an optional system message and the
`Thinking effort level: N` system message ahead of the first user message,
then `<|message_user|><|content_text|>...<|end_message|>` per turn. The
template has no generation prompt; the model opens its own
`<|message_model|>` blocks (`<|content_thinking|>` reasoning, then
`<|content_text|>` the answer) and ends with
`<|content_model_end_sampling|>`. The example stops there or at
`<|endoftext|>`, and feeds the end token at the start of the next turn, so
one session carries the whole conversation (reasoning included) and each
turn prefills only its new tokens. `--effort` defaults to `none` (level 0,
not the template's 0.9); the model still writes a short reasoning block at
level 0.

Each session runs a warm-up first (a two-token prefill and one decode step,
then `truncate(0)`), so a reply's figures leave out the first forward
calls' one-time costs. With the file partly out of the page cache the
warm-up itself absorbs the reads: one such run took 6.4 s to warm up, then
prefilled at 63.4 tok/s and decoded at 33.04 tok/s, against 0.4 s of
warm-up when the file is cached (a run before the warm-up existed spent
11.8 s on its first 33-token prefill). After every reply the example
prints:

- `prefill N tok in S s = R tok/s`: the tokens this turn fed (the previous
  reply's end token, the turn markers and the user text) and the wall time
  of that one `prefill` call;
- `first token after S s`: from submitting the line (before tokenizing) to
  the first generated token being sampled;
- `generated N tok, M decode steps in S s = R tok/s`: tokens sampled
  (including the final end token, which is not fed) and the `decode_step`
  calls that produced them; the rate is steps over decode wall time,
  sampling and printing included;
- `stop`, and `context` used out of `--ctx`.

On exit the session line sums those over every turn. Measured 2026-11-27
on the M5 Max above, release build, warm page cache, `--bench` (33-token
prompt, 290 tokens generated at the default effort):

| layout | prefill (33 tokens) | first token | decode |
|---|---|---|---|
| mainline `Q8_0` | 68.5 tok/s | 0.483 s | 32.12 tok/s |
| unsloth `UD-Q8_K_XL` | 81.0 / 93.1 tok/s (two runs) | 0.409 / 0.356 s | 26.10 / 26.18 tok/s |

A 33-token prompt is one short prefill chunk, so these prefill rates are
below the 512-token baseline above; the decode rates sit between that
baseline and Task 17's 16-token figures, as the context is about 300.

## Spec D: speed

Spec D makes decode and prefill faster without changing outputs, and adds
`Session::verify`. Every step is one commit, measured against the baseline
below; gates never move (a run past one stops the work).

### Commands

The real-file runs of Spec D go only through these scripts (one `cargo test`
process per test, release build, logs under `$SPEC_D_LOGS`, default
`/tmp/spec-d`):

```sh
export INKLING_MAINLINE_GGUF=<path>/Inkling-2-Mini-Q8_0.gguf
export INKLING_UNSLOTH_GGUF=<path>/Inkling-2-Mini-UD-Q8_K_XL.gguf
crates/inkling-engine/tools/spec_d_gates.sh <label> [decode|prefill|verify|f16|all]
crates/inkling-engine/tools/spec_d_bench.sh <label>
crates/inkling-engine/tools/spec_d_prof.sh <label>
```

The three prefill-decision runs (`prefill_paths_speed`, `graph_prefill_against_the_scalar_mainline`, `graph_prefill_against_the_scalar_unsloth` in `tests/prefill_decision.rs`) are run one `cargo test --release -p inkling-engine --features candle --test prefill_decision -- --ignored --nocapture --test-threads 1 --exact <name>` each; they are measurements, not gates.

`decode` runs the nine decode, greedy, unsloth, truncation and decode
router-pick gates (seven before T7-fix added the two router-pick tests); `prefill`
the three prefill gates; `verify` (from the verify task on) the two
verify-against-decode gates; `f16` the decode set's seven token and argmax
tests with `INKLING_KV_F16=1` (no router-pick tests; numeric figures printed,
not gated). Measure
on a quiet machine: the bench prints the top CPU consumers first; rerun if
anything else uses more than 10% CPU or holds a model. The profiling knobs
(`INKLING_PROF=time|kernels|sections`, `INKLING_BENCH_PREFILL_REPEAT`,
`INKLING_BENCH_WINDOW`, `INKLING_BENCH_VERIFY`, `INKLING_BENCH_VERIFY_REPS`) are
documented in `examples/bench.rs` and `src/prof.rs`; all are off by default.

The `all` gate set takes about 15 to 30 minutes (T4-controllers: about 30),
most of it the decode gates running the scalar reference on the CPU; the other
gate sets are shorter.

### Spec D gate log

Figures as each gate test prints them (`rel_rms`; tokens as counts).

| step | M logits / state vs scalar | U logits / state vs scalar | M top-32 | M greedy vs llama.cpp | U greedy vs scalar | U vs M on Metal | truncate M (37/64/70, 65+decode) | truncate U (37/64/70, 65+decode) |
|---|---|---|---|---|---|---|---|---|
| baseline | 1.245e-6 / 2.800e-6 | 1.389e-6 / 1.943e-6 | 9.822e-2 | 0 differing | 1.389e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T2-route | 1.245e-6 / 2.800e-6 | 1.389e-6 / 1.943e-6 | 9.822e-2 | 0 differing | 1.389e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T3-attention | 1.344e-6 / 3.165e-6 | 1.344e-6 / 2.147e-6 | 9.822e-2 | 0 differing | 1.344e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T3-fix (decode set) | 1.344e-6 / 3.165e-6 | 1.344e-6 / 2.147e-6 | 9.822e-2 | 0 differing | 1.344e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T4-controllers | 1.525e-6 / 3.156e-6 | 1.304e-6 / 2.097e-6 | 9.822e-2 | 0 differing | 1.304e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T5-bf16v | 1.525e-6 / 3.156e-6 | 1.361e-6 / 2.129e-6 | 9.822e-2 | 0 differing | 1.361e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T6-fusion | 1.525e-6 / 3.156e-6 | 1.361e-6 / 2.129e-6 | 9.822e-2 | 0 differing | 1.361e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 7.225e-7 / 0 / 7.560e-7, 0 |
| T7-router-head | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T7-fix | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T8-f16-off (default f32 cache) | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T8-f16 (`INKLING_KV_F16=1`; figures recorded, not gated; **router-pick gates FAIL**) | 6.382e-2 / 1.507e-1 | 2.055e-2 / 2.059e-1 | 7.866e-2 | 0 differing | 2.055e-2, no argmax flips | 3.182e-2 | 3.355e-5 / 0 / 8.358e-6, 0 | 6.056e-3 / 0 / 1.018e-5, 0 |
| T10-rows | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T11-block | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T12-verify | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T13-verify | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |
| T16B | 2.148e-6 / 3.703e-6 | 1.313e-6 / 2.053e-6 | 9.822e-2 | 0 differing | 1.313e-6, no argmax flips | 3.181e-2 | 2.259e-7 / 0 / 3.455e-7, 0 | 4.514e-7 / 0 / 5.323e-7, 0 |


`T11-block` (`spec_d_gates.sh T11-block all`): all twelve gates passed and
every figure line of the per-test logs equals `T8-f16-off`'s (decode tok/s
aside), router-pick and prefill gates included. The decode graph now runs
blocks of up to `VERIFY_MAX` (8) tokens (`DecodeGraph::step_block`); a block
of one dispatches what the single-token graph did (same kernels; the per-slot
router rows sit at `[slot][tn][experts]`, the same offsets for one token), and
the lib digests (f32 5f5e9e6a04634517, q8_0 64afce22a4a0d325,
prefill-then-decode 2c862b93ea2b90cf) are unchanged. At T11 nothing on the
session path called a block of more than one token (`Session::verify`, T12,
does now). On the tiny models a
block equals single steps bit for bit (logits, K/V, conv, router rows) with
F32 experts (`moe_slots`), grouped `Q8_0` experts and an f16 cache; the grouped
NVFP4 experts (unsloth layers 0-19) are the known exception: the grouped kernel
agrees with the per-slot one within 3.3e-7 on its outputs, and the graph-level
gap is not yet measured (Task 13).
Logs: `/tmp/spec-d/gates-T11-block`.

`T12-verify` (`spec_d_gates.sh T12-verify all`): `Session::verify` runs up to
`VERIFY_MAX` (8) tokens through `Backend::verify` (the Metal backend's
`step_block` with every token's logits) and commits them; a speculative caller
keeps an accepted prefix with `truncate(pos_before + accepted)`. It shares
`prefill`'s undo rule (`Session::guarded`: the checkpoint at the start, else
nothing for a backend that claims `verify_is_atomic` and reaches no
checkpoint, else a snapshot) and splits a block at every multiple of 64 so the
checkpoint is taken. A broken session's `pos()` and `tokens()` now report the
sequence the failed call was to leave. All twelve gates passed, figure lines
identical to `T11-block`; the `verify` gate set was not run (no
`verify_oracle` yet, Task 13), and the graph-level gap between verify and
sequential decode on the Unsloth file is still unmeasured. Logs:
`/tmp/spec-d/gates-T12-verify`.

`T10-rows` (`spec_d_gates.sh T10-rows all`): all twelve gates passed and
every figure line of the per-test logs equals `T8-f16-off`'s (decode tok/s
aside), router-pick and prefill gates included. `ik_mix` now carries a token
dimension (`mix` is `mix_tokens` with one token and a stride of `hidden`, the
same addresses and order), and `matvec`, `matvec_wide`, `matmul_small` and
each `matvec_multi` job refuse an output over their input; the lib digests
(f32 5f5e9e6a04634517, q8_0 64afce22a4a0d325, prefill-then-decode
2c862b93ea2b90cf) are unchanged. Logs: `/tmp/spec-d/gates-T10-rows`.

`T8-f16-off` (`spec_d_gates.sh T8-f16-off all`, this tree with the variable
unset): all twelve gates passed and all 37 figure lines of the console equal
T7-fix's (decode tok/s aside), the router-pick gates (0 of 3024 differing,
gaps 1.580e-6 / 4.277e-6) and the three prefill gates included. The lib
digests (f32 5f5e9e6a04634517, q8_0 64afce22a4a0d325, prefill-then-decode
2c862b93ea2b90cf) are unchanged. Logs: `/tmp/spec-d/gates-T8-f16-off`.

`T8-f16` comes from the decode set run with `INKLING_KV_F16=1`
(`/tmp/spec-d/gates-T8-f16` and `-run2`, the same figures to the printed
digit; T8fix-f16 below reads the same). Its logits, state, top-32 and
truncation figures are against the f32 scalar or llama.cpp. They are
recorded, not gated: on an f16 cache the real-file tests gate only tokens
and argmax. The two router-pick gates fail under f16, see "Optional f16 K/V
cache". The `f16` gate set leaves them out, since they fail by design.

From T7-fix on, the `all` set has twelve gates. The two new ones are the
decode router-pick gates: no pick differs from the scalar's over the 3024
`(slot, step)` cells of either file. The smallest 8th-9th score gap is
1.580e-6 on M and 4.277e-6 on U (see "T7-fix: decode router picks, the head
lap").

All ten `all`-set gates passed at the baseline (decode and prefill; `verify`
does not exist yet). The prefill gates read: Metal prefill vs `result_output`
2.980e-2 (argmax 149879); vs scalar, logits 5.636e-7, worst token K/V
2.994e-6, no router picks differing; f32 dense vs native, logits 9.514e-7,
worst slot K/V 2.404e-6, no router picks differing. The figures differ from
the Spec B tables above (mainline worst step 1.735e-6, truncation 3.935e-7),
the cause of which was not investigated; every gate still passes with the
thresholds the tests carry.

`T2-route` (simdgroup-parallel `ik_route`, `spec_d_gates.sh T2-route all`):
all ten gates passed with every figure equal to the baseline's to the printed
digit, the prefill ones included (2.980e-2; 5.636e-7, 2.994e-6, no router
picks differing; 9.514e-7, 2.404e-6, none differing), as expected of a kernel
whose ids and weights are bit-identical to the serial one
(`the_parallel_router_equals_the_serial_one_bit_for_bit`). Logs:
`/tmp/spec-d/gates-T2-route`.

`T3-attention` (split attention, `ATTN_SPLIT_MIN` 32, `spec_d_gates.sh
T3-attention all`): all ten gates passed at their unchanged thresholds, the
greedy runs with 0 tokens differing from llama.cpp and no argmax flips against
the Unsloth scalar. The decode-vs-scalar figures move, as a new summation
order should (mainline worst step logits 1.245e-6 to 1.344e-6, K/V/conv
2.800e-6 to 3.165e-6; Unsloth 1.389e-6 to 1.344e-6 and 1.943e-6 to 2.147e-6;
the decode test's own truncate(70) replay 4.744e-7); the llama.cpp top-32
figure, the Unsloth-vs-mainline figure, the session truncation figures and
the three prefill gates (which do not run decode attention) read as at the
baseline. Logs: `/tmp/spec-d/gates-T3-attention`.

`T3-fix` (review fixes: the split limits written by `source()`, no kernel
arithmetic changed, `spec_d_gates.sh T3-fix decode`): all seven decode gates
passed with every figure equal to T3-attention's to the printed digit. Logs:
`/tmp/spec-d/gates-T3-fix`.

`T4-controllers` (two-dispatch controllers, mainline's controllers narrowed to
BF16 at load, `spec_d_gates.sh T4-controllers all`): all ten gates passed at
their unchanged thresholds, with 0 tokens differing from llama.cpp and no
argmax flips against the Unsloth scalar; the mainline decode test printed
`controllers narrowed to BF16 at load: 144`. The decode-vs-scalar figures move
with the new down-dot order (mainline worst step logits 1.344e-6 to 1.525e-6,
K/V/conv 3.165e-6 to 3.156e-6; Unsloth 1.344e-6 to 1.304e-6 and 2.147e-6 to
2.097e-6; the decode test's own truncate(70) replay 4.744e-7 to 5.161e-7). The
llama.cpp top-32 figure, Unsloth vs mainline, the session truncation figures
and the three prefill gates (the prefill runs its controllers on candle, not
these kernels) read as at T3. Logs: `/tmp/spec-d/gates-T4-controllers`.

`T5-bf16v` (vectorised BF16 matvec, `spec_d_gates.sh T5-bf16v all`): all ten
gates passed at their unchanged thresholds, with 0 tokens differing from
llama.cpp and no argmax flips against the Unsloth scalar. Only the Unsloth
decode-vs-scalar figures move (worst step logits 1.304e-6 to 1.361e-6, K/V/conv
2.097e-6 to 2.129e-6), the Unsloth file being the only one with BF16 matvecs.
Every mainline figure, the decode test's own truncate(70) replay (5.161e-7)
included, reads as at T4 to the printed digit, as do Unsloth vs mainline, the
session truncation figures (both runs of each comparison take the same
kernels) and the three prefill gates (the prefill's BF16 products are
candle's). Logs: `/tmp/spec-d/gates-T5-bf16v`.

`T6-fusion` (conv ping-pong, fused projection matvecs, fewer copies,
`spec_d_gates.sh T6-fusion all`): all ten gates passed with every figure equal
to T5-bf16v's to the printed digit, Unsloth's decode-vs-scalar figures (its
BF16 projections now in `ik_mv_multi_bf16_v`) and the decode test's own
truncate(70) replay (5.161e-7) included, as a change that reorders no
arithmetic should. The new kernel guard printed `mainline: 97 one-token
matvec dispatches checked, 0 BF16, every attention projection group fused`
and `unsloth: 97 ..., 73 BF16, every attention projection group fused`. Logs:
`/tmp/spec-d/gates-T6-fusion`.

`T6-fix` (BF16 groups split by vectorisation, the guard recording the
dispatches the graph encodes, `spec_d_gates.sh T6-fix all`): all ten gates
passed with every figure equal to T6-fusion's to the printed digit (no group
on either real file splits). The recorded guard printed `mainline: 145
one-token matvec dispatches in a decode step, 0 BF16, each of 48 attention
projection groups one fused dispatch` and `unsloth: 145 ..., 97 BF16, ...`:
real dispatches of one step (48 slots of projections, `attn_output` and
router, then the LM head), where T6-fusion's 97 counted list entries. Logs:
`/tmp/spec-d/gates-T6-fix`.

### Spec D speed log

Median of three interleaved runs (`spec_d_bench.sh`), M5 Max, release.

| step | M decode tok/s | U decode tok/s | M / U ms per step at pos 89 | M / U ms per step at pos 281 | M / U prefill 25 warm (s) | M / U prefill 256 (tok/s) | notes |
|---|---|---|---|---|---|---|---|
| baseline | 18.1 | 16.5 | 57.1 / 62.7 | 53.1 / 62.6 | 0.82 / 0.63 | 42.8 / 58.8 | NOT QUIET, see below |
| baseline (retry) | 20.6 | 18.3 | 41.6 / 55.3 | 51.8 / 55.5 | 1.17 / 0.58 | 35.4 / 51.3 | NOT QUIET, see below |
| T5-bf16v | 30.64 | 26.67 | 24.95 / 28.89 | 33.79 / 39.53 | 0.472 / 0.467 | 28.0 / 59.4 | NOT QUIET (load 7-17); A/B against 2841bd4 in "T5-bf16v: vectorised BF16 matvec, A/B" (prefill one run each) |
| T6-fusion | 33.03 | 23.75 | 23.73 / 43.85 | 31.55 / 44.38 | 0.438 / 0.399 | 53.4 / 68.1 | NOT QUIET (load 12-37); not from `spec_d_bench.sh`: from the A/B script `/tmp/spec-d/ab-T6-fusion/ab.sh` against 8b4f34f (decode median of three interleaved rounds, prefill one run each), see "T6-fusion: conv ping-pong, fused projections, fewer copies, A/B"; `spec_d_prof.sh T6-fusion` was not run |
| T7-router-head | n/a | n/a | M 21.82 / U 25.53 (median of 3, new) | M 28.77 / U 30.18 | not resolved, see below | not run | NOT QUIET (load 5.7-7.5); not from `spec_d_bench.sh`: A/B script `/tmp/spec-d/ab-T7-router-head/ab.sh` against 9045ce0, see "T7-router-head: wide router matvec, BF16 head, A/B" |
| f16 cache (T8, `INKLING_KV_F16=1`) | 24.67 (off 25.60) | 22.17 (off 21.15) | 34.64 / 38.67 (off 28.53 / 37.52) | 44.36 / 45.55 (off 40.54 / 46.32) | not run | not run | NOT QUIET (load 11 rising to 283): no difference resolved; 1023-step window at pos 985 M 37.25 / U 46.54 (off 41.77 / 44.03). One binary, off and on interleaved, see "Optional f16 K/V cache" |
| T9-mm | n/a | n/a | n/a | n/a | n/a | n/a | no decode change: `matmul_small` (`ik_mm_q8_0`, `ik_mm_f32`, `ik_mm_bf16`, `ik_mm_bf16_v`, tile `MM_TILE` = 8) is not yet called by the decode or prefill path, so no bench and no real-file run; each token's output is bit-identical to its single-token `matvec` (1, 2, 7, 8, 9, 17 tokens, Q8_0, aligned and unaligned BF16, F32); the three tiny-model digests are unchanged |
| T10-rows | 53.37 | 48.43 | 18.68 / 20.54 | 18.85 / 20.81 | 0.367 / 0.397 (repeats 1-2: M 0.367, 0.364; U 0.397, 0.403) | 81.3 / 99.9 (repeat 1; repeat 0 83.5 / 103.8) | NOT QUIET (load 2.8-2.9, a browser renderer at 60% CPU and a llama-server process present): `spec_d_bench.sh T10-rows`, logs `/tmp/spec-d/bench-T10-rows`. Not an A/B: faster than earlier rows mostly because the machine was less loaded. The decode graph's only change is `ik_mix`'s indexing (bit-identical); `mix_tokens` and `conv_block` (`ik_conv_block`, at most `CONV_MAX_TAPS` = 8 taps) are not yet called by decode or prefill |
| T11-block | 53.15 | 48.25 | 18.74 / 20.63 | 18.89 / 20.87 | 0.371 / 0.374 (repeats 1-2: M 0.371, 0.368; U 0.374, 0.349) | 80.6 / 99.5 (repeat 1; repeat 0 82.2 / 101.0) | NOT QUIET (load 2.3-2.5, a llama-server process present, browser renderers at 5-7% CPU): `spec_d_bench.sh T11-block`, logs `/tmp/spec-d/bench-T11-block`. Equal to T10-rows within noise, as expected: the one-token decode path dispatches the same kernels; the only difference is the scratch sized for blocks of `VERIFY_MAX` (8) tokens. At T11 nothing on the session path ran a block of more than one token yet (Task 12 added `Session::verify`; no speed figure for it is recorded here) |
| T13-verify | 52.35 | 48.07 | 19.00 / 20.72 | 19.15 / 20.86 | 0.366 / 0.312 (repeats 1-2: M 0.369, 0.372; U 0.320, 0.320) | 83.6 / 104.1 (repeat 0; repeat 1 81.3 / 101.8) | NOT QUIET (load 2.3, `duetexpertd` at 74% CPU at start, browser renderers, a llama-server process present): `spec_d_bench.sh T13`, logs `/tmp/spec-d/bench-T13`. No decode or prefill change in this task (equal to T11-block within noise); `Session::verify` timings in "Spec D: verify" below |
| T16B | n/a | n/a | n/a | n/a | 0.2205 / 0.2555 (old 0.371 / 0.3325; medians of 12 repeats) | 100.5-102.4 / 111.2-112.8 (old 84.2-87.3 / 100.2-105.0; one run each) | NOT QUIET (load 3.5): not from `spec_d_bench.sh`: A/B of the prefill only against 3240352, logs `/tmp/spec-d/ab-T16B`, see "T16B: the candle prefill on candle's command stream". No decode change |
| T18-final | not re-measured (52.35 / 48.07 at T13-verify, NOT QUIET, load 2.3; decode code unchanged since) | not re-measured | 19.00 / 20.72 (T13) | 19.15 / 20.86 (T13) | 0.220 / 0.257 (T17B, NOT QUIET, load 3.1-3.9) | 123 / 145 (T17B: 2.023-2.137 s and 1.751-1.779 s for 256 tokens, NOT QUIET, load 3.1-3.9) | **The quiet-machine rerun was not done**: `uptime` showed load 4.4 at the start of T18 and 7.7-10.8 at its end, against the 1.0 needed. The T18 change removed one unreferenced kernel and edited docs, so these cells are the latest figures of the tasks that last changed each path, each NOT QUIET at its own load; they are not one run and no ratio between them and the baseline row is claimed. To run it: see "Spec D summary", "The quiet rerun still to do" |

### Spec D: verify

`tests/verify_oracle.rs` (`spec_d_gates.sh <label> verify`) checks
`Session::verify` against sequential `decode_step` on both real files. The
oracle prompt (16 tokens) is prefilled and its 64 greedy tokens decoded one
step at a time, keeping each step's logits and routed experts. Then 20
(start, k) blocks, each on a fresh session brought to `start` by prefill plus
decode steps, are verified: k from 1 to 8, starts 16 to 70, including blocks
that end on 64 ((56, 8), (57, 7), (58, 6), (59, 5), (61, 3), (62, 2)),
cross it ((60, 8), (63, 4), (63, 8)) or start on it ((64, 8)), and one at
70. Every row's argmax must
equal the sequential step's, the logits rel_rms must be within the tolerance,
and the last token's per-slot routed experts (`last_routes`) are compared
and reported (not gated). Finally a verify of 8 at 24 is truncated to 27 and
8 decode steps follow.

Measured, identical on all of three runs (T13-verify-2, -3 and -4;
T13-verify-1 had six blocks and measured unsloth 4.293e-7):

| | verify vs sequential decode (20 blocks, 1..=8 tokens) | argmax | router picks differing (last token of 20 blocks, 960 slots) | verify, truncate(27), 8 decode steps |
|---|---|---|---|---|
| mainline | 0 (bit-identical on every logit) | all equal | 0 | 9.697e-7 |
| unsloth | 5.401e-7 (block at 30, token 4) | all equal | 0 | 9.500e-7 |

On the Unsloth file, layers 0-19 carry NVFP4 experts that the block path
sends through `moe_grouped` against decode's per-slot `moe_slots` (kernel
level 3.3e-7). The feared dispatch-size dependence of a token's logits is
measured here at graph level and is small: 5.4e-7, the same size as the
truncation replay's figures, with equal tokens and equal expert picks. The
mainline file's experts are Q8_0, whose grouped and per-slot kernels are
bit-equal, so its verify is bit-identical.

Decisions: `TOL_VERIFY_MAINLINE` is 0.0 (the test then asserts bit-identity);
`TOL_VERIFY_UNSLOTH` is 1.1e-6 (about 2x 5.401e-7);
`TOL_VERIFY_TRUNCATE_MAINLINE` 2.0e-6 and `TOL_VERIFY_TRUNCATE_UNSLOTH` 1.9e-6
(about 2x their worst). The truncation figures include the prefill replay of
27 tokens from the checkpoint at 0, which is not the decode graph, so they
sit where the existing truncation gates (3.5e-7 to 7.6e-7 against an
uninterrupted run) do. The greedy tokens verify returns equal sequential
decoding's on both files, which is what Spec C's identical-output promise
needs; verify is not bit-identical on Unsloth, so a speculative decoder
that must be bit-identical to plain decode on Unsloth would not be, though it
is token-identical on this prompt (one prompt, 64 tokens: a larger sample
before relying on it past a router near-tie).

Speed (`INKLING_BENCH_VERIFY=2,4,8 INKLING_BENCH_VERIFY_REPS=5`, 230-token
prompt, at position 231, best of five, M5 Max, release; **NOT QUIET**: load
2.3, browser renderers busy, a llama-server process present; relative
figures only, logs `/tmp/spec-d/T13-vM.out`, `T13-vU.out`):

| k | prefill M / U (ms) | verify M / U (ms) | k decode steps M / U (ms) | verify / one step M / U | modelled T_verify(k)/T_dec |
|---|---|---|---|---|---|
| 2 | 258.9 / 222.7 | 29.2 / 35.1 | 38.9 / 46.4 | 1.50 / 1.52 | 1.34 |
| 4 | 279.0 / 247.9 | 42.7 / 53.3 | 76.6 / 100.9 | 2.23 / 2.11 | 1.98 |
| 8 | 335.0 / 292.2 | 70.4 / 99.1 | 165.6 / 205.4 | 3.40 / 3.86 | 3.12 |

"verify / one step" divides verify by the mean decode step of the same row
(k decode steps / k). Verify beats k sequential steps by 1.3x (k=2), 1.8-1.9x
(k=4) and 2.1-2.4x (k=8), and the prefill used as a verification pass by
about 3-9x (mainline 8.9 / 6.5 / 4.8x, Unsloth 6.3 / 4.7 / 2.9x at k=2 / 4 / 8; k=8 only 3-5x), but it costs more than the profile's modelled ratios: 9% to
13% over on mainline and 7% to 24% over on Unsloth (k=8 the worst).

`spec_d_gates.sh T13 decode` (every figure line identical to T12-verify):
mainline greedy 0 differing from llama.cpp, top-32 9.822e-2; unsloth greedy
64/64, no argmax flips, 1.313e-6; unsloth vs mainline 3.181e-2; truncation
M 2.259e-7 / 0 / 3.455e-7, U 4.514e-7 / 0 / 5.323e-7; decode logits / state
M 2.148e-6 / 3.703e-6, U 1.313e-6 / 2.053e-6; decode router picks differing:
none over 3024 (slot, step) on either file. `spec_d_gates.sh T13 prefill`
also passed (prefill vs result_output 2.980e-2; vs scalar 5.636e-7; F32 dense
9.514e-7). `spec_d_bench.sh T13`: decode median M 52.35 / U 48.07 tok/s (NOT QUIET,
load 2.3, see the speed log).

**The baseline is not a quiet-machine baseline.** The machine is shared with
other sessions: during both runs `ps` showed `c2rs`, `tree-sitter`, `rustc`,
`rustfmt` and `clang` processes at 75-100% CPU each (load average 13-30), plus
an idle Unsloth Studio `llama-server` (pid 50933, about 22 GB resident, 0% CPU)
holding the Unsloth file. The figures sit well under the Spec B quiet numbers
(decode near 33 / 26 tok/s, warm prefill 25 near 0.375 / 0.315 s) and swing run
to run (mainline step 37 to 61 ms at pos 89), so they are not a basis for
judging a speedup of a few percent. Rerun `spec_d_bench.sh` on an idle machine
before the first speed claim; the kernel shares below are less affected, since
each dispatch is timed on the GPU. Logs: `/tmp/spec-d/bench-baseline`,
`/tmp/spec-d/bench-baseline-retry`.

#### Baseline kernel shares

`spec_d_prof.sh baseline`: `INKLING_PROF=kernels`, 64 decode steps after a
256-token prompt, ms per step summed over a scope's dispatches (sum of
dispatches 38.0 ms M, 45.4 ms U; absolute times about 10% high).

| scope | M ms/step | M share | U ms/step | U share |
|---|---|---|---|---|
| d moe | 7.55 | 19.9% | 4.99 (+1.38 bf16 spare experts) | 11.0% (+3.0%) |
| d router | 6.46 | 17.0% | 6.42 | 14.1% |
| d control | 6.32 | 16.6% | 6.15 | 13.5% |
| d attention | 5.27 | 13.9% | 5.24 | 11.5% |
| d attn proj | 4.46 | 11.7% | 12.45 | 27.4% |
| d attn in mix | 1.32 | 3.5% | 1.22 | 2.7% |
| d norms | 1.10 | 2.9% | 1.14 | 2.5% |
| d spare copy | 1.02 | 2.7% | 0.77 | 1.7% |
| d lm head | 0.94 | 2.5% | 2.21 | 4.9% |
| d conv | 0.93 | 2.4% | 0.87 | 1.9% |
| d ffn in mix | 0.77 | 2.0% | 0.78 | 1.7% |
| d clip+vnorm | 0.67 | 1.8% | 0.64 | 1.4% |
| d msg mix | 0.35 | 0.9% | 0.30 | 0.7% |
| d residual | 0.32 | 0.8% | 0.30 | 0.7% |
| d kv write | 0.26 | 0.7% | 0.27 | 0.6% |
| d gate | 0.22 | 0.6% | 0.22 | 0.5% |
| rest (bank, embed norm, out mix+norm) | 0.06 | 0.2% | 0.06 | 0.1% |

The `d router` scope is almost all `ik_route` (110.9 us x 48 slots per step,
5.3 ms) and `d control` is `ik_mv_f32` at 17-18 us per call. The Unsloth file's
`d attn proj` is `ik_mv_bf16` at 35.4 us per call against 12.7 us for Q8_0's
`ik_mv_q8_0`, the largest per-file gap. In the profile run the queue's GPU span
is 52.8 ms per step while the dispatches sum to 38.0 / 45.4 ms (gaps between
dispatches), and a step's wall time is 78 / 73 ms (profiling serializes
encoders).

#### T2-route: parallel router, A/B

`ik_route` is now one simdgroup per token (lane `l` owns experts `l`, `l + 32`,
...; each pick is a xor-butterfly reduction under a total order), with the
Spec B one-thread kernel kept as `ik_route_serial`, its bit-exact oracle in
the tests. Because the machine is still not quiet, the old kernel (a release
`bench` built from 184a889) and the new one were run back to back in the same
session, alternating per run, rather than against the baseline table: load
average 8.5 at the start (two `rustfmt` at 99% CPU, the idle Unsloth Studio
`llama-server` pid 50933 still holding the Unsloth file) and 2.7 at the end.
These are relative figures under load, not speed claims. Logs:
`/tmp/spec-d/ab-T2-route`.

`INKLING_PROF=kernels`, 64 decode steps after a 256-token prompt, one run
each:

| | M old | M new | U old | U new |
|---|---|---|---|---|
| decode `ik_route` per call (us) | 143.32 | 9.69 | 108.32 | 10.87 |
| decode `ik_route` per step (48 calls, ms) | 6.88 | 0.46 | 5.20 | 0.52 |
| prefill `ik_route` per call, grouped MoE path (us, 256-token prompt) | 109.73 | 23.05 | 176.58 | 21.56 |
| sum of decode dispatches per step (ms) | 44.05 | 30.96 | 43.89 | 39.47 |

`d router` drops by 6.4 ms (M) and 4.7 ms (U) per step in this run, against
the plan's estimate of about 4.3 ms; the rest of the scope (`ik_mv_f32`, 22-27
us per call) is unchanged in code and moves only with load.

Decode, `INKLING_BENCH_WINDOW=64 bench <file> 25 256`, three runs per binary
interleaved (old M, new M, old U, new U, repeated), median:

| | M old | M new | U old | U new |
|---|---|---|---|---|
| decode tok/s (256 steps) | 26.66 | 29.77 | 21.10 | 23.17 |
| ms per step at pos 89 | 32.6 | 28.9 | 41.6 | 38.6 |
| ms per step at pos 281 | 38.7 | 35.8 | 49.5 | 45.1 |
| runs (tok/s) | 26.26, 27.18, 26.66 | 27.93, 29.77, 29.87 | 20.69, 21.56, 21.10 | 23.17, 23.58, 22.65 |

Every new run beat every old run on both files.

#### T3-attention: split-over-positions attention, A/B

Decode attention is now `attn_block`: `ik_attn_part` runs one threadgroup (4
simdgroups) per (kv head, split, query) with an online softmax over its split,
the lanes spread over the head dim so every K and V row is read once for the
whole query group, and `ik_attn_merge` folds the splits with the zero-logit
sink. A query's arithmetic depends only on its own position, so a block of
queries gives the same bits as one call per query
(`a_query_computes_the_same_bits_alone_or_in_a_block`); the verify task relies
on that. `attn_decode` stays until Task 18. The old (c8c74e6) and new release
`bench` binaries were run back to back on the mainline and Unsloth files under
the same load: load average about 3 throughout, one unrelated `oracle-run`
process at 100% CPU the whole time, and the idle Unsloth Studio `llama-server`
(pid 50933) still holding the Unsloth file. Relative figures under load, not
speed claims. Logs: `/tmp/spec-d/ab-T3-attention`.

**Split length** (Step 6). GPU time per `d attention` call (`INKLING_PROF=kernels`,
32 decode steps after a prompt of 64, 512 and 1000 tokens, mainline), part +
merge, one run per binary, interleaved:

| prompt | old `ik_attn_decode` (us) | split 32 (us) | split 64 (us) | split 128 (us) |
|---|---|---|---|---|
| 64 | 34.1 | 32.7 + 5.6 = 38.4 | 57.5 + 4.5 = 62.1 | 162.9 + 10.6 = 173.4 |
| 512 | 195.3 | 39.0 + 18.4 = 57.4 | 65.5 + 11.8 = 77.3 | 124.4 + 8.6 = 133.0 |
| 1000 | 356.7 | 55.3 + 34.2 = 89.5 | 70.7 + 18.8 = 89.5 | 125.8 + 11.8 = 137.6 |

The wall-clock rows the plan asks for (`INKLING_BENCH_WINDOW=64 bench
<mainline> 25 1023`, ms per step, two runs each; the 1023-step run has no
window ending at 1048, its last full window ends at 985):

| | pos 89 | pos 537 | pos 985 |
|---|---|---|---|
| old | 24.0 / 35.4 | 30.5 / 58.4 | 37.3 / 61.8 |
| split 32 | 24.7 / 43.8 | 26.4 / 46.1 | 29.4 / 48.0 |
| split 64 | 26.2 / 35.0 | 30.1 / 43.7 | 31.7 / 43.0 |
| split 128 | 27.1 / 35.8 | 35.7 / 41.2 | 42.3 / 41.3 |

The second round ran under a load spike that slowed every binary by a third
or more, so the wall clock cannot rank 32 and 64; the GPU-timed table can, and
32 is kept (`ATTN_SPLIT_MIN`): least time per call at every prompt length
(tied with 64 at 1000, where its merge over more splits catches up). At 64
positions the split kernel is about as fast as the old one (38 vs 34 us); the
gain is in the slope.

**Kernel share** (`spec_d_prof.sh`'s setting: 64 decode steps after a 256-token
prompt, 48 attention calls per step):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| `d attention` per call (us) | 98.59 | 35.66 + 11.28 | 105.96 | 35.32 + 11.14 |
| `d attention` per step (ms) | 4.73 | 2.25 | 5.09 | 2.23 |
| sum of decode dispatches per step (ms) | 28.66 | 27.25 | 38.06 | 35.28 |

From the split-length table, the attention cost per step grows by about 16.5
us per position with the old kernel and about 2.6 us per position with the
split one (48 calls, prompts 64 to 1000), against the baseline's 13.9 us.

**Decode** (`INKLING_BENCH_WINDOW=64 bench <file> 25 1023`, three runs per
binary interleaved old M, new M, old U, new U, median):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| decode tok/s (1023 steps) | 24.12 | 27.21 | 20.13 | 22.62 |
| ms per step at pos 89 | 28.3 | 28.1 | 39.8 | 38.5 |
| ms per step at pos 537 | 40.7 | 36.7 | 50.5 | 44.1 |
| ms per step at pos 985 | 46.9 | 38.2 | 55.1 | 46.8 |
| runs (tok/s) | 28.35, 24.12, 24.12 | 32.95, 26.98, 27.21 | 21.82, 19.42, 20.13 | 22.62, 21.53, 22.98 |

Every new run beat the old run next to it on both files. Near position 89 the
two are within noise, as the kernel table predicts.

**Tolerances** (Step 7). Five runs of the split tests gave the same figures to
the printed digit each time: worst shape case 5.384e-7 (full, extent 8), gate
`TOL_ATTN_SPLIT` 1.1e-6; huge logits 1.361e-6, gate `TOL_ATTN_SPLIT_HUGE`
2.7e-6. The 10001-key case reads 8.585e-6 against the scalar, which is the
scalar's own error, so that case is gated against the test-only f64 reference
`host_attn_f64` (the scalar's math, sink, pad row, window and relative bias
included, every sum and exp in f64) instead: 1.562e-7, gate
`TOL_ATTN_SPLIT_F64` 3.2e-7. Against the same reference (seed 97, offset 7,
`ATTN_SPLIT_MIN` 32; the 3001 and 301/302 rows from a one-off run, the
10001 row from the committed test):

| keys | split vs f64 | scalar vs f64 | old `attn_decode` vs f64 | split vs scalar |
|---|---|---|---|---|
| 10001 | 1.562e-7 | 8.596e-6 | 4.396e-6 | 8.585e-6 |
| 3001 | 1.690e-7 | 2.598e-6 | 1.384e-6 | 2.611e-6 |
| 301/302 | 9.364e-8 | 3.761e-7 | 2.841e-7 | 3.806e-7 |

The reference itself is checked against the scalar on three short cases
(windowed, through the pad row, uneven groups): at most 5.386e-7, gate
`TOL_ATTN_F64_REF` 1.1e-6. Every split mutation still misses by more than 10x
its gate (the closest, the sink dropped from the merge, 5.669e-4 against
1.1e-6), including the four added in review: the merge's rescale dropped from
the sum of exps (4.301e-1) and from the weighted V (9.511e-1), on 301/302
keys; every query of a block reading keys up to the block's last position
(1.398e-1, SWA queries 10..=21); and the split length floored (1.544e-2 against
3.2e-7, 10001 keys). The split limits `IK_ATTN_MAX_HD`, `IK_ATTN_MAX_G` and
`IK_ATTN_MAX_REL` are now written by `source()` from the `ATTN_MAX_*`
constants, as the split constants already were.

The tiny-model gates (unchanged thresholds) before and after: f32 graph vs
scalar worst logits 5.576e-6 to 8.783e-6 (gate 1.2e-5), its K/V and conv
5.882e-6 to 3.719e-6; q8_0 1.268e-6 to 1.039e-6 (gate 2.5e-6); prefill then
decode worst step 5.204e-6 to 5.154e-6 (gate 8.0e-6); truncate 8.848e-7 to
7.506e-7 (gate 2.0e-6).

#### T4-controllers: two-dispatch controllers, mainline's controllers as BF16, A/B

Each controller is now two dispatches over any number of tokens:
`ik_ctrl_down_*` (one threadgroup of 256 per rank row and token) forms both
inverse RMS norms in `ik_rms_norm`'s order and the down dot over the 256
threads into the rank-wide gate, and `ik_ctrl_up_*` (one simdgroup per
channel) forms the gain and forget projections and the mix in llama.cpp's
order with precise tanh. It replaces two `ik_rms_norm`, three matvecs and
`ik_control_mix` (six dispatches). A block of tokens gives the bits of one
call per token (`control_over_tokens_equals_one_call_per_token`, F32, BF16
and `Q8_0`). The down kernel follows down's type and the up kernel the type
gain and forget share, so the tiny `Q8_0` model (a `Q8_0` down over F32 gain
and forget, its rank 2 not being whole blocks) still runs, as do the F32 down
under BF16 gain and forget and the BF16 down under F32 ones that partial
narrowing can make (`control_takes_a_down_of_another_type_than_gain_and_forget`;
q8 down 9.760e-8 / 9.287e-7 at hid 64 rank 2 / hid 2304 rank 64, f32 down and
bf16 up 1.111e-7 / 1.477e-6, bf16 down and f32 up 8.951e-8 / 1.387e-6, every
projection `Q8_0` 7.725e-7, an F32 down under `Q8_0` gain and forget
1.537e-6, a `Q8_0` down under F32 gain and forget on another salt (`ctrl_q8_down`) 1.682e-6). Gain and forget of two types are refused, and `DecodeGraph::new`
runs the kernels' weight checks (`kernels::ctrl_kernels`) on every controller,
so such a model fails at load rather than at its first step.

Mainline's F32 controllers are narrowed to BF16 at load when every value is
exactly BF16 (`quant::bf16_exact`, `DevModel::ctrl_bf16`); otherwise they stay
F32. Down narrows on its own; gain and forget narrow together or not at all,
since the up kernel reads both as one type (an exact gain under an inexact
forget leaves both F32: `partly_exact_controllers_narrow_by_pairs_and_decode_like_the_scalar`,
which also runs each mixed result against the scalar, worst logits 1.364e-6 to
1.982e-6 over 20 positions, gate 1.2e-5). On the real file all 144 are narrowed (the decode test prints
`controllers narrowed to BF16 at load: 144` and asserts it), so mainline now
reads the controllers through the BF16 kernels, as the Unsloth file does: 96
controller calls per step at 4 x 2304 x 64 values each, 226.5 MB per step as
F32 and 113.2 MB as BF16. "Half the bytes" is bytes read per decode step: the
candle prefill still reads the F32 controllers from the file, and on the
no-copy load the narrowed tensors live in buffers of their own, ~57 MB
resident on top of the mapped file. A one-off script compared the narrowed bytes of
every mainline controller tensor with the Unsloth file's BF16 tensor of the
same controller (`blk.L.loop_{q,k,v,ffn}_ctrl_*` against
`blk.L.loop_{attn,k,v,mlp}_*`): 144 of 144 byte-equal, as the value test
`unsloth_loop_tensors_equal_mainline_bit_for_bit` implies. The tiny-model test
`narrowed_controllers_decode_bit_for_bit_like_the_f32_ones` checks that the
narrowed graph's logits equal the unnarrowed graph's bit for bit over 12
steps.

The old (4ada5c2) and new release `bench` binaries ran back to back under
heavy load: load average 5.7 to 8.6, unrelated `rustc` (up to 354% CPU) and
test processes (up to 258%) running throughout, and the idle Unsloth Studio
`llama-server` (pid 50933) still holding the Unsloth file. Relative figures
under load, not speed claims. Logs: `/tmp/spec-d/ab-T4-controllers`.

**Kernel share** (`spec_d_prof.sh`'s setting: 64 decode steps after a 256-token
prompt, one run per binary):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| `d control` per step (ms) | 5.58 | 1.83 | 6.58 | 1.79 |
| per call (us) | rms 3.76, `ik_mv_f32` 15.92, mix 2.89 | down 13.16, up 5.87 | rms 4.82, `ik_mv_bf16` 18.42, mix 3.60 | down 12.97, up 5.65 |
| sum of decode dispatches per step (ms) | 26.16 | 24.33 | 39.38 | 32.49 |

`d control` falls by 3.75 ms (M) and 4.79 ms (U) per step, against the
baseline's 5.6 ms. Mainline's controller kernels now take as long as
Unsloth's, its weights being the same BF16 bytes.

**Decode** (`INKLING_BENCH_WINDOW=64 bench <file> 25 256`, three runs per
binary interleaved, median):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| decode tok/s (256 steps) | 30.67 | 29.67 | 24.61 | 26.28 |
| ms per step at pos 89 | 28.5 | 26.8 | 37.8 | 33.9 |
| ms per step at pos 281 | 32.1 | 29.6 | 41.8 | 38.5 |
| runs (tok/s) | 30.16, 31.63, 30.67 | 26.81, 34.95, 29.67 | 24.98, 24.61, 22.85 | 27.17, 26.28, 24.13 |

Under this load the wall clock cannot resolve a 3.75 ms per step change on
mainline: its new runs spread from 26.8 to 35.0 tok/s and beat the old run
next to them in one round of three, and its tok/s median sits below the old
one while its median step times at both positions sit below the old ones.
Unsloth's new runs beat the old run next to them in all three rounds. The GPU-timed
table above is the reliable figure; rerun on an idle machine before any claim.

**Tolerance** (Step 6). Five runs of the controller tests gave the same
figures each time: worst 1.813e-6 (`ctrl_main`: BF16, rank 64, gains x4, in
place; Spec B's rms + matvec path measured 1.932e-6 on the same case),
`ctrl_wide` 1.726e-6, the others 1.2e-8 to 9.3e-7; `TOL_CTRL` 4.0e-6 becomes
3.6e-6. Every controller mutation misses by more than 700x the gate (the
closest, the message half normed by cur's inverse, 2.698e-3; simdgroup 7
dropped from the norms 3.452e-3). Three mutations reach the `Q8_0` read: the
block stride written as 32 bytes instead of 34 (NaN on every projection
`Q8_0`, `ctrl_q8`, and NaN with only gain and forget `Q8_0`, `ctrl_q8_up`) and
every block scaled by the row's first block's scale, which fails each
kernel on its own: 9.588e-2 on `ctrl_q8`, 9.937e-2 with only down
`Q8_0` (`ctrl_q8_down`), 9.651e-2 with only gain and forget `Q8_0`. The tiny-model gates (unchanged
thresholds) before and after: f32 graph vs scalar 8.783e-6 and 3.719e-6 at
both; q8_0 1.039e-6 to 9.943e-7 (K/V 6.786e-7 to 6.532e-7); prefill then
decode worst step 5.154e-6 at both; truncate 7.506e-7 at both.

#### T5-bf16v: vectorised BF16 matvec, A/B

`ik_mv_bf16_v` takes BF16 rows of whole `ushort4`s: lane `l` loads the
`ushort4` at columns `4(l + 32 i)`, widens it and takes `dot` with the
input's `float4`; a simdgroup forms two rows and a threadgroup of four
simdgroups eight. `kernels::matvec_kernel(w, x_off)` picks it when `cols % 4
== 0`, the weight offset is 8-byte aligned and the input offset 16-byte
aligned (the input stride is `cols` floats, so every token's row is then
16-aligned too); every other BF16 weight keeps `ik_mv_bf16`. The rule is a
silent choice between two correct kernels, not a refusal, so nothing is
checked at load. On the Unsloth file every decode BF16 matvec takes the new
kernel (profile: 22528 `d attn proj` and 64 `d lm head` calls of
`ik_mv_bf16_v` over 64 steps, no `ik_mv_bf16` left); the mainline file has no
BF16 matvec (its controllers run on the controller kernels), so its decode
code path is unchanged. The prefill's own BF16 products stay candle's.

The old (2841bd4) and new release `bench` binaries ran back to back under
load: load average 7.5 at the start, 6.9 after the profile runs, 16.6 after
the decode runs and 16.7 at the end, with unrelated `rustc` processes at up
to 354% CPU, a browser renderer at 224%, and the idle Unsloth Studio
`llama-server` (pid 50933) still holding the Unsloth file. Relative figures
under load, not speed claims. Logs: `/tmp/spec-d/ab-T5-bf16v` (`prof-*`
pass 1, `prof2-*` pass 2, `prof3-*` the alternating mainline series).

**Kernel share** (64 decode steps after a 256-token prompt; pass 1 ran old
then new per file, pass 2 new then old; per-call figures in us, pass 1 / pass
2):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| `d attn proj` matvec per call | 11.27 / 12.18 (`ik_mv_q8_0`) | 14.66 / 14.55 (`ik_mv_q8_0`) | 37.62 / 36.74 (`ik_mv_bf16`) | 22.50 / 25.23 (`ik_mv_bf16_v`) |
| `d lm head` matvec per call | 858.9 / 863.3 | 960.1 / 956.5 | 2144.5 / 2181.0 | 1615.7 / 1647.0 |
| unchanged `ik_attn_part` per call | 32.91 / 38.69 | 50.65 / 49.24 | 44.52 / 41.76 | 38.57 / 43.40 |
| unchanged `ik_attn_merge` per call | 10.39 / 12.14 | 16.90 / 15.60 | 13.98 / 12.97 | 12.47 / 13.79 |
| sum of decode dispatches per step (ms) | 22.31 / 24.41 | 30.03 / 29.68 | 36.56 / 34.99 | 28.10 / 31.34 |

On Unsloth the kernels this change leaves alone drift by -13% to +6% between
the binaries, while the attention projections fall by 40% / 31% (37.6 to 22.5,
36.7 to 25.2 us per call) and the LM head by 25% / 24%. Mainline runs the same
kernels in both binaries (no call of `ik_mv_bf16_v`), yet every one of them,
`ik_mv_q8_0` and attention included, read 11% to 63% slower in the new
binary in both passes. A third mainline series alternating old, new, old,
new rose monotonically with time (dispatch sum 25.09, 27.91, 28.53, 30.22 ms;
load average climbing from 8.6 to 24), the second old run slower than the
first new one, so the gap is within the drift of this machine; there is no
code difference on that path to explain it. Not resolved under this load:
rerun on an idle machine. The snapshots name the load (`rustc` up to 354%
CPU, a browser renderer at 224%), not its timing between runs.

**Decode** (`INKLING_BENCH_WINDOW=64 bench <file> 25 256`, three runs per
binary interleaved, median):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| decode tok/s (256 steps) | 31.82 | 30.64 | 23.78 | 26.67 |
| ms per step at pos 89 | 24.19 | 24.95 | 35.68 | 28.89 |
| ms per step at pos 281 | 33.47 | 33.79 | 42.42 | 39.53 |
| runs (tok/s) | 33.02, 31.82, 30.08 | 33.52, 24.42, 30.64 | 25.86, 23.52, 23.78 | 30.06, 22.27, 26.67 |

Unsloth's new runs beat the old run next to them in two rounds of three, and
its median step is lower at both positions; mainline, whose decode is
unchanged, moves only within the run-to-run spread. Warm prefill (one run
each, the BF16 products being candle's in both binaries) swung with the load
in both directions (25 tokens best repeat: M 0.569 / 0.472 s, U 0.418 / 0.467
s; 256 tokens best repeat: M 53.0 / 28.0 tok/s, U 46.1 / 59.4 tok/s, old / new) and says
nothing about this change.

**Tolerance** (Step 4). Five runs gave the same figures each time: worst
4.963e-8 (2304 x 2304, one token), then 4.957e-8 (9 x 4608, two tokens, weight
offset 8), 4.866e-8 (201 x 2308, three tokens, offsets 8/4), 4.405e-8,
4.330e-8, 3.977e-8 (the main case, 64 x 2304, two tokens), and 0 for 1 x 4 and
8 x 2304; `TOL_MV_BF16_V` is 1.0e-7. A block of three tokens equals three
one-token calls bit for bit
(`the_vectorised_bf16_matvec_over_tokens_equals_one_call_per_token`). The
ten source mutations each miss by more than 30000x the gate:

| mutation | case | mutated rel_rms |
|---|---|---|
| the fourth value of every load dropped | main | 2.505e-1 |
| the first two values of every load swapped | main | 8.282e-1 |
| the last `ushort4` of every row dropped | main | 3.069e-3 |
| rows read at a stride one `ushort4` short | main | 1.340e0 |
| lane 0's partial written without the simdgroup sum | main | 9.688e-1 |
| the second row of each simdgroup never written | main | 7.022e-1 |
| the last row of a partial threadgroup never written | tail (201 rows) | 9.165e-2 |
| the four simdgroups of a threadgroup share their rows | main | 8.592e-1 |
| every token writes token 0's output | main | 7.322e-1 (varies run to run: both tokens race for one output row) |
| every token reads token 0's input | main | 2.486e-1 |

`the_bf16_matvec_matches_the_widened_scalar_one` now runs 3070 columns (not
whole `ushort4`s), so it keeps testing `ik_mv_bf16` under `TOL_MV_BF16`
(5.374e-8 there).
The tail case also runs the dropped-last-`ushort4` mutation (T6 carry-in):
its 2308 columns are 577 `ushort4`s, so only lane 0 loads in the last round,
which the main case (576, a multiple of 32) never exercises; mutated
1.923e-3.

#### T6-fusion: conv ping-pong, fused projections, fewer copies, A/B

No arithmetic changes: every value is computed by the expression that
computed it before, and only the copies and dispatches that carry it go.

- The three single-token matvec kernels now call the inline dots the routed
  kernels use (`ik_q8_dot`, `ik_f32_dot`, `ik_bf16_dot`, moved with
  `ik_bf16v_dot` to the top of `kernels.metal`); each is the loop it
  replaces.
- `matvec_multi` runs up to `MV_MULTI_MAX` (8) one-token matvecs of one
  weight type in one dispatch: grid row `row` finds its entry `m` in
  `start[]`, then computes the single kernel's inline dot for row `row -
  start[m]` of entry `m`'s weight, input and output (buffers `m`, `8 + m`,
  `16 + m`). `ik_mv_multi_bf16_v` keeps `ik_mv_bf16_v`'s layout (two rows per
  simdgroup, eight per threadgroup). A BF16 group splits by what each job
  would take alone (`matvec_multi_plan`): the jobs `matvec` would send to
  `ik_mv_bf16_v` go in one `ik_mv_multi_bf16_v` dispatch, the rest in one
  `ik_mv_multi_bf16` dispatch, so every fused row is its single matvec's row
  whatever the other jobs are (T6-fix; at T6-fusion one non-vectorisable job
  sent the whole group to the plain kernel, which never happens on the real
  files). `matvec_multi_splits_bf16_jobs_by_what_each_takes_alone` checks
  the bits of every row of a seven-job group with each non-vectorisable
  cause (`cols % 4`, input offset `% 16`, weight offset `% 8`) and an empty
  job against one matvec per job; on the T6-fusion plan it fails, 8 of the
  41 rows differing.
- `conv_step` takes an output history: with `Some`, `hist` is only read and
  the shifted history goes to `hist_out` (refused partly over `hist` or over
  any other operand).
- The decode graph no longer copies the live conv history into the spares at
  the start of the command buffer (192 copies per step): every conv step
  reads the live history and writes the spare, which is still swapped in only
  after the command buffer completed and the logits were read, so a failed
  step leaves the state as it was (`a_failed_decode_step_changes_nothing_and_the_run_continues_exactly`,
  exact). K and V are convolved straight into cache row `pos` and clipped and
  normed there (no `s.k`/`s.v` and no two KV copies per slot), the layer
  input `cur` serves as llama.cpp's `inpSA` (no copy), the attention mix
  writes straight into the three input rows (no `mixed` buffer), and the
  shared SWA norm feeds one row to all three projections instead of copying
  it twice. Each layer's six or eight attention projections (Q, K, V, rel,
  sink, gate, plus the dynamic K/V tap projections on full attention) are one
  `matvec_multi` dispatch when their weights share a type, as on both real
  files; otherwise one matvec each
  (`mixed_type_projections_run_one_matvec_each_and_decode_like_the_scalar`).
  The graph mutation `SpareNotRefreshed` became `ConvReadsSpare` (the conv
  steps read the two-steps-old spare).
- Guard: every one-token matvec of the graph (attention projections,
  `attn_output`, router, LM head) goes through one method, `DecodeGraph::mv`,
  the module's only caller of the matvec kernels, which records each
  dispatch it encodes (site, type, kernel, job count) while
  `DecodeGraph::record_matvecs` is on. The real-file decode gates record
  their last decode step and assert that every slot's attention projections
  are exactly one fused `ik_mv_multi_*` dispatch of six or eight matvecs and
  (Unsloth) that every BF16 dispatch takes the vectorised dot, so a quiet
  fallback to a slower kernel, a split group or a new matvec on a slow
  kernel fails there. (At T6-fusion the guard was a hand-written list beside
  the graph, `matvec_kernels`, which counted list entries, not dispatches.)

**Bit identity.** An FNV-1a digest of the tiny-model logits
(`metalbackend` tests, printed, never asserted) reads the same before and
after each step of the change: f32 graph-only over 70 positions
`5f5e9e6a04634517`, `q8_0` `64afce22a4a0d325`, prefill then decode
`2c862b93ea2b90cf`. The tiny files have F32 and `Q8_0` dense weights; the
BF16 evidence is the Unsloth gate figures, below. `matvec_multi` gives the
single matvecs' bits on every type and kernel
(`matvec_multi_equals_one_matvec_per_job_bit_for_bit`, and the ragged
eight-job case `matvec_multi_over_ragged_entries_equals_one_matvec_per_job_bit_for_bit`:
odd row counts, one job without rows, 41 rows, every binding slot used, the
plain BF16 kernel included), and the out-of-place conv the in-place bits
(`conv_step_out_of_place_equals_in_place_and_keeps_the_source`), so no
tolerance moves. Scalar figures of the new cases: multi `Q8_0` 4.996e-8 /
ragged 4.911e-8 (gate 1.0e-7), BF16 vectorised 5.146e-8 / 5.348e-8 (1.0e-7),
plain BF16 ragged 6.181e-8 (1.2e-7), F32 5.040e-8 / 5.858e-8 (1.1e-7), conv
ping-pong 6.968e-8 (1.4e-7). `TOL_MV_BF16`'s comment now cites its current
worst, 6.870e-8 (the 3 x 100 edge case; 5.374e-8 on 64 x 3070).

**Mutations** (`every_kernel_source_mutation_fails_its_test`; the rewritten
single-token matvecs had no source mutation before):

| mutation | case | unpatched | mutated |
|---|---|---|---|
| mv `Q8_0`: every token reads token 0's input | `mv_q8` (96 x 2304, 3 tokens) | 5.077e-8 | 4.429e-1 |
| mv BF16: rows read at half their stride | `mv_bf16` (64 x 3070) | 5.374e-8 | 1.432e0 |
| mv F32: every token reads token 0's input | `mv_f32` (64 x 4608, 2 tokens) | 5.396e-8 | 4.908e-1 |
| multi: a row past an entry's start stays in the previous entry | `mv_multi_f32` | 5.040e-8 | 2.198e-1 |
| multi: entry 1 reads entry 0's input | `mv_multi_f32` | 5.040e-8 | 2.131e-1 |
| multi: entry 7 reads entry 6's weight | ragged F32 | 5.858e-8 | 7.119e-1 |
| multi: entry 7 writes into entry 6's output | ragged F32 | 5.858e-8 | 5.207e-1 |
| multi `Q8_0`: rows read at half their entry's stride | ragged `Q8_0` | 4.911e-8 | 5.364e-1 |
| multi BF16 plain: rows read at half their entry's stride (T6-fix) | ragged BF16, 2306 / 770 columns (`ik_mv_multi_bf16`) | 6.181e-8 | 1.159e0 |
| multi BF16 vectorised: the second row of each simdgroup never written | ragged BF16 | 5.348e-8 | 6.904e-1 |
| multi BF16 vectorised: the four simdgroups share their rows | ragged BF16 | 5.348e-8 | 8.557e-1 |
| multi BF16 vectorised: the last row of a partial threadgroup never written | ragged BF16 | 5.348e-8 | 1.810e-1 |
| multi BF16 vectorised: entries read at a stride one `ushort4` short | ragged BF16 | 5.348e-8 | 1.261e0 |
| conv: the newest raw input never stored | `conv_static` | 2.298e-8 | 8.397e-1 |
| conv: the shift reads the output history | `conv_pingpong` | 3.678e-8 | 1.105e0 |
| conv: static taps read the output history | `conv_pingpong` | 3.678e-8 | 3.154e-1 |
| conv: dynamic taps read the output history | `conv_pingpong` | 3.678e-8 | 3.041e-1 |

The last three are invisible in place (`hist_out` is `hist`), hence the
ping-pong case: six dynamic conv tokens alternating between two history
buffers, the second starting as values a stale read would show.

The old (8b4f34f) and new release `bench` binaries, plus a third
(`nofuse`: this change with BF16 projections kept on one matvec per job,
Step 8's alternative), ran back to back under heavy load: load average 18 at
the start, 28 and 37 during the profiles, 20 after the decode runs and 12 at
the end, with unrelated `rustc` processes (up to 440% CPU) and a release
test binary of another project (up to 295%) running, and the idle Unsloth
Studio `llama-server` (pid 50933) still holding the Unsloth file. Relative
figures under load, not speed claims. Logs: `/tmp/spec-d/ab-T6-fusion`
(`prof-*` pass 1, old first; `prof2-*` pass 2, new first).

**Dispatches per step** (decode section of the kernel profile, all scopes'
call counts over 64 steps): 2315 old, 1580 new on both files (1836 with
BF16 unfused). The 735 removed are the 192 spare copies, the 96 K/V cache
copies, the 48 `inpSA` copies, 256 matvecs (each layer's six or eight
projections now one dispatch: 352 to 96 `d attn proj` calls with `wo`) and
143 copies of the attention inputs (the mixed rows, and the shared-norm
row).

**Kernel share** (64 decode steps after a 256-token prompt; ms per step,
pass 1 / pass 2):

| | M old | M new | U old | U new | U nofuse |
|---|---|---|---|---|---|
| sum of decode dispatches | 27.64 / 25.33 | 24.33 / 22.21 | 33.05 / 28.58 | 29.45 / 26.84 | 29.40 / 27.24 |
| `d attn proj` (with `wo`) | 4.93 / 4.50 | 3.58 / 3.28 | 9.77 / 8.10 | 7.21 / 6.17 | 8.92 / 8.41 |
| `d attn in mix` | 1.41 / 1.30 | 0.97 / 0.89 | 1.42 / 1.27 | 1.03 / 0.95 | 0.93 / 0.85 |
| `d spare copy` + `d kv write` | 1.05 / 1.05 | 0 | 1.08 / 0.91 | 0 | 0 |

The fused projection dispatch (`ik_mv_multi_q8_0` 53.4 / 49.0 us per call
on mainline, `ik_mv_multi_bf16_v` 109.9 / 94.1 us on Unsloth, one per layer)
replaces six to eight calls of 12.8 to 27.8 us. Against the old binary
next to it the dispatch sum falls 3.3 / 3.1 ms per step on mainline and 3.6
/ 1.7 ms on Unsloth, against the profile's 3 to 4 ms estimate (Unsloth's
second pass falls short of it); the drift between passes (old Unsloth 33.05
then 28.58) is as large as the change, so only the sign is firm. **Fused or not, BF16:** the fused
Unsloth projections (with `wo`) take 7.21 / 6.17 ms per step against 8.92 /
8.41 unfused in both passes, so the graph (`mv_jobs` then, `mv` since T6-fix) keeps BF16 fused; the outputs are
the same bits either way.

**Decode** (`INKLING_BENCH_WINDOW=64 bench <file> 25 256`, three rounds
interleaved, median):

| | M old | M new | U old | U new | U nofuse |
|---|---|---|---|---|---|
| decode tok/s (256 steps) | 24.35 | 33.03 | 24.77 | 23.75 | 24.56 |
| ms per step at pos 89 | 33.91 | 23.73 | 38.12 | 43.85 | 39.91 |
| ms per step at pos 281 | 39.11 | 31.55 | 42.71 | 44.38 | 39.58 |
| runs (tok/s) | 24.28, 29.21, 24.35 | 33.03, 33.57, 29.23 | 27.21, 24.77, 19.67 | 25.03, 23.73, 23.75 | 24.56, 24.42, 24.93 |

At load averages of 20 to 37 the wall clock does not resolve a 3 ms per
step change: mainline's new runs beat the old run next to them in all three
rounds, Unsloth's in one of three (the Unsloth runs came after the mainline
ones in each round, under the heaviest load). Warm prefill (one run each;
the prefill does not run the decode graph): 25 tokens best repeat M 0.510 /
0.438 s, U 0.384 / 0.399 s; 256 tokens best repeat M 57.0 / 53.4 tok/s, U
68.3 / 68.1 tok/s, old / new. Rerun on an idle machine before any claim.

#### T7-router-head: wide router matvec, BF16 head, A/B

`matvec_wide` (`ik_mv_wide_{f32,bf16}`, one 256-thread threadgroup per
`(row, token)`, 8 simdgroup partials added in order) runs the router (128 rows
of 2304 F32 on both files) and `prefill::KMat` (was `Q8Mat`) now also holds the
BF16 output head (`PMat::from_bytes_kernel`), so the Unsloth prefill head runs
through `ik_mv_bf16_v` instead of candle's chunked widening matmul. Deviations
from the plan text: the plan's kernel did not compile (a `uint2` threadgroup
position next to a `uint` thread position; the thread position is a `uint2`,
`.x` used); the tiny `Q8_0` model's router is `Q8_0`, not F32 as the plan
said, so `DecodeGraph::mv_wide` sends a type without a wide kernel through the
plain `mv`, and `router_fits` refuses at build any router that is neither
F32/BF16/`Q8_0` nor `experts x hidden`; the prefill profile scopes are now
`p kmat lm head` / `p kmat dense`; `kernels::matvec_wide_kernel` names the kernel
for the graph's record (crate-visible since the T20 narrowing).

**Tolerances.** `TOL_MV_WIDE` 1.3e-7: measured 6.562e-8 (128 x 2304 BF16, one
token; 5.354e-8 on the router's F32 shape), five identical runs, M5 Max,
2026-11-27, gate ~2x, against the f64 scalar matvec. `TOL_KMAT_BF16` 1.0e-7:
measured 4.898e-8 (300 x 2304, three tokens; 4.851e-8 for one), five identical
runs, ~2x. A token's bits do not depend on the token count (tests
`the_wide_matvec_gives_a_token_the_same_bits_whatever_the_token_count`, and the
same check in the KMat test).

**Mutations** (each `from` occurs once in `kernels.metal`, enforced by
`Gpu::patched`; the unpatched figure is the same for all on one case):

| mutation | case | unpatched | mutated |
|---|---|---|---|
| wide: simdgroup 7's partial dropped | F32 128 x 2304 | 5.354e-8 | 1.256e-1 |
| wide: every row reads row 0's weights | F32 128 x 2304 | 5.354e-8 | 2.017e0 |
| wide: every token reads token 0's input | F32 128 x 2304 | 5.354e-8 | 2.575e-1 |
| wide: every token writes token 0's output | F32 128 x 2304 | 5.354e-8 | 7.428e-1 |
| wide: the last column of a row is skipped | BF16 40 x 2500 | 5.610e-8 | 8.182e-4 |
| wide: the BF16 entry widens a neighbour's column | BF16 40 x 2500 | 5.610e-8 | 1.707e0 |
| wide: the F32 entry reads a neighbour's column | F32 128 x 2304 | 5.354e-8 | 1.679e0 |

The `tg.x >= p.n` guard cannot be mutated: the grid is exactly rows x tokens,
so no input reaches it.

**Digests.** The three tiny-model logits digests (f32 5f5e9e6a04634517, q8_0
64afce22a4a0d325, prefill-then-decode 2c862b93ea2b90cf) are unchanged: the tiny
models' hidden widths (8 and 32) fit one simdgroup, where the wide kernel's
summation order equals `ik_mv_f32`'s, so the unit tests cannot see the
reordering; the 2304-column kernel tests and the real-file gates do.
`check_fused_step` asserts the f32 model's router sites record
`ik_mv_wide_f32` and the `Q8_0` model's `ik_mv_q8_0`; the real-file guard
(`check_matvec_kernels`) asserts every router dispatch is `ik_mv_wide_*`.

**Gates** (`spec_d_gates.sh T7-router-head all`): all ten passed, inside the
unchanged thresholds (mainline decode logits 3.5e-6, state 6.7e-6). Mainline's
decode-vs-scalar figure rose from 1.525e-6 / 3.156e-6 to 2.148e-6 / 3.703e-6
(the router's logits are reordered; its truncate(70) replay 5.203e-7), Unsloth's
fell slightly (1.361e-6 / 2.129e-6 to 1.313e-6 / 2.053e-6), greedy 0 differing
from llama.cpp, no Unsloth argmax flip, the prefill gates unchanged to the
printed digit (2.980e-2; 5.636e-7 and 2.994e-6, no router picks differing;
9.514e-7 and 2.404e-6), the Unsloth truncation figures 4.514e-7 / 5.323e-7
against 7.225e-7 / 7.560e-7 before (its prefill head is now our kernel).
The guard printed 145 one-token matvec dispatches per step on both files
(97 BF16 on Unsloth, routers excluded from that count now). Logs:
`/tmp/spec-d/gates-T7-router-head`.

**Speed (NOT QUIET: load average 5.7 to 7.5 throughout, a `rustc` at ~320% CPU
at the start; old = 9045ce0, new = this change, same machine, back to back,
relative figures, no absolute claims).** Kernel profile, `d router` per step
(48 dispatches), two passes (old first, then new first):

| | M old | M new | U old | U new |
|---|---|---|---|---|
| `d router` matvec, us per dispatch | 22.3 / 23.2 | 6.7 / 6.6 | 24.8 / 23.6 | 6.1 / 6.0 |
| `d router` matvec, ms per step | 1.07 / 1.12 | 0.32 / 0.32 | 1.19 / 1.13 | 0.30 / 0.29 |

The router matvec falls about 0.8 ms per step on both files (the sum of decode
dispatches, 21 to 25 ms, drifts more between passes than that). Decode, median
of three interleaved rounds (ms/step at pos 89 / pos 281, tok/s): M old 23.29 /
28.63, 36.2; new 21.82 / 28.77, 36.5. U old 25.09 / 32.51, 32.4; new 25.53 /
30.18, 33.6. Differences of 1 to 7% sit inside the run-to-run swing, so only
the kernel figure above is firm.

Prefill 25 tokens, warm, four interleaved rounds of four repeats (repeat times
in seconds, median of the twelve kept): M old 0.475, new 0.460 (the mainline
prefill code path is unchanged: its head and dense weights are `Q8_0`, the
same kernel); U old 0.426, new 0.426. **The plan's expected 15 ms fall of the
Unsloth prefill is not resolved here**: pairs of rounds go both ways (U new
lower in rounds 1 and 3 of the middle repeat, higher in rounds 2 and 4) and the
noise is tens of ms. What is measured is the head's kernel itself:
`p kmat lm head ik_mv_bf16_v` 1.93 / 1.78 ms per call (201024 rows); the
removed widening path's cost was not profiled. In the first (single-run)
pass the mainline prefill 25 read 0.49 old and 0.53 to 0.65 new on identical
code, which shows the noise. Prefill 256 (one run each, not a claim): M 59.2 /
60.3 tok/s new repeats against 61.2 / 56.6 old; U 74.7 / 74.9 new against
71.6 / 71.4 old. Logs: `/tmp/spec-d/ab-T7-router-head` (`pf-*` the extra
prefill rounds).

#### T7-fix: decode router picks, the head lap

**Decode router picks.** The decode graph now keeps one row of router logits
and expert ids per slot (`rlog` is `slots x experts`, `ids` is
`slots x experts_used`, each slot binding its own row for the router matvec,
`route` and the MoE): no dispatch is added and the arithmetic is unchanged.
`DecodeGraph::last_routes` reads them back after a step. The new gates
`session_oracle.rs::{mainline,unsloth}_metal_decode_routes_match_the_scalar_reference`
run the generate prompt through the Metal prefill, then 63 greedy decode-graph
steps, and compare every `(slot, step)`'s picks with the scalar pass's over
the same tokens (3024 cells per file). No pick differs on either file. The
smallest gap between the 8th and 9th biased scores was 1.580e-6 on mainline
(slot 25, step 16) and 4.277e-6 on Unsloth (slot 38, step 23).

**The head lap** (`c lm head`, `INKLING_PROF=sections`, Unsloth prefill of 25
tokens, `INKLING_BENCH_PREFILL_REPEAT=8`, four rounds with old and new
alternating first, 32 warm calls each, the cold first call dropped). Old is
9045ce0's release `bench` (candle's widening matmul), new is this tree's.
**NOT QUIET: load average 15 to 35 throughout.**

| | min | median | max |
|---|---|---|---|
| old (widening), ms | 23.3 | 29.4 | 69.0 |
| new (`KMat` BF16 kernel), ms | 2.06 | 2.77 | 38.6 |

10 of the 32 new calls read 21 to 39 ms (load spikes). The rest sit at 2.1 to
3.2 ms. The plan's profile had put the widening at 15 ms; under this load the
old lap never read below 23 ms. The end-to-end warm prefill 25 medians (old
0.927 s, new 1.062 s) do not show the fall. Sections mode synchronizes the
device before the lap, so the lap cannot show what `KMat::metal_fwd` costs in
a normal run: its `wait_until_completed` drains candle's pending work and our
queue then runs synchronously, where candle's matmul was only enqueued. That
lost overlap may absorb part of the expected gain. Logs and script:
`/tmp/spec-d/head-T7-fix`.

**Gates** (`spec_d_gates.sh T7-fix all`): all twelve passed, every figure
equal to T7-router-head's to the printed digit (decode tok/s aside, as it
moves with load). Logs: `/tmp/spec-d/gates-T7-fix`.

#### Optional f16 K/V cache

`INKLING_KV_F16=1` makes every `MetalBackend::new` (and
`InklingModel::session`) keep K and V in f16. The variable is read once per
process, when the first backend is built (`KvType::from_env`); there is no
Rust switch apart from `MetalBackend::new_with_kv`. The default stays f32,
and with the variable unset every figure is unchanged (`T8-f16-off`
above). Only K and V round. The conv history, its snapshots and checkpoints,
and every other state stay f32, so truncation replays as before. `kv_bytes`
and the device-fit check count 2 bytes per value under f16 (196,608 bytes
per position on the real model, half of f32), and a K clip past 65504 is
refused at build. The decode graph runs the conv, clip and V norm on f32 rows
in a scratch buffer, then rounds each row into the cache (`ik_to_f16`, round
to nearest even, bit-equal to the host's `half` and to candle's cast, which
the prefill uses). Attention reads halves through `ik_attn_part_h`, the
f32 kernel's arithmetic on widened values. The order clip in f32, then
round to f16 is not pinned by any graph test: the f16 graph tests compare
against the f32 scalar within `TOL_DECODE_F16`, which a round-then-clip
order would also meet, so only the code and the kernel gates fix it.

**Kernel gates** (unchanged f32 gates; `kernels::tests`): the f16 attention
against the scalar over the same rounded keys reads 4.237e-7 (12 queries at
290, several splits, 2-aligned offsets) and at most 4.721e-7 over the seven
shape cases, inside `TOL_ATTN_SPLIT` 1.1e-6. The 10001-key case reads
1.921e-7 against the f64 reference over rounded keys, inside
`TOL_ATTN_SPLIT_F64` 3.2e-7. A query's bits do not depend on the block
(asserted for f16). The rounding itself, f16 attention against the f32 keys,
reads 3.428e-5, gate `TOL_ATTN_F16` 7.0e-5. `ik_to_f16` is exact. New
mutations: `to_f16` halving (5.000e-1) and reading a neighbour (1.685e0),
f16 V read from the K cache (4.994e0). Each fails its gate by far more
than 10x.

**Tiny model** (`metalbackend::tests`, five runs, identical): f16 graph
against the f32 scalar, logits 6.974e-3, K/V and conv 2.789e-3, prefill then
decode 4.428e-3, every greedy token equal; gate `TOL_DECODE_F16` 1.4e-2.
Truncation, f16 against f16: 3.508e-5, gate `TOL_TRUNCATE_F16` 7.0e-5. The
K/V row mutation reads 1.611e0 on an f16 cache, so the looser gate still
sees the write site.

**Real files, the exact gates.** Tokens hold on this prompt. Mainline gives
64/64 greedy tokens equal to llama.cpp's, unsloth has no argmax flip against
its scalar, and every truncation keeps its argmax. **The two decode
router-pick gates fail under f16:** 608 of 3024 `(slot, step)` picks differ
from the f32 scalar's on mainline (first at step 6, 8th-9th gaps up to
about 1.3e-2), and 44 of 3024 on unsloth (first at step 23). A per-slot
diagnostic run (not committed) shows the mechanism. The slots before the
first flip carry K/V errors equal to the f16 rounding alone (about 2.1e-4,
against about 1e-6 for the f32 cache). A slot past a flipped pick drifts by
up to about 1e0 at single positions (mainline position 34, unsloth 77): a
different expert, not an accumulating rounding. The pick gates have no f16
twin and were not loosened. The f16 cache therefore fails its gate set, and
the default stays f32.

**Real files, the f16 numeric figures: recorded, not gated.** By the user's
decision, the f16 cache has no model-level numeric tolerances. On an f16
cache the real-file tests gate only tokens and argmax, and print every other
figure labelled `f16 cache, not gated` (the kernel and tiny-model f16 gates
above stay). The figures are flip-dominated, identical over the runs, and
hold for this one prompt (another may flip more picks):
- mainline logits 6.382e-2 and state 1.507e-1 against the scalar;
- unsloth 2.055e-2 and 2.059e-1;
- the decode test's truncate(70) 3.825e-5;
- session truncations: mainline 3.355e-5 / 0 / 8.358e-6, 0; unsloth
  6.056e-3 / 0 / 1.018e-5, 0. Unsloth's truncate(37) is probably a pick flip
  in the replay; that was not verified.

Mainline's llama.cpp top-32 figure reads 7.866e-2 under f16 against 9.822e-2
on the f32 cache. That is an observation, not explained here.

**Speed** (NOT QUIET: load average 11 at the start, rising to 283; one
release `bench`, variable off then on per file, three interleaved rounds,
`/tmp/spec-d/ab-T8-f16`). No difference is resolved. Median decode tok/s
over 256 steps, off / on: M 25.60 / 24.67, U 21.15 / 22.17. Over 1023 steps:
M 26.67 / 26.67, U 23.07 / 22.02. Window at pos 985: M 41.77 / 37.25 ms, U
44.03 / 46.54 ms. The attention, the only reader of the cache, cost about
2.25 ms per step near position 300 (T3), so halving its bytes cannot save
more than about a millisecond there. That is below this run's noise.

### Notes for verify (D2)

- The wide router kernel (`matvec_wide`) and the plain matvec are not
  bit-identical: they sum in different orders. Verify's multi-token router
  must therefore go through `matvec_wide` too, or decode and verify would
  disagree.

### Spec D: prefill decision

Whether the block graph (`MetalBackend::graph_prefill`, blocks of `max_block`
tokens through `DecodeGraph::step_block`) can replace the candle prefill.
Measurements, not gates; three decision runs in `tests/prefill_decision.rs`,
each alone, release, with the header's command and `--exact <name>`:
`prefill_paths_speed`, `graph_prefill_against_the_scalar_mainline`,
`graph_prefill_against_the_scalar_unsloth`. The backend is
`MetalBackend::new_with_block(file, cfg, 512, 256)` (cap 512, 256-token blocks).

Speed (NOT QUIET: load 2.0 to 2.6, browser renderers and WindowServer
running; three runs, each the median of three timed runs after a warm-up;
ratio is graph / candle, lower is better for the graph). Run 1 / run 2 / run 3.

| tokens | candle M (s) | graph M (s) | ratio M | candle U (s) | graph U (s) | ratio U |
|---|---|---|---|---|---|---|
| 25 | 0.377 / 0.375 / 1.734 | 0.152 / 0.196 / 0.788 | 0.40 / 0.52 / 0.45 | 0.294 / 0.419 / 0.509 | 0.185 / 0.270 / 0.520 | 0.63 / 0.64 / 1.02 |
| 64 | 0.689 / 0.752 / 2.248 | 0.430 / 0.564 / 1.456 | 0.62 / 0.75 / 0.65 | 0.519 / 0.876 / 1.081 | 0.534 / 0.890 / 1.104 | 1.03 / 1.02 / 1.02 |
| 128 | 1.245 / 1.499 / 3.547 | 0.983 / 1.297 / 2.674 | 0.79 / 0.87 / 0.75 | 0.985 / 1.846 / 2.363 | 1.072 / 2.394 / 2.435 | 1.09 / 1.30 / 1.03 |
| 256 | 2.651 / 3.150 / 8.050 | 2.101 / 2.877 / 4.947 | 0.79 / 0.91 / 0.61 | 2.087 / 25.182 / 3.807 | 2.302 / 14.295 / 3.703 | 1.10 / 0.57 / 0.97 |

(M mainline Q8_0, U Unsloth UD-Q8_K_XL. Absolute times vary 2-4x between runs
under load; run 3 was the slowest. Unsloth 256 in run 2 hit a stall, 25 s,
so its ratio is not meaningful.)

Agreement with the scalar pass (16-token oracle prompt, f32 scalar reference):

| file | graph logits | argmax graph / scalar | worst slot K/V | candle logits |
|---|---|---|---|---|
| mainline | 6.963e-7 | 149879 / 149879 | 9.336e-7 | 5.636e-7 |
| unsloth | 5.785e-7 | 149879 / 149879 | 1.034e-6 | 5.097e-7 |

Decision: branch B, because condition 1 failed on both files in every run.
The graph prefill of 64 tokens takes 0.62, 0.75 and 0.65 of the candle time
on mainline (worst 0.75) and 1.03, 1.02 and 1.02 on Unsloth (worst 1.03; the
graph is no faster at all), against the required at most 0.50. Condition 2
held (mainline logits 6.963e-7 <= 1.3e-6 and K/V 9.336e-7 <= 5.0e-6; unsloth
logits 5.785e-7 <= 2.8e-6; argmax equal on both). Condition 3 held (the
256-token block ran at cap 512 on both files without an allocation or device
limit error; its split-attention partial scratch is `attn_part_floats(256, 24,
128)` floats, about 204 MB, computed, not measured). The decision does not flip between runs: no
run reaches 0.5 at 64 tokens on either file.

The two paths stay separate because the graph prefill is not fast enough to
replace the candle prefill (condition 1: at most 0.75 of the candle time on
mainline and no gain on Unsloth at 64 tokens), and it takes no conv
checkpoints inside a block, so a `Session` could not use it without losing
truncation.

The raw logs of this decision's runs (load, scalar references, three speed
runs) are in `/tmp/spec-d/t14logs/` on the machine that ran them, not in the
repository. NOT QUIET: the machine was busy during all of them.

Consequences of branch B: Task 15 changes only how a `Session` feeds chunks
(the `Backend::prefill_chunk` and `forward_checkpointed` defaults, so every
backend's calls stay as they were); Task 16B puts the candle prefill on its
own command stream with persistent scratch and shared experts; Task 17B
gives it 256-token chunks with conv checkpoints inside them, and the paths
stay separate; Tasks 16A and 17A (the graph prefill, deleting the candle
one) are not run.

#### T16B: the candle prefill on candle's command stream

Our kernels in the candle prefill (the `KMat` dense and head products, the
router top-k and the routed experts) are now encoded on candle's own command
buffer through `kernels::Enc::candle` (an `Enc` holding candle's
`ComputeCommandEncoder`) instead of on a queue of ours after a wait. Metal's
hazard tracking (every buffer involved, candle's and ours, is tracked)
orders them after the candle work that wrote their inputs and before the
candle work that reads their outputs, so the prefill no longer waits inside a
chunk: gone are `KMat::metal_fwd`'s `wait_until_completed` before every dense
product and `moe_on_device`'s `synchronize` before every layer's experts.
Only a traced prefill (`forward_traced`) still waits, to read the router's
picks back. The chunk's last logits read (`to_vec1`) drains candle's stream,
so the decode graph's own queue still sees a finished prefill. The routed
experts' scratch (`ids`, route weights, `h`, `ys` and the grouped scratch) is
allocated once per `PrefillModel` for `PREFILL_CHUNK` x `experts_used` slots
(`MoeScratch`) and reused by every layer and call; every kernel writing it
assigns rather than accumulates, as the decode graph's persistent scratch
already relies on. The per-call `GroupScratch::for_slots` view (its speed share was not
measured separately from the rest of T16B) sizes the
grouped dispatch for the chunk's own slots (a 25-token chunk dispatches 141
tiles over 128 experts, not the 256 of a full chunk; the tiles past
`n_tiles` return either way, so no result changes). `MetalBackend` builds the
prefill with `PrefillModel::with_experts` over `DevModel::experts()`, the
decode graph's own expert bindings, so the experts are bound once (and copied
once, when the file does not fit one Metal buffer). A chunk longer than
`PREFILL_CHUNK` is refused by the MoE (`forward_chunked` callers pass at most
3 today). The profile scopes `p kmat lm head`, `p kmat dense`, `p moe *`,
`p syncs` and `p alloc` no longer exist (nothing runs on a queue of ours in
the prefill). `INKLING_PROF=kernels` therefore no longer times any prefill
dispatch (they are encoded on candle's command buffer, not on a queue it
can time); its figures cover the decode graph only.

No kernel source changed, so no `KERNEL_MUTATIONS` entry was added. The lib
digests are unchanged (f32 5f5e9e6a04634517, q8_0 64afce22a4a0d325,
prefill-then-decode 2c862b93ea2b90cf), and the new
`the_kept_moe_scratch_and_shared_experts_change_no_bit` shows, on the grouped
`Q8_0`-experts and the per-slot F32 tiny models, that a 3-token prefill after a
7-token one on the same model, and one over the decode graph's experts, equal
a fresh model's bit for bit.

`spec_d_gates.sh T16B all`: all fourteen gates passed (decode, prefill and
verify sets), and every figure line of the per-test logs equals `T15`'s
(timings aside): mainline greedy 0 differing from llama.cpp, top-32 9.822e-2;
unsloth greedy 64/64, no argmax flips, 1.313e-6; unsloth vs mainline
3.181e-2; truncation M 2.259e-7 / 0 / 3.455e-7, U 4.514e-7 / 0 / 5.323e-7;
prefill vs result_output 2.980e-2, vs scalar logits 5.636e-7 (worst token K/V
2.994e-6, router picks differing none), F32 dense 9.514e-7; verify M
bit-identical, U 5.401e-7. The ordering changed, the arithmetic did not, so
the figures should not move, and none did. Logs: `/tmp/spec-d/gates-T16B`.

Speed, A/B against 3240352 (NOT QUIET: load 3.5, other sessions running; one
release `bench` binary per side, `/tmp/spec-d/ab-T16B`): warm prefill of 25
tokens, three interleaved rounds of four repeats each, seconds per repeat:

| file | old (3240352) | new (T16B) |
|---|---|---|
| mainline | 0.365 to 0.389 (median 0.371) | 0.219 to 0.224 (median 0.2205) |
| unsloth | 0.291 to 0.398 (median 0.3325) | 0.254 to 0.259 (median 0.2555) |

Prefill of 256 tokens (one run of two repeats each, not a claim): mainline
2.931 / 3.041 s old against 2.499 / 2.548 s new; unsloth 2.439 / 2.556 s old
against 2.270 / 2.303 s new. The decode path did not change (`spec_d_bench.sh`
not run for this task).

#### T17B: 256-token candle prefill chunks with conv checkpoints inside them

`MetalBackend::prefill_chunk` is now `PREFILL_CHUNK` (256), so a `Session`
feeds the candle prefill up to 256 tokens per call (a call still ends on the
next multiple of 256 counted from the last multiple of 64, so the chunk after
the first starts on a checkpoint). The conv checkpoints that used to need a
call boundary at every multiple of 64 are now captured inside the call:
`conv` returns its concatenated input `x` (`past` history rows, then one row
per token), and the history before position `pos0 + j` is `x.narrow(0, j,
past)`; `PrefillModel::forward_checkpointed` collects those for every
multiple of 64 the chunk crosses and returns them as `ConvSnapshot`s. A
one-token call goes through the decode graph and snapshots after itself when
it ends on a multiple of 64. A failed call returns no snapshots, and
`Session` restores its checkpoint as before. No kernel was added or changed,
so there is no `KERNEL_MUTATIONS` entry.

Numerics (tiny model, CPU and Metal): checkpoints taken inside a chunk equal
those of a 64-token chunking bit for bit when both runs are the same single
chunk of at most 64 tokens (asserted), and within `TOL_CHECKPOINT` (5e-6, measured worst 2e-6 to 3e-6) where they cut
differently; against the scalar model they agree within `TOL_CKPT_SCALAR`
(4e-5, measured worst 1.948e-5, f32 accumulation order). The 64-token
chunking is not ground truth: with one token pattern tried first, the 64-chunk
run flipped a router near-tie at one token that the single chunk and the
scalar agreed on (conv stream 2 of slot 7 differed 1.5e-2 from the scalar),
so mid-sequence runs are held to the scalar only and the test pattern avoids
that tie.

`forward_chunked` with a chunk over `PREFILL_CHUNK` on Metal is now refused
up front (`check_chunk`), before any layer writes K/V or conv; the earlier
behaviour was an error at the first MoE layer after earlier layers had
written. `an_oversized_metal_chunk_is_refused_before_any_work` checks pos,
the conv snapshot and K are untouched. A chunk larger than the token count is
fine.

Gates: `spec_d_gates.sh T17B all`, 14 of 14 ok (`/tmp/spec-d/gates-T17B`),
the decode, greedy, unsloth, router-pick, prefill and verify figure lines equal
T16B's, except the truncation figures, which moved: mainline truncation worst
3.455e-7 to 4.367e-7 (truncate(37) 2.259e-7 to 3.071e-7, truncate(64) 0 to
2.542e-7, truncate(70) 3.455e-7 to 4.367e-7); Unsloth worst 5.323e-7 to
5.350e-7 (truncate(37) 4.514e-7 to 5.342e-7, truncate(64) 0 to 4.750e-7);
`truncate(65) then decode vs uninterrupted decode` 0.000e0 to 6.384e-7
(mainline) and 6.090e-7 (Unsloth), worst position 64 to 67; and `truncate(70)
then 9 graph steps` 5.203e-7 to 5.644e-7. The cause is the new chunking: the
session's first prefill of 75 tokens is now one chunk, so K/V rows 0..64 and
the checkpoint at 64 come from a 75-token chunk, while the uninterrupted
references cut elsewhere (the decode check's reference prefills 64 tokens as
one chunk). A bit-exact property of those sub-checks (reference and restored
state from the same 64-token chunk) was lost; they now agree only within the unchanged `TOL_TRUNCATE_*` gates,
with argmax equal on every check. Greedy and the Unsloth no-flip gates did not
move.

Lib digests unchanged: f32 5f5e9e6a04634517, q8_0 64afce22a4a0d325,
prefill-then-decode 2c862b93ea2b90cf.

Speed (NOT QUIET: load 3.1 to 3.9, other sessions running; one run, not a
claim): the bench's warm prefill of 256 tokens takes 2.023 / 2.137 s on
mainline (T16B 2.499 / 2.548 s) and 1.751 / 1.779 s on Unsloth (T16B 2.270 /
2.303 s); 25 tokens 0.220 s mainline, 0.257 s Unsloth, one chunk either way,
so unchanged from T16B (0.2205, 0.2555). The candle path still costs about
8 ms per token at 256 tokens on mainline (2.1 s / 256) and about 7 ms on
Unsloth, which is why the graph prefill (branch A) was measured and not
adopted: it was no faster than 0.75 of the candle time at 64 tokens.

#### Why the candle prefill stays

Task 14's condition 1 failed on both files in every run: the block graph's
64-token prefill took 0.62, 0.75 and 0.65 of the candle time on mainline and
1.03, 1.02 and 1.02 on Unsloth, against the required at most 0.50, and the
graph takes no conv checkpoints inside a block. With 256-token chunks and
in-chunk checkpoints the candle path gained what the graph would have given
a long prompt (fewer, larger calls) without losing truncation.

### Spec D summary

What Spec D did, in the order of the step table: a parallel router (T2), split
attention (T3), two-dispatch controllers with mainline's F32 controllers
stored as BF16 (T4), a vectorised BF16 matvec (T5), conv ping-pong and fused
projections (T6), a wide few-row router matvec and a BF16 head (T7), an
optional f16 K/V cache (T8), token-tiled products, row kernels and the block
graph behind `Session::verify` (T9-T13), and a prefill decision (T14) that
kept the candle prefill and made it cheaper (T15-T17B: 256-token chunks, one
command stream, kept scratch and shared experts). T18 removed the Spec B
attention kernel (`ik_attn_decode` with `attn_decode`, `AttnArgs`, `IkAttn`,
its tests and its nine `attn:` mutations); `ik_route_serial` (the parallel
router's bit-exact oracle) and `ik_mv_bf16` (unaligned BF16 rows) stay.

**Every figure below is NOT QUIET** (shared machine: the baseline at load
13-30, later rows at load 2.3-3.9 and higher). The two columns were measured
at different loads and at different commits, so the table is not an A/B and
its quotients are not speedups; only the A/B sections above (old and new
binaries interleaved in one session) carry relative claims. The T18 run was
not quiet either (load 4.4 at the start, 7.7 to 10.8 at the end).

| metric | baseline (NOT QUIET, load 13-30) | latest figure (NOT QUIET, source row) | target |
|---|---|---|---|
| mainline decode tok/s | 18.1 (retry 20.6) | 52.35 (T13-verify, load 2.3; T10 53.37, T11 53.15) | 70-80 |
| unsloth decode tok/s | 16.5 (retry 18.3) | 48.07 (T13-verify) | none set |
| ms per step at pos 89, M / U | 57.1 / 62.7 (retry 41.6 / 55.3) | 19.00 / 20.72 (T13-verify) | none set |
| ms per step at pos 281, M / U | 53.1 / 62.6 (retry 51.8 / 55.5) | 19.15 / 20.86 (T13-verify) | none set |
| ms per step at pos about 537 | not measured | not measured (`INKLING_BENCH_WINDOW` windows were run at 985 only, in the f16 row) | none set |
| warm 25-token prefill (s), M / U | 0.82 / 0.63 (retry 1.17 / 0.58) | 0.220 / 0.257 (T17B; T16B 0.2205 / 0.2555) | 0.12 |
| 256-token prefill tok/s, M / U | 42.8 / 58.8 (retry 35.4 / 51.3) | 123 / 145 (T17B, one run of two repeats: 2.023 / 2.137 s and 1.751 / 1.779 s) | none set |
| verify k = 2 / 4 / 8 over one decode step, M | n/a | 1.50 / 2.23 / 3.40 (T13) | none set |
| verify k = 2 / 4 / 8 over one decode step, U | n/a | 1.52 / 2.11 / 3.86 (T13) | none set |

Neither target was met on the figures in hand: decode sits at about 52 tok/s
against 70-80, and the warm 25-token prefill at about 0.22 s against 0.12 s.
Whether a quiet machine moves either is open; the T10 to T13 rows differ
by 2% over three tasks at load 2.3-2.9 with no decode change in between, which
bounds the noise at that load, not at a quiet one.

**Per-kernel shares.** The baseline table is above ("Baseline kernel shares").
`spec_d_prof.sh T18-final` was not run (not quiet, and the profile serialises
encoders), so no after-table exists; the A/B sections give the per-kernel
figures of the steps that were profiled (T2: `ik_route` 143.32 to 9.69 us per
call on mainline, 108.32 to 10.87 us on unsloth; T7: the head lap 29.4 to 2.8
ms).

**Tolerances Spec D introduced or re-measured** (measured figure, gate; all on
one M5 Max, release, 2026-11-27, kernel gates about 2x the measured value):

| constant | measured | gate |
|---|---|---|
| `TOL_ATTN_SPLIT` | 5.384e-7 (full, extent 8, queries 5..=12) | 1.1e-6 |
| `TOL_ATTN_SPLIT_F64` (10001 keys against the f64 reference) | 1.562e-7 | 3.2e-7 |
| `TOL_ATTN_SPLIT_HUGE` (logits in the thousands) | 1.361e-6 | 2.7e-6 |
| `TOL_ATTN_F16` (f16 cache against the unrounded scalar) | 3.428e-5 | 7.0e-5 |
| `TOL_CTRL` | 1.813e-6 (`ctrl_main`; seed dependent, see below) | 3.6e-6 |
| `TOL_MV_BF16_V` | 4.963e-8 | 1.0e-7 |
| `TOL_MV_WIDE` | 6.562e-8 | 1.3e-7 |
| `TOL_KMAT_BF16` (branch B, prefill lm head) | 4.898e-8 | 1.0e-7 |
| `TOL_DECODE_F16` (f16 cache, tiny model, against the f32 scalar) | logits 6.974e-3 | 1.4e-2 |
| `TOL_TRUNCATE_F16` | 3.508e-5 | 7.0e-5 |
| `TOL_VERIFY_MAINLINE` / `TOL_VERIFY_UNSLOTH` (real files, new gates) | 0 (bit-identical) / 5.401e-7 | 0.0 / 1.1e-6 |
| `TOL_VERIFY_TRUNCATE_MAINLINE` / `_UNSLOTH` (real files, new gates) | 9.697e-7 / 9.500e-7 | 2.0e-6 / 1.9e-6 |
| `TOL_VERIFY_TRUNCATE_ABOVE_CKPT` (tiny model) | 2.121e-6 | 4.5e-6 |
| `TOL_CHECKPOINT` (tiny model, T17B) | 2e-6 to 3e-6 | 5e-6 |
| `TOL_CKPT_SCALAR` (tiny model, T17B) | 1.948e-5 | 4e-5 |

The three real-file constants `TOL_VERIFY_UNSLOTH` (1.1e-6),
`TOL_VERIFY_TRUNCATE_MAINLINE` (2.0e-6) and `TOL_VERIFY_TRUNCATE_UNSLOTH`
(1.9e-6) are new gates for a new comparison (a verified block, and a verified
block followed by a replay through the prefill, against sequential graph
steps), accepted as such by the user; each sits at about 2x its measured
value. Every real-file constant that existed before Spec D is unchanged. The
mainline replay figure (9.697e-7) is above the old `TOL_TRUNCATE_MAINLINE`
(8.0e-7, in `session_oracle.rs`) because it compares a different path, so
Spec C's rollback may drift up to about 2.5x that old truncation gate (2.0e-6
over 8.0e-7) and still pass. Open point: the headroom of
`truncate(65) then decode` on mainline is thin, 6.384e-7 against the 8.0e-7
gate (1.25x), after the T17B chunking change.

The per-model f16 gates are token equality and argmax (the numeric model-level
f16 tolerances were dropped by decision in T8 for the real files; the two
tiny-model `_F16` constants above remain). `TOL_CTRL` is seed dependent
(other seeds reach 5e-6 to 7e-6 even with one dtype); whether the host f32
reference is the excess has not been checked against an f64 reference. The
progress ledger lists the `TOL_CKPT_SCALAR` measured worst as 1.1e-5; the code
and the T17B section say 1.948e-5, which this table follows.

**Deviations and open points.**

- The f16 K/V cache is an environment variable (`INKLING_KV_F16=1`, plus
  `MetalBackend::new_with_kv`), not a public API switch, and fails the decode
  router-pick gates by design (its gates are tokens only).
- `Backend` gained `verify`, `verify_is_atomic`, `prefill_chunk` and
  `forward_checkpointed`; it is a public trait and all four are defaulted.
- **Public surface (T20 narrowing).** The user accepted as public:
  `Backend::{verify, verify_is_atomic, prefill_chunk, forward_checkpointed}`,
  `Session::verify` and `VERIFY_MAX`, `MetalBackend::{new_with_kv,
  new_with_block, graph_prefill}` (and with them `prefill::KvType`) and
  `INKLING_KV_F16=1`. There is no `MetalBackend::forward_traced`; the traced
  prefill is `PrefillModel::forward_traced`, which predates Spec D. Everything
  else Spec D added is `pub(crate)`: `metalbackend::kv_bytes_for`,
  `DevState::new_kv`, `PrefillModel::{with_experts, forward_checkpointed}`,
  `DecodeGraph::{max_block, step_block}`, `decode::LOGIT_ROWS_MAX`,
  `devweights::{LayerExperts, experts, tensor_bytes_at}`,
  `quant::bf16_exact`, and every new function, struct and constant of
  `kernels` except `Enc` and `Ew`. Still `pub` beyond the accepted list, each
  `#[doc(hidden)]` where it is not an accepted item, and why: the integration
  tests under `tests/` and `examples/bench.rs` are separate crates and cannot
  see `pub(crate)`: `DevState::kv` (the oracles' `check_kv`),
  `DecodeGraph::{record_matvecs, recorded_matvecs, ctrl_narrowed,
  last_routes}` with `decode::{MvDispatch, SlotRoute}` (the decode, session and
  verify oracles read them), and `prof::{on, report}` (the bench; the rest of
  `prof` is `pub(crate)` and the module is doc-hidden). `kernels::Enc`,
  `kernels::Ew` and `prefill::KMat` stay `pub` and doc-hidden only because
  already-public functions (`kernels::matvec`, `rms_norm`, `ew`, `moe_slots`,
  `Queue::run`, `prefill::PMat::K` and others, all predating or beside Spec D)
  take them in their signatures, and narrowing them would force narrowing the
  whole public kernel API, which is outside this change.
- Rollback after a partial acceptance is a full `truncate`: a checkpoint
  restore plus a replay of up to 64 tokens through prefill (`Session::truncate`
  replays 64 when `p` is a positive multiple of 64, from the checkpoint at
  `p - 64`). Spec C must measure its cost, see the rollback-cost warning below.
- **Rollback-cost warning for Spec C.** A rollback replays up to 64 tokens
  through the candle prefill, about 0.22 s warm for 25 tokens (T17B, NOT
  QUIET), against about 87 ms saved by one fully accepted k=8 block, so a
  single rollback can cancel two accepted blocks. The likely fix is a
  pre-block conv snapshot and re-verifying only the accepted prefix instead of
  a truncate. Also: after any rollback even mainline is only token-identical
  to plain decoding (worst 9.697e-7 in `verify_oracle`'s truncate check), not
  bit-identical, because the replay runs through the prefill kernels.
- The D3 branch taken was B (keep the candle prefill). The block graph's
  64-token prefill took 0.62, 0.75 and 0.65 of the candle time on mainline and
  1.03, 1.02 and 1.02 on unsloth against the required at most 0.50 and it takes
  no conv checkpoints inside a block, so branch A (16A, 17A) was skipped
  ("Spec D: prefill decision", "Why the candle prefill stays").
- Verify reads the dense projections and the head once per tile of 8 but the
  router and controllers once per token; BF16 experts (unsloth layers 20-23)
  and F32 experts read an expert once per slot (no grouped BF16 kernel). On
  unsloth, NVFP4 experts in a block go through `moe_grouped`, so verify is not
  bit-identical there (5.401e-7, equal tokens and equal picks on one 64-token
  prompt); a larger prompt sample is advisable before Spec C relies on it.
- Truncation figures moved at T17B (bit-exact sub-checks of `truncate(64)` and
  `truncate(65)` lost to 256-token chunking) and stay inside the unchanged
  `TOL_TRUNCATE_*` gates.
- Linux and Windows are compile-checked only (no GPU); a Linux target
  `cargo check` and `cargo clippy --all-targets -D warnings` of this crate with
  and without `candle` pass as of T18 (T18 fixed two test-only warnings there:
  an unused `TOL_KMAT_BF16` and `check_chunk`'s unused `self` and `Result`
  off macOS). Single GPU (M5 Max).
- Carried from the task reviews and still open: `mv_checks` does not refuse
  an output overlapping its weights; the real-file router picks of a verify
  block are compared for the last token only; the quiet-machine baseline
  (below).

**The quiet rerun still to do.** On an otherwise idle machine (1-minute load
average below about 1.0, no other model holder, `ps` showing nothing above 10%
CPU), from the repository root:

```sh
export INKLING_MAINLINE_GGUF=<path>/Inkling-2-Mini-Q8_0.gguf
export INKLING_UNSLOTH_GGUF=<path>/Inkling-2-Mini-UD-Q8_K_XL.gguf
crates/inkling-engine/tools/spec_d_bench.sh T18-quiet
crates/inkling-engine/tools/spec_d_prof.sh T18-quiet
```

then add a `T18-quiet` row to the speed log and replace the "latest figure"
column of the summary table with it. Until then no speedup is claimed.

#### T18: gates after the cleanup

`spec_d_gates.sh T18 all`: 14 of 14 ok (`/tmp/spec-d/gates-T18`), every figure
line equal to T17B's: mainline greedy 0 differing from llama.cpp, top-32
9.822e-2; unsloth greedy 64/64, 1.313e-6; unsloth vs mainline 3.181e-2;
truncation M 4.367e-7 (truncate(65) then decode 6.384e-7), U 5.350e-7
(6.090e-7); decode vs scalar M 2.148e-6 / 3.703e-6, U 1.313e-6 / 2.053e-6; no
router pick differing over 3024 (slot, step) on either file; prefill vs
result_output 2.980e-2, vs scalar 5.636e-7; F32 dense 9.514e-7; verify M
bit-identical, U 5.401e-7. Lib digests unchanged: f32 5f5e9e6a04634517, q8_0
64afce22a4a0d325, prefill-then-decode 2c862b93ea2b90cf.
`every_kernel_source_mutation_fails_its_test` passes with the nine `attn:`
entries gone (the other needles still match exactly once).

## B3: the plank adapter

plank runs this crate behind its `Engine` trait (`crates/native-engine/src/inklingengine.rs`,
`docs/INKLING.md`). B3 added what that needs and changed no kernel and no
`Backend`; the Spec D gates did not move.

### `OwnedSession`

`InklingModel::owned_session(self: &Arc<Self>, ctx)` returns an
`OwnedSession`: a `Session<MetalBackend>` plus the `Arc<InklingModel>` that
backs the file reference inside it, so the pair can sit in one `'static` value
(plank's engine) and cross threads. The contract:

- The session field is declared before the model and the struct has no `Drop`
  impl, so the session drops first. A test pins the field order; the SAFETY
  comment on `owned_session` lists the five invariants behind the one `unsafe`
  lifetime extension.
- It is `Send`, derived by the compiler (no `unsafe impl`). One owner moves it
  between threads. `Sync` is not a supported use: the `&self` methods (`pos`,
  `tokens`, `snapshot`) must stay read-only, and they still submit work on the
  session's one command stream. Each session opens its own candle Metal device
  and command stream.
- Methods: `pos`, `cap`, `tokens` (`&[i32]`), `broken`, `prefill`,
  `decode_step`, `truncate`, `snapshot`, `restore`, `model`. K/V is allocated
  when the session opens. A prefill or step either commits or leaves the
  session as it was; `truncate` restores the checkpoint at or below the cut and
  replays up to 64 tokens (within the Spec D truncation gates, not bit-exact);
  a failure that cannot be undone breaks the session and everything after it
  refuses.

### The `PLIK` layout

Integers little endian. `snapshot()` writes it and `restore()` reads it:

| field | bytes |
|---|---|
| magic `PLIK` | 4 |
| format `2u32` | 4 |
| signature: `u32` length, then text | 4 + n |
| `n_tokens: u32`, then the tokens as `i32` | 4 + 4n |
| `has_logits: u8`, then `vocab` f32 when 1 | 1 + 4v |
| `n_checkpoints: u32`, then per checkpoint `pos: u64` and its conv floats | |
| the conv floats at `pos` | |
| per slot: K rows `0..pos`, then V rows `0..pos`, f32 | |

The signature is the config's `Debug` text, the K/V cache type and a SHA-256
of the GGUF header (every metadata key and value, tokenizer included, and every
tensor's name, dims and type; no weights and no offsets, so a `.ggd` delta of
the same file keeps its blobs). Format 1, which had no digest, is refused as
another format. K/V is f32 whatever the cache type; an f16 cache widens and
narrows exactly. `restore` checks every field and length before it writes, so a
refused blob leaves the session as it was; once it writes, a failure poisons
the session. A restored session is the original bit for bit (the tiny-model
Metal test asserts equal logits bits over further steps and after a truncation;
`tests/snapshot_real.rs` does it on both real files).

Size on both real files: 453,124 bytes a position (393,216 of K/V, 59,904 of
checkpoints, 4 of token) plus a fixed part of about 8.5 MB (the position-0
checkpoint, the conv history, the last logits and the signature; 8,468,766 as
measured with the digest in the signature on the mainline file, one byte less
on the Unsloth file, whose layout name in the signature is one byte shorter;
`SNAPSHOT_BYTES_PER_POSITION` and `SNAPSHOT_FIXED_BYTES` in `lib.rs`, which
`tests/snapshot_real.rs` asserts). The decode graph's router rows
and `last_tn` are not restored, so nothing may read routes after a restore
before the next forward call.

### The `testgguf` feature

`testgguf` (off by default; it enables `candle` and flint's `testgguf`)
compiles `inkling_engine::testgguf`: `tiny_chat_header()` and
`tiny_chat_model()`, a tiny tokenizer header carrying the twelve chat markers
(`TINY_MARKERS`) and a tiny chat model, so a dependent (plank's
`cargo test --lib`) tests the template and the stream translation with no
model file.

### New public items

`api::OwnedSession` with `pos`, `tokens`, `cap`, `prefill`, `decode_step`,
`truncate`, `broken`, `snapshot`, `restore`, `model`; `InklingModel::owned_session`;
in `chat`: `CONTENT_XML`, `CONTENT_INVOKE_TOOL_JSON`, `ReplyReader::in_header`,
and the pure piece builders `system_message`, `user_message`, `effort_message`,
`tool_declare`, `tool_message`, `thinking_block`, `text_block`,
`tool_call_json`, `tool_call_block`, `canonical_json`, `tool_call_json_value`,
`tool_specs_json`, `tool_declare_value` and `assistant_message`; the
`testgguf` module.

### Gates after B3

Checked after each engine-crate task with `spec_d_gates.sh <label> all`, whose
figure lines `spec_c_figdiff.sh` compares with the reference run: 14 of 14
figure lines equal at the B0 baseline and after the snapshot work (labels
`B0-base`, `B3-T3`, `B3-T3b`), all NOT QUIET (load 3 to 10), so no speed is
claimed from them. After the whole of B3 (label `B3-final`, at `700ebab`,
2026-11-29): `spec_d_gates.sh B3-final all` 14 of 14 ok, exit 0, each of the
14 logs saying one test passed, and `spec_c_figdiff.sh` against
`gates-C0-base`: `figure lines equal`. The three lib digests (f32
`5f5e9e6a04634517`, q8_0 `64afce22a4a0d325`, prefill-then-decode
`2c862b93ea2b90cf`) are the constants `metalbackend.rs` asserts, and
`cargo test -p inkling-engine --features candle --lib` passed on the same tree
(314 passed, 1 ignored), so they are unchanged. NOT QUIET (1-minute load 5.72
at the start, 2.23 at the end); the run also crossed a switch from AC to
battery and a system sleep, so its timings mean nothing, and the figure diff
masks them anyway.
