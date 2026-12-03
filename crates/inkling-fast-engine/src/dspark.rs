use crate::engine::{D, EPS, HEAD_DIM, KV_DIM, N_HEADS, N_KV_HEADS, Q_DIM, VOCAB_UNPADDED};
use crate::gguf::{GgufFile, TensorInfo};
use crate::metal::{Buffer, ComputeEncoder, MetalDevice, Pipeline};
use std::sync::Arc;

pub const DSPARK_LAYERS: usize = 3;
pub const DSPARK_INTER: usize = 9216;
pub const DSPARK_RANK: usize = 256;
pub const DSPARK_MAX_BLOCK: usize = 8; // 1 anchor + up to 7 drafts
pub const DSPARK_SLIDING_WIN: usize = 1023;
pub const DSPARK_SLIDING_CAP: usize = 1088;

#[derive(Clone, Copy)]
struct TRef {
    offset: usize,
}

fn tref(gguf: &GgufFile, name: &str) -> Result<TRef, String> {
    let t: &TensorInfo = gguf.tensor(name)?;
    Ok(TRef {
        offset: t.file_offset,
    })
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct DSparkLayer {
    is_sliding: bool,
    dflare_norm: TRef,
    attn_norm: TRef,
    q: TRef,
    k: TRef,
    v: TRef,
    o: TRef,
    k_ctx: TRef,
    v_ctx: TRef,
    q_norm: TRef,
    k_norm: TRef,
    k_ctx_norm: TRef,
    ffn_norm: TRef,
    ffn_gate: TRef,
    ffn_up: TRef,
    ffn_down: TRef,
}

struct DSparkKv {
    is_sliding: bool,
    cap: usize,
    k_cache: Buffer, // [cap, 8, 128] half
    v_cache: Buffer, // [cap, 8, 128] half
}

struct DSparkPipelines {
    embed_q8_0_norm: Pipeline,
    rms_norm_batch: Pipeline,
    q8_0_matmul_batch: Pipeline,
    q8_0_matmul_mma: Pipeline,
    q8_0_matmul_bt5: Pipeline,
    q8_0_matmul_verify8: Pipeline,
    q8_0_matvec: Pipeline,
    vec_add: Pipeline,
    argmax_stage1: Pipeline,
    argmax_stage2: Pipeline,
    argmax_stage2_remap: Pipeline,
    dspark_mix_taps: Pipeline,
    dspark_init_block: Pipeline,
    dspark_head_norm_rope: Pipeline,
    dspark_v_cache_write: Pipeline,
    dspark_attn_bidir: Pipeline,
    dspark_attn_bidir_splitk_s1: Pipeline,
    dspark_attn_bidir_splitk_s2: Pipeline,
    silu_mul: Pipeline,
    f32_to_f16_transpose: Pipeline,
    dspark_markov_prep: Pipeline,
    bf16_matvec_bias: Pipeline,
    dspark_markov_update: Pipeline,
    dspark_markov_logits: Pipeline,
}

pub struct DSparkDrafter {
    device: Arc<MetalDevice>,
    _gguf: GgufFile,
    weights_buf: Buffer,
    layers: Vec<DSparkLayer>,
    alphas: [[f32; 4]; 4], // softmax(dspark_fuse[i, :]) for i=0..3
    mask_embd: TRef,
    output_norm: TRef,
    dspark_norm: TRef,
    markov_w1: TRef,
    joint_proj_w: TRef,
    joint_proj_b: TRef,
    // Pre-folded Target LM Head @ hidden_out:
    pub draft_vocab: usize,
    pruned_lm_head: Option<Buffer>, // [draft_vocab, D] Q8_0 when frequency-pruned
    remap_buf: Option<Buffer>,      // [draft_vocab] u32 -> original vocab ID
    fold_w: Buffer,                 // [draft_vocab, 256] half
    fold_b: Buffer,                 // [draft_vocab] f32
    // Persistent per-layer context KV cache:
    kv: Vec<DSparkKv>,
    pub ctx_end: usize,
    // Scratch buffers for drafting up to 8 tokens:
    anchor: Buffer,       // [D] f32
    ctx_mix: Buffer,      // [256, D] f32 (projects up to 256 new context positions per chunk)
    ctx_k: Buffer,        // [256, KV_DIM] f32
    ctx_v: Buffer,        // [256, KV_DIM] f32
    part_o: Buffer,       // [8, 24, 16, 128] f32
    part_m: Buffer,       // [8, 24, 16] f32
    part_l: Buffer,       // [8, 24, 16] f32
    h: Buffer,            // [8, D] f32
    x_norm: Buffer,       // [8, D] f32
    q: Buffer,            // [8, Q_DIM] f32
    k_blk: Buffer,        // [8, KV_DIM] f32
    v_blk: Buffer,        // [8, KV_DIM] f32
    attn_out: Buffer,     // [8, Q_DIM] f32
    o_out: Buffer,        // [8, D] f32
    ffn_gate: Buffer,     // [8, 9216] f32
    ffn_up: Buffer,       // [8, 9216] f32
    ffn_act: Buffer,      // [8, 9216] f32
    ffn_down: Buffer,     // [8, D] f32
    rows_norm: Buffer,    // [8, D] f32
    base_logits: Buffer,  // [7, VOCAB_UNPADDED] f32
    newest: Buffer,       // [D] f32
    rnn_state: Buffer,    // [256] f32 (shared so we can zero easily)
    rnn_fed: Buffer,      // [5120] f32
    rnn_p: Buffer,        // [768] f32
    rnn_latent: Buffer,   // [256] f32
    step_logits: Buffer,  // [VOCAB_UNPADDED] f32
    argmax_val: Buffer,   // [256] f32
    argmax_idx: Buffer,   // [256] u32
    draft_tokens: Buffer, // [8] u32 (shared! [0] = anchor t1, [1..=k] = drafted tokens)
    pipelines: DSparkPipelines,
}

impl DSparkDrafter {
    pub fn load(
        path: &str,
        device: Arc<MetalDevice>,
        target_weights: &Buffer,
        target_lm_head_offset: usize,
        max_ctx: usize,
        vocab_ids: Option<&[u32]>,
    ) -> Result<Self, String> {
        let draft_vocab = match vocab_ids {
            Some(ids) => ids.len().clamp(1024, VOCAB_UNPADDED),
            None => VOCAB_UNPADDED,
        };
        let (pruned_lm_head, remap_buf) = if let Some(ids) = vocab_ids {
            let row_bytes = (D / 32) * 34; // 72 * 34 = 2448 bytes/row
            let lm_buf = device.new_shared_buffer(draft_vocab * row_bytes);
            let rm_buf = device.new_shared_buffer(draft_vocab * 4);
            unsafe {
                let src_base = target_weights.as_ptr().add(target_lm_head_offset);
                let dst_base = lm_buf.as_mut_ptr();
                for (i, &vid) in ids[..draft_vocab].iter().enumerate() {
                    std::ptr::copy_nonoverlapping(
                        src_base.add((vid as usize) * row_bytes),
                        dst_base.add(i * row_bytes),
                        row_bytes,
                    );
                }
            }
            rm_buf.as_mut_slice::<u32>()[..draft_vocab].copy_from_slice(&ids[..draft_vocab]);
            (Some(lm_buf), Some(rm_buf))
        } else {
            (None, None)
        };
        let gguf = GgufFile::open_weights_only(path)?;
        let weights_buf = unsafe {
            device.new_nocopy_buffer(gguf.mmap_ptr as *mut std::ffi::c_void, gguf.mmap_len)?
        };

        let pipelines = DSparkPipelines {
            embed_q8_0_norm: device.pipeline("embed_q8_0_norm")?,
            rms_norm_batch: device.pipeline("rms_norm_batch")?,
            q8_0_matmul_batch: device.pipeline("q8_0_matmul_batch")?,
            q8_0_matmul_mma: device.pipeline("q8_0_matmul_mma")?,
            q8_0_matmul_bt5: device.pipeline("q8_0_matmul_bt5")?,
            q8_0_matmul_verify8: device.pipeline("q8_0_matmul_verify8")?,
            q8_0_matvec: device.pipeline("q8_0_matvec_v1")?,
            vec_add: device.pipeline("vec_add")?,
            argmax_stage1: device.pipeline("argmax_stage1")?,
            argmax_stage2: device.pipeline("argmax_stage2")?,
            argmax_stage2_remap: device.pipeline("argmax_stage2_remap")?,
            dspark_mix_taps: device.pipeline("dspark_mix_taps")?,
            dspark_init_block: device.pipeline("dspark_init_block")?,
            dspark_head_norm_rope: device.pipeline("dspark_head_norm_rope")?,
            dspark_v_cache_write: device.pipeline("dspark_v_cache_write")?,
            dspark_attn_bidir: device.pipeline("dspark_attn_bidir")?,
            dspark_attn_bidir_splitk_s1: device.pipeline("dspark_attn_bidir_splitk_s1")?,
            dspark_attn_bidir_splitk_s2: device.pipeline("dspark_attn_bidir_splitk_s2")?,
            silu_mul: device.pipeline("silu_mul")?,
            f32_to_f16_transpose: device.pipeline("f32_to_f16_transpose")?,
            dspark_markov_prep: device.pipeline("dspark_markov_prep")?,
            bf16_matvec_bias: device.pipeline("bf16_matvec_bias")?,
            dspark_markov_update: device.pipeline("dspark_markov_update")?,
            dspark_markov_logits: device.pipeline("dspark_markov_logits")?,
        };

        // Compute softmax(dspark_fuse) [4, 4]
        let fuse_t = gguf.tensor("dspark_fuse.weight")?;
        let fuse_f32 = unsafe {
            std::slice::from_raw_parts(gguf.mmap_ptr.add(fuse_t.file_offset) as *const f32, 16)
        };
        let mut alphas = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let row = &fuse_f32[r * 4..(r + 1) * 4];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..4 {
                alphas[r][c] = (row[c] - mx).exp();
                sum += alphas[r][c];
            }
            for c in 0..4 {
                alphas[r][c] /= sum;
            }
        }

        let sliding_pattern = [true, false, true];
        let mut layers = Vec::with_capacity(DSPARK_LAYERS);
        let mut kv = Vec::with_capacity(DSPARK_LAYERS);
        for i in 0..DSPARK_LAYERS {
            let p = format!("blk.{}", i);
            let is_sliding = sliding_pattern[i];
            layers.push(DSparkLayer {
                is_sliding,
                dflare_norm: tref(&gguf, &format!("{}.dflare_norm.weight", p))?,
                attn_norm: tref(&gguf, &format!("{}.attn_norm.weight", p))?,
                q: tref(&gguf, &format!("{}.attn_q.weight", p))?,
                k: tref(&gguf, &format!("{}.attn_k.weight", p))?,
                v: tref(&gguf, &format!("{}.attn_v.weight", p))?,
                o: tref(&gguf, &format!("{}.attn_output.weight", p))?,
                k_ctx: tref(&gguf, &format!("{}.attn_k_ctx.weight", p))?,
                v_ctx: tref(&gguf, &format!("{}.attn_v_ctx.weight", p))?,
                q_norm: tref(&gguf, &format!("{}.attn_q_norm.weight", p))?,
                k_norm: tref(&gguf, &format!("{}.attn_k_norm.weight", p))?,
                k_ctx_norm: tref(&gguf, &format!("{}.attn_k_ctx_norm.weight", p))?,
                ffn_norm: tref(&gguf, &format!("{}.ffn_norm.weight", p))?,
                ffn_gate: tref(&gguf, &format!("{}.ffn_gate.weight", p))?,
                ffn_up: tref(&gguf, &format!("{}.ffn_up.weight", p))?,
                ffn_down: tref(&gguf, &format!("{}.ffn_down.weight", p))?,
            });
            let cap = if is_sliding {
                DSPARK_SLIDING_CAP
            } else {
                max_ctx
            };
            kv.push(DSparkKv {
                is_sliding,
                cap,
                k_cache: device.new_private_buffer(cap * KV_DIM * 2),
                v_cache: device.new_private_buffer(cap * KV_DIM * 2),
            });
        }

        let mask_embd = tref(&gguf, "mask_embd.weight")?;
        let output_norm = tref(&gguf, "output_norm.weight")?;
        let dspark_norm = tref(&gguf, "dspark_norm.weight")?;
        let markov_w1 = tref(&gguf, "markov_w1.weight")?;
        let joint_proj_w = tref(&gguf, "joint_proj.weight")?;
        let joint_proj_b = tref(&gguf, "joint_proj.bias")?;
        let hidden_out_w_t = gguf.tensor("dspark_hidden_out.weight")?;
        let hidden_out_b_t = gguf.tensor("dspark_hidden_out.bias")?;

        // Pre-fold fold_w = Target_LM_Head[V_draft, 2304] @ hidden_out[2304, 256] -> [V_draft, 256] half
        // and fold_b = Target_LM_Head[V_draft, 2304] @ hidden_out_bias[2304] -> [V_draft] f32
        let fold_w = device.new_private_buffer(draft_vocab * DSPARK_RANK * 2);
        let fold_b = device.new_private_buffer(draft_vocab * 4);
        {
            // Transpose hidden_out [2304, 256] BF16 -> [256, 2304] F32
            let ho_bf16 = unsafe {
                std::slice::from_raw_parts(
                    gguf.mmap_ptr.add(hidden_out_w_t.file_offset) as *const u16,
                    D * DSPARK_RANK,
                )
            };
            let ho_t_buf = device.new_shared_buffer(DSPARK_RANK * D * 4);
            let ho_t = ho_t_buf.as_mut_slice::<f32>();
            for d in 0..D {
                for r in 0..DSPARK_RANK {
                    ho_t[r * D + d] = bf16_to_f32(ho_bf16[d * DSPARK_RANK + r]);
                }
            }
            let tmp_f32 = device.new_private_buffer(DSPARK_RANK * draft_vocab * 4);

            let (lm_buf, lm_off) = match pruned_lm_head.as_ref() {
                Some(b) => (b, 0usize),
                None => (target_weights, target_lm_head_offset),
            };
            let cb = device.command_buffer();
            let enc = cb.compute_encoder();
            let b_r = DSPARK_RANK as u32;
            let n_v = draft_vocab as u32;
            let k_d = D as u32;
            enc.set_pipeline(&pipelines.q8_0_matmul_batch);
            enc.set_buffer(0, lm_buf, lm_off);
            enc.set_buffer(1, &ho_t_buf, 0);
            enc.set_buffer(2, &tmp_f32, 0);
            enc.set_bytes(3, &b_r);
            enc.set_bytes(4, &n_v);
            enc.set_bytes(5, &k_d);
            enc.dispatch_threadgroups(((n_v + 7) / 8, (b_r + 3) / 4, 1), (64, 1, 1));

            enc.set_pipeline(&pipelines.f32_to_f16_transpose);
            enc.set_buffer(0, &tmp_f32, 0);
            enc.set_buffer(1, &fold_w, 0);
            enc.set_bytes(2, &b_r);
            enc.set_bytes(3, &n_v);
            enc.dispatch_threads(((DSPARK_RANK * draft_vocab) as u32, 1, 1), (256, 1, 1));

            enc.set_pipeline(&pipelines.q8_0_matvec);
            enc.set_buffer(0, lm_buf, lm_off);
            enc.set_buffer(1, &weights_buf, hidden_out_b_t.file_offset);
            enc.set_buffer(2, &fold_b, 0);
            enc.set_bytes(3, &n_v);
            enc.set_bytes(4, &k_d);
            enc.dispatch_threadgroups(((n_v + 7) / 8, 1, 1), (64, 1, 1));

            enc.end();
            let fold_ms = cb.commit_and_wait();
            eprintln!(
                "[dspark] loaded & pre-folded Markov head (vocab={}) in {:.1} ms",
                draft_vocab, fold_ms
            );
        }

        let anchor = device.new_private_buffer(D * 4);
        let ctx_mix = device.new_private_buffer(256 * D * 4);
        let ctx_k = device.new_private_buffer(256 * KV_DIM * 4);
        let ctx_v = device.new_private_buffer(256 * KV_DIM * 4);
        let part_o = device.new_private_buffer(DSPARK_MAX_BLOCK * N_HEADS * 16 * HEAD_DIM * 4);
        let part_m = device.new_private_buffer(DSPARK_MAX_BLOCK * N_HEADS * 16 * 4);
        let part_l = device.new_private_buffer(DSPARK_MAX_BLOCK * N_HEADS * 16 * 4);
        let h = device.new_private_buffer(DSPARK_MAX_BLOCK * D * 4);
        let x_norm = device.new_private_buffer(DSPARK_MAX_BLOCK * D * 4);
        let q = device.new_private_buffer(DSPARK_MAX_BLOCK * Q_DIM * 4);
        let k_blk = device.new_private_buffer(DSPARK_MAX_BLOCK * KV_DIM * 4);
        let v_blk = device.new_private_buffer(DSPARK_MAX_BLOCK * KV_DIM * 4);
        let attn_out = device.new_private_buffer(DSPARK_MAX_BLOCK * Q_DIM * 4);
        let o_out = device.new_private_buffer(DSPARK_MAX_BLOCK * D * 4);
        let ffn_gate = device.new_private_buffer(DSPARK_MAX_BLOCK * DSPARK_INTER * 4);
        let ffn_up = device.new_private_buffer(DSPARK_MAX_BLOCK * DSPARK_INTER * 4);
        let ffn_act = device.new_private_buffer(DSPARK_MAX_BLOCK * DSPARK_INTER * 4);
        let ffn_down = device.new_private_buffer(DSPARK_MAX_BLOCK * D * 4);
        let rows_norm = device.new_private_buffer(DSPARK_MAX_BLOCK * D * 4);
        let base_logits = device.new_private_buffer(7 * draft_vocab * 4);
        let newest = device.new_private_buffer(D * 4);
        let rnn_state = device.new_shared_buffer(DSPARK_RANK * 4);
        let rnn_fed = device.new_private_buffer(5120 * 4);
        let rnn_p = device.new_private_buffer(768 * 4);
        let rnn_latent = device.new_private_buffer(DSPARK_RANK * 4);
        let step_logits = device.new_private_buffer(draft_vocab * 4);
        let argmax_val = device.new_private_buffer(256 * 4);
        let argmax_idx = device.new_private_buffer(256 * 4);
        let draft_tokens = device.new_shared_buffer(DSPARK_MAX_BLOCK * 4);

        Ok(Self {
            device,
            _gguf: gguf,
            weights_buf,
            layers,
            alphas,
            mask_embd,
            output_norm,
            dspark_norm,
            markov_w1,
            joint_proj_w,
            joint_proj_b,
            draft_vocab,
            pruned_lm_head,
            remap_buf,
            fold_w,
            fold_b,
            kv,
            ctx_end: 0,
            anchor,
            ctx_mix,
            ctx_k,
            ctx_v,
            part_o,
            part_m,
            part_l,
            h,
            x_norm,
            q,
            k_blk,
            v_blk,
            attn_out,
            o_out,
            ffn_gate,
            ffn_up,
            ffn_act,
            ffn_down,
            rows_norm,
            base_logits,
            newest,
            rnn_state,
            rnn_fed,
            rnn_p,
            rnn_latent,
            step_logits,
            argmax_val,
            argmax_idx,
            draft_tokens,
            pipelines,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_end = 0;
    }

    /// Roll back DSpark's context projection cursor to `pos`.
    /// Global layer KV `[0..pos)` is append-only and intact; for the 2 sliding
    /// layers, rewinding `ctx_end` by up to `SLIDING_KV_CAP` (1280) ensures the
    /// next `draft()` cleanly refills their ring buffers from `taps_buf`.
    pub fn rollback_to(&mut self, pos: usize) {
        if self.ctx_end > pos {
            self.ctx_end = pos.saturating_sub(1280);
        }
    }

    #[inline]
    fn enc_q8_mm(
        &self,
        enc: &ComputeEncoder,
        w_buf: &Buffer,
        w_off: usize,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        b: u32,
        n: u32,
        k: u32,
    ) {
        if b >= 16 {
            enc.set_pipeline(&self.pipelines.q8_0_matmul_mma);
            enc.set_buffer(0, w_buf, w_off);
            enc.set_buffer(1, x, x_off);
            enc.set_buffer(2, y, y_off);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n);
            enc.set_bytes(5, &k);
            enc.dispatch_threadgroups(((n + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipelines.q8_0_matmul_batch);
            enc.set_buffer(0, w_buf, w_off);
            enc.set_buffer(1, x, x_off);
            enc.set_buffer(2, y, y_off);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n);
            enc.set_bytes(5, &k);
            enc.dispatch_threadgroups(((n + 7) / 8, (b + 3) / 4, 1), (64, 1, 1));
        }
    }

    /// Draft `k` tokens (1..=7) following committed token `t1` at `position` (`taps_buf[0..position]` populated).
    /// Returns `(drafted_tokens_vec_of_len_k, gpu_ms)`.
    pub fn draft(
        &mut self,
        t1: u32,
        position: usize,
        k: usize,
        taps_buf: &Buffer,
        target_weights: &Buffer,
        target_embd_off: usize,
        target_embd_norm_off: usize,
        target_lm_head_off: usize,
    ) -> (Vec<u32>, f64) {
        assert!(k >= 1 && k <= 7);
        assert!(position >= 1);
        let block = (k + 1) as u32;
        let dim = D as u32;
        let eps = EPS;

        // Zero RNN state and write anchor token t1 at draft_tokens[0]
        self.rnn_state.zero();
        self.draft_tokens.as_mut_slice::<u32>()[0] = t1;

        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();

        // 1. Embed anchor token t1 using target's embed + embed_norm -> self.anchor
        {
            enc.set_pipeline(&self.pipelines.embed_q8_0_norm);
            enc.set_buffer(0, target_weights, target_embd_off);
            enc.set_buffer(1, target_weights, target_embd_norm_off);
            enc.set_buffer(2, &self.anchor, 0);
            enc.set_bytes(3, &t1);
            enc.set_bytes(4, &dim);
            enc.set_bytes(5, &eps);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }

        // 2. Build initial block h[0..block] = [anchor, mask_embd, ..., mask_embd]
        {
            enc.set_pipeline(&self.pipelines.dspark_init_block);
            enc.set_buffer(0, &self.anchor, 0);
            enc.set_buffer(1, &self.weights_buf, self.mask_embd.offset);
            enc.set_buffer(2, &self.h, 0);
            enc.set_bytes(3, &block);
            enc.set_bytes(4, &dim);
            enc.dispatch_threads((block * dim, 1, 1), (256, 1, 1));
        }

        // 3. Run 3 DSpark layers
        for i in 0..DSPARK_LAYERS {
            let layer = &self.layers[i];
            let kv = &self.kv[i];

            // 3a. Project any newly committed context positions [ctx_end .. position) in chunks of 256 (MMA!)
            let mut p_cur = self.ctx_end;
            while p_cur < position {
                let n_chunk = (position - p_cur).min(256) as u32;
                let p_u32 = p_cur as u32;
                let alpha = self.alphas[i];
                enc.set_pipeline(&self.pipelines.dspark_mix_taps);
                enc.set_buffer(0, taps_buf, 0);
                enc.set_buffer(1, &self.weights_buf, layer.dflare_norm.offset);
                enc.set_buffer(2, &self.ctx_mix, 0);
                enc.set_bytes(3, &p_u32);
                enc.set_bytes(4, &alpha);
                enc.set_bytes(5, &dim);
                enc.set_bytes(6, &eps);
                enc.dispatch_threadgroups((n_chunk, 1, 1), (256, 1, 1));

                self.enc_q8_mm(
                    &enc,
                    &self.weights_buf,
                    layer.k_ctx.offset,
                    &self.ctx_mix,
                    0,
                    &self.ctx_k,
                    0,
                    n_chunk,
                    KV_DIM as u32,
                    dim,
                );
                self.enc_q8_mm(
                    &enc,
                    &self.weights_buf,
                    layer.v_ctx.offset,
                    &self.ctx_mix,
                    0,
                    &self.ctx_v,
                    0,
                    n_chunk,
                    KV_DIM as u32,
                    dim,
                );

                // k_ctx_norm + RoPE + write to kv.k_cache
                let nkv = N_KV_HEADS as u32;
                let write_kv: u32 = 1;
                let is_sl: u32 = if kv.is_sliding { 1 } else { 0 };
                let kv_cap = kv.cap as u32;
                enc.set_pipeline(&self.pipelines.dspark_head_norm_rope);
                enc.set_buffer(0, &self.ctx_k, 0);
                enc.set_buffer(1, &self.weights_buf, layer.k_ctx_norm.offset);
                enc.set_buffer(2, &kv.k_cache, 0);
                enc.set_bytes(3, &nkv);
                enc.set_bytes(4, &p_u32);
                enc.set_bytes(5, &write_kv);
                enc.set_bytes(6, &is_sl);
                enc.set_bytes(7, &kv_cap);
                enc.set_bytes(8, &eps);
                enc.dispatch_threadgroups((nkv, n_chunk, 1), (64, 1, 1));

                // write v_ctx -> kv.v_cache
                enc.set_pipeline(&self.pipelines.dspark_v_cache_write);
                enc.set_buffer(0, &self.ctx_v, 0);
                enc.set_buffer(1, &kv.v_cache, 0);
                enc.set_bytes(2, &n_chunk);
                enc.set_bytes(3, &p_u32);
                enc.set_bytes(4, &is_sl);
                enc.set_bytes(5, &kv_cap);
                enc.dispatch_threads((n_chunk * KV_DIM as u32, 1, 1), (256, 1, 1));

                p_cur += n_chunk as usize;
            }

            // 3b. Block RMSNorm + Q, K, V projections
            let has_w: u32 = 1;
            enc.set_pipeline(&self.pipelines.rms_norm_batch);
            enc.set_buffer(0, &self.h, 0);
            enc.set_buffer(1, &self.weights_buf, layer.attn_norm.offset);
            enc.set_buffer(2, &self.x_norm, 0);
            enc.set_bytes(3, &dim);
            enc.set_bytes(4, &eps);
            enc.set_bytes(5, &has_w);
            enc.dispatch_threadgroups((block, 1, 1), (256, 1, 1));

            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.q.offset,
                &self.x_norm,
                0,
                &self.q,
                0,
                block,
                Q_DIM as u32,
                dim,
            );
            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.k.offset,
                &self.x_norm,
                0,
                &self.k_blk,
                0,
                block,
                KV_DIM as u32,
                dim,
            );
            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.v.offset,
                &self.x_norm,
                0,
                &self.v_blk,
                0,
                block,
                KV_DIM as u32,
                dim,
            );

            // q_norm + RoPE & k_norm + RoPE at `position`
            let pos_u32 = position as u32;
            let no_wkv: u32 = 0;
            let zero_u: u32 = 0;
            let nq = N_HEADS as u32;
            let nkv = N_KV_HEADS as u32;
            enc.set_pipeline(&self.pipelines.dspark_head_norm_rope);
            enc.set_buffer(0, &self.q, 0);
            enc.set_buffer(1, &self.weights_buf, layer.q_norm.offset);
            enc.set_buffer(2, &kv.k_cache, 0);
            enc.set_bytes(3, &nq);
            enc.set_bytes(4, &pos_u32);
            enc.set_bytes(5, &no_wkv);
            enc.set_bytes(6, &zero_u);
            enc.set_bytes(7, &zero_u);
            enc.set_bytes(8, &eps);
            enc.dispatch_threadgroups((nq, block, 1), (64, 1, 1));

            enc.set_buffer(0, &self.k_blk, 0);
            enc.set_buffer(1, &self.weights_buf, layer.k_norm.offset);
            enc.set_buffer(2, &kv.k_cache, 0);
            enc.set_bytes(3, &nkv);
            enc.set_bytes(4, &pos_u32);
            enc.set_bytes(5, &no_wkv);
            enc.set_bytes(6, &zero_u);
            enc.set_bytes(7, &zero_u);
            enc.set_bytes(8, &eps);
            enc.dispatch_threadgroups((nkv, block, 1), (64, 1, 1));

            // Bidirectional attention over [ctx_KV, block_KV] (16-split Flash Decoding for ctx >= 256!)
            let is_sl: u32 = if kv.is_sliding { 1 } else { 0 };
            let win = DSPARK_SLIDING_WIN as u32;
            let kv_cap = kv.cap as u32;
            if pos_u32 >= 256 {
                let n_splits: u32 = 16;
                enc.set_pipeline(&self.pipelines.dspark_attn_bidir_splitk_s1);
                enc.set_buffer(0, &self.q, 0);
                enc.set_buffer(1, &kv.k_cache, 0);
                enc.set_buffer(2, &kv.v_cache, 0);
                enc.set_buffer(3, &self.k_blk, 0);
                enc.set_buffer(4, &self.v_blk, 0);
                enc.set_buffer(5, &self.part_o, 0);
                enc.set_buffer(6, &self.part_m, 0);
                enc.set_buffer(7, &self.part_l, 0);
                enc.set_bytes(8, &block);
                enc.set_bytes(9, &pos_u32);
                enc.set_bytes(10, &is_sl);
                enc.set_bytes(11, &win);
                enc.set_bytes(12, &kv_cap);
                enc.set_bytes(13, &n_splits);
                enc.dispatch_threadgroups((nq, block, n_splits), (32, 1, 1));

                enc.set_pipeline(&self.pipelines.dspark_attn_bidir_splitk_s2);
                enc.set_buffer(0, &self.part_o, 0);
                enc.set_buffer(1, &self.part_m, 0);
                enc.set_buffer(2, &self.part_l, 0);
                enc.set_buffer(3, &self.attn_out, 0);
                enc.set_bytes(4, &n_splits);
                enc.dispatch_threadgroups((nq, block, 1), (32, 1, 1));
            } else {
                enc.set_pipeline(&self.pipelines.dspark_attn_bidir);
                enc.set_buffer(0, &self.q, 0);
                enc.set_buffer(1, &kv.k_cache, 0);
                enc.set_buffer(2, &kv.v_cache, 0);
                enc.set_buffer(3, &self.k_blk, 0);
                enc.set_buffer(4, &self.v_blk, 0);
                enc.set_buffer(5, &self.attn_out, 0);
                enc.set_bytes(6, &block);
                enc.set_bytes(7, &pos_u32);
                enc.set_bytes(8, &is_sl);
                enc.set_bytes(9, &win);
                enc.set_bytes(10, &kv_cap);
                enc.dispatch_threadgroups((nq, block, 1), (32, 1, 1));
            }

            // O proj + residual
            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.o.offset,
                &self.attn_out,
                0,
                &self.o_out,
                0,
                block,
                dim,
                Q_DIM as u32,
            );
            let bd = block * dim;
            enc.set_pipeline(&self.pipelines.vec_add);
            enc.set_buffer(0, &self.h, 0);
            enc.set_buffer(1, &self.o_out, 0);
            enc.set_buffer(2, &self.h, 0);
            enc.set_bytes(3, &bd);
            enc.dispatch_threads((bd, 1, 1), (256, 1, 1));

            // FFN: rms_norm -> gate, up -> silu_mul -> down + residual
            enc.set_pipeline(&self.pipelines.rms_norm_batch);
            enc.set_buffer(0, &self.h, 0);
            enc.set_buffer(1, &self.weights_buf, layer.ffn_norm.offset);
            enc.set_buffer(2, &self.x_norm, 0);
            enc.set_bytes(3, &dim);
            enc.set_bytes(4, &eps);
            enc.set_bytes(5, &has_w);
            enc.dispatch_threadgroups((block, 1, 1), (256, 1, 1));

            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.ffn_gate.offset,
                &self.x_norm,
                0,
                &self.ffn_gate,
                0,
                block,
                DSPARK_INTER as u32,
                dim,
            );
            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.ffn_up.offset,
                &self.x_norm,
                0,
                &self.ffn_up,
                0,
                block,
                DSPARK_INTER as u32,
                dim,
            );

            let bi = block * DSPARK_INTER as u32;
            enc.set_pipeline(&self.pipelines.silu_mul);
            enc.set_buffer(0, &self.ffn_gate, 0);
            enc.set_buffer(1, &self.ffn_up, 0);
            enc.set_buffer(2, &self.ffn_act, 0);
            enc.set_bytes(3, &bi);
            enc.dispatch_threads((bi, 1, 1), (256, 1, 1));

            self.enc_q8_mm(
                &enc,
                &self.weights_buf,
                layer.ffn_down.offset,
                &self.ffn_act,
                0,
                &self.ffn_down,
                0,
                block,
                dim,
                DSPARK_INTER as u32,
            );
            enc.set_pipeline(&self.pipelines.vec_add);
            enc.set_buffer(0, &self.h, 0);
            enc.set_buffer(1, &self.ffn_down, 0);
            enc.set_buffer(2, &self.h, 0);
            enc.set_bytes(3, &bd);
            enc.dispatch_threads((bd, 1, 1), (256, 1, 1));
        }

        // 4. Final output_norm on h[0..block], then batched Target LM head on rows[1..=k] -> base_logits[k, V]
        {
            let has_w: u32 = 1;
            enc.set_pipeline(&self.pipelines.rms_norm_batch);
            enc.set_buffer(0, &self.h, 0);
            enc.set_buffer(1, &self.weights_buf, self.output_norm.offset);
            enc.set_buffer(2, &self.rows_norm, 0);
            enc.set_bytes(3, &dim);
            enc.set_bytes(4, &eps);
            enc.set_bytes(5, &has_w);
            enc.dispatch_threadgroups((block, 1, 1), (256, 1, 1));
        }
        let (lm_buf, lm_off) = match self.pruned_lm_head.as_ref() {
            Some(b) => (b, 0usize),
            None => (target_weights, target_lm_head_off),
        };
        self.enc_q8_mm(
            &enc,
            lm_buf,
            lm_off,
            &self.rows_norm,
            D * 4, // skip row 0 (anchor)!
            &self.base_logits,
            0,
            k as u32,
            self.draft_vocab as u32,
            dim,
        );

        // 5. Compute newest = rmsNorm(mix(taps[position - 1], alpha[3]), dspark_norm)
        {
            let last_p = (position - 1) as u32;
            let alpha3 = self.alphas[3];
            enc.set_pipeline(&self.pipelines.dspark_mix_taps);
            enc.set_buffer(0, taps_buf, 0);
            enc.set_buffer(1, &self.weights_buf, self.dspark_norm.offset);
            enc.set_buffer(2, &self.newest, 0);
            enc.set_bytes(3, &last_p);
            enc.set_bytes(4, &alpha3);
            enc.set_bytes(5, &dim);
            enc.set_bytes(6, &eps);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }

        // 6. Markov RNN chain: k steps left-to-right on GPU!
        let n_p: u32 = 768;
        let k_fed: u32 = 5120;
        let n_v = self.draft_vocab as u32;
        let cnt_256: u32 = 256;
        for step in 0..k {
            enc.set_pipeline(&self.pipelines.dspark_markov_prep);
            enc.set_buffer(0, &self.rnn_state, 0);
            enc.set_buffer(1, &self.weights_buf, self.markov_w1.offset);
            enc.set_buffer(2, &self.draft_tokens, step * 4);
            enc.set_buffer(3, &self.rows_norm, (step + 1) * D * 4);
            enc.set_buffer(4, &self.newest, 0);
            enc.set_buffer(5, &self.rnn_fed, 0);
            enc.dispatch_threads((5120, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.bf16_matvec_bias);
            enc.set_buffer(0, &self.weights_buf, self.joint_proj_w.offset);
            enc.set_buffer(1, &self.weights_buf, self.joint_proj_b.offset);
            enc.set_buffer(2, &self.rnn_fed, 0);
            enc.set_buffer(3, &self.rnn_p, 0);
            enc.set_bytes(4, &n_p);
            enc.set_bytes(5, &k_fed);
            enc.dispatch_threadgroups((n_p / 4, 1, 1), (128, 1, 1));

            enc.set_pipeline(&self.pipelines.dspark_markov_update);
            enc.set_buffer(0, &self.rnn_p, 0);
            enc.set_buffer(1, &self.rnn_state, 0);
            enc.set_buffer(2, &self.rnn_latent, 0);
            enc.dispatch_threads((256, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.dspark_markov_logits);
            enc.set_buffer(0, &self.fold_w, 0);
            enc.set_buffer(1, &self.fold_b, 0);
            enc.set_buffer(2, &self.base_logits, step * self.draft_vocab * 4);
            enc.set_buffer(3, &self.rnn_latent, 0);
            enc.set_buffer(4, &self.step_logits, 0);
            enc.set_bytes(5, &n_v);
            enc.dispatch_threadgroups(((n_v + 255) / 256, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.argmax_stage1);
            enc.set_buffer(0, &self.step_logits, 0);
            enc.set_buffer(1, &self.argmax_val, 0);
            enc.set_buffer(2, &self.argmax_idx, 0);
            enc.set_bytes(3, &n_v);
            enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));

            if let Some(ref rm) = self.remap_buf {
                enc.set_pipeline(&self.pipelines.argmax_stage2_remap);
                enc.set_buffer(0, &self.argmax_val, 0);
                enc.set_buffer(1, &self.argmax_idx, 0);
                enc.set_buffer(2, rm, 0);
                enc.set_buffer(3, &self.draft_tokens, (step + 1) * 4);
                enc.set_bytes(4, &cnt_256);
                enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
            } else {
                enc.set_pipeline(&self.pipelines.argmax_stage2);
                enc.set_buffer(0, &self.argmax_val, 0);
                enc.set_buffer(1, &self.argmax_idx, 0);
                enc.set_buffer(2, &self.draft_tokens, (step + 1) * 4);
                enc.set_bytes(3, &cnt_256);
                enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
            }
        }

        enc.end();
        let gpu_ms = cb.commit_and_wait();
        self.ctx_end = position;
        let out = self.draft_tokens.as_slice::<u32>()[1..=k].to_vec();
        (out, gpu_ms)
    }
}
