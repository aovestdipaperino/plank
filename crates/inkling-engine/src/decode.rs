//! The decode graph over blocks of `t_n` tokens: one for decoding, up to
//! `VERIFY_MAX` for `Session::verify`. The whole forward of every token of
//! the block, all 48 slots, runs in one command buffer with one serial
//! encoder, over scratch buffers allocated once for the largest block,
//! writing K and V straight into the device state (the flint pattern). The
//! router's top-k runs on the GPU (`ik_route`), so a block needs no host
//! round trip until its logits. The block bank and the message bank live in
//! two small depth buffers; the host tracks which rows hold what while it
//! encodes, since the schedule is the same for every token. (The prefill
//! stayed on candle, see LAYOUTS.md "Why the candle prefill stays"; this
//! graph is not used for it.)
//!
//! Every kernel computes each token of a block with the arithmetic it uses
//! for one token, so a token's logits and state are those of single steps
//! (`metalbackend::tests::a_block_of_k_tokens_equals_k_single_steps_bit_for_bit`).
//! The one exception is the grouped NVFP4 experts of a block (the unsloth
//! file's layers 0-19): the grouped kernel agrees with the per-slot kernel
//! of a single step within 3.3e-7 on its outputs, not bit for bit; at graph
//! level on the real file a verified block differs from sequential steps by
//! at most 5.401e-7 `rel_rms` in the logits, one prompt's figure (20 blocks of
//! 1..=8 tokens over one oracle prompt; LAYOUTS.md "Spec D: verify"). A
//! block of one token dispatches exactly what the single-token graph did.
//!
//! A block is failure-atomic: the graph never writes the live conv history.
//! Every conv reads the live history and writes the advanced one into a
//! spare set of tensors, which is swapped into the state only after the
//! command buffer completed without error and the logits were read. On any
//! failure the state's conv history and position are as before the call;
//! the only other state writes, K and V rows `pos .. pos + tn`, lie past the
//! state's position and are overwritten by the next block there.

#![expect(
    clippy::many_single_char_names,
    reason = "reflayer's names: c config, k kernels, s scratch, m model, l layer, h hidden"
)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, MetalDevice, Tensor};
use candle_metal_kernels::metal::Buffer;

use crate::config::InklingConfig;
use crate::devweights::{DevLayer, DevModel, tensor_at, tensor_bytes_at};
use crate::kernels::{
    ATTN_MAX_GROUP, ATTN_MAX_HD, ATTN_MAX_REL, At, AttnBlockArgs, CtrlScratch, Enc, Ew,
    GroupScratch, Kernels, KvType, MIX_MAX_STATES, MoeArgs, MvJob, Queue, attn_block,
    attn_part_floats, clip_rows, control, conv_block, conv_step, ctrl_kernels, ew, kernels,
    matmul_small, matvec_wide, matvec_wide_kernel, mix_tokens, moe_grouped, moe_slots, read_f32,
    rms_norm, route, to_f16, write_f32, zeros_f32,
};
use crate::prefill::DevState;
use crate::refops::{sigmoid, tau};
use crate::session::VERIFY_MAX;
use crate::slots::{Step, slot_of};
use crate::state::STREAMS;
use crate::{Result, err, prof};

/// The most logit rows one block returns (`step_block` with `all`): a
/// verify's tokens. A prefill block asks for its last row only.
pub(crate) const LOGIT_ROWS_MAX: usize = VERIFY_MAX;

/// Scratch buffers, sized for the model and the largest block (`mb`
/// tokens). Every per-token buffer holds a block's tokens contiguously,
/// `[mb][width]`; a buffer of several rows holds each row's block,
/// `[rows][tn][width]` for the block being run ([`blk`]).
#[derive(Debug)]
struct Scratch {
    /// The raw embedding rows: `[mb][hidden]`.
    x: Buffer,
    cur: Buffer,
    ffn_inp: Buffer,
    prelude: Buffer,
    /// Blocks then the current stream: `[MIX_MAX_STATES][tn][hidden]`.
    depth: Buffer,
    /// The previous pass's bank blocks then its output:
    /// `[MIX_MAX_STATES][tn][hidden]`.
    bank: Buffer,
    /// The four messages: `[4][tn][hidden]`.
    msgs: Buffer,
    /// The Q, K and V inputs: `[3][tn][hidden]`.
    in3: Buffer,
    ctrl: CtrlScratch,
    q: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    kd: Buffer,
    vd: Buffer,
    r: Buffer,
    sinks: Buffer,
    gate: Buffer,
    ctx: Buffer,
    proj: Buffer,
    attn_out: Buffer,
    h: Buffer,
    /// The router logits, `[slot][tn][experts]`, so a finished block still
    /// holds every slot's ([`DecodeGraph::last_routes`]).
    rlog: Buffer,
    /// The routed expert ids (u32), `[slot][tn][experts_used]`.
    ids: Buffer,
    route_w: Buffer,
    moe_h: Buffer,
    ys: Buffer,
    moe: Buffer,
    ffn_out: Buffer,
    /// `[min(mb, LOGIT_ROWS_MAX)][vocab_padded]`.
    logits: Buffer,
    /// The split attention partials of a block's queries.
    part: Buffer,
    /// An f16 block's K then V rows in f32 (`[2][tn][kv_heads *
    /// head_dim]`), before each is rounded into the cache.
    kv32: Buffer,
    /// The grouped experts' scratch for `mb * experts_used` slots: only with
    /// blocks of more than one token and a layer of `Q8_0` or NVFP4
    /// experts (the kinds `moe_grouped` runs).
    group: Option<GroupScratch>,
}

/// The device buffers of one slot's state: its live K and V, and the spare
/// conv history the step advances.
struct SlotBufs {
    k: (Buffer, usize),
    v: (Buffer, usize),
    conv: [(Buffer, usize); STREAMS],
}

/// A deliberate failure, for the atomicity tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailAt {
    /// While encoding, after part of the graph was encoded (nothing runs).
    Encode,
    /// After the command buffer completed, before the state is committed.
    AfterRun,
}

/// A deliberate bug at one site of the graph, so a test can show its gate
/// sees that site.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mutation {
    /// Full-attention layers scale Q and R by 1 instead of tau.
    NoTau,
    /// The bank starts at the first core block instead of after it.
    BankFirst,
    /// An SWA layer with messages norms the Q input once and copies it to
    /// K and V, as one without messages does.
    SwaSharedNormWithMessages,
    /// No layer starts a residual block (no stream reset, nothing pushed).
    NoBlocks,
    /// A block start pushes the attention output instead of the layer's
    /// input.
    WrongBlockPushed,
    /// K and V go into the row before `pos` (row 0 at position 0).
    KvRowBefore,
    /// The conv steps read the spare history (two steps old) instead of
    /// the live one.
    ConvReadsSpare,
    /// The FFN controller reads the Q message.
    FfnReadsQMessage,
    /// Every token of a block scales Q and R by the first token's tau.
    BlockTauOfFirst,
    /// A block returning its last row only mixes its first token's output.
    LastRowOfFirst,
}

/// One one-token matvec dispatch of a recorded step
/// ([`DecodeGraph::record_matvecs`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)]
pub struct MvDispatch {
    /// The graph site it belongs to, such as `slot 3 blk.3 attention
    /// projections`: unique within a step.
    pub site: String,
    /// The weight type.
    pub ty: u32,
    /// The kernel dispatched.
    pub kernel: &'static str,
    /// How many matvecs the dispatch runs.
    pub jobs: usize,
}

/// One slot's routing in the last decode step ([`DecodeGraph::last_routes`]).
#[derive(Debug, Clone, Default, PartialEq)]
#[doc(hidden)]
pub struct SlotRoute {
    /// The experts `ik_route` picked, in its order.
    pub ids: Vec<usize>,
    /// Every expert's biased score `sigmoid(logit) + bias`, the order the
    /// router sorts by (computed on the host from the device logits, as
    /// `prefill::PrefillTrace::scores`).
    pub scores: Vec<f32>,
}

/// The decode graph of one model on one Metal device.
#[derive(Debug)]
pub struct DecodeGraph {
    cfg: InklingConfig,
    k: Arc<Kernels>,
    q: Queue,
    model: DevModel,
    s: Scratch,
    cap: usize,
    /// The most tokens one block runs.
    max_block: usize,
    /// The token count of the last block whose encode succeeded (stored
    /// when the command buffer is committed), so [`Self::last_routes`]
    /// finds the last token's router rows in the layout they were written
    /// in. A block that fails to encode commits nothing and changes neither
    /// the rows nor this; one that fails on the GPU leaves partial rows in
    /// its own layout.
    last_tn: AtomicUsize,
    /// The conv history the next block advances, `[slot][stream]`, swapped
    /// with the state's after a block succeeds.
    spare: Mutex<Vec<[Tensor; STREAMS]>>,
    /// Whether [`Self::mv`] records its dispatches into `mv_log`.
    mv_rec: AtomicBool,
    mv_log: Mutex<Vec<MvDispatch>>,
    #[cfg(test)]
    pub(crate) fail: Mutex<Option<FailAt>>,
    #[cfg(test)]
    pub(crate) mutation: Mutex<Option<Mutation>>,
}

const F: usize = 4; // bytes per f32

/// Row `i` of a `[rows][tn][width]` scratch: its token 0. With `tn` 1 this
/// is row `i` of `[rows][width]`.
fn blk(b: &Buffer, i: usize, tn: usize, width: usize) -> At<'_> {
    (b, i * tn * width * F)
}

/// A slot state buffer as an [`At`].
fn at(b: &(Buffer, usize)) -> At<'_> {
    (&b.0, b.1)
}

/// The conv history widths of the four streams: K, V, the attention output
/// and the FFN output.
fn stream_widths(c: &InklingConfig) -> [usize; STREAMS] {
    let kv_w = c.kv_heads * c.head_dim;
    [kv_w, kv_w, c.hidden, c.hidden]
}

/// Every controller of `model` passes the kernels' weight checks
/// (`kernels::ctrl_kernels`) at the config's rank: a model `control` would
/// refuse fails when the graph is built, not at its first step.
fn ctrls_fit(c: &InklingConfig, model: &DevModel) -> Result<()> {
    for (i, l) in model.layers.iter().enumerate() {
        for m in l.ctrl.iter().flat_map(|(mats, _)| mats) {
            ctrl_kernels(m, c.hidden).map_err(|e| err(format!("layer {i}: {e}")))?;
            if m.down.rows != c.gate_rank {
                return Err(err(format!(
                    "layer {i}: a controller of rank {}, the config's is {}",
                    m.down.rows, c.gate_rank
                )));
            }
        }
    }
    Ok(())
}

/// A router of `ty`, `rows` x `cols` must be one a matvec runs, one row per
/// expert over the hidden width: F32 and BF16 take the wide kernel (both
/// real files), `Q8_0` (the tiny quantized test model) the plain one.
fn router_fits(c: &InklingConfig, layer: usize, ty: u32, rows: usize, cols: usize) -> Result<()> {
    if matvec_wide_kernel(ty).is_none() && ty != crate::quant::GGML_Q8_0 {
        return Err(err(format!(
            "layer {layer}: a router of ggml type {ty} has no matvec kernel (F32, BF16 or Q8_0)"
        )));
    }
    if rows != c.experts || cols != c.hidden {
        return Err(err(format!(
            "layer {layer}: a router of {rows} x {cols}, the config's is {} x {}",
            c.experts, c.hidden
        )));
    }
    Ok(())
}

/// Refuses an attention shape the split kernel cannot run (head dim, group,
/// relative width).
fn attention_fits(c: &InklingConfig) -> Result<()> {
    if c.head_dim > ATTN_MAX_HD
        || c.kv_heads == 0
        || !c.heads.is_multiple_of(c.kv_heads)
        || c.heads / c.kv_heads > ATTN_MAX_GROUP
        || c.n_relative > ATTN_MAX_REL
    {
        return Err(err(format!(
            "decode graph: attention of {} heads over {} kv heads, head dim {}, relative width {} is outside the split kernel's limits",
            c.heads, c.kv_heads, c.head_dim, c.n_relative
        )));
    }
    Ok(())
}

impl DecodeGraph {
    /// # Errors
    /// A model of another layer count or without a core layer's
    /// controllers, a controller the kernels refuse (`kernels::ctrl_kernels`)
    /// or of another rank, more depth states than the mix kernel takes, a
    /// context outside the trained one, a `max_block` of 0, scratch sizes
    /// that overflow, an expert count above the grouped kernels' limit
    /// (`GROUP_MAX_EXPERTS`: the grouped scratch is sized for every graph,
    /// so this refusal applies to plain one-token decode too, not only to
    /// blocks), or an allocation failure.
    pub fn new(
        cfg: &InklingConfig,
        model: DevModel,
        dev: &MetalDevice,
        cap: usize,
        max_block: usize,
    ) -> Result<Self> {
        let c = cfg;
        if cap == 0 || cap > c.context_length {
            return Err(err(format!(
                "a context of {cap} positions is outside 1..={}, the trained context",
                c.context_length
            )));
        }
        if max_block == 0 {
            return Err(err(
                "decode graph: blocks of 0 tokens (a block of at least one token)",
            ));
        }
        if model.layers.len() != c.physical_layers
            || model
                .layers
                .iter()
                .enumerate()
                .any(|(i, l)| l.ctrl.is_some() != (c.loop_start..c.loop_end).contains(&i))
        {
            return Err(err(
                "decode graph: the device model does not match the config's layers",
            ));
        }
        ctrls_fit(c, &model)?;
        for (i, l) in model.layers.iter().enumerate() {
            router_fits(c, i, l.router.ty, l.router.rows, l.router.cols)?;
        }
        if c.attn_res_block == 0 {
            return Err(err("decode graph: residual blocks of 0 layers"));
        }
        let blocks = c.physical_layers.div_ceil(c.attn_res_block) + 1;
        if blocks > MIX_MAX_STATES {
            return Err(err(format!(
                "{blocks} depth states exceed the mix kernel's {MIX_MAX_STATES}"
            )));
        }
        attention_fits(c)?;
        let s = Self::scratch(c, &model, dev, max_block)?;
        let cdev = Device::Metal(dev.clone());
        let past = c.conv_len.saturating_sub(1);
        let w = stream_widths(c);
        let spare = (0..c.slots)
            .map(|_| {
                Ok([
                    Tensor::zeros((past, w[0]), DType::F32, &cdev)?,
                    Tensor::zeros((past, w[1]), DType::F32, &cdev)?,
                    Tensor::zeros((past, w[2]), DType::F32, &cdev)?,
                    Tensor::zeros((past, w[3]), DType::F32, &cdev)?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg: c.clone(),
            k: kernels(dev, c.situ_beta, c.situ_linear_beta)?,
            q: Queue::new(dev)?,
            model,
            s,
            cap,
            max_block,
            last_tn: AtomicUsize::new(1),
            spare: Mutex::new(spare),
            mv_rec: AtomicBool::new(false),
            mv_log: Mutex::new(Vec::new()),
            #[cfg(test)]
            fail: Mutex::new(None),
            #[cfg(test)]
            mutation: Mutex::new(None),
        })
    }

    /// The scratch of blocks of up to `mb` tokens, every size checked.
    fn scratch(
        c: &InklingConfig,
        model: &DevModel,
        dev: &MetalDevice,
        mb: usize,
    ) -> Result<Scratch> {
        let n = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| err("decode graph: scratch sizes overflow"))
        };
        let z = |len: usize| zeros_f32(dev, len);
        let (h, q_w, kv_w) = (
            c.hidden,
            n(c.heads, c.head_dim)?,
            n(c.kv_heads, c.head_dim)?,
        );
        let lr = mb.min(LOGIT_ROWS_MAX);
        let mbh = n(mb, h)?;
        let used = n(mb, c.experts_used)?;
        let grouped = mb > 1
            && model.layers.iter().any(|l| {
                matches!(
                    l.gate_up.ty,
                    crate::quant::GGML_Q8_0 | crate::quant::GGML_NVFP4
                )
            });
        Ok(Scratch {
            x: z(mbh)?,
            cur: z(mbh)?,
            ffn_inp: z(mbh)?,
            prelude: z(mbh)?,
            depth: z(n(MIX_MAX_STATES, mbh)?)?,
            bank: z(n(MIX_MAX_STATES, mbh)?)?,
            msgs: z(n(4, mbh)?)?,
            in3: z(n(3, mbh)?)?,
            ctrl: CtrlScratch::new(dev, c.gate_rank, mb)?,
            q: z(n(mb, q_w)?)?,
            kraw: z(n(mb, kv_w)?)?,
            vraw: z(n(mb, kv_w)?)?,
            kd: z(n(mb, n(c.conv_len, c.kv_heads)?)?)?,
            vd: z(n(mb, n(c.conv_len, c.kv_heads)?)?)?,
            r: z(n(mb, n(c.heads, c.n_relative)?)?)?,
            sinks: z(n(mb, c.heads)?)?,
            gate: z(n(mb, q_w)?)?,
            ctx: z(n(mb, q_w)?)?,
            proj: z(mbh)?,
            attn_out: z(mbh)?,
            h: z(mbh)?,
            rlog: z(n(c.slots, n(mb, c.experts)?)?)?,
            ids: z(n(c.slots, used)?)?,
            route_w: z(used)?,
            moe_h: z(n(used, c.expert_ffn)?)?,
            ys: z(n(used, h)?)?,
            moe: z(mbh)?,
            ffn_out: z(mbh)?,
            logits: z(n(lr, c.vocab_padded)?)?,
            part: z(attn_part_floats(mb, c.heads, c.head_dim)?)?,
            kv32: z(n(2, n(mb, kv_w)?)?)?,
            group: if grouped {
                Some(GroupScratch::new(dev, used, c.experts)?)
            } else {
                None
            },
        })
    }

    /// The most tokens one block runs.
    #[must_use]
    pub(crate) fn max_block(&self) -> usize {
        self.max_block
    }

    /// The device layers, for tests that check which kernels a model takes.
    #[cfg(test)]
    pub(crate) fn model_layers(&self) -> &[DevLayer] {
        &self.model.layers
    }

    /// Whether the grouped experts' scratch was allocated.
    #[cfg(test)]
    pub(crate) fn has_group_scratch(&self) -> bool {
        self.s.group.is_some()
    }

    /// How many controller projections the loader narrowed to BF16.
    #[must_use]
    #[doc(hidden)]
    pub fn ctrl_narrowed(&self) -> usize {
        self.model.ctrl_bf16
    }

    /// Whether the weights sit on the whole-file no-copy buffer.
    #[must_use]
    pub fn no_copy(&self) -> bool {
        self.model.no_copy
    }

    #[cfg(test)]
    fn fails_at(&self, at: FailAt) -> bool {
        self.fail.lock().is_ok_and(|f| *f == Some(at))
    }

    #[cfg(test)]
    fn mutated(&self, m: Mutation) -> bool {
        self.mutation.lock().is_ok_and(|f| *f == Some(m))
    }

    fn copy(&self, enc: &Enc, src: At<'_>, dst: At<'_>, n: usize) -> Result<()> {
        ew(&self.k, enc, Ew::Copy, src, src, dst, n)
    }

    /// Every one-token matvec of the graph, the jobs of one site at
    /// `site`: one job takes [`matvec`](crate::kernels::matvec), jobs of
    /// one type one `matvec_multi` call (one dispatch, as on both real
    /// files, or two for a BF16 group only partly vectorisable), jobs of
    /// mixed types one matvec each. The only caller of the matvec kernels
    /// in this module besides [`Self::mv_wide`] (the router), which logs
    /// its own, so a recorded step ([`Self::record_matvecs`]) lists every
    /// one-token matvec dispatch the step encodes.
    fn mv(&self, enc: &Enc, site: std::fmt::Arguments<'_>, jobs: &[MvJob<'_>]) -> Result<()> {
        use crate::kernels::{matvec, matvec_kernel, matvec_multi, matvec_multi_plan};
        let fused = jobs.len() > 1 && jobs.iter().all(|j| j.w.ty == jobs[0].w.ty);
        if self.mv_rec.load(Ordering::Relaxed) {
            let no_kernel = |ty| err(format!("no matvec kernel for ggml type {ty}"));
            let mut ds = Vec::new();
            if fused {
                let ty = jobs[0].w.ty;
                for (kernel, idx) in matvec_multi_plan(jobs).ok_or_else(|| no_kernel(ty))? {
                    ds.push((ty, kernel, idx.len()));
                }
            } else {
                for j in jobs.iter().filter(|j| j.w.rows > 0) {
                    let kernel = matvec_kernel(j.w, j.x.1).ok_or_else(|| no_kernel(j.w.ty))?;
                    ds.push((j.w.ty, kernel, 1));
                }
            }
            let mut log = self
                .mv_log
                .lock()
                .map_err(|_| err("decode graph: matvec log lock poisoned"))?;
            log.extend(ds.into_iter().map(|(ty, kernel, jobs)| MvDispatch {
                site: site.to_string(),
                ty,
                kernel,
                jobs,
            }));
        }
        if fused {
            matvec_multi(&self.k, enc, jobs)
        } else {
            jobs.iter()
                .try_for_each(|j| matvec(&self.k, enc, j.w, j.x, j.y, 1))
        }
    }

    /// A few-row matvec (the router) of `tn` tokens through the wide
    /// kernel, whose per-token result does not depend on the token count; a
    /// type without one (`Q8_0`, accepted at build by `router_fits`) goes
    /// through [`Self::mv`] for one token and [`matmul_small`] (the same
    /// bits per token) for more. One token is logged like [`Self::mv`]'s
    /// dispatches; a block records nothing.
    fn mv_wide(
        &self,
        enc: &Enc,
        site: std::fmt::Arguments<'_>,
        j: &MvJob<'_>,
        tn: usize,
    ) -> Result<()> {
        if tn > 1 {
            return if matvec_wide_kernel(j.w.ty).is_some() {
                matvec_wide(&self.k, enc, j.w, j.x, j.y, tn)
            } else {
                matmul_small(&self.k, enc, j.w, j.x, j.y, tn)
            };
        }
        if matvec_wide_kernel(j.w.ty).is_none() {
            let job = MvJob {
                w: j.w,
                x: j.x,
                y: j.y,
            };
            return self.mv(enc, site, &[job]);
        }
        if self.mv_rec.load(Ordering::Relaxed) && j.w.rows > 0 {
            let kernel = matvec_wide_kernel(j.w.ty)
                .ok_or_else(|| err(format!("no wide matvec kernel for ggml type {}", j.w.ty)))?;
            self.mv_log
                .lock()
                .map_err(|_| err("decode graph: matvec log lock poisoned"))?
                .push(MvDispatch {
                    site: site.to_string(),
                    ty: j.w.ty,
                    kernel,
                    jobs: 1,
                });
        }
        matvec_wide(&self.k, enc, j.w, j.x, j.y, 1)
    }

    /// Turns the recording of one-token matvec dispatches on or off: while
    /// on, each step the graph encodes replaces the record with its own
    /// dispatches ([`Self::recorded_matvecs`]); a block of more than one
    /// token leaves the record empty (its products are tiled). A guard
    /// against a quiet fallback to a slower kernel; off by default.
    ///
    /// # Errors
    /// A poisoned record lock.
    #[doc(hidden)]
    pub fn record_matvecs(&self, on: bool) -> Result<()> {
        self.mv_log
            .lock()
            .map_err(|_| err("decode graph: matvec log lock poisoned"))?
            .clear();
        self.mv_rec.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// Every one-token matvec dispatch of the last step encoded while
    /// recording, in encoding order (empty when none was).
    ///
    /// # Errors
    /// A poisoned record lock.
    #[doc(hidden)]
    pub fn recorded_matvecs(&self) -> Result<Vec<MvDispatch>> {
        Ok(self
            .mv_log
            .lock()
            .map_err(|_| err("decode graph: matvec log lock poisoned"))?
            .clone())
    }

    /// Every slot's routing for the last token of the last block run (the
    /// token of the last step), indexed by slot, read back from the per-slot
    /// router rows the block leaves on the device (zeros before the first
    /// step). For the real-file gates that check the decode graph's expert
    /// choices against the scalar reference (`session_oracle.rs`); not used
    /// on the decode path.
    ///
    /// # Errors
    /// A poisoned lock, or a slot schedule that does not fit the buffers.
    #[doc(hidden)]
    pub fn last_routes(&self) -> Result<Vec<SlotRoute>> {
        let c = &self.cfg;
        // a block holds this lock until its command buffer has completed
        let _guard = self
            .spare
            .lock()
            .map_err(|_| err("decode graph: spare conv lock poisoned"))?;
        let tn = self.last_tn.load(Ordering::Relaxed);
        let mut out = vec![SlotRoute::default(); c.slots];
        for step in crate::slots::schedule(c) {
            let l = &self.model.layers[step.phys];
            let bias = match &l.exp_bias {
                Some(b) if b.off % F == 0 => read_f32(&b.buf, b.off / F, b.len)?,
                Some(_) => return Err(err("a router bias at an unaligned offset")),
                None => Vec::new(),
            };
            // the slot's last token: row `slot * tn + tn - 1`
            let last = (step.slot * tn + tn).saturating_sub(1);
            let logits = read_f32(&self.s.rlog, last * c.experts, c.experts)?;
            let ids = read_f32(&self.s.ids, last * c.experts_used, c.experts_used)?;
            let r = out
                .get_mut(step.slot)
                .ok_or_else(|| err(format!("slot {} past the slot count", step.slot)))?;
            r.ids = ids
                .iter()
                .map(|v| usize::try_from(v.to_bits()).map_err(|_| err("expert id past usize")))
                .collect::<Result<_>>()?;
            r.scores = logits
                .iter()
                .enumerate()
                .map(|(i, x)| sigmoid(*x) + bias.get(i).copied().unwrap_or(0.0))
                .collect();
        }
        Ok(out)
    }

    /// The attention projections of layer `l` from its three normed inputs
    /// `ins` (Q, K, V), the K and V dynamic tap projections last when the
    /// layer has them.
    fn proj_jobs<'a>(&'a self, l: &'a DevLayer, ins: [At<'a>; 3]) -> Vec<MvJob<'a>> {
        let s = &self.s;
        let [in0, in1, in2] = ins;
        let mut jobs = vec![
            MvJob {
                w: &l.wq,
                x: in0,
                y: (&s.q, 0),
            },
            MvJob {
                w: &l.wk,
                x: in1,
                y: (&s.kraw, 0),
            },
            MvJob {
                w: &l.wv,
                x: in2,
                y: (&s.vraw, 0),
            },
            MvJob {
                w: &l.wrel,
                x: in0,
                y: (&s.r, 0),
            },
            MvJob {
                w: &l.wsink,
                x: in0,
                y: (&s.sinks, 0),
            },
            MvJob {
                w: &l.wgate,
                x: in0,
                y: (&s.gate, 0),
            },
        ];
        if let (Some(pk), Some(pv)) = (&l.kconv_proj, &l.vconv_proj) {
            jobs.push(MvJob {
                w: pk,
                x: in1,
                y: (&s.kd, 0),
            });
            jobs.push(MvJob {
                w: pv,
                x: in2,
                y: (&s.vd, 0),
            });
        }
        jobs
    }

    /// One token at `st.pos` from its raw embedding row: a block of one.
    ///
    /// # Errors
    /// As [`Self::step_block`].
    pub fn step(&self, st: &mut DevState, embed: &[f32]) -> Result<Vec<f32>> {
        self.step_block(st, embed, 1, true)?
            .pop()
            .ok_or_else(|| err("decode step: no logits"))
    }

    /// `tn` tokens at `st.pos ..` from their raw embedding rows (`tn *
    /// hidden` floats) in one command buffer: every token's logits when
    /// `all` (at most [`LOGIT_ROWS_MAX`] tokens), else the last token's.
    /// Every kernel computes each token with its one-token arithmetic, so a
    /// token's logits and state equal those of single steps (the grouped
    /// NVFP4 experts are the exception, see the module doc).
    ///
    /// # Errors
    /// A block of 0 or more than [`Self::max_block`] tokens, more rows of
    /// logits than [`LOGIT_ROWS_MAX`], embedding rows of another size, a
    /// block past the context, a state on another device or of another
    /// shape, or a GPU failure. On every error the state's position and conv
    /// history are as before the call (K/V rows past `st.pos` may hold
    /// partial work, which the next block there overwrites).
    pub(crate) fn step_block(
        &self,
        st: &mut DevState,
        embeds: &[f32],
        tn: usize,
        all: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        if tn == 0 || tn > self.max_block {
            return Err(err(format!(
                "a block of {tn} tokens is outside 1..={}",
                self.max_block
            )));
        }
        if all && tn > LOGIT_ROWS_MAX {
            return Err(err(format!(
                "a block of {tn} tokens cannot return more than {LOGIT_ROWS_MAX} logit rows"
            )));
        }
        let end = st
            .pos
            .checked_add(tn)
            .ok_or_else(|| err("decode block: position overflows"))?;
        if end > st.cap || end > self.cap {
            let (s, v) = if tn == 1 { ("", "is") } else { ("s", "are") };
            return Err(err(format!(
                "{tn} token{s} at position {} {v} past the context of {}",
                st.pos,
                st.cap.min(self.cap)
            )));
        }
        if Some(embeds.len()) != tn.checked_mul(c.hidden) {
            return Err(err(format!(
                "decode block: {} embedding floats for {tn} rows of {}",
                embeds.len(),
                c.hidden
            )));
        }
        self.check_shapes(st)?;
        let mut spare = self
            .spare
            .lock()
            .map_err(|_| err("decode graph: spare conv lock poisoned"))?;
        // the state must live on the graph's device, or the swap would mix
        // devices (checked on every tensor before anything runs)
        let gdev = spare
            .first()
            .map(|s| s[0].device())
            .ok_or_else(|| err("decode graph: no slots"))?;
        if st
            .k
            .iter()
            .chain(&st.v)
            .chain(st.conv.iter().flatten())
            .any(|t| !t.device().same_device(gdev))
        {
            return Err(err("decode step: a state tensor is on another device"));
        }
        self.run_block(st, embeds, tn, all, &mut spare)
    }

    /// Every slot's K, V and conv tensors have the graph's shapes, and K
    /// and V the state's cache type.
    fn check_shapes(&self, st: &DevState) -> Result<()> {
        let c = &self.cfg;
        let kv_w = c.kv_heads * c.head_dim;
        let past = c.conv_len.saturating_sub(1);
        let w = stream_widths(c);
        let kv_dtype = match st.kv {
            KvType::F32 => DType::F32,
            KvType::F16 => DType::F16,
        };
        if st.k.len() != c.slots || st.v.len() != c.slots || st.conv.len() != c.slots {
            return Err(err("decode step: a state of another slot count"));
        }
        for i in 0..c.slots {
            for t in [&st.k[i], &st.v[i]] {
                if t.dims2()? != (st.cap, kv_w) {
                    return Err(err(format!("decode step: slot {i} K/V of another shape")));
                }
                if t.dtype() != kv_dtype {
                    return Err(err(format!("decode step: slot {i} K/V of another dtype")));
                }
            }
            for (j, t) in st.conv[i].iter().enumerate() {
                if t.dims2()? != (past, w[j]) {
                    return Err(err(format!(
                        "decode step: slot {i} conv stream {j} of another shape"
                    )));
                }
            }
        }
        Ok(())
    }

    /// The block after its checks: encode, run, read the logits, commit.
    fn run_block(
        &self,
        st: &mut DevState,
        embeds: &[f32],
        tn: usize,
        all: bool,
        spare: &mut Vec<[Tensor; STREAMS]>,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let t0 = prof::on().then(std::time::Instant::now);
        // candle work on the state (a prefill, a restore) must land first
        if let Some(t) = st.k.first() {
            t.device().synchronize()?;
        }
        if let Some(t) = t0 {
            prof::add("decode step", "1 candle sync", prof::since(t));
        }
        let bufs: Vec<SlotBufs> = (0..c.slots)
            .map(|i| {
                Ok(SlotBufs {
                    k: tensor_bytes_at(&st.k[i])?,
                    v: tensor_bytes_at(&st.v[i])?,
                    conv: [
                        tensor_at(&spare[i][0])?,
                        tensor_at(&spare[i][1])?,
                        tensor_at(&spare[i][2])?,
                        tensor_at(&spare[i][3])?,
                    ],
                })
            })
            .collect::<Result<_>>()?;
        let live: Vec<[(Buffer, usize); STREAMS]> = (0..c.slots)
            .map(|i| {
                Ok([
                    tensor_at(&st.conv[i][0])?,
                    tensor_at(&st.conv[i][1])?,
                    tensor_at(&st.conv[i][2])?,
                    tensor_at(&st.conv[i][3])?,
                ])
            })
            .collect::<Result<_>>()?;
        write_f32(&self.s.x, 0, embeds)?;
        if let Some(t) = t0 {
            prof::add("decode step", "2 sync+bind+write", prof::since(t));
        }
        let (pos, kv) = (st.pos, st.kv);
        prof::set_scope("decode");
        self.q.run(|enc| {
            self.encode(enc, &bufs, &live, pos, tn, all, kv)?;
            // the queue commits once the encode succeeded, so the router
            // rows are laid out for `tn` tokens from here on. An encode
            // failure commits nothing and leaves the previous block's rows
            // and layout; a GPU error after the commit leaves partial rows
            // in the new layout
            self.last_tn.store(tn, Ordering::Relaxed);
            prof::set_scope("decode");
            Ok(())
        })?;
        if let Some(t) = t0 {
            prof::add("decode step", "3 ..run done", prof::since(t));
        }
        #[cfg(test)]
        if self.fails_at(FailAt::AfterRun) {
            return Err(err("decode step: injected failure after the run"));
        }
        let rows = if all { tn } else { 1 };
        let flat = read_f32(&self.s.logits, 0, rows * c.vocab_padded)?;
        let logits: Vec<Vec<f32>> = flat
            .chunks(c.vocab_padded)
            .map(|r| r[..c.vocab].to_vec())
            .collect();
        if let Some(t) = t0 {
            prof::add("decode step", "4 ..logits read (step wall)", prof::since(t));
        }
        // nothing below can fail: commit the advanced history and the tokens
        std::mem::swap(&mut st.conv, spare);
        st.pos += tn;
        Ok(logits)
    }

    /// The short conv of `tn` tokens, reading the live history `hin` and
    /// writing the advanced one to the spare `hout`: one token through
    /// `conv_step` (D1's kernel), more through `conv_block` (the same
    /// arithmetic per token).
    #[expect(clippy::too_many_arguments, reason = "one conv's operands")]
    fn conv(
        &self,
        enc: &Enc,
        tn: usize,
        x: At<'_>,
        hin: &(Buffer, usize),
        hout: &(Buffer, usize),
        taps: At<'_>,
        dynamic: Option<(At<'_>, usize)>,
        y: At<'_>,
        channels: usize,
    ) -> Result<()> {
        let n_conv = self.cfg.conv_len;
        if tn == 1 {
            conv_step(
                &self.k,
                enc,
                x,
                at(hin),
                Some(at(hout)),
                taps,
                dynamic,
                y,
                channels,
                n_conv,
            )
        } else {
            conv_block(
                &self.k,
                enc,
                x,
                at(hin),
                at(hout),
                taps,
                dynamic,
                y,
                channels,
                n_conv,
                tn,
            )
        }
    }

    /// `clip_rows` over `taus.len()` tokens of `heads` rows of `width`, each
    /// token with its own tau: one dispatch per run of equal taus (one on
    /// SWA layers and below the log-scale floor).
    #[expect(
        clippy::too_many_arguments,
        reason = "clip_rows' operands and the taus"
    )]
    fn clip_tau(
        &self,
        enc: &Enc,
        x: At<'_>,
        scale: Option<At<'_>>,
        width: usize,
        heads: usize,
        threshold: f32,
        taus: &[f32],
    ) -> Result<()> {
        let mut t = 0;
        while t < taus.len() {
            let mut e = t + 1;
            while e < taus.len() && taus[e].to_bits() == taus[t].to_bits() {
                e += 1;
            }
            let off = x.1 + t * heads * width * F;
            clip_rows(
                &self.k,
                enc,
                (x.0, off),
                scale,
                width,
                (e - t) * heads,
                heads,
                threshold,
                taus[t],
            )?;
            t = e;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the slot schedule of RefModel::forward in one place"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's buffers, position, size, output and cache type"
    )]
    fn encode(
        &self,
        enc: &Enc,
        bufs: &[SlotBufs],
        live: &[[(Buffer, usize); STREAMS]],
        pos: usize,
        tn: usize,
        all: bool,
        kv: KvType,
    ) -> Result<()> {
        let (c, k, s, m) = (&self.cfg, &*self.k, &self.s, &self.model);
        let h = c.hidden;
        let th = tn * h;
        if self.mv_rec.load(Ordering::Relaxed) {
            self.mv_log
                .lock()
                .map_err(|_| err("decode graph: matvec log lock poisoned"))?
                .clear();
        }
        prof::set_scope("d embed norm");
        rms_norm(
            k,
            enc,
            (&s.x, 0),
            Some(m.tok_norm.at()),
            (&s.cur, 0),
            h,
            tn,
            c.rms_eps,
        )?;
        let mut nb = 0usize;
        let step0 = |ip: usize| Step {
            slot: ip,
            phys: ip,
            ip,
            pass: 0,
        };
        for ip in 0..c.loop_start {
            self.layer(enc, bufs, live, step0(ip), &mut nb, false, pos, tn, kv)?;
        }
        self.copy(enc, (&s.cur, 0), (&s.prelude, 0), th)?;
        let prelude_nb = nb;
        for pass in 0..c.passes {
            let mut nbank = 0;
            if pass > 0 {
                // the bank: the previous pass's blocks after the prelude's
                // and the first core block (`refmodel::pass_bank`), then its
                // output
                let first = prelude_nb + 1;
                #[cfg(test)]
                let first = if self.mutated(Mutation::BankFirst) {
                    prelude_nb
                } else {
                    first
                };
                if nb < first {
                    return Err(err(format!(
                        "the previous pass left {nb} blocks, but the bank skips the prelude's {prelude_nb} and the first core block"
                    )));
                }
                prof::set_scope("d bank");
                for i in first..nb {
                    self.copy(
                        enc,
                        blk(&s.depth, i, tn, h),
                        blk(&s.bank, i - first, tn, h),
                        th,
                    )?;
                }
                nbank = nb - first;
                self.copy(enc, (&s.cur, 0), blk(&s.bank, nbank, tn, h), th)?;
                nbank += 1;
                self.copy(enc, (&s.prelude, 0), (&s.cur, 0), th)?;
                nb = prelude_nb;
            }
            for ip in c.loop_start..c.loop_end {
                if pass > 0 {
                    let Some((_, q)) = &m.layers[ip].ctrl else {
                        return Err(err(format!("core layer {ip} has no message queries")));
                    };
                    prof::set_scope("d msg mix");
                    mix_tokens(
                        k,
                        enc,
                        (&s.bank, 0),
                        nbank,
                        th,
                        q.at(),
                        4,
                        (&s.msgs, 0),
                        h,
                        tn,
                    )?;
                }
                let step = Step {
                    slot: slot_of(c, pass, ip)?,
                    phys: ip,
                    ip,
                    pass,
                };
                self.layer(enc, bufs, live, step, &mut nb, pass > 0, pos, tn, kv)?;
            }
        }
        for ip in c.loop_end..c.physical_layers {
            self.layer(enc, bufs, live, step0(ip), &mut nb, false, pos, tn, kv)?;
        }
        prof::set_scope("d out mix+norm");
        self.copy(enc, (&s.cur, 0), blk(&s.depth, nb, tn, h), th)?;
        // every token's output for a verify, the last one's for a prefill
        let (t0, rows) = if all { (0, tn) } else { (tn - 1, 1) };
        #[cfg(test)]
        let t0 = if self.mutated(Mutation::LastRowOfFirst) {
            0
        } else {
            t0
        };
        mix_tokens(
            k,
            enc,
            (&s.depth, t0 * h * F),
            nb + 1,
            th,
            m.out_res_query.at(),
            1,
            (&s.h, 0),
            h,
            rows,
        )?;
        rms_norm(
            k,
            enc,
            (&s.h, 0),
            Some(m.out_norm.at()),
            (&s.h, 0),
            h,
            rows,
            c.rms_eps,
        )?;
        prof::set_scope("d lm head");
        let head = MvJob {
            w: &m.output,
            x: (&s.h, 0),
            y: (&s.logits, 0),
        };
        if tn == 1 {
            self.mv(enc, format_args!("output"), &[head])?;
        } else {
            matmul_small(k, enc, head.w, head.x, head.y, rows)?;
        }
        // a cap of 0 means no cap, as in llama.cpp `build_output`
        if c.softcap != 0.0 {
            ew(
                k,
                enc,
                Ew::Softcap(c.softcap),
                (&s.logits, 0),
                (&s.logits, 0),
                (&s.logits, 0),
                rows * c.vocab_padded,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one function per llama.cpp build_layer, as reflayer::layer"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's state, schedule step, size and cache type"
    )]
    fn layer(
        &self,
        enc: &Enc,
        bufs: &[SlotBufs],
        live: &[[(Buffer, usize); STREAMS]],
        step: Step,
        nb: &mut usize,
        msgs: bool,
        pos: usize,
        tn: usize,
        kv: KvType,
    ) -> Result<()> {
        let (c, k, s) = (&self.cfg, &*self.k, &self.s);
        let l: &DevLayer = &self.model.layers[step.phys];
        let sb = bufs
            .get(step.slot)
            .ok_or_else(|| err(format!("no state for slot {}", step.slot)))?;
        let lv = live
            .get(step.slot)
            .ok_or_else(|| err(format!("no live conv history for slot {}", step.slot)))?;
        #[cfg(test)]
        let lv = if self.mutated(Mutation::ConvReadsSpare) {
            &sb.conv
        } else {
            lv
        };
        let (h, heads, kvh, hd, n_rel) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.n_relative);
        let (q_w, kv_w, th) = (heads * hd, kvh * hd, tn * h);
        let b3 = |i: usize| blk(&s.in3, i, tn, h);

        #[cfg(test)]
        if self.fails_at(FailAt::Encode) && step.slot == c.slots / 2 {
            return Err(err("decode step: injected failure while encoding"));
        }

        // attention inputs. The layer input `cur` is not written before the
        // residual at the end, so it is llama.cpp's inpSA. Mix (all but
        // layer 0) straight into the input rows, then messages and norms.
        prof::set_scope("d attn in mix");
        let shared_norm = l.swa && !msgs;
        #[cfg(test)]
        let shared_norm =
            shared_norm || (l.swa && self.mutated(Mutation::SwaSharedNormWithMessages));
        if let Some(qs) = &l.attn_res_query {
            self.copy(enc, (&s.cur, 0), blk(&s.depth, *nb, tn, h), th)?;
            let nq = if l.swa { 1 } else { 3 };
            mix_tokens(
                k,
                enc,
                (&s.depth, 0),
                *nb + 1,
                th,
                qs.at(),
                nq,
                (&s.in3, 0),
                h,
                tn,
            )?;
        } else {
            self.copy(enc, (&s.cur, 0), b3(0), th)?;
        }
        // one mixed row feeds Q, K and V on SWA layers and layer 0: three
        // copies of it unless a single shared norm serves all three
        if !shared_norm && (l.swa || l.attn_res_query.is_none()) {
            self.copy(enc, b3(0), b3(1), th)?;
            self.copy(enc, b3(0), b3(2), th)?;
        }
        let ctrl = if msgs {
            let Some((mats, _)) = &l.ctrl else {
                return Err(err(format!("layer {} has no controllers", step.phys)));
            };
            Some(mats)
        } else {
            None
        };
        prof::set_scope("d control");
        if let Some(mats) = ctrl {
            for (j, mat) in mats.iter().enumerate().take(3) {
                control(
                    k,
                    enc,
                    mat,
                    &s.ctrl,
                    b3(j),
                    blk(&s.msgs, j, tn, h),
                    b3(j),
                    h,
                    tn,
                )?;
            }
        }
        prof::set_scope("d norms");
        let ins = if shared_norm {
            rms_norm(
                k,
                enc,
                b3(0),
                Some(l.norms[0].at()),
                b3(0),
                h,
                tn,
                c.rms_eps,
            )?;
            [b3(0); 3]
        } else {
            for j in 0..3 {
                rms_norm(
                    k,
                    enc,
                    b3(j),
                    Some(l.norms[j].at()),
                    b3(j),
                    h,
                    tn,
                    c.rms_eps,
                )?;
            }
            [b3(0), b3(1), b3(2)]
        };

        // projections (fused in one dispatch for one token, token-tiled for
        // a block), convs (dynamic taps on full attention)
        prof::set_scope("d attn proj");
        let jobs = self.proj_jobs(l, ins);
        if tn == 1 {
            self.mv(
                enc,
                format_args!("slot {} blk.{} attention projections", step.slot, step.phys),
                &jobs,
            )?;
        } else {
            for j in &jobs {
                matmul_small(k, enc, j.w, j.x, j.y, tn)?;
            }
        }
        let (kd, vd) = if l.kconv_proj.is_some() && l.vconv_proj.is_some() {
            (Some(((&s.kd, 0), kvh)), Some(((&s.vd, 0), kvh)))
        } else {
            (None, None)
        };
        // K and V of positions pos .. pos + tn go through the conv straight
        // into cache rows `pos ..`, where their clip and norm then run in
        // place. An f16 cache: the conv, clip and norm run on f32 rows in
        // `kv32`, then one rounding each into the cache rows (below, before
        // the attention)
        let kv_row = pos;
        #[cfg(test)]
        let kv_row = if self.mutated(Mutation::KvRowBefore) {
            pos.saturating_sub(1)
        } else {
            kv_row
        };
        let (k_at, v_at) = match kv {
            KvType::F32 => (
                (&sb.k.0, sb.k.1 + kv_row * kv_w * F),
                (&sb.v.0, sb.v.1 + kv_row * kv_w * F),
            ),
            KvType::F16 => ((&s.kv32, 0), (&s.kv32, tn * kv_w * F)),
        };
        prof::set_scope("d conv");
        self.conv(
            enc,
            tn,
            (&s.kraw, 0),
            &lv[0],
            &sb.conv[0],
            l.k_conv.at(),
            kd,
            k_at,
            kv_w,
        )?;
        self.conv(
            enc,
            tn,
            (&s.vraw, 0),
            &lv[1],
            &sb.conv[1],
            l.v_conv.at(),
            vd,
            v_at,
            kv_w,
        )?;

        // clips, the V norm, tau of each token's position on full attention
        prof::set_scope("d clip+vnorm");
        let taus: Vec<f32> = (0..tn)
            .map(|t| {
                if l.swa {
                    1.0
                } else {
                    tau(pos + t, c.log_scale_floor, c.log_scale_alpha)
                }
            })
            .collect();
        #[cfg(test)]
        let taus = if self.mutated(Mutation::NoTau) {
            vec![1.0; tn]
        } else if self.mutated(Mutation::BlockTauOfFirst) {
            vec![taus[0]; tn]
        } else {
            taus
        };
        self.clip_tau(
            enc,
            (&s.q, 0),
            Some(l.q_clip.at()),
            hd,
            heads,
            c.qk_clip,
            &taus,
        )?;
        clip_rows(k, enc, k_at, None, hd, tn * kvh, kvh, c.qk_clip, 1.0)?;
        rms_norm(k, enc, v_at, None, v_at, hd, tn * kvh, c.rms_eps)?;
        self.clip_tau(
            enc,
            (&s.r, 0),
            Some(l.rel_clip.at()),
            n_rel,
            heads,
            c.relative_clip,
            &taus,
        )?;
        if kv == KvType::F16 {
            let hb = kv.bytes();
            to_f16(
                k,
                enc,
                k_at,
                (&sb.k.0, sb.k.1 + kv_row * kv_w * hb),
                tn * kv_w,
            )?;
            to_f16(
                k,
                enc,
                v_at,
                (&sb.v.0, sb.v.1 + kv_row * kv_w * hb),
                tn * kv_w,
            )?;
        }

        let extent = if l.swa {
            c.sliding_window
        } else {
            c.relative_extent
        };
        let a = AttnBlockArgs {
            q: (&s.q, 0),
            k: at(&sb.k),
            v: at(&sb.v),
            r: (&s.r, 0),
            sinks: (&s.sinks, 0),
            table: l.rel_bias.at(),
            part: (&s.part, 0),
            out: (&s.ctx, 0),
        };
        prof::set_scope("d attention");
        attn_block(
            k,
            enc,
            &a,
            pos,
            tn,
            heads,
            kvh,
            hd,
            n_rel,
            extent,
            l.swa.then_some(c.sliding_window),
            kv,
        )?;

        // gate, output projection, post conv
        prof::set_scope("d gate");
        ew(
            k,
            enc,
            Ew::SigmoidMul,
            (&s.ctx, 0),
            (&s.gate, 0),
            (&s.ctx, 0),
            tn * q_w,
        )?;
        prof::set_scope("d attn proj");
        let wo = MvJob {
            w: &l.wo,
            x: (&s.ctx, 0),
            y: (&s.proj, 0),
        };
        if tn == 1 {
            self.mv(
                enc,
                format_args!("slot {} blk.{} attn_output", step.slot, step.phys),
                &[wo],
            )?;
        } else {
            matmul_small(k, enc, wo.w, wo.x, wo.y, tn)?;
        }
        prof::set_scope("d conv");
        self.conv(
            enc,
            tn,
            (&s.proj, 0),
            &lv[2],
            &sb.conv[2],
            l.post_conv.at(),
            None,
            (&s.attn_out, 0),
            h,
        )?;

        // residual blocks: the first layer of a block starts a new stream,
        // and the layer's input joins the bank
        prof::set_scope("d residual");
        let starts_block = step.ip.is_multiple_of(c.attn_res_block);
        #[cfg(test)]
        let starts_block = starts_block && !self.mutated(Mutation::NoBlocks);
        if starts_block {
            let pushed = &s.cur;
            #[cfg(test)]
            let pushed = if self.mutated(Mutation::WrongBlockPushed) {
                &s.attn_out
            } else {
                pushed
            };
            self.copy(enc, (pushed, 0), blk(&s.depth, *nb, tn, h), th)?;
            *nb += 1;
            self.copy(enc, (&s.attn_out, 0), (&s.ffn_inp, 0), th)?;
        } else {
            ew(
                k,
                enc,
                Ew::Add,
                (&s.cur, 0),
                (&s.attn_out, 0),
                (&s.ffn_inp, 0),
                th,
            )?;
        }

        // FFN input: mix, messages, norm
        prof::set_scope("d ffn in mix");
        self.copy(enc, (&s.ffn_inp, 0), blk(&s.depth, *nb, tn, h), th)?;
        mix_tokens(
            k,
            enc,
            (&s.depth, 0),
            *nb + 1,
            th,
            l.ffn_res_query.at(),
            1,
            (&s.h, 0),
            h,
            tn,
        )?;
        prof::set_scope("d control");
        if let Some(mats) = ctrl {
            let m_row = 3;
            #[cfg(test)]
            let m_row = if self.mutated(Mutation::FfnReadsQMessage) {
                0
            } else {
                m_row
            };
            control(
                k,
                enc,
                &mats[3],
                &s.ctrl,
                (&s.h, 0),
                blk(&s.msgs, m_row, tn, h),
                (&s.h, 0),
                h,
                tn,
            )?;
        }
        prof::set_scope("d norms");
        rms_norm(
            k,
            enc,
            (&s.h, 0),
            Some(l.ffn_norm.at()),
            (&s.h, 0),
            h,
            tn,
            c.rms_eps,
        )?;

        // router on the GPU, routed experts (grouped by expert for a block of
        // Q8_0 or NVFP4 experts), post conv, residual; the slot's own router
        // rows, kept after the block (`last_routes`)
        prof::set_scope("d router");
        let rlog = blk(&s.rlog, step.slot, tn, c.experts);
        let ids = blk(&s.ids, step.slot, tn, c.experts_used);
        self.mv_wide(
            enc,
            format_args!("slot {} blk.{} router", step.slot, step.phys),
            &MvJob {
                w: &l.router,
                x: (&s.h, 0),
                y: rlog,
            },
            tn,
        )?;
        route(
            k,
            enc,
            rlog,
            l.exp_bias.as_ref().map(super::devweights::DevVec::at),
            ids,
            (&s.route_w, 0),
            c.experts,
            c.experts_used,
            c.weights_scale,
            tn,
        )?;
        let ma = MoeArgs {
            x: (&s.h, 0),
            ids,
            route: (&s.route_w, 0),
            h: (&s.moe_h, 0),
            ys: (&s.ys, 0),
            out: (&s.moe, 0),
        };
        prof::set_scope(if l.gate_up.ty == crate::quant::GGML_BF16 {
            "d moe (bf16)"
        } else {
            "d moe"
        });
        let grouped = tn > 1
            && matches!(
                l.gate_up.ty,
                crate::quant::GGML_Q8_0 | crate::quant::GGML_NVFP4
            );
        if grouped {
            let gs = s.group.as_ref().ok_or_else(|| {
                err(format!(
                    "layer {}: a block of grouped experts without the grouped scratch",
                    step.phys
                ))
            })?;
            moe_grouped(
                k,
                enc,
                &l.gate_up,
                &l.down,
                &ma,
                gs,
                tn,
                c.experts_used,
                c.situ_beta,
                c.situ_linear_beta,
            )?;
        } else {
            moe_slots(
                k,
                enc,
                &l.gate_up,
                &l.down,
                &ma,
                tn,
                c.experts_used,
                c.situ_beta,
                c.situ_linear_beta,
            )?;
        }
        prof::set_scope("d conv");
        self.conv(
            enc,
            tn,
            (&s.moe, 0),
            &lv[3],
            &sb.conv[3],
            l.ffn_post_conv.at(),
            None,
            (&s.ffn_out, 0),
            h,
        )?;
        prof::set_scope("d residual");
        ew(
            k,
            enc,
            Ew::Add,
            (&s.ffn_inp, 0),
            (&s.ffn_out, 0),
            (&s.cur, 0),
            th,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmodel::tiny_model_cfg;

    #[test]
    fn the_graph_refuses_a_router_no_matvec_kernel_can_run() {
        let c = tiny_model_cfg();
        let (e, h) = (c.experts, c.hidden);
        assert!(router_fits(&c, 0, crate::quant::GGML_F32, e, h).is_ok());
        assert!(router_fits(&c, 0, crate::quant::GGML_BF16, e, h).is_ok());
        assert!(router_fits(&c, 0, crate::quant::GGML_Q8_0, e, h).is_ok());
        for (ty, rows, cols, want) in [
            (crate::quant::GGML_NVFP4, e, h, "no matvec kernel"),
            (crate::quant::GGML_F32, e + 1, h, "the config's"),
            (crate::quant::GGML_F32, e, h + 1, "the config's"),
        ] {
            let m = router_fits(&c, 3, ty, rows, cols).unwrap_err().0;
            assert!(m.contains("layer 3") && m.contains(want), "{m}");
        }
    }

    #[test]
    fn the_graph_refuses_an_attention_the_split_kernel_cannot_run() {
        assert!(attention_fits(&tiny_model_cfg()).is_ok());
        let bad: [fn(&mut InklingConfig); 5] = [
            |c| c.head_dim = ATTN_MAX_HD + 1,
            |c| c.kv_heads = 0,
            |c| c.kv_heads = 3,
            |c| (c.heads, c.kv_heads) = (5 * 2, 2),
            |c| c.n_relative = ATTN_MAX_REL + 1,
        ];
        for (i, f) in bad.into_iter().enumerate() {
            let mut c = tiny_model_cfg();
            f(&mut c);
            let e = attention_fits(&c).unwrap_err().0;
            assert!(e.contains("split kernel"), "case {i}: {e}");
        }
    }
}
