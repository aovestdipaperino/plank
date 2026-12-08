//! The Metal backend: the candle prefill for chunks of two or more tokens,
//! the decode graph for single tokens, both over one [`DevState`].

use candle_core::Device;
use flint_engine::file::GgufFile;
use objc2_metal::MTLDevice as _;

use crate::config::InklingConfig;
use crate::decode::DecodeGraph;
use crate::devweights::DevModel;
use crate::prefill::{DenseMode, DevState, KvType, PREFILL_CHUNK, PrefillModel};
use crate::reflayer0::{GgufSource, embed_rows};
use crate::session::{Backend, CHECKPOINT_EVERY, VERIFY_MAX};
use crate::state::ConvSnapshot;
use crate::{Result, err};

/// The largest finite f16.
const F16_MAX: f32 = 65504.0;

/// The K/V cache a session of `cap` positions allocates up front.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBytes {
    /// One slot's K (or V) buffer: `cap * kv_heads * head_dim * b`, `b`
    /// the bytes per cached value (4, or 2 for an f16 cache).
    pub per_buffer: u64,
    /// Every slot's K and V: `cap * per_position`.
    pub total: u64,
    /// `slots * 2 * kv_heads * head_dim * b`: 393,216 bytes on
    /// Inkling-2-Mini (48 slots, 8 KV heads of 128, f32), 196,608 f16.
    pub per_position: u64,
}

/// The K/V bytes of a `cap`-position cache of this process's cache type
/// (`KvType::from_env`: f32, or f16 with `INKLING_KV_F16=1`, which halves
/// it), every product checked. [`MetalBackend::new`] sizes its cache the
/// same way.
///
/// # Errors
/// A product that overflows `u64` (a hostile config or `cap`).
pub fn kv_bytes(c: &InklingConfig, cap: usize) -> Result<KvBytes> {
    kv_bytes_for(c, cap, KvType::from_env())
}

/// [`kv_bytes`] for an explicit cache element type.
///
/// # Errors
/// A product that overflows `u64`.
pub(crate) fn kv_bytes_for(c: &InklingConfig, cap: usize, kv: KvType) -> Result<KvBytes> {
    let overflow = || err(format!("a K/V cache of {cap} positions overflows"));
    let w = |n: usize| u64::try_from(n).map_err(|_| overflow());
    let row = w(c.kv_heads)?
        .checked_mul(w(c.head_dim)?)
        .and_then(|n| n.checked_mul(u64::try_from(kv.bytes()).ok()?))
        .ok_or_else(overflow)?;
    let per_position = row
        .checked_mul(2)
        .and_then(|n| n.checked_mul(w(c.slots).ok()?))
        .ok_or_else(overflow)?;
    let cap = w(cap)?;
    Ok(KvBytes {
        per_buffer: row.checked_mul(cap).ok_or_else(overflow)?,
        total: per_position.checked_mul(cap).ok_or_else(overflow)?,
        per_position,
    })
}

/// What one Metal device can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    /// `MTLDevice::maxBufferLength`.
    pub max_buffer: u64,
    /// `MTLDevice::recommendedMaxWorkingSetSize`.
    pub working_set: u64,
}

/// Refuses a cache whose single buffer the device will not make or whose
/// total passes the device's recommended working set (the weights come on
/// top of it, so passing this is necessary, not sufficient).
///
/// # Errors
/// Either limit exceeded, with the sizes named.
pub fn check_kv_fits(kv: &KvBytes, limits: &DeviceLimits) -> Result<()> {
    if kv.per_buffer > limits.max_buffer {
        return Err(err(format!(
            "one K/V buffer of {} bytes is larger than the device's largest buffer ({} bytes); ask for a shorter context",
            kv.per_buffer, limits.max_buffer
        )));
    }
    if kv.total > limits.working_set {
        return Err(err(format!(
            "the K/V cache of {} bytes ({} per position) exceeds the device's recommended working set of {} bytes; ask for a shorter context",
            kv.total, kv.per_position, limits.working_set
        )));
    }
    Ok(())
}

/// Inkling on the first Metal device.
#[derive(Debug)]
pub struct MetalBackend<'a> {
    cfg: InklingConfig,
    file: &'a GgufFile,
    prefill: PrefillModel<'a>,
    graph: DecodeGraph,
    state: DevState,
}

impl<'a> MetalBackend<'a> {
    /// A backend whose K/V cache has this process's cache type
    /// (`KvType::from_env`: f32 unless `INKLING_KV_F16=1`, read once when
    /// the first backend is built).
    ///
    /// # Errors
    /// No Metal device, `cap` outside the trained context, an expert count
    /// above the grouped kernels' limit (`GROUP_MAX_EXPERTS`; the decode
    /// graph sizes its grouped scratch for every backend, so this applies to
    /// plain decode too), or a weight or device failure.
    pub fn new(file: &'a GgufFile, cfg: &InklingConfig, cap: usize) -> Result<Self> {
        Self::build(file, cfg, cap, false, KvType::from_env(), VERIFY_MAX)
    }

    /// [`Self::new`] with an explicit K/V cache type.
    ///
    /// # Errors
    /// As [`Self::new`], and for an f16 cache a K clip threshold past f16's
    /// range (the cached K values would not fit).
    pub fn new_with_kv(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        cap: usize,
        kv: KvType,
    ) -> Result<Self> {
        Self::build(file, cfg, cap, false, kv, VERIFY_MAX)
    }

    /// [`Self::new`] with the decode graph's weights copied tensor by
    /// tensor, as for a file larger than one Metal buffer.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_copied(file: &'a GgufFile, cfg: &InklingConfig, cap: usize) -> Result<Self> {
        Self::build(file, cfg, cap, true, KvType::from_env(), VERIFY_MAX)
    }

    /// [`Self::new`] with a block graph of `max_block` tokens: the Spec D
    /// prefill decision measures the graph as a prefill through it.
    ///
    /// # Errors
    /// As [`Self::new`], or `max_block` below [`VERIFY_MAX`].
    pub fn new_with_block(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        cap: usize,
        max_block: usize,
    ) -> Result<Self> {
        if max_block < VERIFY_MAX {
            return Err(err(format!(
                "a block graph of {max_block} tokens cannot verify {VERIFY_MAX}"
            )));
        }
        Self::build(file, cfg, cap, false, KvType::from_env(), max_block)
    }

    /// The block graph as a prefill: `tokens` in blocks of the graph's
    /// `max_block`, returning the last token's logits. It takes no conv
    /// checkpoint inside a block, so a `Session` never calls it.
    ///
    /// # Errors
    /// No tokens, or as [`DecodeGraph::step_block`].
    pub fn graph_prefill(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let src = GgufSource::new(self.file);
        let mut last = Err(err("graph prefill needs at least one token"));
        for chunk in tokens.chunks(self.graph.max_block()) {
            let rows = embed_rows(&self.cfg, &src, chunk)?.concat();
            last = self
                .graph
                .step_block(&mut self.state, &rows, chunk.len(), false)?
                .pop()
                .ok_or_else(|| err("graph prefill: no logits"));
        }
        last
    }

    fn build(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        cap: usize,
        copied: bool,
        kv: KvType,
        max_block: usize,
    ) -> Result<Self> {
        // every cached K head row has an L2 norm of at most `qk_clip`, so no
        // value past it; V rows are RMS-normed (at most sqrt(head_dim))
        if kv == KvType::F16 && (!cfg.qk_clip.is_finite() || cfg.qk_clip.abs() > F16_MAX) {
            return Err(err(format!(
                "an f16 K/V cache cannot hold keys clipped at {}: past f16's {F16_MAX}",
                cfg.qk_clip
            )));
        }
        let dev = Device::new_metal(0).map_err(|e| err(format!("no Metal device: {e}")))?;
        let Device::Metal(md) = &dev else {
            return Err(err("Device::new_metal returned another device"));
        };
        // refuse a cache the device cannot hold before allocating any of it
        // (the trained context of the real model asks for ~412 GB of K/V)
        let raw: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice> = md.device().as_ref();
        let limits = DeviceLimits {
            max_buffer: u64::try_from(raw.maxBufferLength()).unwrap_or(u64::MAX),
            working_set: raw.recommendedMaxWorkingSetSize(),
        };
        check_kv_fits(&kv_bytes_for(cfg, cap, kv)?, &limits)?;
        let state = DevState::new_kv(cfg, cap, &dev, kv)?;
        let model = if copied {
            DevModel::new_copied(file, cfg, md)?
        } else {
            DevModel::new(file, cfg, md)?
        };
        // the prefill shares the graph's experts: one binding, and no
        // second copy when the file does not fit one Metal buffer
        let experts = model.experts();
        let graph = DecodeGraph::new(cfg, model, md, cap, max_block)?;
        let prefill = PrefillModel::with_experts(file, cfg, &dev, DenseMode::Native, experts)?;
        Ok(Self {
            cfg: cfg.clone(),
            file,
            prefill,
            graph,
            state,
        })
    }

    /// The device state, for tests and tools that read K/V back.
    #[must_use]
    pub fn state(&self) -> &DevState {
        &self.state
    }

    /// The device state, for the snapshot reader.
    pub(crate) fn state_mut(&mut self) -> &mut DevState {
        &mut self.state
    }

    /// The decode graph, for tests and tools.
    #[must_use]
    pub fn graph(&self) -> &DecodeGraph {
        &self.graph
    }
}

impl Backend for MetalBackend<'_> {
    fn config(&self) -> &InklingConfig {
        &self.cfg
    }

    fn pos(&self) -> usize {
        self.state.pos
    }

    fn cap(&self) -> usize {
        self.state.cap
    }

    fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        match tokens {
            [] => Err(err("forward needs at least one token")),
            [t] => {
                let row = embed_rows(&self.cfg, &GgufSource::new(self.file), &[*t])?
                    .pop()
                    .ok_or_else(|| err("no embedding row"))?;
                self.graph.step(&mut self.state, &row)
            }
            _ => self.prefill.forward(&mut self.state, tokens),
        }
    }

    /// Chunks of [`PREFILL_CHUNK`]: the candle prefill takes conv
    /// checkpoints from inside its chunks.
    fn prefill_chunk(&self) -> usize {
        PREFILL_CHUNK
    }

    fn forward_checkpointed(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, Vec<ConvSnapshot>)> {
        match tokens {
            [] => Err(err("forward needs at least one token")),
            [_] => {
                let logits = self.forward(tokens)?;
                let snaps = if self.state.pos.is_multiple_of(CHECKPOINT_EVERY) {
                    vec![self.state.snapshot()?]
                } else {
                    Vec::new()
                };
                Ok((logits, snaps))
            }
            _ => self.prefill.forward_checkpointed(&mut self.state, tokens),
        }
    }

    fn snapshot(&self) -> Result<ConvSnapshot> {
        self.state.snapshot()
    }

    fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
        self.state.restore(snap)
    }

    fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(err("verify needs at least one token"));
        }
        let rows = embed_rows(&self.cfg, &GgufSource::new(self.file), tokens)?.concat();
        self.graph
            .step_block(&mut self.state, &rows, tokens.len(), true)
    }

    /// The block graph is failure-atomic like the one-token step (it never
    /// writes the live conv history, and commits after the command buffer
    /// and the logit read succeeded); the embedding lookup touches no state.
    fn verify_is_atomic(&self) -> bool {
        true
    }

    /// One token runs the decode graph, which never writes the live conv
    /// history and commits only after the command buffer succeeded
    /// (`DecodeGraph::step`); the embedding lookup before it touches no
    /// state.
    fn one_token_forward_is_atomic(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[expect(
    clippy::many_single_char_names,
    reason = "c, s, m, r, a, b: config, synth, metal, reference, the two runs"
)]
mod tests {
    use objc2_metal::MTLDevice;

    use super::*;
    use crate::decode::{FailAt, Mutation, MvDispatch};
    use crate::fixture::rel_rms;
    use crate::reflayer0::Emulate;
    use crate::refmodel::RefModel;
    use crate::session::{RefBackend, Session};
    use crate::state::STREAMS;
    use crate::testmodel::{
        gguf_bytes, gguf_bytes_q8, gguf_bytes_q8_but, synth_model, tiny_model_cfg, tiny_q8_cfg,
    };

    // Per-case gates, each about 2x its own case's measured figure (worst of
    // the logits and the state, identical over three runs) on one Apple GPU
    // (M5 Max), 2026-11-27. The constants must stay separate: one shared
    // 1.2e-5 would sit 13x above the truncation case and let a bug 10x its
    // own noise through.

    /// F32 file, every token through the graph from position 0 past the
    /// checkpoint at 64: measured logits 5.576e-6 (position 48), K/V and
    /// conv 5.882e-6. The size of `prefill::tests::TOL_PREFILL`'s 4.5e-6
    /// (f32 summation order through 48 slots). Also the mutation test's
    /// unmutated run (measured 5.647e-6).
    const TOL_DECODE_F32: f64 = 1.2e-5;

    /// `Q8_0` file (dense weights really `Q8_0`), graph only over 70
    /// positions: measured logits 1.268e-6, K/V and conv 7.741e-7.
    const TOL_DECODE_Q8: f64 = 2.5e-6;

    /// The Metal prefill of 5 tokens against the scalar: measured 8.578e-7
    /// (cap 30) and 8.481e-7 (cap 0).
    const TOL_PREFILL_TINY: f64 = 1.8e-6;

    /// Then 9 graph steps from that prefill: measured logits 3.689e-6,
    /// K/V and conv 3.990e-6.
    const TOL_PREFILL_THEN_DECODE: f64 = 8.0e-6;

    /// The same run with `final_logit_softcapping` 0 (the graph skips the
    /// softcap dispatch): measured step logits 3.690e-6, K/V and conv
    /// 3.990e-6, so the dispatch contributes nothing at this size.
    const TOL_DECODE_NOCAP: f64 = 8.0e-6;

    /// Truncate then continue against an uninterrupted Metal run (Metal
    /// against Metal, only the replay's kernels differ): measured 9.368e-7
    /// (worst of positions 1, 63, 64, 70).
    const TOL_TRUNCATE_TINY: f64 = 2.0e-6;

    /// Graph steps to 60, a verify block of 8 across 64, then
    /// `truncate(66)` (the checkpoint at 64 was snapshotted from graph
    /// state, the two tokens after it replay through the prefill) against
    /// a pure prefill of 66: measured 2.121e-6 (graph conv history against
    /// prefill conv history, so a little above `TOL_TRUNCATE_TINY`'s
    /// prefill-only replay). A new case with its own gate, about 2x.
    const TOL_VERIFY_TRUNCATE_ABOVE_CKPT: f64 = 4.5e-6;

    // The f16 cache's own gates (f16 K/V against the f32 scalar); the f32
    // gates above never move. Identical over five runs on one Apple GPU (M5
    // Max), 2026-11-27; each gate ~2x.

    /// Graph only over 70 positions on an f16 cache against the f32 scalar:
    /// measured logits 6.974e-3, K/V and conv 2.789e-3; prefill then nine
    /// steps 4.428e-3; the row-before mutation's unmutated run 6.340e-3.
    /// The rounding of every cached value (relative 2^-11), not summation
    /// order, so about 1000x `TOL_DECODE_F32`. Tokens stay equal (asserted).
    const TOL_DECODE_F16: f64 = 1.4e-2;
    /// Truncate then continue on an f16 cache against its own uninterrupted
    /// f16 run: measured 3.508e-5 (worst of positions 1, 63, 64, 70).
    const TOL_TRUNCATE_F16: f64 = 7.0e-5;

    /// A backend with an f32 cache whatever `INKLING_KV_F16` says, so these
    /// tests (and their f32 gates and digests) do not follow the
    /// environment.
    fn f32_backend<'a>(
        file: &'a GgufFile,
        c: &InklingConfig,
        cap: usize,
    ) -> Result<MetalBackend<'a>> {
        MetalBackend::new_with_kv(file, c, cap, KvType::F32)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
            )
            .0
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The logits digests of the tiny models, pinned since Spec D began:
    /// a change means an output changed. Stop and report; never re-pin.
    const DIGEST_GRAPH_F32: u64 = 0x5f5e_9e6a_0463_4517;
    const DIGEST_GRAPH_Q8_0: u64 = 0x64af_ce22_a4a0_d325;
    const DIGEST_PREFILL_THEN_DECODE: u64 = 0x2c86_2b93_ea2b_90cf;

    /// FNV-1a over the bits of `v` folded into `h`: a bit-identity probe
    /// across a refactor, asserted against the pinned digests above on
    /// the Apple GPU the figures were taken on.
    fn digest(h: u64, v: &[f32]) -> u64 {
        v.iter().fold(h, |h, x| {
            (h ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Prints the Metal device the test runs on, or `SKIPPED` and `false`.
    fn metal() -> bool {
        if let Ok(Device::Metal(d)) = candle_core::Device::new_metal(0) {
            let raw: &objc2::runtime::ProtocolObject<dyn MTLDevice> = d.device().as_ref();
            println!("running on Metal device {}", raw.name());
            true
        } else {
            eprintln!("SKIPPED: no Metal device");
            false
        }
    }

    /// The recorded one-token matvecs of a step, grouped by site in
    /// encoding order.
    fn by_site(ds: &[MvDispatch]) -> Vec<(&str, Vec<&MvDispatch>)> {
        let mut out: Vec<(&str, Vec<&MvDispatch>)> = Vec::new();
        for d in ds {
            match out.last_mut() {
                Some((s, v)) if *s == d.site => v.push(d),
                _ => {
                    assert!(
                        out.iter().all(|(s, _)| *s != d.site),
                        "site {} recorded twice in a step",
                        d.site
                    );
                    out.push((&d.site, vec![d]));
                }
            }
        }
        out
    }

    /// A step over weights of one type per layer: per slot one fused
    /// projection dispatch of six or eight matvecs, then `attn_output` and
    /// the router alone, then the LM head alone.
    fn check_fused_step(label: &str, c: &InklingConfig, ds: &[MvDispatch]) {
        let sites = by_site(ds);
        assert_eq!(sites.len(), 3 * c.slots + 1, "{label}: sites of a step");
        for (site, d) in &sites {
            assert_eq!(d.len(), 1, "{label}: {site} takes {} dispatches", d.len());
            let d = d[0];
            if site.contains("attention projections") {
                assert!(
                    d.kernel.starts_with("ik_mv_multi_") && matches!(d.jobs, 6 | 8),
                    "{label}: {site}: {d:?}"
                );
            } else {
                assert!(
                    !d.kernel.starts_with("ik_mv_multi_") && d.jobs == 1,
                    "{label}: {site}: {d:?}"
                );
            }
            if site.ends_with("router") {
                // F32 routers (both real files) take the wide kernel; the
                // tiny quantized model's `Q8_0` router the plain one
                let want = if label == "f32" {
                    "ik_mv_wide_f32"
                } else {
                    "ik_mv_q8_0"
                };
                assert_eq!(d.kernel, want, "{label}: {site}");
            }
        }
        let proj = sites
            .iter()
            .filter(|(s, _)| s.contains("attention projections"))
            .count();
        assert_eq!(proj, c.slots, "{label}: one projection group per slot");
    }

    /// The mixed-type step (`Q8_0` file, sink projections F32): every
    /// projection one single matvec of its own type's kernel, the kernel
    /// `matvec` alone takes, so each row keeps its single matvec's bits.
    fn check_unfused_step(c: &InklingConfig, ds: &[MvDispatch]) {
        use crate::quant::{GGML_F32, GGML_Q8_0};
        let sites = by_site(ds);
        assert_eq!(sites.len(), 3 * c.slots + 1, "sites of a step");
        let mut f32_proj = 0;
        for (site, d) in &sites {
            if site.contains("attention projections") {
                assert!(matches!(d.len(), 6 | 8), "{site}: {} dispatches", d.len());
            } else {
                assert_eq!(d.len(), 1, "{site}");
            }
            for d in d {
                assert_eq!(d.jobs, 1, "{site}: {d:?}");
                match d.ty {
                    GGML_Q8_0 => assert_eq!(d.kernel, "ik_mv_q8_0", "{site}"),
                    GGML_F32 => {
                        assert_eq!(d.kernel, "ik_mv_f32", "{site}");
                        f32_proj += usize::from(site.contains("attention projections"));
                    }
                    ty => panic!("{site}: type {ty}"),
                }
            }
        }
        assert_eq!(f32_proj, c.slots, "one F32 sink projection per slot");
    }

    fn seq(n: usize) -> Vec<i32> {
        (0..n)
            .map(|i| i32::try_from((i * 7 + i / 5) % 10).unwrap())
            .collect()
    }

    /// The worst `rel_rms` over every slot's K, V (rows `0..pos`) and conv
    /// stream between the Metal session and the scalar one.
    fn state_err(m: &Session<MetalBackend<'_>>, r: &Session<RefBackend<'_>>) -> f64 {
        let mut worst = 0f64;
        let rs = r.backend().state();
        for (slot, want) in rs.slots.iter().enumerate() {
            let (k, v) = m.backend().state().kv_host(slot).unwrap();
            worst = worst.max(rel_rms(&k, &want.k)).max(rel_rms(&v, &want.v));
        }
        let ms = m.backend().snapshot().unwrap();
        let rsnap = r.backend().snapshot().unwrap();
        for (x, y) in ms.slots.iter().zip(&rsnap.slots) {
            for st in 0..STREAMS {
                worst = worst.max(rel_rms(&x.hist[st], &y.hist[st]));
            }
        }
        worst
    }

    /// Prefill 5 tokens then 9 decode steps through the graph against the
    /// scalar session: the prefill logits, the worst step's logits, the
    /// state error (K, V, conv) and the digest of the nine step logits.
    fn prefill_then_decode(c: &InklingConfig) -> (f64, f64, f64, u64) {
        let s = synth_model(c);
        let file = GgufFile::from_bytes(&gguf_bytes(c, &s)).unwrap();
        let mut m = Session::new(f32_backend(&file, c, 64).unwrap()).unwrap();
        let r = RefModel::new(c, &s, Emulate::default()).unwrap();
        let mut sref = Session::new(RefBackend::new(r, 64).unwrap()).unwrap();
        let prompt = [3, 1, 4, 1, 5];
        let a = m.prefill(&prompt).unwrap().to_vec();
        let b = sref.prefill(&prompt).unwrap().to_vec();
        let pre = rel_rms(&a, &b);
        let mut worst = 0.0f64;
        let mut tok = i32::try_from(argmax(&b)).unwrap();
        let mut dg = 0xcbf2_9ce4_8422_2325u64;
        // 9 decode steps: past the window (3), the relative extent (3) and
        // the log-scale floor (2), through all 16 slots and the messages
        for _ in 0..9 {
            let a = m.decode_step(tok).unwrap().to_vec();
            dg = digest(dg, &a);
            let b = sref.decode_step(tok).unwrap().to_vec();
            worst = worst.max(rel_rms(&a, &b));
            assert_eq!(argmax(&a), argmax(&b), "greedy token");
            tok = i32::try_from(argmax(&b)).unwrap();
        }
        (pre, worst, state_err(&m, &sref), dg)
    }

    #[test]
    fn metal_prefill_then_decode_matches_the_scalar_session_step_for_step() {
        if !metal() {
            return;
        }
        let (pre, worst, es, dg) = prefill_then_decode(&tiny_model_cfg());
        println!(
            "prefill {pre:.3e}; decode graph vs scalar, worst step {worst:.3e}, K/V and conv {es:.3e}, logits digest {dg:016x}"
        );
        crate::metal::gpu_gate(pre <= TOL_PREFILL_TINY, || format!("prefill {pre:.3e}"));
        crate::metal::gpu_gate(worst <= TOL_PREFILL_THEN_DECODE, || format!("{worst:.3e}"));
        crate::metal::gpu_gate(es <= TOL_PREFILL_THEN_DECODE, || format!("state {es:.3e}"));
        crate::metal::gpu_gate(dg == DIGEST_PREFILL_THEN_DECODE, || {
            format!(
                "the prefill-then-decode logits digest changed ({dg:016x}): STOP and report, do not re-pin"
            )
        });
    }

    /// `final_logit_softcapping` 0 means no cap: the graph skips the softcap
    /// dispatch (every other test's config caps at 30).
    #[test]
    fn a_zero_softcap_runs_the_graph_without_the_dispatch_like_the_scalar() {
        if !metal() {
            return;
        }
        let mut c = tiny_model_cfg();
        c.softcap = 0.0;
        let (pre, worst, es, _) = prefill_then_decode(&c);
        println!("softcap 0: prefill {pre:.3e}, worst step {worst:.3e}, K/V and conv {es:.3e}");
        assert!(pre <= TOL_PREFILL_TINY, "prefill {pre:.3e}");
        assert!(worst <= TOL_DECODE_NOCAP, "{worst:.3e}");
        assert!(es <= TOL_DECODE_NOCAP, "state {es:.3e}");
    }

    /// Every token through the graph from position 0 (no prefill at all),
    /// past the first checkpoint at 64, on the F32 file and on the file
    /// with `Q8_0` dense weights (the reference reads the same file).
    #[test]
    fn the_graph_alone_matches_the_scalar_from_position_zero_past_a_checkpoint() {
        if !metal() {
            return;
        }
        for (label, c) in [("f32", tiny_model_cfg()), ("q8_0", tiny_q8_cfg())] {
            let s = synth_model(&c);
            let bytes = if label == "f32" {
                gguf_bytes(&c, &s)
            } else {
                gguf_bytes_q8(&c, &s)
            };
            let file = GgufFile::from_bytes(&bytes).unwrap();
            if label == "q8_0" {
                // the file really holds Q8_0 dense weights
                let t = file.header.tensor("blk.1.attn_q.weight").unwrap();
                assert_eq!(t.ggml_type, crate::quant::GGML_Q8_0);
            }
            let src = GgufSource::new(&file);
            let mut m = Session::new(f32_backend(&file, &c, 128).unwrap()).unwrap();
            m.backend().graph().record_matvecs(true).unwrap();
            let r = RefModel::new(&c, &src, Emulate::default()).unwrap();
            let mut sref = Session::new(RefBackend::new(r, 128).unwrap()).unwrap();
            let (mut worst, mut at) = (0f64, 0);
            let mut dg = 0xcbf2_9ce4_8422_2325u64;
            for (p, t) in seq(70).into_iter().enumerate() {
                let a = m.decode_step(t).unwrap().to_vec();
                dg = digest(dg, &a);
                let b = sref.decode_step(t).unwrap().to_vec();
                let e = rel_rms(&a, &b);
                if e > worst {
                    (worst, at) = (e, p);
                }
                assert_eq!(argmax(&a), argmax(&b), "{label}: greedy token at {p}");
                if p == 0 {
                    check_fused_step(label, &c, &m.backend().graph().recorded_matvecs().unwrap());
                }
            }
            assert_eq!(m.checkpoint_positions(), vec![0, 64]);
            let es = state_err(&m, &sref);
            println!(
                "{label}: graph-only vs scalar over 70 positions, worst logits {worst:.3e} at {at}, K/V and conv {es:.3e}, logits digest {dg:016x}"
            );
            let tol = if label == "f32" {
                TOL_DECODE_F32
            } else {
                TOL_DECODE_Q8
            };
            crate::metal::gpu_gate(worst <= tol, || {
                format!("{label}: logits {worst:.3e} at {at}")
            });
            crate::metal::gpu_gate(es <= tol, || format!("{label}: state {es:.3e}"));
            let want = if label == "f32" {
                DIGEST_GRAPH_F32
            } else {
                DIGEST_GRAPH_Q8_0
            };
            crate::metal::gpu_gate(dg == want, || {
                format!(
                    "{label}: the graph-only logits digest changed ({dg:016x}): STOP and report, do not re-pin"
                )
            });
        }
    }

    /// A layer whose attention projections mix types (the `Q8_0` file with
    /// its sink projections left F32) runs them one matvec each instead of
    /// one fused dispatch, and decodes like the scalar on the same file.
    #[test]
    fn mixed_type_projections_run_one_matvec_each_and_decode_like_the_scalar() {
        if !metal() {
            return;
        }
        let c = tiny_q8_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes_q8_but(&c, &s, "attn_sink_proj")).unwrap();
        let t = file.header.tensor("blk.1.attn_sink_proj.weight").unwrap();
        assert_eq!(t.ggml_type, crate::quant::GGML_F32);
        let src = GgufSource::new(&file);
        let mut m = Session::new(f32_backend(&file, &c, 32).unwrap()).unwrap();
        m.backend().graph().record_matvecs(true).unwrap();
        let r = RefModel::new(&c, &src, Emulate::default()).unwrap();
        let mut sref = Session::new(RefBackend::new(r, 32).unwrap()).unwrap();
        let mut worst = 0f64;
        for (p, t) in seq(20).into_iter().enumerate() {
            let a = m.decode_step(t).unwrap().to_vec();
            let b = sref.decode_step(t).unwrap().to_vec();
            worst = worst.max(rel_rms(&a, &b));
            assert_eq!(argmax(&a), argmax(&b), "greedy token at {p}");
            if p == 0 {
                check_unfused_step(&c, &m.backend().graph().recorded_matvecs().unwrap());
            }
        }
        let es = state_err(&m, &sref);
        println!(
            "mixed-type projections, one matvec each: graph vs scalar over 20 positions, worst logits {worst:.3e}, K/V and conv {es:.3e}"
        );
        assert!(worst <= TOL_DECODE_Q8, "logits {worst:.3e}");
        assert!(es <= TOL_DECODE_Q8, "state {es:.3e}");
    }

    /// Controllers only partly exactly BF16: the loader narrows down on its
    /// own and gain and forget only together, so an exact gain under an
    /// inexact forget stays F32 (the up kernel reads both as one type), and
    /// each mix it does make (BF16 down under F32 gain and forget, F32 down
    /// under BF16 ones) decodes like the scalar on the same values.
    #[test]
    fn partly_exact_controllers_narrow_by_pairs_and_decode_like_the_scalar() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let per = 4 * (c.loop_end - c.loop_start);
        for (exact, narrowed) in [
            (&["gain"][..], 0),
            (&["down", "gain"][..], per),
            (&["gain", "forget"][..], 2 * per),
        ] {
            let mut s = synth_model(&c);
            let mut masked = 0;
            for layer in c.loop_start..c.loop_end {
                for (n, dims) in crate::weights::loop_tensors(&c, layer) {
                    if exact.iter().any(|p| n.contains(&format!("_ctrl_{p}."))) {
                        let dims: Vec<usize> =
                            dims.iter().map(|d| usize::try_from(*d).unwrap()).collect();
                        let v: Vec<f32> = s.t[&n]
                            .1
                            .iter()
                            .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
                            .collect();
                        s.set(&n, &dims, v);
                        masked += 1;
                    }
                }
            }
            assert_eq!(masked, exact.len() * per, "{exact:?}");
            let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
            let mut m = Session::new(f32_backend(&file, &c, 32).unwrap()).unwrap();
            assert_eq!(m.backend().graph().ctrl_narrowed(), narrowed, "{exact:?}");
            let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
            let mut sref = Session::new(RefBackend::new(r, 32).unwrap()).unwrap();
            let mut worst = 0f64;
            for (p, t) in seq(20).into_iter().enumerate() {
                let a = m.decode_step(t).unwrap().to_vec();
                let b = sref.decode_step(t).unwrap().to_vec();
                worst = worst.max(rel_rms(&a, &b));
                assert_eq!(argmax(&a), argmax(&b), "{exact:?}: greedy token at {p}");
            }
            println!(
                "controllers exact in {exact:?}: {narrowed} narrowed, graph vs scalar over 20 positions, worst logits {worst:.3e}"
            );
            assert!(worst <= TOL_DECODE_F32, "{exact:?}: logits {worst:.3e}");
        }
    }

    #[test]
    fn copied_weights_run_the_graph_bit_for_bit_like_the_no_copy_buffer() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let mut a = Session::new(f32_backend(&file, &c, 64).unwrap()).unwrap();
        let mut b = Session::new(
            MetalBackend::build(&file, &c, 64, true, KvType::F32, VERIFY_MAX).unwrap(),
        )
        .unwrap();
        assert!(a.backend().graph().no_copy());
        assert_eq!(file.metal_no_copy(), Some(true));
        assert!(!b.backend().graph().no_copy());
        for t in seq(12) {
            let x = bits(a.decode_step(t).unwrap());
            assert_eq!(x, bits(b.decode_step(t).unwrap()));
        }
    }

    /// A step that fails while encoding (nothing runs) or after the command
    /// buffer ran (the spares advanced, K/V row `pos` written) leaves the
    /// conv history and position bit-identical, and the run then continues
    /// bit for bit like one that never failed.
    #[test]
    fn a_failed_decode_step_changes_nothing_and_the_run_continues_exactly() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let all = seq(14);
        let mut want = Session::new(f32_backend(&file, &c, 64).unwrap()).unwrap();
        want.prefill(&all[..5]).unwrap();
        let mut want_logits = Vec::new();
        for t in &all[5..] {
            want_logits.push(bits(want.decode_step(*t).unwrap()));
        }
        for fail in [FailAt::Encode, FailAt::AfterRun] {
            let mut a = Session::new(f32_backend(&file, &c, 64).unwrap()).unwrap();
            a.prefill(&all[..5]).unwrap();
            for t in &all[5..8] {
                a.decode_step(*t).unwrap();
            }
            let before = a.backend().snapshot().unwrap();
            let kv: Vec<_> = (0..c.slots)
                .map(|i| a.backend().state().kv_host(i).unwrap())
                .collect();
            let logits = bits(a.logits().unwrap());
            *a.backend().graph().fail.lock().unwrap() = Some(fail);
            let e = a.decode_step(all[8]).unwrap_err();
            assert!(e.0.contains("injected"), "{fail:?}: {e}");
            *a.backend().graph().fail.lock().unwrap() = None;
            assert_eq!(a.pos(), 8, "{fail:?}");
            assert_eq!(a.backend().pos(), 8, "{fail:?}");
            assert_eq!(a.backend().snapshot().unwrap(), before, "{fail:?}");
            for (i, x) in kv.iter().enumerate() {
                assert_eq!(&a.backend().state().kv_host(i).unwrap(), x, "{fail:?}");
            }
            assert_eq!(bits(a.logits().unwrap()), logits, "{fail:?}");
            for (i, t) in all[8..].iter().enumerate() {
                assert_eq!(
                    bits(a.decode_step(*t).unwrap()),
                    want_logits[3 + i],
                    "{fail:?}: step {i} after the failure"
                );
            }
        }
    }

    /// Each deliberate bug in the graph moves the run past the gate by more
    /// than 10x, and the unmutated run stays inside it.
    #[test]
    fn every_graph_mutation_moves_the_decode_gate() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let run = |mutation: Option<Mutation>| {
            let mut m = Session::new(f32_backend(&file, &c, 64).unwrap()).unwrap();
            let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
            let mut sref = Session::new(RefBackend::new(r, 64).unwrap()).unwrap();
            m.prefill(&[3, 1, 4, 1, 5]).unwrap();
            sref.prefill(&[3, 1, 4, 1, 5]).unwrap();
            *m.backend().graph().mutation.lock().unwrap() = mutation;
            let mut worst = 0f64;
            for t in seq(9) {
                // a mutation the graph refuses outright is seen too
                let a = m.decode_step(t)?.to_vec();
                let b = sref.decode_step(t).unwrap().to_vec();
                worst = worst.max(rel_rms(&a, &b));
            }
            Ok::<f64, crate::Error>(worst.max(state_err(&m, &sref)))
        };
        let clean = run(None).unwrap();
        println!("unmutated: {clean:.3e}");
        assert!(clean <= TOL_DECODE_F32, "{clean:.3e}");
        for mutation in [
            Mutation::NoTau,
            Mutation::BankFirst,
            Mutation::SwaSharedNormWithMessages,
            Mutation::NoBlocks,
            Mutation::WrongBlockPushed,
            Mutation::KvRowBefore,
            Mutation::ConvReadsSpare,
            Mutation::FfnReadsQMessage,
        ] {
            let e = match run(Some(mutation)) {
                Ok(e) => e,
                Err(e) => {
                    // only the missing blocks starve the next pass's bank
                    // (a refusal); every other mutation must be caught by
                    // the numeric gate, not by an error
                    assert_eq!(mutation, Mutation::NoBlocks, "{mutation:?} errored: {e}");
                    assert!(
                        e.0.contains("the previous pass left 0 blocks, but the bank skips"),
                        "{mutation:?}: not the bank-underflow message: {e}"
                    );
                    println!("{mutation:?} (mutated): refused: {e}");
                    continue;
                }
            };
            println!("{mutation:?} (mutated): {e:.3e}");
            assert!(
                e.is_nan() || e > 10.0 * TOL_DECODE_F32,
                "{mutation:?}: the gate {TOL_DECODE_F32:.1e} cannot see it ({e:.3e})"
            );
        }
    }

    /// Feeds `toks` one decode step at a time on the backend.
    fn steps(b: &mut MetalBackend<'_>, toks: &[i32]) -> Vec<Vec<f32>> {
        toks.iter().map(|t| b.forward(&[*t]).unwrap()).collect()
    }

    /// The block graph over k tokens gives the logits, K/V and conv history
    /// of k single steps, bit for bit: every kernel computes a token alone
    /// and in a block with the same arithmetic (each has its own bit test),
    /// and these models' experts take the per-slot (F32) and grouped `Q8_0`
    /// (bit-equal to per-slot) kernels. The router rows `last_routes` reads
    /// are the last token's.
    #[test]
    fn a_block_of_k_tokens_equals_k_single_steps_bit_for_bit() {
        use crate::quant::{GGML_F32, GGML_Q8_0};
        use crate::testmodel::{gguf_bytes_q8_experts, tiny_q8_experts_cfg};
        if !metal() {
            return;
        }
        // (label, config, the routed experts' type): F32 experts take
        // `moe_slots` in a block, `Q8_0` experts `moe_grouped`
        for (label, c, experts) in [
            ("f32", tiny_model_cfg(), GGML_F32),
            ("q8_0 dense", tiny_q8_cfg(), GGML_F32),
            ("q8_0 dense and experts", tiny_q8_experts_cfg(), GGML_Q8_0),
        ] {
            let s = synth_model(&c);
            let bytes = match label {
                "f32" => gguf_bytes(&c, &s),
                "q8_0 dense" => gguf_bytes_q8(&c, &s),
                _ => gguf_bytes_q8_experts(&c, &s),
            };
            let file = GgufFile::from_bytes(&bytes).unwrap();
            let src = GgufSource::new(&file);
            let probe = f32_backend(&file, &c, 8).unwrap();
            assert!(
                probe
                    .graph
                    .model_layers()
                    .iter()
                    .all(|l| l.gate_up.ty == experts),
                "{label}: the experts are not of the expected type"
            );
            assert_eq!(
                probe.graph.has_group_scratch(),
                experts == GGML_Q8_0,
                "{label}"
            );
            drop(probe);
            let toks = seq(80);
            // (start, k): from position 0, inside the window, a full block,
            // one ending on 64, one crossing it
            for (p0, kk) in [(0usize, 2usize), (5, 3), (9, 8), (60, 4), (61, 8)] {
                let mut a = f32_backend(&file, &c, 128).unwrap();
                let mut b = f32_backend(&file, &c, 128).unwrap();
                assert_eq!(a.graph.max_block(), VERIFY_MAX);
                steps(&mut a, &toks[..p0]);
                steps(&mut b, &toks[..p0]);
                let rows = embed_rows(&c, &src, &toks[p0..p0 + kk]).unwrap().concat();
                let blk = a.graph.step_block(&mut a.state, &rows, kk, true).unwrap();
                let one = steps(&mut b, &toks[p0..p0 + kk]);
                assert_eq!(blk.len(), kk);
                for (i, (x, y)) in blk.iter().zip(&one).enumerate() {
                    assert_eq!(
                        bits(x),
                        bits(y),
                        "{label}: block at {p0} of {kk}, token {i}"
                    );
                }
                assert_eq!(a.state.pos, b.state.pos);
                assert_eq!(
                    a.snapshot().unwrap(),
                    b.snapshot().unwrap(),
                    "{label}: conv history"
                );
                for slot in 0..c.slots {
                    assert_eq!(
                        a.state.kv_host(slot).unwrap(),
                        b.state.kv_host(slot).unwrap(),
                        "{label}: slot {slot} K/V"
                    );
                }
                assert_eq!(
                    a.graph.last_routes().unwrap(),
                    b.graph.last_routes().unwrap(),
                    "{label}: the last token's router rows"
                );
                // the last-row form returns the block's last logits only
                let mut d = f32_backend(&file, &c, 128).unwrap();
                steps(&mut d, &toks[..p0]);
                let last = d.graph.step_block(&mut d.state, &rows, kk, false).unwrap();
                assert_eq!(last.len(), 1);
                assert_eq!(bits(&last[0]), bits(&one[kk - 1]), "{label}: last row only");
            }
        }
    }

    /// On an f16 cache too a block equals single steps bit for bit: each
    /// token's K and V are rounded into the cache once, before the
    /// attention, as one step rounds its own.
    #[test]
    fn a_block_on_an_f16_cache_equals_single_steps_bit_for_bit() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let src = GgufSource::new(&file);
        let toks = seq(80);
        for (p0, kk) in [(0usize, 3usize), (9, 8), (61, 8)] {
            let f16 = || MetalBackend::new_with_kv(&file, &c, 128, KvType::F16).unwrap();
            let (mut a, mut b) = (f16(), f16());
            steps(&mut a, &toks[..p0]);
            steps(&mut b, &toks[..p0]);
            let rows = embed_rows(&c, &src, &toks[p0..p0 + kk]).unwrap().concat();
            let blk = a.graph.step_block(&mut a.state, &rows, kk, true).unwrap();
            let one = steps(&mut b, &toks[p0..p0 + kk]);
            for (i, (x, y)) in blk.iter().zip(&one).enumerate() {
                assert_eq!(bits(x), bits(y), "f16: block at {p0} of {kk}, token {i}");
            }
            assert_eq!(
                a.snapshot().unwrap(),
                b.snapshot().unwrap(),
                "f16: conv history"
            );
            for slot in 0..c.slots {
                assert_eq!(
                    a.state.kv_host(slot).unwrap(),
                    b.state.kv_host(slot).unwrap(),
                    "f16: slot {slot} K/V"
                );
            }
        }
    }

    /// A graph of blocks larger than [`LOGIT_ROWS_MAX`] refuses to return
    /// every row of one, and its last-row form equals single steps bit for
    /// bit across a token tile ([`crate::kernels::MM_TILE`] 8) inside the
    /// graph.
    #[test]
    fn a_block_past_the_logit_rows_returns_its_last_row_only() {
        use crate::decode::LOGIT_ROWS_MAX;
        if !metal() {
            return;
        }
        let c = tiny_q8_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes_q8(&c, &s)).unwrap();
        let src = GgufSource::new(&file);
        let toks = seq(30);
        let kk = LOGIT_ROWS_MAX + 2;
        let mut a = f32_backend(&file, &c, 64).unwrap();
        let candle_core::Device::Metal(md) = a.state.k[0].device().clone() else {
            panic!("a Metal backend's state is on Metal");
        };
        a.graph =
            DecodeGraph::new(&c, DevModel::new(&file, &c, &md).unwrap(), &md, 64, kk).unwrap();
        assert_eq!(a.graph.max_block(), kk);
        let mut b = f32_backend(&file, &c, 64).unwrap();
        steps(&mut a, &toks[..3]);
        steps(&mut b, &toks[..3]);
        let rows = embed_rows(&c, &src, &toks[3..3 + kk]).unwrap().concat();
        let e = a
            .graph
            .step_block(&mut a.state, &rows, kk, true)
            .unwrap_err();
        assert!(e.0.contains("logit rows"), "{e}");
        assert_eq!(a.state.pos, 3);
        let last = a.graph.step_block(&mut a.state, &rows, kk, false).unwrap();
        let one = steps(&mut b, &toks[3..3 + kk]);
        assert_eq!(last.len(), 1);
        assert_eq!(bits(&last[0]), bits(&one[kk - 1]));
        assert_eq!(a.snapshot().unwrap(), b.snapshot().unwrap());
        for slot in 0..c.slots {
            assert_eq!(
                a.state.kv_host(slot).unwrap(),
                b.state.kv_host(slot).unwrap()
            );
        }
    }

    /// A block that fails while encoding or after its command buffer ran
    /// changes nothing, and the run continues bit for bit.
    #[test]
    fn a_failed_block_changes_nothing_and_the_run_continues_exactly() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let src = GgufSource::new(&file);
        let toks = seq(20);
        let rows = embed_rows(&c, &src, &toks[8..13]).unwrap().concat();
        let mut want = f32_backend(&file, &c, 64).unwrap();
        steps(&mut want, &toks[..8]);
        let want_blk: Vec<Vec<u32>> = want
            .graph
            .step_block(&mut want.state, &rows, 5, true)
            .unwrap()
            .iter()
            .map(|v| bits(v))
            .collect();
        for fail in [FailAt::Encode, FailAt::AfterRun] {
            let mut a = f32_backend(&file, &c, 64).unwrap();
            steps(&mut a, &toks[..8]);
            let before = a.snapshot().unwrap();
            let kv: Vec<_> = (0..c.slots).map(|i| a.state.kv_host(i).unwrap()).collect();
            *a.graph.fail.lock().unwrap() = Some(fail);
            let e = a
                .graph
                .step_block(&mut a.state, &rows, 5, true)
                .unwrap_err();
            assert!(e.0.contains("injected"), "{fail:?}: {e}");
            *a.graph.fail.lock().unwrap() = None;
            assert_eq!(a.state.pos, 8, "{fail:?}");
            assert_eq!(a.snapshot().unwrap(), before, "{fail:?}");
            for (i, x) in kv.iter().enumerate() {
                assert_eq!(&a.state.kv_host(i).unwrap(), x, "{fail:?}");
            }
            let got: Vec<Vec<u32>> = a
                .graph
                .step_block(&mut a.state, &rows, 5, true)
                .unwrap()
                .iter()
                .map(|v| bits(v))
                .collect();
            assert_eq!(got, want_blk, "{fail:?}: the block after the failure");
        }
    }

    /// `Session::verify` on Metal against `decode_step` on Metal, bit for
    /// bit (the tiny models' kernels are per-token identical), then a
    /// truncation inside the block against an uninterrupted run, and a
    /// failed verify that changes nothing (and whose router rows
    /// `last_routes` still reads coherently).
    #[test]
    fn metal_verify_equals_decode_steps_and_rolls_back() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let all = seq(90);
        let new = || Session::new(f32_backend(&file, &c, 128).unwrap()).unwrap();
        let (mut a, mut b) = (new(), new());
        a.prefill(&all[..5]).unwrap();
        b.prefill(&all[..5]).unwrap();
        // grow both by single steps to 58, then verify 8 crossing 64
        for t in &all[5..58] {
            a.decode_step(*t).unwrap();
            b.decode_step(*t).unwrap();
        }
        let v = a.verify(&all[58..66]).unwrap();
        let w: Vec<Vec<f32>> = all[58..66]
            .iter()
            .map(|t| b.decode_step(*t).unwrap().to_vec())
            .collect();
        for (i, (x, y)) in v.iter().zip(&w).enumerate() {
            assert_eq!(bits(x), bits(y), "verify token {i}");
        }
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
        // accept 2 of 8: truncate(60) restores 0 and replays 60 tokens
        a.truncate(60).unwrap();
        let mut u = new();
        let want = u.prefill(&all[..60]).unwrap().to_vec();
        let e = rel_rms(a.logits().unwrap(), &want);
        println!("verify then truncate(60) vs prefill(60): {e:.3e}");
        assert!(e <= TOL_TRUNCATE_TINY, "{e:.3e}");
        assert_eq!(argmax(a.logits().unwrap()), argmax(&want));
        // a failed verify off a checkpoint changes nothing, at encode time
        // (nothing committed: last_routes still reads the previous block's
        // rows) and after the run (partial rows in the new layout)
        for fail in [FailAt::Encode, FailAt::AfterRun] {
            let routes_before = a.backend().graph().last_routes().unwrap();
            let before = (
                a.pos(),
                bits(a.logits().unwrap()),
                a.backend().snapshot().unwrap(),
            );
            *a.backend().graph().fail.lock().unwrap() = Some(fail);
            assert!(a.verify(&all[60..63]).is_err(), "{fail:?}");
            *a.backend().graph().fail.lock().unwrap() = None;
            assert_eq!(
                before,
                (
                    a.pos(),
                    bits(a.logits().unwrap()),
                    a.backend().snapshot().unwrap()
                ),
                "{fail:?}"
            );
            assert!(a.broken().is_none());
            let failed_routes = a.backend().graph().last_routes().unwrap();
            if fail == FailAt::Encode {
                assert_eq!(failed_routes, routes_before, "encode failure");
            } else {
                // the same block succeeding writes the same rows
                a.verify(&all[60..63]).unwrap();
                assert_eq!(failed_routes, a.backend().graph().last_routes().unwrap());
                a.truncate(60).unwrap();
            }
        }
    }

    /// A full block of 8 (aligned to nothing) through a session, and a
    /// truncation above a checkpoint the block took mid-way.
    #[test]
    fn metal_verify_full_block_and_truncate_above_its_checkpoint() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let all = seq(90);
        let new = || Session::new(f32_backend(&file, &c, 128).unwrap()).unwrap();
        let (mut a, mut b) = (new(), new());
        a.prefill(&all[..10]).unwrap();
        b.prefill(&all[..10]).unwrap();
        let v = a.verify(&all[10..10 + VERIFY_MAX]).unwrap();
        assert_eq!(v.len(), VERIFY_MAX);
        for (i, t) in all[10..10 + VERIFY_MAX].iter().enumerate() {
            assert_eq!(bits(&v[i]), bits(b.decode_step(*t).unwrap()), "token {i}");
        }
        // 60..68 crosses 64; truncate(66) restores the checkpoint at 64
        for t in &all[18..60] {
            a.decode_step(*t).unwrap();
            b.decode_step(*t).unwrap();
        }
        a.verify(&all[60..68]).unwrap();
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
        a.truncate(66).unwrap();
        let mut u = new();
        let want = u.prefill(&all[..66]).unwrap().to_vec();
        let e = rel_rms(a.logits().unwrap(), &want);
        println!("verify 60..68 then truncate(66) vs prefill(66): {e:.3e}");
        assert!(e <= TOL_VERIFY_TRUNCATE_ABOVE_CKPT, "{e:.3e}");
        assert_eq!(argmax(a.logits().unwrap()), argmax(&want));
    }

    #[test]
    fn step_block_refuses_bad_sizes() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        let mut b = f32_backend(&file, &c, 16).unwrap();
        let row = vec![0.0; c.hidden];
        let e = |r: Result<Vec<Vec<f32>>>| r.unwrap_err().0;
        assert!(e(b.graph.step_block(&mut b.state, &[], 0, true)).contains("block of 0"));
        assert!(
            e(b.graph.step_block(&mut b.state, &row.repeat(9), 9, true)).contains("block of 9")
        );
        assert!(
            e(b.graph.step_block(&mut b.state, &row.repeat(9), 9, false)).contains("block of 9")
        );
        assert!(e(b.graph.step_block(&mut b.state, &row.repeat(2), 3, true)).contains("embedding"));
        b.state.pos = 14;
        assert!(e(b.graph.step_block(&mut b.state, &row.repeat(3), 3, true)).contains("context"));
        assert_eq!(b.state.pos, 14);
        // the last two positions still take a block of two
        assert_eq!(
            b.graph
                .step_block(&mut b.state, &row.repeat(2), 2, true)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(b.state.pos, 16);
    }

    /// The worst `rel_rms` over every slot's K, V (rows `0..pos`) and conv
    /// stream between a Metal backend and a scalar one.
    fn backend_state_err(m: &MetalBackend<'_>, r: &RefBackend<'_>) -> f64 {
        let mut worst = 0f64;
        for (slot, want) in r.state().slots.iter().enumerate() {
            let (k, v) = m.state.kv_host(slot).unwrap();
            worst = worst.max(rel_rms(&k, &want.k)).max(rel_rms(&v, &want.v));
        }
        for (x, y) in m
            .snapshot()
            .unwrap()
            .slots
            .iter()
            .zip(&r.snapshot().unwrap().slots)
        {
            for st in 0..STREAMS {
                worst = worst.max(rel_rms(&x.hist[st], &y.hist[st]));
            }
        }
        worst
    }

    /// `every_graph_mutation_moves_the_decode_gate` with the nine tokens in
    /// three blocks of three, the middle one returning its last row only,
    /// plus the two block-only sites (each token's own tau, the last row's
    /// output mix).
    #[test]
    fn every_graph_mutation_moves_the_block_gate() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let src = GgufSource::new(&file);
        let run = |mutation: Option<Mutation>| {
            let mut m = f32_backend(&file, &c, 64).unwrap();
            let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
            let mut sref = RefBackend::new(r, 64).unwrap();
            m.forward(&[3, 1, 4, 1, 5]).unwrap();
            sref.forward(&[3, 1, 4, 1, 5]).unwrap();
            *m.graph.mutation.lock().unwrap() = mutation;
            let mut worst = 0f64;
            for (i, chunk) in seq(9).chunks(3).enumerate() {
                let rows = embed_rows(&c, &src, chunk).unwrap().concat();
                let all = i != 1;
                let a = m.graph.step_block(&mut m.state, &rows, 3, all)?;
                let want: Vec<Vec<f32>> =
                    chunk.iter().map(|t| sref.forward(&[*t]).unwrap()).collect();
                let want = if all { &want[..] } else { &want[2..] };
                assert_eq!(a.len(), want.len());
                for (row, w) in a.iter().zip(want) {
                    worst = worst.max(rel_rms(row, w));
                }
            }
            Ok::<f64, crate::Error>(worst.max(backend_state_err(&m, &sref)))
        };
        let clean = run(None).unwrap();
        println!("block, unmutated: {clean:.3e}");
        assert!(clean <= TOL_DECODE_F32, "{clean:.3e}");
        for mutation in [
            Mutation::NoTau,
            Mutation::BankFirst,
            Mutation::SwaSharedNormWithMessages,
            Mutation::NoBlocks,
            Mutation::WrongBlockPushed,
            Mutation::KvRowBefore,
            Mutation::ConvReadsSpare,
            Mutation::FfnReadsQMessage,
            Mutation::BlockTauOfFirst,
            Mutation::LastRowOfFirst,
        ] {
            match run(Some(mutation)) {
                Ok(e) => {
                    println!("block, {mutation:?} (mutated): {e:.3e}");
                    assert!(
                        e.is_nan() || e > 10.0 * TOL_DECODE_F32,
                        "{mutation:?}: the gate cannot see it ({e:.3e})"
                    );
                }
                Err(e) => {
                    assert_eq!(mutation, Mutation::NoBlocks, "{mutation:?} errored: {e}");
                    assert!(e.0.contains("the previous pass left 0 blocks"), "{e}");
                    println!("block, {mutation:?} (mutated): refused: {e}");
                }
            }
        }
    }

    /// The Metal backend takes checkpoints from inside its 256-token
    /// chunks, and one after a one-token call that ends on a multiple of 64.
    #[test]
    fn metal_forward_checkpointed_returns_the_checkpoints_it_crosses() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let all = seq(200);
        let mut m = f32_backend(&file, &c, 256).unwrap();
        assert_eq!(m.prefill_chunk(), PREFILL_CHUNK);
        assert!(m.forward_checkpointed(&[]).is_err());
        let (_, snaps) = m.forward_checkpointed(&all[..62]).unwrap();
        assert!(snaps.is_empty());
        let (_, snaps) = m.forward_checkpointed(&all[62..63]).unwrap();
        assert!(snaps.is_empty());
        let (_, snaps) = m.forward_checkpointed(&all[63..64]).unwrap();
        assert_eq!(snaps.iter().map(|s| s.pos).collect::<Vec<_>>(), [64]);
        assert_eq!(snaps[0], m.snapshot().unwrap());
        let (_, snaps) = m.forward_checkpointed(&all[64..200]).unwrap();
        assert_eq!(snaps.iter().map(|s| s.pos).collect::<Vec<_>>(), [128, 192]);
        assert_eq!(m.pos(), 200);
    }

    #[test]
    fn metal_truncation_continues_like_an_uninterrupted_metal_run() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let seq = seq(80);
        let mut base = Session::new(f32_backend(&file, &c, 128).unwrap()).unwrap();
        let want = base.prefill(&seq).unwrap().to_vec();
        let mut worst = 0f64;
        for p in [1usize, 63, 64, 70] {
            let mut a = Session::new(f32_backend(&file, &c, 128).unwrap()).unwrap();
            a.prefill(&seq[..75]).unwrap();
            a.truncate(p).unwrap();
            let got = a.prefill(&seq[p..]).unwrap().to_vec();
            // not bit-exact: the replay may run a chunk through other
            // kernels (graph vs candle) than the uninterrupted run did
            let e = rel_rms(&got, &want);
            worst = worst.max(e);
            assert!(e <= TOL_TRUNCATE_TINY, "truncate({p}) {e:.3e}");
            assert_eq!(argmax(&got), argmax(&want));
        }
        println!("truncate then continue vs uninterrupted, worst {worst:.3e}");
    }

    /// The graph over an f16 cache against the scalar session (logits,
    /// greedy tokens and state), a prefill then decode on it, and a
    /// truncation on it against its own uninterrupted run.
    #[test]
    fn an_f16_cache_tracks_the_scalar_and_truncates_consistently() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let f16 = |cap| {
            let b = MetalBackend::new_with_kv(&file, &c, cap, KvType::F16).unwrap();
            assert_eq!(b.state().kv, KvType::F16);
            assert!(
                b.state()
                    .k
                    .iter()
                    .chain(&b.state().v)
                    .all(|t| t.dtype() == candle_core::DType::F16)
            );
            assert!(
                b.state()
                    .conv
                    .iter()
                    .flatten()
                    .all(|t| t.dtype() == candle_core::DType::F32)
            );
            Session::new(b).unwrap()
        };
        let mut m = f16(128);
        let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut sref = Session::new(RefBackend::new(r, 128).unwrap()).unwrap();
        let mut worst = 0f64;
        for (p, t) in seq(70).into_iter().enumerate() {
            let a = m.decode_step(t).unwrap().to_vec();
            let b = sref.decode_step(t).unwrap().to_vec();
            worst = worst.max(rel_rms(&a, &b));
            assert_eq!(argmax(&a), argmax(&b), "f16 cache: greedy token at {p}");
        }
        let es = state_err(&m, &sref);
        println!(
            "f16 cache vs scalar over 70 positions: worst logits {worst:.3e}, K/V and conv {es:.3e}"
        );
        assert!(worst <= TOL_DECODE_F16, "{worst:.3e}");
        assert!(es <= TOL_DECODE_F16, "state {es:.3e}");
        // a prefill then graph steps on an f16 cache
        let mut m = f16(64);
        let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut sref = Session::new(RefBackend::new(r, 64).unwrap()).unwrap();
        let prompt = [3, 1, 4, 1, 5];
        let mut pw = rel_rms(m.prefill(&prompt).unwrap(), sref.prefill(&prompt).unwrap());
        for t in seq(9) {
            let a = m.decode_step(t).unwrap().to_vec();
            let b = sref.decode_step(t).unwrap().to_vec();
            pw = pw.max(rel_rms(&a, &b));
            assert_eq!(argmax(&a), argmax(&b), "f16 prefill then decode");
        }
        println!("f16 cache prefill then decode vs scalar: worst {pw:.3e}");
        assert!(pw <= TOL_DECODE_F16, "{pw:.3e}");
        let all = seq(80);
        let want = f16(128).prefill(&all).unwrap().to_vec();
        let mut tw = 0f64;
        for p in [1usize, 63, 64, 70] {
            let mut a = f16(128);
            a.prefill(&all[..75]).unwrap();
            a.truncate(p).unwrap();
            let got = a.prefill(&all[p..]).unwrap().to_vec();
            tw = tw.max(rel_rms(&got, &want));
            assert_eq!(argmax(&got), argmax(&want), "f16 truncate({p})");
        }
        println!("f16 truncate then continue: worst {tw:.3e}");
        assert!(tw <= TOL_TRUNCATE_F16, "{tw:.3e}");
    }

    /// The K/V write site is seen on an f16 cache too: the row-before
    /// mutation moves the f16 gate by more than 10x, and the graph refuses a
    /// state whose tensors are not of its cache type, a clip past f16's
    /// range, and a cache type mixed up with the tensors'.
    #[test]
    fn an_f16_cache_sees_its_write_site_and_refuses_what_it_cannot_hold() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let run = |mutation: Option<Mutation>| {
            let b = MetalBackend::new_with_kv(&file, &c, 64, KvType::F16).unwrap();
            let mut m = Session::new(b).unwrap();
            let r = RefModel::new(&c, &s, Emulate::default()).unwrap();
            let mut sref = Session::new(RefBackend::new(r, 64).unwrap()).unwrap();
            m.prefill(&[3, 1, 4, 1, 5]).unwrap();
            sref.prefill(&[3, 1, 4, 1, 5]).unwrap();
            *m.backend().graph().mutation.lock().unwrap() = mutation;
            let mut worst = 0f64;
            for t in seq(9) {
                let a = m.decode_step(t).unwrap().to_vec();
                let b = sref.decode_step(t).unwrap().to_vec();
                worst = worst.max(rel_rms(&a, &b));
            }
            worst.max(state_err(&m, &sref))
        };
        let clean = run(None);
        let bad = run(Some(Mutation::KvRowBefore));
        println!("f16 cache: unmutated {clean:.3e}, KvRowBefore (mutated) {bad:.3e}");
        assert!(clean <= TOL_DECODE_F16, "{clean:.3e}");
        assert!(
            bad.is_nan() || bad > 10.0 * TOL_DECODE_F16,
            "the f16 gate {TOL_DECODE_F16:.1e} cannot see the K/V row ({bad:.3e})"
        );
        let mut huge = c.clone();
        huge.qk_clip = 1.0e5;
        let e = MetalBackend::new_with_kv(&file, &huge, 8, KvType::F16).unwrap_err();
        assert!(e.0.contains("f16"), "{e}");
        assert!(MetalBackend::new_with_kv(&file, &huge, 8, KvType::F32).is_ok());
        let mut b = MetalBackend::new_with_kv(&file, &c, 8, KvType::F32).unwrap();
        let row = vec![0.0; c.hidden];
        b.state.kv = KvType::F16;
        let e = b.graph.step(&mut b.state, &row).unwrap_err();
        assert!(e.0.contains("another dtype"), "{e}");
        assert_eq!(b.state.pos, 0);
    }

    #[test]
    fn kv_bytes_are_counted_per_position_and_refused_past_the_device() {
        let mut c = tiny_model_cfg();
        let kv = kv_bytes_for(&c, 10, KvType::F32).unwrap();
        let row = (c.kv_heads * c.head_dim * 4) as u64;
        assert_eq!(kv.per_buffer, row * 10);
        assert_eq!(kv.per_position, row * 2 * c.slots as u64);
        assert_eq!(kv.total, kv.per_position * 10);
        // an f16 cache: exactly half of every figure
        let h = kv_bytes_for(&c, 10, KvType::F16).unwrap();
        assert_eq!(
            (h.per_buffer * 2, h.per_position * 2, h.total * 2),
            (kv.per_buffer, kv.per_position, kv.total)
        );
        // the real model's shape: 48 slots, 8 KV heads of 128
        (c.slots, c.kv_heads, c.head_dim) = (48, 8, 128);
        // `kv_bytes` counts the bytes of the cache type the environment
        // asks for (the variable read here directly, not through
        // `KvType::from_env`), as `MetalBackend::new` allocates
        let f16_env = std::env::var("INKLING_KV_F16").as_deref() == Ok("1");
        assert_eq!(
            kv_bytes(&c, 1).unwrap().per_position,
            if f16_env { 196_608 } else { 393_216 },
            "INKLING_KV_F16=1 set: {f16_env}"
        );
        let real = kv_bytes_for(&c, 1_048_576, KvType::F32).unwrap();
        assert_eq!(real.per_position, 393_216);
        assert_eq!(real.total, 393_216 * 1_048_576);
        let real_h = kv_bytes_for(&c, 1_048_576, KvType::F16).unwrap();
        assert_eq!(real_h.per_position, 196_608);
        for kv in [KvType::F32, KvType::F16] {
            assert!(
                kv_bytes_for(&c, usize::MAX, kv).is_err(),
                "cap * row overflows"
            );
        }
        c.kv_heads = usize::MAX;
        for kv in [KvType::F32, KvType::F16] {
            assert!(kv_bytes_for(&c, 1, kv).is_err(), "the row overflows");
        }
        let lim = DeviceLimits {
            max_buffer: 100,
            working_set: 1000,
        };
        let fits = |per_buffer, total| {
            check_kv_fits(
                &KvBytes {
                    per_buffer,
                    total,
                    per_position: 1,
                },
                &lim,
            )
        };
        assert!(fits(100, 1000).is_ok());
        assert!(fits(101, 1000).unwrap_err().0.contains("largest buffer"));
        assert!(fits(100, 1001).unwrap_err().0.contains("working set"));
    }

    #[test]
    fn bad_tokens_and_a_full_context_are_errors() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let mut m = Session::new(f32_backend(&file, &c, 4).unwrap()).unwrap();
        assert!(m.decode_step(12).is_err());
        assert!(m.prefill(&[0; 5]).is_err());
        m.prefill(&[0; 4]).unwrap();
        assert!(m.decode_step(0).is_err(), "context full");
        assert!(f32_backend(&file, &c, c.context_length + 1).is_err());
        // the graph itself refuses a full state, a bad row and a short state
        let mut b = f32_backend(&file, &c, 4).unwrap();
        let row = vec![0.0; c.hidden];
        b.state.pos = 4;
        assert!(b.graph.step(&mut b.state, &row).is_err());
        b.state.pos = 0;
        assert!(b.graph.step(&mut b.state, &row[1..]).is_err());
        b.state.conv.pop();
        assert!(b.graph.step(&mut b.state, &row).is_err());
        assert_eq!(b.state.pos, 0);
        // a state made on another candle device
        let other = Device::new_metal(0).unwrap();
        let mut foreign = DevState::new(&c, 4, &other).unwrap();
        let e = b.graph.step(&mut foreign, &row).unwrap_err();
        assert!(e.0.contains("another device"), "{e}");
        assert_eq!(foreign.pos, 0);
    }
}
