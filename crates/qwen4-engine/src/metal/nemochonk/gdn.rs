// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Householder gated delta net after its input projections: the Metal
//! side of [`crate::nemochonk::gdn::mix`], for `t` tokens at once.
//!
//! Four dispatches, in order:
//!
//! 1. `kernel_qwen4_conv_stream`, reused unchanged: its history is
//!    `[conv-1][channels]` oldest first and its weight `[channels][conv]`,
//!    exactly [`crate::nemochonk::gdn::GdnState::conv`] and
//!    [`crate::nemochonk::gdn::MixW::conv`] (`ssm_conv1d` as loaded), and it
//!    applies silu and keeps the raw rows as history, as the CPU does.
//! 2. `kernel_nemo_gdn_prep`: the q/k L2 norms, beta's sigmoid and the
//!    per-token decay `exp(g)`, all in place.
//! 3. `kernel_nemo_gdn_scan`: the `r` delta-rule sub-steps per token, the
//!    decay on the first only, and the scaled read of the last.
//! 4. `kernel_nemo_gdn_out`: `* silu(gate)`, per-head RMS norm, `* norm`.

use crate::metal::nemochonk::weights::GdnRes;
use crate::metal::qwen4::args::ConvStreamArgs;
use crate::metal::{Args, Batch, Grid, View, pod};
use crate::nemochonk::config::Config;
use crate::{Error, Result};

/// `NEMO_GDN_DK`: the key width the kernels are built for (`Config` refuses
/// any other).
pub const DK: usize = 128;

/// Widest convolution `kernel_qwen4_conv_stream` holds (`taps[4]`).
const MAX_CONV: usize = 4;

/// `build_gdn_l2_norm(ctx0, x, 1e-6f)`, as in [`crate::nemochonk::gdn`].
const L2_EPS: f32 = 1e-6;

/// `nemo_gdn_prep_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PrepArgs {
    n_tokens: u32,
    n_head: u32,
    steps: u32,
    channels: u32,
    decay_min: f32,
    l2_eps: f32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(size_of::<PrepArgs>() == 32);
pod!(PrepArgs);

/// `nemo_gdn_scan_args`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ScanArgs {
    n_tokens: u32,
    n_head: u32,
    dv: u32,
    steps: u32,
    channels: u32,
    scale: f32,
    n_snaps: u32,
    pad1: u32,
}
const _: () = assert!(size_of::<ScanArgs>() == 32);
pod!(ScanArgs);

/// `nemo_conv_snap_args`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ConvSnapArgs {
    n_tokens: u32,
    n_channels: u32,
    conv_kernel: u32,
    n_snaps: u32,
}
const _: () = assert!(size_of::<ConvSnapArgs>() == 16);
pod!(ConvSnapArgs);

/// Optional per-token GDN state and conv history snapshot destinations for
/// speculative verify (`1..=3` snapshots, captured after tokens `0..n_snaps`).
#[derive(Debug, Clone, Copy)]
pub struct Snap<'a> {
    pub s: [View<'a>; 3],
    pub conv: [View<'a>; 3],
    pub n_snaps: usize,
}

/// `nemo_gdn_out_args`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct OutArgs {
    n_tokens: u32,
    n_head: u32,
    dv: u32,
    eps: f32,
}
const _: () = assert!(size_of::<OutArgs>() == 16);
pod!(OutArgs);

/// The layer's small f32 weights (the views of [`GdnRes`]).
#[derive(Debug, Clone, Copy)]
pub struct MixW<'a> {
    /// `ssm_conv1d`, `[channels][conv]`, tap 0 the oldest row.
    pub conv: View<'a>,
    /// `ssm_a` (h).
    pub a: View<'a>,
    /// `ssm_dt.bias` (h).
    pub dt_b: View<'a>,
    /// `ssm_norm` (h*dv).
    pub norm: View<'a>,
}

impl<'a> MixW<'a> {
    /// The resident block's buffers.
    #[must_use]
    pub fn of(w: &'a GdnRes) -> Self {
        Self {
            conv: w.conv.all(),
            a: w.a.all(),
            dt_b: w.dt_b.all(),
            norm: w.norm.all(),
        }
    }
}

/// A layer's recurrent state, laid out as
/// [`crate::nemochonk::gdn::GdnState`] so the two copy across unchanged.
#[derive(Debug, Clone, Copy)]
pub struct State<'a> {
    /// `[h][dv][dk]` f32: row `(h, j)` is column `j` of the head's `S`.
    pub s: View<'a>,
    /// The last `conv-1` raw qkv rows, `[conv-1][channels]`, oldest first.
    pub conv: View<'a>,
}

/// The `t` tokens' projections, `[t][..]` each. `qkv`, `beta` and `alpha`
/// are consumed: [`mix`] overwrites them in place.
#[derive(Debug, Clone, Copy)]
pub struct Proj<'a> {
    /// `wq x ++ wk x ++ wv x`, `[t][channels]`; left holding the conv output
    /// with q and k L2-normalised.
    pub qkv: View<'a>,
    /// `ssm_beta x`, `[t][step][head]`, pre-sigmoid; left holding the
    /// sigmoid.
    pub beta: View<'a>,
    /// `ssm_alpha x`, `[t][h]`; left holding the decay `exp(g)`.
    pub alpha: View<'a>,
    /// `wg x`, `[t][h*dv]`, pre-silu; read only.
    pub gate: View<'a>,
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo gdn {what} {v}")))
}

fn need(v: &View<'_>, n: usize, what: &str) -> Result<()> {
    if v.holds_f32(n) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo gdn {what}: {} bytes for {n} f32",
            v.bytes()
        )))
    }
}

/// The shapes the kernels are built for, checked against `cfg`.
fn check_cfg(cfg: &Config) -> Result<()> {
    let ok = cfg.gdn_dk == DK
        && cfg.gdn_heads > 0
        && cfg.gdn_dv > 0
        && cfg.gdn_dv.is_multiple_of(4)
        && cfg.householder > 0
        && (2..=MAX_CONV).contains(&cfg.gdn_conv);
    if ok {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo gdn: unsupported shape heads {} dk {} dv {} r {} conv {}",
            cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv, cfg.householder, cfg.gdn_conv
        )))
    }
}

/// Every view large enough for `t` tokens, the float4-read views 16-byte
/// aligned, `out` clear of the rest, and the views written in place clear of
/// each other.
fn check_views(
    cfg: &Config,
    w: &MixW<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    let (heads, dk, dv) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv);
    let steps = cfg.householder;
    let taps = cfg.gdn_conv;
    let channels = cfg.gdn_channels();
    need(&w.conv, channels * taps, "conv weight")?;
    need(&w.a, heads, "a")?;
    need(&w.dt_b, heads, "dt_b")?;
    need(&w.norm, heads * dv, "norm")?;
    need(&st.s, heads * dv * dk, "state")?;
    need(&st.conv, (taps - 1) * channels, "conv state")?;
    need(&proj.qkv, t * channels, "qkv")?;
    need(&proj.beta, t * steps * heads, "beta")?;
    need(&proj.alpha, t * heads, "alpha")?;
    need(&proj.gate, t * heads * dv, "gate")?;
    need(&out, t * heads * dv, "out")?;
    // The float4 loads of the prep and scan kernels.
    for (name, v) in [("qkv", proj.qkv), ("state", st.s), ("conv state", st.conv)] {
        if v.off % 16 != 0 {
            return Err(Error::Format(format!(
                "nemo gdn {name}: byte offset {} is not 16-byte aligned",
                v.off
            )));
        }
    }
    for (name, v) in [
        ("qkv", proj.qkv),
        ("beta", proj.beta),
        ("alpha", proj.alpha),
        ("gate", proj.gate),
        ("state", st.s),
        ("conv state", st.conv),
    ] {
        if out.overlaps(&v) {
            return Err(Error::Format(format!("nemo gdn: out overlaps {name}")));
        }
    }
    // The views written in place must not share a byte either.
    let written = [
        ("qkv", proj.qkv),
        ("conv state", st.conv),
        ("beta", proj.beta),
        ("alpha", proj.alpha),
        ("state", st.s),
    ];
    for (i, (a, va)) in written.iter().enumerate() {
        for (b, vb) in &written[i + 1..] {
            if va.overlaps(vb) {
                return Err(Error::Format(format!("nemo gdn: {a} overlaps {b}")));
            }
        }
    }
    Ok(())
}

/// [`crate::nemochonk::gdn::mix`] over `t` tokens: the conv, the `r`
/// delta-rule sub-steps per head and token, the gate and the per-head norm.
/// Writes the pre-`wo` output to `out` (`[t][h*dv]`) and advances `st`.
/// The tokens run in order through one scan, so `t` tokens in one call equal
/// `t` calls of one token.
///
/// `qkv`, `beta` and `alpha` are overwritten (see [`Proj`]); `out` must not
/// overlap any input or the state, the views written in place (`qkv`, the
/// conv state, `beta`, `alpha`, the state) must not overlap each other, and
/// `qkv` and both state views must start 16-byte aligned.
///
/// # Errors
/// A shape the kernels do not support, a view too small or misaligned,
/// overlapping views, or a failed dispatch. Nothing is dispatched for `t == 0`.
pub fn mix(
    batch: &mut Batch<'_>,
    cfg: &Config,
    w: &MixW<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    mix_impl(batch, cfg, w, st, proj, out, t, None)
}

/// As [`mix`], additionally capturing post-token GDN state and conv history
/// snapshots after tokens `0..snap.n_snaps` for O(1) speculative rollback.
///
/// # Errors
/// As [`mix`], or if `snap.n_snaps` exceeds 3.
#[expect(clippy::too_many_arguments, reason = "mix with speculative snapshots")]
pub fn mix_snap(
    batch: &mut Batch<'_>,
    cfg: &Config,
    w: &MixW<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    out: View<'_>,
    t: usize,
    snap: &Snap<'_>,
) -> Result<()> {
    if snap.n_snaps == 0 {
        return mix_impl(batch, cfg, w, st, proj, out, t, None);
    }
    if snap.n_snaps > 3 {
        return Err(Error::Format(format!(
            "nemo gdn mix_snap: n_snaps {} > 3",
            snap.n_snaps
        )));
    }
    mix_impl(batch, cfg, w, st, proj, out, t, Some(snap))
}

#[expect(clippy::too_many_arguments, reason = "conv dispatch helper")]
fn dispatch_conv(
    batch: &mut Batch<'_>,
    w: &MixW<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    t32: u32,
    channels: usize,
    c32: u32,
    taps: usize,
    snap: Option<&Snap<'_>>,
) -> Result<()> {
    let grid = Grid::Groups([channels.div_ceil(256), 1, 1], [256, 1, 1]);
    if let Some(sn) = snap {
        let conv = ConvSnapArgs {
            n_tokens: t32,
            n_channels: c32,
            conv_kernel: u32_of(taps, "conv")?,
            n_snaps: u32_of(sn.n_snaps, "n_snaps")?,
        };
        batch.dispatch(
            "kernel_nemo_conv_stream_snap",
            0,
            &Args::new()
                .val(0, &conv)
                .buf(1, proj.qkv)
                .buf(2, st.conv)
                .buf(3, w.conv)
                .buf(4, sn.conv[0])
                .buf(5, sn.conv[1])
                .buf(6, sn.conv[2]),
            grid,
        )
    } else {
        let conv = ConvStreamArgs {
            n_tokens: t32,
            n_channels: c32,
            conv_kernel: u32_of(taps, "conv")?,
            apply_silu: 1,
        };
        batch.dispatch(
            "kernel_qwen4_conv_stream",
            0,
            &Args::new()
                .val(0, &conv)
                .buf(1, proj.qkv)
                .buf(2, st.conv)
                .buf(3, w.conv),
            grid,
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "scan dispatch helper")]
fn dispatch_scan(
    batch: &mut Batch<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    out: View<'_>,
    base: ScanArgs,
    heads: usize,
    dv: usize,
    snap: Option<&Snap<'_>>,
) -> Result<()> {
    let grid = Grid::Groups([dv / 4, heads, 1], [32, 1, 1]);
    if let Some(sn) = snap {
        let scan = ScanArgs {
            n_snaps: u32_of(sn.n_snaps, "n_snaps")?,
            ..base
        };
        batch.dispatch(
            "kernel_nemo_gdn_scan_snap",
            0,
            &Args::new()
                .val(0, &scan)
                .buf(1, proj.qkv)
                .buf(2, proj.beta)
                .buf(3, proj.alpha)
                .buf(4, st.s)
                .buf(5, out)
                .buf(6, sn.s[0])
                .buf(7, sn.s[1])
                .buf(8, sn.s[2]),
            grid,
        )
    } else {
        batch.dispatch(
            "kernel_nemo_gdn_scan",
            0,
            &Args::new()
                .val(0, &base)
                .buf(1, proj.qkv)
                .buf(2, proj.beta)
                .buf(3, proj.alpha)
                .buf(4, st.s)
                .buf(5, out),
            grid,
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "shared mix implementation")]
fn mix_impl(
    batch: &mut Batch<'_>,
    cfg: &Config,
    w: &MixW<'_>,
    st: &State<'_>,
    proj: &Proj<'_>,
    out: View<'_>,
    t: usize,
    snap: Option<&Snap<'_>>,
) -> Result<()> {
    check_cfg(cfg)?;
    check_views(cfg, w, st, proj, out, t)?;
    let (heads, dk, dv) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv);
    let steps = cfg.householder;
    let taps = cfg.gdn_conv;
    let channels = cfg.gdn_channels();
    if t == 0 {
        return Ok(());
    }
    let t32 = u32_of(t, "tokens")?;
    let h32 = u32_of(heads, "heads")?;
    let r32 = u32_of(steps, "steps")?;
    let c32 = u32_of(channels, "channels")?;
    let dv32 = u32_of(dv, "dv")?;

    dispatch_conv(batch, w, st, proj, t32, channels, c32, taps, snap)?;

    let prep = PrepArgs {
        n_tokens: t32,
        n_head: h32,
        steps: r32,
        channels: c32,
        decay_min: cfg.decay_min,
        l2_eps: L2_EPS,
        pad0: 0,
        pad1: 0,
    };
    batch.dispatch(
        "kernel_nemo_gdn_prep",
        0,
        &Args::new()
            .val(0, &prep)
            .buf(1, proj.qkv)
            .buf(2, proj.beta)
            .buf(3, proj.alpha)
            .buf(4, w.a)
            .buf(5, w.dt_b),
        Grid::Groups([(1 + steps) * heads, t, 1], [32, 1, 1]),
    )?;

    // `1/sqrt(S_v)` of the kernel, with `S_v` the padded value width (dk):
    // FINDINGS.md, "NemoChonk GDN output scale".
    let scale =
        1.0 / f32::from(u16::try_from(dk).map_err(|_| Error::Format("nemo gdn dk".into()))?).sqrt();
    let scan_base = ScanArgs {
        n_tokens: t32,
        n_head: h32,
        dv: dv32,
        steps: r32,
        channels: c32,
        scale,
        n_snaps: 0,
        pad1: 0,
    };
    dispatch_scan(batch, st, proj, out, scan_base, heads, dv, snap)?;

    let fin = OutArgs {
        n_tokens: t32,
        n_head: h32,
        dv: dv32,
        eps: cfg.rms_eps,
    };
    batch.dispatch(
        "kernel_nemo_gdn_out",
        0,
        &Args::new()
            .val(0, &fin)
            .buf(1, out)
            .buf(2, proj.gate)
            .buf(3, w.norm),
        Grid::Groups([heads, t, 1], [32, 1, 1]),
    )
}
