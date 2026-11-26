//! Layer 0 in scalar Rust against the llama.cpp fixtures. Needs the `Q8_0` file:
//! `INKLING_MAINLINE_GGUF=... cargo test -p inkling-engine --features candle --test layer0_oracle -- --ignored`
//! (about 30 s in a debug build, 3 s with `--release`; `--nocapture` prints every stage).
//! `metal_layer0_matches_scalar` also needs a Metal device and skips without one.

#![cfg(feature = "candle")]

use std::path::{Path, PathBuf};

use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, rel_rms};
use inkling_engine::reflayer0::{
    ClipCounts, Emulate, GgufSource, Layer0Out, Qkvr, WeightSource, attn0_from, ffn0, layer0,
    layer0_with,
};
use inkling_engine::weights::Weights;

fn fixtures() -> Fixtures {
    Fixtures::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")).expect("fixtures")
}

fn open() -> (GgufFile, Weights) {
    let p =
        PathBuf::from(std::env::var("INKLING_MAINLINE_GGUF").expect("set INKLING_MAINLINE_GGUF"));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
}

/// The fixture's `kq_b-0` is `[256 kv cells, tokens, heads]`, of which only the
/// first `tokens` cells are live. Returns the live `[head][token][kv]` cells and
/// the causal subset (`kv <= t`) of both the fixture and `got`.
fn kq_b_views(fx: &Fixtures, got: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t = fx.tensor("kq_b-0").unwrap();
    let [cells, tokens, heads] = t.dims[..] else {
        panic!("kq_b-0 dims {:?}", t.dims)
    };
    let mut live = Vec::new();
    let (mut want_c, mut got_c) = (Vec::new(), Vec::new());
    for h in 0..heads {
        for tok in 0..tokens {
            for kv in 0..tokens {
                let v = t.data[(h * tokens + tok) * cells + kv];
                live.push(v);
                if kv <= tok {
                    want_c.push(v);
                    got_c.push(got[(h * tokens + tok) * tokens + kv]);
                }
            }
        }
    }
    (live, want_c, got_c)
}

/// The fixture's live `kq_b` cells as `[head][token][kv]`.
fn live_kq_b(fx: &Fixtures) -> Vec<f32> {
    let t = fx.tensor("kq_b-0").unwrap();
    let [cells, tokens, heads] = t.dims[..] else {
        panic!("kq_b-0 dims {:?}", t.dims)
    };
    (0..heads * tokens)
        .flat_map(|row| t.data[row * cells..row * cells + tokens].iter().copied())
        .collect()
}

/// Every compared stage with its `rel_rms` against the fixture.
fn errors(fx: &Fixtures, out: &Layer0Out) -> Vec<(&'static str, f64)> {
    let plain: [(&str, &str, &Vec<f32>); 11] = [
        ("inp_embd", "inp_embd", &out.inp_embd),
        ("tok_norm_out", "tok_norm_out", &out.tok_rms),
        ("Qcur-0", "Qcur-0", &out.qcur),
        ("Kcur-0", "Kcur-0", &out.kcur),
        ("Vcur-0", "Vcur-0", &out.vcur),
        ("Rcur-0", "Rcur-0", &out.rcur),
        ("kq_b-0 (all live cells)", "", &out.kq_b),
        ("attn_out-0", "attn_out-0", &out.attn_out),
        ("ffn_inp-0", "ffn_inp-0", &out.ffn_inp),
        ("ffn_out-0", "ffn_out-0", &out.ffn_out),
        ("l_out-0", "l_out-0", &out.l_out),
    ];
    let (live, want_c, got_c) = kq_b_views(fx, &out.kq_b);
    let mut v: Vec<(&'static str, f64)> = plain
        .iter()
        .map(|(label, fname, got)| {
            let e = if fname.is_empty() {
                rel_rms(got, &live)
            } else {
                rel_rms(got, &fx.tensor(fname).unwrap().data)
            };
            (*label, e)
        })
        .collect();
    v.insert(7, ("kq_b-0 (causal cells)", rel_rms(&got_c, &want_c)));
    v
}

/// Per-token `rel_rms` of a `[token][hidden]` tensor, to spot a token whose
/// expert choice flipped.
fn per_token(got: &[f32], want: &[f32], width: usize) -> Vec<f64> {
    got.chunks(width)
        .zip(want.chunks(width))
        .map(|(g, w)| rel_rms(g, w))
        .collect()
}

#[test]
fn fixtures_are_self_consistent() {
    let fx = fixtures();
    assert_eq!(fx.tokens.len(), 16);
    let q = fx.tensor("Qcur-0").unwrap();
    assert_eq!(q.dims, vec![128, 24, 16]);
    assert_eq!(fx.tensor("l_out-0").unwrap().dims, vec![2304, 16]);
    assert_eq!(fx.tensor("kq_b-0").unwrap().dims, vec![256, 16, 24]);
}

/// Per-stage `rel_rms` ceilings for the plain f32 reference against llama.cpp's
/// CPU run, each 1.5x the value measured on the committed fixtures (llama.cpp
/// 46f4da2, `Q8_0` file), rounded up. The reference is deterministic, so the
/// margin only absorbs platform float differences. Measured:
///   `inp_embd` 0, `tok_norm_out` 0, `Qcur` 6.73e-3, `Kcur` 5.96e-3, `Vcur` 3.92e-3,
///   `Rcur` 2.15e-3, `kq_b` (causal cells) 1.74e-3, (all live cells) 1.58e-3,
///   `attn_out`/`ffn_inp` 5.20e-3, `ffn_out` 8.70e-3, `l_out` 6.79e-3.
/// The gap is llama.cpp's rounding, not the math: see
/// `llama_cpp_roundings_explain_the_gap`, which reproduces those roundings and
/// gets everything through `attn_out` to ~2e-7 and `ffn_out` to ~3e-5.
const TOL: [(&str, f64); 13] = [
    ("inp_embd", 1e-6),
    ("tok_norm_out", 1e-6),
    ("Qcur-0", 1.1e-2),
    ("Kcur-0", 9.0e-3),
    ("Vcur-0", 6.0e-3),
    ("Rcur-0", 3.3e-3),
    ("kq_b-0 (all live cells)", 2.4e-3),
    ("kq_b-0 (causal cells)", 2.7e-3),
    ("attn_out-0", 8.0e-3),
    ("ffn_inp-0", 8.0e-3),
    ("ffn_out-0", 1.4e-2),
    ("l_out-0", 1.1e-2),
    ("ffn_out-0 from llama.cpp's ffn_inp", 1.1e-2),
];

/// Ceilings with llama.cpp's roundings emulated (`Emulate` all on), each
/// about 2x the measured value. Measured: `Qcur` 1.50e-7, `Kcur` 1.57e-7,
/// `Vcur` 1.29e-7, `Rcur` 1.25e-7, `kq_b` 1.45e-7 / 1.58e-7, `attn_out` 1.52e-7,
/// `ffn_out` 2.67e-5, `l_out` 1.98e-5, `ffn_out` from llama.cpp's `ffn_inp`
/// 2.67e-5. Everything up to `attn_out` is bit-close (f32 rounding); the FFN
/// keeps a 2.7e-5 residual, concentrated on token 6 (1.2e-4) and carried to the
/// next tokens by the post conv, whether fed our `ffn_inp` or llama.cpp's.
/// Platform dependent: the emulation reproduces an ARM CPU run.
const TOL_EMULATED: [(&str, f64); 13] = [
    ("inp_embd", 1e-6),
    ("tok_norm_out", 1e-6),
    ("Qcur-0", 3e-7),
    ("Kcur-0", 3.2e-7),
    ("Vcur-0", 2.6e-7),
    ("Rcur-0", 2.5e-7),
    ("kq_b-0 (all live cells)", 2.9e-7),
    ("kq_b-0 (causal cells)", 3.2e-7),
    ("attn_out-0", 3.1e-7),
    ("ffn_inp-0", 3.1e-7),
    ("ffn_out-0", 5.4e-5),
    ("l_out-0", 4e-5),
    ("ffn_out-0 from llama.cpp's ffn_inp", 5.4e-5),
];

/// Runs layer 0 with `emu` and checks every stage named in `tol`, printing
/// all of them.
fn check(emu: Emulate, tol: &[(&str, f64)]) {
    let fx = fixtures();
    let (f, w) = open();
    let src = GgufSource::new(&f);
    let out = if emu == Emulate::default() {
        layer0(&w, &src, &fx.tokens).unwrap()
    } else {
        layer0_with(&w, &src, &fx.tokens, emu).unwrap()
    };
    let want_ffn = &fx.tensor("ffn_out-0").unwrap().data;
    let iso = ffn0(&w, &src, &out.x, &fx.tensor("ffn_inp-0").unwrap().data, emu).unwrap();
    let mut errs = errors(&fx, &out);
    errs.push((
        "ffn_out-0 from llama.cpp's ffn_inp",
        rel_rms(&iso, want_ffn),
    ));
    println!("--- {emu:?}");
    for (name, e) in &errs {
        println!("{name}: {e:.3e}");
    }
    let pt: Vec<String> = per_token(&out.ffn_out, want_ffn, 2304)
        .iter()
        .map(|e| format!("{e:.1e}"))
        .collect();
    println!("ffn_out per token: {}", pt.join(" "));
    for (name, limit) in tol {
        let e = errs
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no stage {name}"))
            .1;
        assert!(
            e <= *limit,
            "{name} differs from llama.cpp by {e:.3e} (> {limit:.1e})"
        );
    }
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn layer0_matches_llama_cpp() {
    check(Emulate::default(), &TOL);
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn llama_cpp_roundings_explain_the_gap() {
    check(
        Emulate {
            q8_activations: true,
            f16_attention: true,
        },
        &TOL_EMULATED,
    );
}

/// Rows of a fixture tensor whose L2 norm sits at `threshold` (to 1e-4
/// relative): the rows llama.cpp's clip shrank, since a clipped row leaves
/// with norm `threshold * n / (n + 1e-6)` and an unclipped one below it.
fn clipped_rows(data: &[f32], width: usize, threshold: f32) -> (usize, f32) {
    let mut n = 0;
    let mut max_ratio = 0.0f32;
    for row in data.chunks(width) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        max_ratio = max_ratio.max(norm / threshold);
        if norm >= threshold * (1.0 - 1e-4) {
            n += 1;
        }
    }
    (n, max_ratio)
}

/// How much of the fixture the clip covers. If no row were clipped, a wrong
/// clip constant would pass every other oracle check, so the model-free
/// tests in `refops` and `reflayer0` pin the clip on synthetic rows; this
/// test asserts that the reference clips exactly the rows llama.cpp did and
/// prints how many that is.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn clip_coverage_matches_llama_cpp() {
    let fx = fixtures();
    let (file, w) = open();
    let src = GgufSource::new(&file);
    let out = layer0(&w, &src, &fx.tokens).unwrap();
    let cfg = &w.cfg;
    let rows = |name: &str, width: usize, threshold: f32| {
        clipped_rows(&fx.tensor(name).unwrap().data, width, threshold)
    };
    let (q, q_max) = rows("Qcur-0", cfg.head_dim, cfg.qk_clip);
    let (k, k_max) = rows("Kcur-0", cfg.head_dim, cfg.qk_clip);
    let (rel, rel_max) = rows("Rcur-0", cfg.n_relative, cfg.relative_clip);
    let tokens = fx.tokens.len();
    println!(
        "clipped rows (ours / llama.cpp): Q {}/{q} of {}, K {}/{k} of {}, Rel {}/{rel} of {}",
        out.clipped.q,
        tokens * cfg.heads,
        out.clipped.k,
        tokens * cfg.kv_heads,
        out.clipped.rel,
        tokens * cfg.heads
    );
    println!(
        "largest post-clip norm / threshold in the fixture: Q {q_max:.4}, K {k_max:.4}, Rel {rel_max:.4}"
    );
    assert_eq!(out.clipped, ClipCounts { q, k, rel });
}

/// Steps 6 to 8 fed llama.cpp's own post-clip `Qcur`/`Kcur`/`Vcur`/`Rcur`,
/// with `x` rebuilt exactly from the fixture `tok_norm_out` (which matches at
/// 0). Measured `rel_rms` of `attn_out` (which includes the post conv)
/// against the fixture, by emulation: plain 4.54e-3; `Q8_0` activations
/// 1.06e-3; + f16 K/V/mask 6.80e-7; the same with llama.cpp's own `kq_b`
/// 6.80e-7. Gate: about 2x the fully emulated value.
const ATTN_ISOLATED_TOL: f64 = 1.4e-6;

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn attention_from_llama_cpp_inputs_matches() {
    let fx = fixtures();
    let (file, w) = open();
    let src = GgufSource::new(&file);
    let hid = w.cfg.hidden;
    let norm_w = src.f32s("token_embd_norm.weight").unwrap();
    let x: Vec<f32> = fx
        .tensor("tok_norm_out")
        .unwrap()
        .data
        .iter()
        .enumerate()
        .map(|(i, v)| v * norm_w[i % hid])
        .collect();
    let data = |name: &str| &fx.tensor(name).unwrap().data;
    let rows = Qkvr {
        qcur: data("Qcur-0"),
        kcur: data("Kcur-0"),
        vcur: data("Vcur-0"),
        rcur: data("Rcur-0"),
        kq_b: None,
    };
    let live = live_kq_b(&fx);
    let want = data("attn_out-0");
    let full = Emulate {
        q8_activations: true,
        f16_attention: true,
    };
    let q8_only = Emulate {
        q8_activations: true,
        ..Emulate::default()
    };
    let fixture_bias = Qkvr {
        kq_b: Some(&live),
        ..rows
    };
    let runs = [
        ("plain", Emulate::default(), rows),
        ("q8", q8_only, rows),
        ("q8 + f16 K/V/mask", full, rows),
        ("q8 + f16, llama.cpp's own kq_b", full, fixture_bias),
    ];
    let mut gated = Vec::new();
    for (label, emu, rows) in runs {
        let got = attn0_from(&w, &src, &x, rows, emu).unwrap();
        let (_, want_c, got_c) = kq_b_views(&fx, &got.kq_b);
        let e = rel_rms(&got.attn_out, want);
        println!(
            "{label}: attn_out {e:.3e}, kq_b (causal) {:.3e}",
            rel_rms(&got_c, &want_c)
        );
        let pt: Vec<String> = per_token(&got.attn_out, want, hid)
            .iter()
            .map(|e| format!("{e:.1e}"))
            .collect();
        println!("  attn_out per token: {}", pt.join(" "));
        if emu == full {
            gated.push((label, e));
        }
    }
    // both fully emulated runs: our own bias from llama.cpp's Rcur, and its kq_b
    assert_eq!(gated.len(), 2);
    for (label, e) in gated {
        assert!(
            e <= ATTN_ISOLATED_TOL,
            "{label}: attention fed llama.cpp's inputs differs by {e:.3e} (> {ATTN_ISOLATED_TOL:.1e})"
        );
    }
}

/// Per-field `rel_rms` ceilings for the Metal path against the scalar
/// reference on the oracle prompt, each about 2x the measured value
/// (identical over five runs on an M-series GPU). Measured: `inp_embd` 0,
/// `tok_rms` 9.24e-8, `x` 1.05e-7, `qcur` 8.21e-7, `kcur` 8.09e-7, `vcur` 5.77e-7,
/// `rcur` 5.71e-7, `kq_b` 7.23e-7, `attn_out`/`ffn_inp` 1.06e-6, `ffn_out` 1.17e-6,
/// `l_out` 9.85e-7. Both sides are plain f32 and differ only in accumulation
/// (the scalar reference sums projections in f64, Metal in f32 in its own
/// order), so these are rounding level, about 3 orders of magnitude below the
/// fixture gates: a translation bug lands far above them.
const TOL_METAL_VS_SCALAR: [(&str, f64); 12] = [
    ("inp_embd", 0.0),
    ("tok_rms", 2e-7),
    ("x", 2.2e-7),
    ("qcur", 1.7e-6),
    ("kcur", 1.7e-6),
    ("vcur", 1.2e-6),
    ("rcur", 1.2e-6),
    ("kq_b", 1.5e-6),
    ("attn_out", 2.2e-6),
    ("ffn_inp", 2.2e-6),
    ("ffn_out", 2.4e-6),
    ("l_out", 2e-6),
];

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn metal_layer0_matches_scalar() {
    use inkling_engine::metal::layer0_metal;
    let Ok(dev) = candle_core::Device::new_metal(0) else {
        eprintln!("SKIPPED: metal_layer0_matches_scalar: no Metal device");
        return;
    };
    let fx = fixtures();
    let (f, w) = open();
    let src = GgufSource::new(&f);
    let scalar = layer0(&w, &src, &fx.tokens).unwrap();
    let gpu = layer0_metal(&w, &src, &fx.tokens, &dev).unwrap();
    let fields: [(&str, &Vec<f32>, &Vec<f32>); 12] = [
        ("inp_embd", &gpu.inp_embd, &scalar.inp_embd),
        ("tok_rms", &gpu.tok_rms, &scalar.tok_rms),
        ("x", &gpu.x, &scalar.x),
        ("qcur", &gpu.qcur, &scalar.qcur),
        ("kcur", &gpu.kcur, &scalar.kcur),
        ("vcur", &gpu.vcur, &scalar.vcur),
        ("rcur", &gpu.rcur, &scalar.rcur),
        ("kq_b", &gpu.kq_b, &scalar.kq_b),
        ("attn_out", &gpu.attn_out, &scalar.attn_out),
        ("ffn_inp", &gpu.ffn_inp, &scalar.ffn_inp),
        ("ffn_out", &gpu.ffn_out, &scalar.ffn_out),
        ("l_out", &gpu.l_out, &scalar.l_out),
    ];
    for ((name, a, b), (tname, limit)) in fields.iter().zip(TOL_METAL_VS_SCALAR) {
        assert_eq!(*name, tname);
        let e = rel_rms(a, b);
        println!("{name}: Metal vs scalar rel_rms {e:.3e}");
        assert!(
            e <= limit,
            "{name}: Metal differs from the scalar reference by {e:.3e} (> {limit:.1e})"
        );
    }
    assert_eq!(gpu.clipped, scalar.clipped, "clip counts");
    // the oracle, at the plain reference's per-stage gates (Metal is plain f32)
    let want = errors(&fx, &scalar);
    for ((name, e), (_, e_scalar)) in errors(&fx, &gpu).iter().zip(&want) {
        let limit = TOL.iter().find(|(n, _)| n == name).unwrap().1;
        println!("{name}: Metal vs llama.cpp {e:.3e} (scalar {e_scalar:.3e})");
        assert!(
            *e <= limit,
            "{name}: Metal differs from llama.cpp by {e:.3e} (> {limit:.1e})"
        );
    }
}
