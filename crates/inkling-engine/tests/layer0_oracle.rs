//! Layer 0 in scalar Rust against the llama.cpp fixtures. Needs the `Q8_0` file:
//! `INKLING_MAINLINE_GGUF=... cargo test -p inkling-engine --features candle --test layer0_oracle -- --ignored`
//! (about 30 s in a debug build, 3 s with `--release`; `--nocapture` prints every stage).

#![cfg(feature = "candle")]

use std::path::{Path, PathBuf};

use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, rel_rms};
use inkling_engine::reflayer0::{Emulate, GgufSource, Layer0Out, ffn0, layer0, layer0_with};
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
/// gets the projections to ~1e-4 and an FFN fed llama.cpp's own input to ~3e-5.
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
/// about 2x the measured value. Measured: `Qcur` 1.42e-4, `Kcur` 1.36e-4,
/// `Vcur` 8.99e-5, `Rcur` 4.27e-5, `kq_b` 2.55e-5 / 2.69e-5, `attn_out` 6.46e-4,
/// `ffn_out` from llama.cpp's `ffn_inp` 2.67e-5. The whole-layer `ffn_out`
/// (4.24e-3) is not gated here: once its input differs from llama.cpp's by
/// even 6e-4 the `Q8_0` rounding of the expert inputs no longer lines up, so it
/// falls back to plain `Q8_0` noise.
const TOL_EMULATED: [(&str, f64); 11] = [
    ("inp_embd", 1e-6),
    ("tok_norm_out", 1e-6),
    ("Qcur-0", 3e-4),
    ("Kcur-0", 3e-4),
    ("Vcur-0", 2e-4),
    ("Rcur-0", 1e-4),
    ("kq_b-0 (all live cells)", 6e-5),
    ("kq_b-0 (causal cells)", 6e-5),
    ("attn_out-0", 1.3e-3),
    ("ffn_inp-0", 1.3e-3),
    ("ffn_out-0 from llama.cpp's ffn_inp", 6e-5),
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
