//! The Spec D prefill decision: the block graph as a prefill against the
//! candle prefill, in speed and in agreement with the scalar pass.
//! Measurements, not gates: they print and only fail if they cannot run.
//! Run each alone, release, on a quiet machine:
//! `cargo test --release -p inkling-engine --features candle --test prefill_decision -- --ignored --nocapture --test-threads 1 --exact <name>`

#![cfg(all(feature = "candle", target_os = "macos"))]
#![expect(clippy::many_single_char_names, reason = "a measurement script")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, Generated, rel_rms};
use inkling_engine::metalbackend::MetalBackend;
use inkling_engine::reflayer0::{Emulate, GgufSource};
use inkling_engine::refmodel::{RefModel, Want};
use inkling_engine::session::Backend;
use inkling_engine::state::State;
use inkling_engine::weights::Weights;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn open(var: &str) -> (GgufFile, Weights) {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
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

/// The median of three timed runs after one warm-up run.
fn warm_median(mut run: impl FnMut() -> f64) -> f64 {
    run();
    let mut t = [run(), run(), run()];
    t.sort_by(f64::total_cmp);
    t[1]
}

#[test]
#[ignore = "needs both files and a Metal device"]
fn prefill_paths_speed() {
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let mut seq = g.prompt_tokens.clone();
    seq.extend(&g.generated);
    let toks: Vec<i32> = seq.iter().copied().cycle().take(256).collect();
    for var in ["INKLING_MAINLINE_GGUF", "INKLING_UNSLOTH_GGUF"] {
        let (f, w) = open(var);
        let mut b = MetalBackend::new_with_block(&f, &w.cfg, 512, 256).unwrap();
        let zero = b.snapshot().unwrap();
        for n in [25usize, 64, 128, 256] {
            let candle = warm_median(|| {
                b.restore(&zero).unwrap();
                let t = Instant::now();
                b.forward(&toks[..n]).unwrap();
                t.elapsed().as_secs_f64()
            });
            let graph = warm_median(|| {
                b.restore(&zero).unwrap();
                let t = Instant::now();
                b.graph_prefill(&toks[..n]).unwrap();
                t.elapsed().as_secs_f64()
            });
            println!(
                "{var}: {n} tokens, candle prefill {candle:.3} s, graph prefill {graph:.3} s, ratio {:.2}",
                graph / candle
            );
        }
    }
}

/// The graph prefill of the 16-token oracle prompt against the plain f32
/// scalar pass: last-token logits, argmax, every slot's K/V, and the candle
/// prefill's figures beside them.
fn against_the_scalar(var: &str) {
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open(var);
    let c = &w.cfg;
    let mut b = MetalBackend::new_with_block(&f, c, 64, 256).unwrap();
    let zero = b.snapshot().unwrap();
    let graph = b.graph_prefill(&fx.tokens).unwrap();
    let gkv: Vec<_> = (0..c.slots)
        .map(|s| b.state().kv_host(s).unwrap())
        .collect();
    b.restore(&zero).unwrap();
    let candle = b.forward(&fx.tokens).unwrap();
    let src = GgufSource::new(&f);
    let r = RefModel::new(c, &src, Emulate::default()).unwrap();
    let mut st = State::new(c, 64).unwrap();
    let want = r
        .forward(&mut st, &fx.tokens, Want::Last, None)
        .unwrap()
        .remove(0);
    let worst_kv = gkv
        .iter()
        .zip(&st.slots)
        .map(|((k, v), s)| rel_rms(k, &s.k).max(rel_rms(v, &s.v)))
        .fold(0f64, f64::max);
    println!(
        "{var}: graph prefill vs scalar logits {:.3e} (argmax {} / {}), worst slot K/V {worst_kv:.3e}; candle prefill vs scalar logits {:.3e}",
        rel_rms(&graph, &want),
        argmax(&graph),
        argmax(&want),
        rel_rms(&candle, &want)
    );
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn graph_prefill_against_the_scalar_mainline() {
    against_the_scalar("INKLING_MAINLINE_GGUF");
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device; the scalar half takes minutes"]
fn graph_prefill_against_the_scalar_unsloth() {
    against_the_scalar("INKLING_UNSLOTH_GGUF");
}
