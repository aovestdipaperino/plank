//! Metal against the scalar reference and llama.cpp on the real files.
//! Ignored: needs `INKLING_MAINLINE_GGUF` (and `INKLING_UNSLOTH_GGUF` for the
//! unsloth tests) and a Metal device (prints SKIPPED without one).
//! `cargo test --release -p inkling-engine --features candle --test session_oracle -- --ignored --nocapture --test-threads 1`

#![cfg(all(feature = "candle", target_os = "macos"))]

use std::path::{Path, PathBuf};

use candle_core::Device;
use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, rel_rms};
use inkling_engine::prefill::{DevState, PrefillModel};
use inkling_engine::weights::Weights;

/// The Metal prefill's last-token logits against llama.cpp's `result_output`:
/// measured 2.978e-2 (2026-11-26, llama.cpp 46f4da2, M-series GPU), against
/// the scalar pass's 2.980e-2 (`forward_oracle.rs` `TOL_LOGITS`); gate about
/// 2x, the same as `TOL_LOGITS`. Flip-dominated, as there.
const TOL_PREFILL_REAL: f64 = 6.0e-2;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn open(var: &str) -> (GgufFile, Weights) {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
}

fn metal() -> Option<Device> {
    match Device::new_metal(0) {
        Ok(d) => Some(d),
        Err(e) => {
            println!("SKIPPED: no Metal device ({e})");
            None
        }
    }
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

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn metal_prefill_matches_result_output() {
    let Some(dev) = metal() else { return };
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let p = PrefillModel::new(&f, &w.cfg, &dev).unwrap();
    let mut st = DevState::new(&w.cfg, 64, &dev).unwrap();
    let got = p.forward(&mut st, &fx.tokens).unwrap();
    let e = rel_rms(&got, &fx.tensor("result_output").unwrap().data);
    println!(
        "metal prefill vs result_output {e:.3e}, argmax {}",
        argmax(&got)
    );
    assert_eq!(argmax(&got), 149_879);
    assert!(e <= TOL_PREFILL_REAL, "{e:.3e}");
}

/// The Metal prefill against the plain f32 scalar pass on the same file.
/// candle's multi-token `Q8_0` matmul (`kernel_mul_mm_q8_0_f32`) dequantizes
/// the weights to f16 in threadgroup memory (`int8 * half` rounded to half),
/// while the scalar pass and candle's one-token `mul_mv` stay in f32, so the
/// prefill carries a weight rounding the scalar pass does not. Measured
/// (2026-11-26, M-series GPU, the 16-token oracle prompt): last-token logits
/// 9.869e-5 with argmax equal (gate about 2x).
const TOL_PREFILL_VS_SCALAR_LOGITS: f64 = 2.0e-4;

/// Each slot's K and V rows: 1.5e-4 to 2.6e-4 on every slot (worst slot 13)
/// but the two pinned below; gate about 2x.
const TOL_PREFILL_VS_SCALAR_KV: f64 = 5.0e-4;

/// Slots measured above [`TOL_PREFILL_VS_SCALAR_KV`], pinned one by one at
/// about 2x their own figure rather than loosening the common gate. Slot 22
/// (1.515e-3) is token 7 alone (5.9e-3; token 8 1.2e-3, every other token
/// 1.1e-4 to 4.3e-4), with token 7 already at 1.3e-3 in slot 21 and every
/// slot from 24 on back at baseline: a local disturbance, consistent with a
/// router near-tie or a clip edge that the f16 weight rounding tips, not
/// localized further here. Slot 23 (6.0e-4) is raised over all tokens
/// (2.0e-4 to 1.2e-3). A new slot over the common gate fails the test.
const PINNED_KV: [(usize, f64); 2] = [(22, 3.0e-3), (23, 1.2e-3)];

/// Slot 22's tokens other than 7 and 8 stay under the common gate.
const SLOT22_SPIKE_TOKENS: [usize; 2] = [7, 8];

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
#[expect(
    clippy::many_single_char_names,
    reason = "the file's other tests' names"
)]
fn metal_prefill_matches_the_scalar_reference() {
    use inkling_engine::reflayer0::{Emulate, GgufSource};
    use inkling_engine::refmodel::{RefModel, Want};
    use inkling_engine::state::State;
    use std::fmt::Write as _;
    let Some(dev) = metal() else { return };
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let p = PrefillModel::new(&f, &w.cfg, &dev).unwrap();
    let mut ds = DevState::new(&w.cfg, 64, &dev).unwrap();
    let got = p.forward(&mut ds, &fx.tokens).unwrap();
    let src = GgufSource::new(&f);
    let r = RefModel::new(&w.cfg, &src, Emulate::default()).unwrap();
    let mut st = State::new(&w.cfg, 64).unwrap();
    let want = r
        .forward(&mut st, &fx.tokens, Want::Last, None)
        .unwrap()
        .remove(0);
    let e = rel_rms(&got, &want);
    let kv_w = w.cfg.kv_heads * w.cfg.head_dim;
    let mut line = String::new();
    let mut over = Vec::new();
    for slot in 0..w.cfg.slots {
        let (k, v) = ds.kv_host(slot).unwrap();
        let ekv = rel_rms(&k, &st.slots[slot].k).max(rel_rms(&v, &st.slots[slot].v));
        write!(line, " {slot}:{ekv:.1e}").unwrap();
        let gate = PINNED_KV
            .iter()
            .find(|(s, _)| *s == slot)
            .map_or(TOL_PREFILL_VS_SCALAR_KV, |(_, g)| *g);
        if ekv > gate {
            over.push((slot, ekv, gate));
        }
        if slot == 22 {
            for t in (0..fx.tokens.len()).filter(|t| !SLOT22_SPIKE_TOKENS.contains(t)) {
                let rows = t * kv_w..(t + 1) * kv_w;
                let et = rel_rms(&k[rows.clone()], &st.slots[slot].k[rows.clone()])
                    .max(rel_rms(&v[rows.clone()], &st.slots[slot].v[rows]));
                if et > TOL_PREFILL_VS_SCALAR_KV {
                    over.push((100 + t, et, TOL_PREFILL_VS_SCALAR_KV));
                }
            }
        }
    }
    println!("metal prefill vs scalar, per slot worst of K/V:{line}");
    println!(
        "metal prefill vs scalar: logits {e:.3e}, argmax {} / {}",
        argmax(&got),
        argmax(&want)
    );
    assert_eq!(argmax(&got), argmax(&want));
    assert!(e <= TOL_PREFILL_VS_SCALAR_LOGITS, "logits {e:.3e}");
    assert!(
        over.is_empty(),
        "K/V over the gate (slot, error, gate; 100+t is a slot-22 token): {over:?}"
    );
}
