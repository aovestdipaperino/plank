//! The `PLIK` snapshot on the real files: a restored session continues bit
//! for bit, and the size per position is the documented one. Ignored by
//! default: set `INKLING_MAINLINE_GGUF` / `INKLING_UNSLOTH_GGUF` and run
//! with `-- --ignored`. Small on purpose (200 positions, blobs of about
//! 100 MB kept in memory, nothing written to disk).

#![cfg(all(feature = "candle", target_os = "macos"))]

use std::path::PathBuf;
use std::sync::Arc;

use inkling_engine::InklingModel;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn seq(n: usize, salt: usize) -> Vec<i32> {
    (0..n)
        .map(|i| i32::try_from((i * 7919 + salt * 104_729) % 50_000 + 1000).unwrap())
        .collect()
}

fn round_trip(var: &str) {
    let Ok(path) = std::env::var(var) else {
        eprintln!("SKIPPED: set {var} to run this test");
        return;
    };
    let m = Arc::new(InklingModel::open(&PathBuf::from(path)).expect("open"));
    let mut a = m.owned_session(256).unwrap();

    // bytes per position: two snapshots one checkpoint interval apart
    a.prefill(&seq(64, 1)).unwrap();
    let at64 = a.snapshot().unwrap().len();
    a.prefill(&seq(64, 2)).unwrap();
    let at128 = a.snapshot().unwrap().len();
    // 64 positions of K/V and tokens, one more checkpoint and its 8-byte
    // position
    let diff = at128 - at64 - 8;
    assert_eq!(diff % 64, 0, "{var}: {at64} -> {at128}");
    let per = diff / 64;
    println!(
        "{var}: snapshot {at64} bytes at 64, {at128} at 128: {per} bytes per position \
         (K/V, token, checkpoints amortized), fixed {} bytes",
        at64 - 64 * per
    );
    // the figures plank's memory budget is sized from
    assert_eq!(per, inkling_engine::SNAPSHOT_BYTES_PER_POSITION, "{var}");
    // the fixed part differs by the layout's name in the signature: one
    // byte shorter on the Unsloth file
    let fixed = at64 - 64 * per;
    assert!(
        fixed <= inkling_engine::SNAPSHOT_FIXED_BYTES
            && inkling_engine::SNAPSHOT_FIXED_BYTES - fixed <= 1,
        "{var}: fixed {fixed}"
    );

    a.prefill(&seq(60, 3)).unwrap();
    for t in [1001, 2002, 3003] {
        a.decode_step(t).unwrap();
    }
    let blob = a.snapshot().unwrap();
    let mut b = m.owned_session(256).unwrap();
    b.prefill(&seq(10, 4)).unwrap(); // a session that held something else
    b.restore(&blob).unwrap();
    assert_eq!(b.tokens(), a.tokens());
    // tokens, logits, checkpoints, conv and K/V: the same bytes
    assert!(b.snapshot().unwrap() == blob, "{var}: state differs");
    for (i, t) in [4004, 5005, 6006, 7007].into_iter().enumerate() {
        let x = bits(a.decode_step(t).unwrap());
        assert_eq!(bits(b.decode_step(t).unwrap()), x, "{var}: step {i}");
    }
    a.truncate(130).unwrap();
    b.truncate(130).unwrap();
    assert_eq!(
        bits(a.decode_step(8008).unwrap()),
        bits(b.decode_step(8008).unwrap()),
        "{var}: after a truncation"
    );
    // the prefill path after a restore
    let more = seq(20, 6);
    assert_eq!(
        bits(a.prefill(&more).unwrap()),
        bits(b.prefill(&more).unwrap()),
        "{var}: a prefill after the restore"
    );
    // a smaller session refuses it and stays as it was
    let mut small = m.owned_session(64).unwrap();
    small.prefill(&seq(5, 5)).unwrap();
    let e = small.restore(&blob).unwrap_err();
    assert!(e.0.starts_with("snapshot:"), "{e}");
    assert!(small.broken().is_none());
    assert_eq!(small.pos(), 5);
    println!(
        "{var}: restored session matched byte for byte, then bit for bit over 4 steps, a truncation and a prefill"
    );
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn a_mainline_snapshot_restores_bit_for_bit() {
    round_trip("INKLING_MAINLINE_GGUF");
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF"]
fn an_unsloth_snapshot_restores_bit_for_bit() {
    round_trip("INKLING_UNSLOTH_GGUF");
}
