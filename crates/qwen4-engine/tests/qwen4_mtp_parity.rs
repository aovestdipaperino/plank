// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! CPU MTP draft path unit tests and strict-FP recorded reference parity (`mtp_c.json`).

mod qwen4_common;

use qwen4_engine::qwen4::forward::{Forward, NoHooks, RefState};
use qwen4_engine::qwen4::mtp::{
    DEFAULT_MTP_DRAFT_ROWS, MtpOut, MtpRefState, argmax_f32, mtp_step_ref, mtp_step_session,
};
use qwen4_engine::qwen4::ops::{grouped_rms, rms};
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::state::State;
use serde_json::Value;

use crate::qwen4_common::{Rng, fixture, fnv1a64, q4k_path, shared_model};

fn f32_from_bits(v: &Value) -> f32 {
    f32::from_bits(u32::try_from(v.as_u64().expect("u32 bits")).expect("u32"))
}

fn parse_top64(v: &Value) -> Vec<(usize, f32)> {
    v.as_array()
        .expect("top array")
        .iter()
        .map(|pair| {
            let id = usize::try_from(pair[0].as_u64().expect("id")).expect("usize");
            let val = f32_from_bits(&pair[1]);
            (id, val)
        })
        .collect()
}

/// SHA-256 round constants.
const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut sched = [0u32; 64];
    for i in 0..16 {
        sched[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 =
            sched[i - 15].rotate_right(7) ^ sched[i - 15].rotate_right(18) ^ (sched[i - 15] >> 3);
        let s1 =
            sched[i - 2].rotate_right(17) ^ sched[i - 2].rotate_right(19) ^ (sched[i - 2] >> 10);
        sched[i] = sched[i - 16]
            .wrapping_add(s0)
            .wrapping_add(sched[i - 7])
            .wrapping_add(s1);
    }
    let [
        mut va,
        mut vb,
        mut vc,
        mut vd,
        mut ve,
        mut vf,
        mut vg,
        mut vh,
    ] = *state;
    for i in 0..64 {
        let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
        let ch = (ve & vf) ^ ((!ve) & vg);
        let t1 = vh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(sched[i]);
        let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
        let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
        let t2 = s0.wrapping_add(maj);
        vh = vg;
        vg = vf;
        vf = ve;
        ve = vd.wrapping_add(t1);
        vd = vc;
        vc = vb;
        vb = va;
        va = t1.wrapping_add(t2);
    }
    for (slot, delta) in state.iter_mut().zip([va, vb, vc, vd, ve, vf, vg, vh]) {
        *slot = slot.wrapping_add(delta);
    }
}

/// Pure-Rust SHA-256 over little-endian f32 bytes (std-only, no extra crate).
fn sha256_f32_hex(values: &[f32]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut data = Vec::with_capacity(values.len() * 4 + 72);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while (data.len() % 64) != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    for block in data.as_chunks::<64>().0 {
        sha256_compress(&mut state, block);
    }
    let mut hex = String::with_capacity(64);
    for word in state {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

/// Synthetic math check: `eh_proj([en | hn_s]) == eh_proj([en | 0]) + eh_proj([0 | hn_s])`
/// and single-RMS-over-`hc_dim` differs from grouped per-stream RMS when streams
/// have unequal magnitudes.
#[test]
fn eh_proj_split_and_single_rms_over_hc_dim() {
    let embd = 16;
    let n_hc = 4;
    let hc_dim = embd * n_hc;
    let mut rng = Rng::new(42);
    let en = rng.fill(embd, 1.0);
    let mut r_pre = rng.fill(hc_dim, 1.0);
    // Give stream 3 a 10x larger magnitude so single vs grouped RMS differ.
    for v in &mut r_pre[3 * embd..] {
        *v *= 10.0;
    }
    let hnorm = rng.fill(hc_dim, 1.0);
    let mut hn_single = vec![0.0f32; hc_dim];
    let mut hn_grouped = vec![0.0f32; hc_dim];
    rms(&mut hn_single, &r_pre, Some(&hnorm), 1e-6);
    grouped_rms(&mut hn_grouped, &r_pre, Some(&hnorm), n_hc, 1e-6);
    let max_rms_diff = hn_single
        .iter()
        .zip(&hn_grouped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_rms_diff > 0.1,
        "single-RMS and grouped-RMS should differ on imbalanced streams ({max_rms_diff})"
    );

    // Random [embd x 2*embd] weight matrix W = [W_e | W_h].
    let w = rng.fill(embd * 2 * embd, 0.5);
    let matvec = |x: &[f32]| -> Vec<f32> {
        (0..embd)
            .map(|r| {
                let row = &w[r * 2 * embd..(r + 1) * 2 * embd];
                let sum: f64 = row
                    .iter()
                    .zip(x)
                    .map(|(&wi, &xi)| f64::from(wi) * f64::from(xi))
                    .sum();
                #[expect(clippy::cast_possible_truncation, reason = "exact f64-to-f32 cast")]
                {
                    sum as f32
                }
            })
            .collect()
    };

    let mut cat_e = vec![0.0f32; 2 * embd];
    cat_e[..embd].copy_from_slice(&en);
    let ep = matvec(&cat_e);

    for s in 0..n_hc {
        let hs = &hn_single[s * embd..(s + 1) * embd];
        let mut cat_h = vec![0.0f32; 2 * embd];
        cat_h[embd..].copy_from_slice(hs);
        let hp = matvec(&cat_h);
        let split: Vec<f32> = hp.iter().zip(&ep).map(|(h, e)| h + e).collect();

        let mut cat_both = vec![0.0f32; 2 * embd];
        cat_both[..embd].copy_from_slice(&en);
        cat_both[embd..].copy_from_slice(hs);
        let direct = matvec(&cat_both);

        let max_d = split
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-6, "stream {s}: eh_proj split diff {max_d}");
    }
}

/// Bit-exact CPU MTP parity against the strict-FP recorded reference (`mtp_c.json`).
#[test]
fn cpu_mtp_matches_strict_c() {
    let Some(path) = q4k_path() else {
        println!("no Q4K model; skipped");
        return;
    };
    let fx = fixture("mtp_c.json");
    let m = shared_model(&path);
    let pool = Pool::new(0);
    let fwd = Forward::new(m, &pool, None);
    let cfg = m.config();
    let hc_dim = cfg.hc_dim();
    let n_vocab = cfg.n_vocab;

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let positions = case["positions"].as_array().expect("positions");
        assert_eq!(positions.len(), tokens.len() - 1);

        let mut trunk_st = RefState::new(cfg);
        let mut streams: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        for &tok in &tokens {
            let mut r_pre = vec![0.0f32; hc_dim];
            fwd.token_with_stream(&mut trunk_st, tok, None, Some(&mut r_pre), &mut NoHooks)
                .expect("trunk step");
            streams.push(r_pre);
        }

        let mut mtp_st = MtpRefState::new();
        let mut logits = vec![0.0f32; n_vocab];
        for p in positions {
            let pos = usize::try_from(p["pos"].as_u64().expect("pos")).expect("usize");
            let got_argmax = mtp_step_ref(
                &fwd,
                &mut mtp_st,
                &streams[pos],
                tokens[pos + 1],
                pos,
                MtpOut::Logits(&mut logits),
            )
            .expect("mtp_step_ref")
            .expect("argmax");

            let cpu_ref = &p["cpu"];
            let want_argmax =
                u32::try_from(cpu_ref["argmax"].as_u64().expect("argmax")).expect("u32");
            assert_eq!(got_argmax, want_argmax, "{name} pos {pos}: argmax mismatch");

            let want_top = parse_top64(&cpu_ref["top"]);
            if cfg!(target_os = "macos") {
                let want_fnv = cpu_ref["fnv1a64"].as_str().expect("fnv1a64");
                let got_fnv = format!("{:016x}", fnv1a64(&logits));
                assert_eq!(
                    got_fnv, want_fnv,
                    "{name} pos {pos}: FNV-1a mismatch (expected bit-exact on macOS)"
                );
                let want_sha = cpu_ref["sha256"].as_str().expect("sha256");
                let got_sha = sha256_f32_hex(&logits);
                assert_eq!(
                    got_sha, want_sha,
                    "{name} pos {pos}: SHA-256 mismatch (expected bit-exact on macOS)"
                );
                for (id, want_v) in &want_top {
                    assert_eq!(
                        logits[*id].to_bits(),
                        want_v.to_bits(),
                        "{name} pos {pos} id {id}: bit mismatch"
                    );
                }
            } else {
                for (id, want_v) in &want_top {
                    let tol = 1e-6f32 * want_v.abs().max(1.0);
                    let d = (logits[*id] - *want_v).abs();
                    assert!(d <= tol, "{name} pos {pos} id {id}: diff {d} > {tol}");
                }
            }
        }
        println!(
            "CPU MTP strict-C bit-exact: {name} ({} positions) OK",
            positions.len()
        );
    }
}

/// Session f16-cache MTP (`mtp_step_session`) matches the strict-FP recorded reference
/// within M3's f16-cache tolerance, and the 65,536-row pruned draft head
/// matches `argmax(&full_logits[..65_536])`.
#[test]
fn cpu_mtp_f16_cache_matches_ref() {
    let Some(path) = q4k_path() else {
        println!("no Q4K model; skipped");
        return;
    };
    let fx = fixture("mtp_c.json");
    let m = shared_model(&path);
    let pool = Pool::new(0);
    let fwd = Forward::new(m, &pool, None);
    let cfg = m.config();
    let hc_dim = cfg.hc_dim();
    let n_vocab = cfg.n_vocab;

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let positions = case["positions"].as_array().expect("positions");

        let mut st = State::new(cfg);
        let mut streams: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        for &tok in &tokens {
            let mut r_pre = vec![0.0f32; hc_dim];
            fwd.token_session_with_stream(&mut st, tok, None, Some(&mut r_pre), &mut NoHooks)
                .expect("trunk session step");
            streams.push(r_pre);
        }

        let mut logits = vec![0.0f32; n_vocab];
        let mut worst_top64 = 0.0f32;
        for p in positions {
            let pos = usize::try_from(p["pos"].as_u64().expect("pos")).expect("usize");
            let got_argmax = mtp_step_session(
                &fwd,
                &mut st,
                &streams[pos],
                tokens[pos + 1],
                pos,
                MtpOut::Logits(&mut logits),
            )
            .expect("mtp_step_session")
            .expect("argmax");

            let cpu_ref = &p["cpu"];
            let want_top = parse_top64(&cpu_ref["top"]);
            let max_abs = want_top.iter().map(|(_, v)| v.abs()).fold(1.0f32, f32::max);
            let mut pos_worst = 0.0f32;
            for (id, want_v) in &want_top {
                let d = (logits[*id] - *want_v).abs();
                pos_worst = pos_worst.max(d);
            }
            worst_top64 = worst_top64.max(pos_worst);
            assert!(
                pos_worst <= 0.25 * max_abs.max(1.0),
                "{name} pos {pos}: f16-cache top64 diff {pos_worst} too large"
            );
            let gap = want_top[0].1 - want_top[1].1;
            if gap > 0.05 {
                let want_argmax =
                    u32::try_from(cpu_ref["argmax"].as_u64().expect("argmax")).expect("u32");
                assert_eq!(
                    got_argmax, want_argmax,
                    "{name} pos {pos}: argmax mismatch (gap {gap})"
                );
            }

            // On the last position, verify pruned 65,536-row argmax matches
            // full_logits[..65_536] exactly (rewinding mtp_kv by 1 to replay).
            if pos + 1 == positions.len() {
                let want_pruned = argmax_f32(&logits[..DEFAULT_MTP_DRAFT_ROWS]);
                let got_pruned = mtp_step_session(
                    &fwd,
                    &mut st,
                    &streams[pos],
                    tokens[pos + 1],
                    pos,
                    MtpOut::Argmax {
                        draft_rows: DEFAULT_MTP_DRAFT_ROWS,
                    },
                )
                .expect("mtp_step_session pruned")
                .expect("pruned argmax");
                assert_eq!(
                    got_pruned, want_pruned,
                    "{name} pos {pos}: pruned 65536-row argmax mismatch"
                );
            }
        }
        println!("CPU MTP f16-cache: {name} worst top64 diff {worst_top64:.6} OK");
    }
}
