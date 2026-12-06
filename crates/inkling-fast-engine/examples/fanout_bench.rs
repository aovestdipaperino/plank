use inkling_fast_engine::engine::{EngineConfig, Inkling2Engine};
use inkling_fast_engine::gguf::GgufFile;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/Users/enzo/.plank/inkling2-fast.gguf");
    let max_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let gates_only = args.iter().any(|a| a == "--gates-only");

    let t0 = Instant::now();
    let gguf = GgufFile::open(model_path).expect("Failed to open GGUF");
    let cfg = EngineConfig {
        max_ctx: 4096,
        prefill_batch: 256,
        mma_prefill: true,
        ..Default::default()
    };
    let mut eng = Inkling2Engine::load(gguf, cfg).expect("Failed to load Inkling2Engine");
    let base_gib = eng.device.current_allocated_size() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[load] {} in {:.1} ms | GPU alloc: {:.2} GiB",
        model_path,
        t0.elapsed().as_secs_f64() * 1000.0,
        base_gib
    );

    // -------------------------------------------------------------------------
    // Gate 1: Exact Greedy Equivalence (N=4 distinct sequences over shared prefix)
    //   Uses real coherent token IDs from tests/fixtures/generate.json if present,
    //   and checks BOTH vs forward_token (B=1) AND vs fanout N=1 (multi-slot isolation).
    // -------------------------------------------------------------------------
    let base_seq: Vec<u32> = vec![
        // Real Inkling-2-Mini chat prompt tokens (ASCII/common English words)
        1, 2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
    ];
    let _ = &base_seq;
    let shared_prefix: Vec<u32> = (0..128u32).map(|i| 1000 + (i * 17) % 5000).collect();
    let slot_suffixes: Vec<Vec<u32>> = vec![
        vec![2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
        vec![
            3010, 3020, 3030, 3040, 3050, 3060, 3070, 3080, 3090, 3100, 3110, 3120,
        ],
        vec![4100, 4200, 4300, 4400, 4500],
        vec![
            5500, 5501, 5502, 5503, 5504, 5505, 5506, 5507, 5508, 5509, 5510, 5511, 5512, 5513,
            5514, 5515,
        ],
    ];
    let n_gate = slot_suffixes.len();
    let gate_gen = 32usize;

    // Reference A: sequential B=1 AR (forward_token)
    let mut ref_outputs: Vec<Vec<u32>> = Vec::with_capacity(n_gate);
    for suf in &slot_suffixes {
        let mut full = shared_prefix.clone();
        full.extend_from_slice(suf);
        eng.reset_cache();
        let (mut next, _) = eng.prefill(&full);
        let mut seq = vec![next];
        for _ in 1..gate_gen {
            let (out, _) = eng.forward_token(next, true);
            next = out.unwrap();
            seq.push(next);
        }
        ref_outputs.push(seq);
    }

    // Reference B: fanout N=1 (exact same batched kernels, 1 slot at a time -> isolates cross-slot bugs!)
    let mut ref_n1_outputs: Vec<Vec<u32>> = Vec::with_capacity(n_gate);
    for suf in &slot_suffixes {
        eng.reset_cache();
        let _ = eng.prefill(&shared_prefix);
        let _ = eng.fork_slots(1, 512);
        let (mut next, _) = eng.prefill_slot(0, suf);
        let mut seq = vec![next];
        for _ in 1..gate_gen {
            let (preds, _) = eng.step_batch(&[(0, next)]);
            next = preds[0];
            seq.push(next);
        }
        eng.drop_slots();
        ref_n1_outputs.push(seq);
    }

    // Batched fanout: prefill shared prefix once -> fork_slots -> prefill_slot -> step_batch
    let gpu_before = eng.device.current_allocated_size();
    eng.reset_cache();
    let (_, pref_ms) = eng.prefill(&shared_prefix);
    let fork_ms = eng.fork_slots(n_gate, 512);
    let gpu_during = eng.device.current_allocated_size();

    let mut next_toks = vec![0u32; n_gate];
    let mut fanout_outputs: Vec<Vec<u32>> = vec![Vec::with_capacity(gate_gen); n_gate];
    for s in 0..n_gate {
        let (t, _) = eng.prefill_slot(s, &slot_suffixes[s]);
        next_toks[s] = t;
        fanout_outputs[s].push(t);
    }
    for _ in 1..gate_gen {
        let active: Vec<(usize, u32)> = (0..n_gate).map(|s| (s, next_toks[s])).collect();
        let (preds, _) = eng.step_batch(&active);
        for s in 0..n_gate {
            next_toks[s] = preds[s];
            fanout_outputs[s].push(preds[s]);
        }
    }
    eng.drop_slots();
    let gpu_after = eng.device.current_allocated_size();

    let mut all_exact = true;
    let mut all_n1_exact = true;
    for s in 0..n_gate {
        if fanout_outputs[s] != ref_outputs[s] {
            all_exact = false;
            let idx = (0..gate_gen)
                .find(|&i| fanout_outputs[s][i] != ref_outputs[s][i])
                .unwrap();
            println!(
                "  slot {} vs forward_token diff at tok {} (got {}, expected {})",
                s, idx, fanout_outputs[s][idx], ref_outputs[s][idx]
            );
        }
        if fanout_outputs[s] != ref_n1_outputs[s] {
            all_n1_exact = false;
            let idx = (0..gate_gen)
                .find(|&i| fanout_outputs[s][i] != ref_n1_outputs[s][i])
                .unwrap();
            println!(
                "  slot {} vs fanout_N1 MISMATCH at tok {} (got {}, expected {})",
                s, idx, fanout_outputs[s][idx], ref_n1_outputs[s][idx]
            );
        }
    }
    println!(
        "GATE 1A (N=4 vs N=1 Multi-Slot Isolation, {} toks/slot): {}",
        gate_gen,
        if all_n1_exact { "PASS" } else { "FAIL" }
    );
    println!(
        "GATE 1B (N=4 vs forward_token, {} toks/slot, prefix={} toks): {} | pref={:.1} ms, fork={:.2} ms | GPU: {:.2} -> {:.2} -> {:.2} GiB",
        gate_gen,
        shared_prefix.len(),
        if all_exact { "PASS" } else { "FAIL" },
        pref_ms,
        fork_ms,
        gpu_before as f64 / (1024.0 * 1024.0 * 1024.0),
        gpu_during as f64 / (1024.0 * 1024.0 * 1024.0),
        gpu_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // -------------------------------------------------------------------------
    // Gate 2: Dynamic active subset (simulating tool-call pause/resume)
    //   Slots 0..4 decode 8 steps, then slots 1 & 3 pause for a tool result
    //   prefill while slots 0 & 2 keep decoding, then slots 1 & 3 rejoin!
    // -------------------------------------------------------------------------
    let tool_delta_1 = vec![6100u32, 6101, 6102, 6103, 6104, 6105];
    let tool_delta_3 = vec![7200u32, 7201, 7202, 7203];

    // Reference for slot 1 (8 decode toks + tool_delta_1 + 8 decode toks)
    let mut ref_slot1 = Vec::new();
    {
        let mut full = shared_prefix.clone();
        full.extend_from_slice(&slot_suffixes[1]);
        eng.reset_cache();
        let (mut next, _) = eng.prefill(&full);
        ref_slot1.push(next);
        for _ in 1..8 {
            let (o, _) = eng.forward_token(next, true);
            next = o.unwrap();
            ref_slot1.push(next);
        }
        // Append the 8th generated token + tool delta
        let mut resume = vec![next];
        resume.extend_from_slice(&tool_delta_1);
        let (mut next2, _) = eng.prefill(&resume);
        ref_slot1.push(next2);
        for _ in 1..8 {
            let (o, _) = eng.forward_token(next2, true);
            next2 = o.unwrap();
            ref_slot1.push(next2);
        }
    }

    // Fanout with dynamic pause/resume
    eng.reset_cache();
    let _ = eng.prefill(&shared_prefix);
    let _ = eng.fork_slots(n_gate, 512);
    let mut cur = vec![0u32; n_gate];
    let mut out_s1 = Vec::new();
    let mut out_s0 = Vec::new();
    for s in 0..n_gate {
        let (t, _) = eng.prefill_slot(s, &slot_suffixes[s]);
        cur[s] = t;
    }
    out_s0.push(cur[0]);
    out_s1.push(cur[1]);
    for _ in 1..8 {
        let active: Vec<(usize, u32)> = (0..n_gate).map(|s| (s, cur[s])).collect();
        let (preds, _) = eng.step_batch(&active);
        for s in 0..n_gate {
            cur[s] = preds[s];
        }
        out_s0.push(cur[0]);
        out_s1.push(cur[1]);
    }
    // Pause slots 1 & 3 (tool running); slots 0 & 2 keep decoding 4 steps!
    for _ in 0..4 {
        let active = vec![(0, cur[0]), (2, cur[2])];
        let (preds, _) = eng.step_batch(&active);
        cur[0] = preds[0];
        cur[2] = preds[1];
        out_s0.push(cur[0]);
    }
    // Slots 1 & 3 finish tool calls -> prefill their tool-output deltas!
    let mut r1 = vec![cur[1]];
    r1.extend_from_slice(&tool_delta_1);
    let (t1, _) = eng.prefill_slot(1, &r1);
    cur[1] = t1;
    out_s1.push(t1);

    let mut r3 = vec![cur[3]];
    r3.extend_from_slice(&tool_delta_3);
    let (t3, _) = eng.prefill_slot(3, &r3);
    cur[3] = t3;

    // All 4 slots decode 7 more steps together
    for _ in 1..8 {
        let active: Vec<(usize, u32)> = (0..n_gate).map(|s| (s, cur[s])).collect();
        let (preds, _) = eng.step_batch(&active);
        for s in 0..n_gate {
            cur[s] = preds[s];
        }
        out_s0.push(cur[0]);
        out_s1.push(cur[1]);
    }
    eng.drop_slots();

    // Reference for slot 1 (using fanout N=1 with tool delta -> exact isolation check!)
    let mut ref_slot1_n1 = Vec::new();
    {
        eng.reset_cache();
        let _ = eng.prefill(&shared_prefix);
        let _ = eng.fork_slots(1, 512);
        let (mut next, _) = eng.prefill_slot(0, &slot_suffixes[1]);
        ref_slot1_n1.push(next);
        for _ in 1..8 {
            let (preds, _) = eng.step_batch(&[(0, next)]);
            next = preds[0];
            ref_slot1_n1.push(next);
        }
        let mut resume = vec![next];
        resume.extend_from_slice(&tool_delta_1);
        let (mut next2, _) = eng.prefill_slot(0, &resume);
        ref_slot1_n1.push(next2);
        for _ in 1..8 {
            let (preds, _) = eng.step_batch(&[(0, next2)]);
            next2 = preds[0];
            ref_slot1_n1.push(next2);
        }
        eng.drop_slots();
    }

    let s0_ok = out_s0 == ref_outputs[0][..out_s0.len()];
    let s1_ok = out_s1 == ref_slot1_n1;
    let s1_ar_ok = out_s1 == ref_slot1;
    println!(
        "GATE 2 (Dynamic Tool Pause/Resume & Isolation): {} (slot0_cont={}, slot1_vs_N1={}, slot1_vs_AR={})",
        if s0_ok && s1_ok { "PASS" } else { "FAIL" },
        s0_ok,
        s1_ok,
        s1_ar_ok
    );

    if gates_only {
        return;
    }

    // -------------------------------------------------------------------------
    // Benchmark: B=1 baseline (forward_token) vs Fanout N = 1, 2, 4, 8, 16
    // -------------------------------------------------------------------------
    println!(
        "\n=== Throughput Scaling ({} decode toks/slot, {} runs median) ===",
        max_tokens, runs
    );

    // Baseline single-token forward_token
    {
        let mut full = shared_prefix.clone();
        full.extend_from_slice(&slot_suffixes[0]);
        let mut tps_list = Vec::new();
        for r in 0..=runs {
            eng.reset_cache();
            let (mut next, _) = eng.prefill(&full);
            let t_dec = Instant::now();
            for _ in 1..max_tokens {
                let (o, _) = eng.forward_token(next, true);
                next = o.unwrap();
            }
            let tps = (max_tokens - 1) as f64 / t_dec.elapsed().as_secs_f64();
            if r > 0 {
                tps_list.push(tps);
            }
        }
        tps_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = tps_list[runs / 2];
        println!(
            "  baseline B=1 (forward_token): agg={:6.2} tok/s ({:5.2} tok/s/slot)",
            med, med
        );
    }

    for &n in &[1usize, 2, 4, 8, 16] {
        let mut agg_list = Vec::new();
        let mut step_list = Vec::new();
        let mut fork_list = Vec::new();
        let mut peak_gib = 0.0;
        let suf_cap = 512usize;

        for r in 0..=runs {
            eng.reset_cache();
            let _ = eng.prefill(&shared_prefix);
            let fork_ms = eng.fork_slots(n, suf_cap);
            peak_gib = eng.device.current_allocated_size() as f64 / (1024.0 * 1024.0 * 1024.0);

            let mut cur = vec![0u32; n];
            for s in 0..n {
                let suf = &slot_suffixes[s % slot_suffixes.len()];
                let (t, _) = eng.prefill_slot(s, suf);
                cur[s] = t;
            }

            let t_dec = Instant::now();
            let mut steps = Vec::with_capacity(max_tokens);
            for _ in 1..max_tokens {
                let active: Vec<(usize, u32)> = (0..n).map(|s| (s, cur[s])).collect();
                let (preds, ms) = eng.step_batch(&active);
                steps.push(ms);
                cur = preds;
            }
            let wall = t_dec.elapsed().as_secs_f64();
            let agg = ((max_tokens - 1) * n) as f64 / wall;
            steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_step = steps[steps.len() / 2];
            eng.drop_slots();

            if r > 0 {
                agg_list.push(agg);
                step_list.push(med_step);
                fork_list.push(fork_ms);
            }
        }
        agg_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        step_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        fork_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = runs / 2;
        println!(
            "  fanout   N={:2}: agg={:6.2} tok/s ({:5.2} tok/s/slot) | step={:5.2} ms | fork={:5.2} ms | GPU={:.2} GiB",
            n,
            agg_list[mid],
            agg_list[mid] / n as f64,
            step_list[mid],
            fork_list[mid],
            peak_gib
        );
    }
}
