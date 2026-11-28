//! Prefill and decode speed of one model file on Metal, for LAYOUTS.md.
//! `cargo run --release -p inkling-engine --features candle --example bench -- <model.gguf> [prompt] [decode]`
//!
//! Timings are relative unless the machine is idle (other processes share
//! the GPU and CPU); label any figure NOT QUIET otherwise.
//!
//! Optional profiling knobs, all off by default:
//! - `INKLING_PROF=time|kernels|sections` prints the `inkling_engine::prof`
//!   report after the prefill and after the decode loop.
//! - `INKLING_BENCH_PREFILL_REPEAT=n` truncates to 0 and prefills the prompt
//!   `n` more times in the same session, timing each (warm runs).
//! - `INKLING_BENCH_WINDOW=n` prints the mean decode step time of every `n`
//!   steps with the position, for the KV-length slope.
//! - `INKLING_BENCH_VERIFY=2,4,8` then times, at the final position, a
//!   prefill of k tokens, one `Session::verify` of k, and k decode steps,
//!   truncating back after each, `INKLING_BENCH_VERIFY_REPS` times (3).

#[cfg(all(feature = "candle", target_os = "macos"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    let env_usize = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let report = |what: &str| {
        if inkling_engine::prof::on() {
            println!("--- prof: {what}\n{}", inkling_engine::prof::report());
        }
    };
    let argmax = |v: &[f32]| -> Result<i32, std::num::TryFromIntError> {
        i32::try_from(
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |best, (i, x)| {
                    if *x > best.1 { (i, *x) } else { best }
                })
                .0,
        )
    };
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: bench <model.gguf> [prompt_tokens] [decode_tokens]")?;
    let n_prompt: usize = args.next().map_or(Ok(512), |s| s.parse())?;
    let n_decode: usize = args.next().map_or(Ok(64), |s| s.parse())?;
    let verify: Vec<usize> = std::env::var("INKLING_BENCH_VERIFY")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect())
        .unwrap_or_default();
    let vmax = verify.iter().copied().max().unwrap_or(0);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let g = inkling_engine::fixture::Generated::load(&dir.join("generate.json"))?;
    let mut seq = g.prompt_tokens.clone();
    seq.extend(&g.generated);
    let prompt: Vec<i32> = seq.iter().copied().cycle().take(n_prompt).collect();
    let opened = Instant::now();
    let model = inkling_engine::InklingModel::open(std::path::Path::new(&path))?;
    let mut sess = model.session(n_prompt + n_decode + vmax + 1)?;
    println!("open + session: {:.1} s", opened.elapsed().as_secs_f64());
    let _ = inkling_engine::prof::report();
    let t1 = Instant::now();
    let mut logits = sess.prefill(&prompt)?.to_vec();
    let pf = t1.elapsed().as_secs_f64();
    report("prefill");
    for r in 0..env_usize("INKLING_BENCH_PREFILL_REPEAT").unwrap_or(0) {
        sess.truncate(0)?;
        let t = Instant::now();
        logits = sess.prefill(&prompt)?.to_vec();
        let s = t.elapsed().as_secs_f64();
        #[expect(clippy::cast_precision_loss, reason = "token counts")]
        let tps = n_prompt as f64 / s;
        println!("prefill repeat {r}: {n_prompt} tokens {s:.3} s, {tps:.1} tok/s");
        report("prefill repeat");
    }
    let window = env_usize("INKLING_BENCH_WINDOW").unwrap_or(0);
    let t2 = Instant::now();
    let mut tw = Instant::now();
    for i in 0..n_decode {
        logits = sess.decode_step(argmax(&logits)?)?.to_vec();
        if window > 0 && (i + 1) % window == 0 {
            #[expect(clippy::cast_precision_loss, reason = "step counts")]
            let ms = tw.elapsed().as_secs_f64() * 1e3 / window as f64;
            println!("window ending at pos {}: {ms:.3} ms/step", sess.pos());
            tw = Instant::now();
        }
    }
    let dc = t2.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "token counts")]
    let (pf_tps, dc_tps) = (n_prompt as f64 / pf, n_decode as f64 / dc);
    println!("prefill {n_prompt} tokens: {pf:.2} s, {pf_tps:.1} tok/s");
    println!("decode {n_decode} tokens: {dc:.2} s, {dc_tps:.2} tok/s");
    report("decode");
    let reps = env_usize("INKLING_BENCH_VERIFY_REPS").unwrap_or(3);
    let p0 = sess.pos();
    let draft: Vec<i32> = seq.iter().copied().cycle().skip(7).take(vmax).collect();
    for &k in &verify {
        let (mut pre, mut dec, mut ver) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        for _ in 0..reps {
            let t = Instant::now();
            sess.prefill(&draft[..k])?;
            pre = pre.min(t.elapsed().as_secs_f64());
            sess.truncate(p0)?;
            let t = Instant::now();
            sess.verify(&draft[..k])?;
            ver = ver.min(t.elapsed().as_secs_f64());
            sess.truncate(p0)?;
            let t = Instant::now();
            for &tok in &draft[..k] {
                sess.decode_step(tok)?;
            }
            dec = dec.min(t.elapsed().as_secs_f64());
            sess.truncate(p0)?;
        }
        println!(
            "verify k={k} at pos {p0}: prefill {:.2} ms, verify {:.2} ms, {k} decode steps {:.2} ms",
            pre * 1e3,
            ver * 1e3,
            dec * 1e3
        );
    }
    Ok(())
}

#[cfg(not(all(feature = "candle", target_os = "macos")))]
fn main() {
    eprintln!("bench needs macOS and --features candle");
}
