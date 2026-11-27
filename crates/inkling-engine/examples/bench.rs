//! Prefill and decode speed of one model file on Metal, for LAYOUTS.md.
//! `cargo run --release -p inkling-engine --features candle --example bench -- <model.gguf> [prompt] [decode]`

#[cfg(all(feature = "candle", target_os = "macos"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: bench <model.gguf> [prompt_tokens] [decode_tokens]")?;
    let n_prompt: usize = args.next().map_or(Ok(512), |s| s.parse())?;
    let n_decode: usize = args.next().map_or(Ok(64), |s| s.parse())?;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let g = inkling_engine::fixture::Generated::load(&dir.join("generate.json"))?;
    let mut seq = g.prompt_tokens.clone();
    seq.extend(&g.generated);
    let prompt: Vec<i32> = seq.iter().copied().cycle().take(n_prompt).collect();
    let opened = Instant::now();
    let model = inkling_engine::InklingModel::open(std::path::Path::new(&path))?;
    let mut sess = model.session(n_prompt + n_decode + 1)?;
    println!("open + session: {:.1} s", opened.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let mut logits = sess.prefill(&prompt)?.to_vec();
    let pf = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    for _ in 0..n_decode {
        let tok = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (i, x)| {
                if *x > best.1 { (i, *x) } else { best }
            })
            .0;
        logits = sess.decode_step(i32::try_from(tok)?)?.to_vec();
    }
    let dc = t2.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "token counts")]
    let (pf_tps, dc_tps) = (n_prompt as f64 / pf, n_decode as f64 / dc);
    println!("prefill {n_prompt} tokens: {pf:.2} s, {pf_tps:.1} tok/s");
    println!("decode {n_decode} tokens: {dc:.2} s, {dc_tps:.2} tok/s");
    Ok(())
}

#[cfg(not(all(feature = "candle", target_os = "macos")))]
fn main() {
    eprintln!("bench needs macOS and --features candle");
}
