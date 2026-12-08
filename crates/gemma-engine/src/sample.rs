//! Token sampling: greedy, or temperature with min-p and top-p filtering.
//!
//! The RNG is `SplitMix64`, so a seed reproduces a run exactly with no
//! dependency.

/// A seeded sampler over one step's logits.
#[derive(Debug, Clone)]
pub struct Sampler {
    state: u64,
}

impl Sampler {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`, from the top 53 bits.
    // A 53-bit integer is exactly representable in an f64.
    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Picks the next token.
    ///
    /// `greedy`, or a `temperature` of zero or less, takes the argmax.
    /// Otherwise the softmax of `logits / temperature` is filtered: tokens
    /// below `min_p` times the top probability go, then only the smallest
    /// most-likely prefix whose mass reaches `top_p` stays; one is drawn
    /// from what is left. Empty `logits` give token 0.
    pub fn sample(
        &mut self,
        logits: &[f32],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        greedy: bool,
    ) -> u32 {
        if greedy || temperature <= 0.0 || logits.len() < 2 {
            return argmax(logits);
        }
        let t = f64::from(temperature);
        let max = logits
            .iter()
            .copied()
            .filter(|l| !l.is_nan())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return argmax(logits);
        }
        // Logits more than 40*t below max contribute < 4.3e-18 to the partition
        // sum (below f64 epsilon relative to max's exp(0) = 1.0) and cannot be
        // drawn; skipping them avoids a full-vocab Vec allocation and hundreds
        // of thousands of exp() calls on large vocabularies (e.g. Qwen4's 248K).
        // Since p = e / sum and the min_p floor is min_p / sum, filtering
        // `e >= min_p` before dividing by `sum` is exact.
        let min_p_e = f64::from(min_p).max(0.0);
        let mut probs: Vec<(usize, f64)> = Vec::new();
        let mut sum = 0.0_f64;
        for (i, &l) in logits.iter().enumerate() {
            if l.is_nan() || l == f32::NEG_INFINITY {
                continue;
            }
            let z = (f64::from(l) - f64::from(max)) / t;
            if z < -40.0 {
                continue;
            }
            let e = z.exp();
            sum += e;
            if e >= min_p_e {
                probs.push((i, e));
            }
        }
        if probs.is_empty() {
            return argmax(logits);
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut mass = 0.0;
        let mut keep = 0;
        for &(_, p) in &probs {
            mass += p;
            keep += 1;
            if mass >= f64::from(top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let total: f64 = probs.iter().map(|(_, p)| p).sum();
        let mut r = self.next_f64() * total;
        for &(i, p) in &probs {
            if r < p {
                return id(i);
            }
            r -= p;
        }
        probs.last().map_or(0, |&(i, _)| id(i))
    }

    /// Single-pass zero-copy `top_k` + `ban` + `temperature` + `min_p` + `top_p`
    /// sampling directly over a borrowed `logits` slice (e.g. a shared Metal
    /// buffer). When `top_k > 0 && top_k < logits.len()`, keeps only the top
    /// `top_k` `(idx, logit)` pairs in a tiny buffer instead of copying or
    /// scanning the full vocabulary multiple times.
    #[expect(
        clippy::too_many_arguments,
        reason = "sampling parameters mirror Sampler::sample plus top_k and ban"
    )]
    pub fn sample_top_k(
        &mut self,
        logits: &[f32],
        top_k: usize,
        ban: Option<u32>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        greedy: bool,
    ) -> u32 {
        let ban_idx = ban.map(|b| b as usize);
        if greedy || temperature <= 0.0 || logits.len() < 2 {
            return argmax_except(logits, ban_idx);
        }
        if top_k == 0 || top_k >= logits.len() {
            if let Some(bi) = ban_idx
                && bi < logits.len()
            {
                let mut copy = logits.to_vec();
                copy[bi] = f32::NEG_INFINITY;
                return self.sample(&copy, temperature, top_p, min_p, false);
            }
            return self.sample(logits, temperature, top_p, min_p, false);
        }
        // Single-pass top-k selection: maintain the `top_k` largest `(idx, val)`
        // entries and track the minimum among them so >99.9% of elements are
        // skipped with one predicted comparison.
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        let mut min_pos = 0usize;
        let mut min_val = f32::INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if Some(i) == ban_idx || l.is_nan() || l == f32::NEG_INFINITY {
                continue;
            }
            if top.len() < top_k {
                if l < min_val {
                    min_val = l;
                    min_pos = top.len();
                }
                top.push((i, l));
            } else if l > min_val {
                top[min_pos] = (i, l);
                // Recompute minimum in the small `top_k` buffer.
                min_pos = 0;
                min_val = top[0].1;
                for (j, &(_, v)) in top.iter().enumerate().skip(1) {
                    if v < min_val {
                        min_val = v;
                        min_pos = j;
                    }
                }
            }
        }
        if top.is_empty() {
            return argmax_except(logits, ban_idx);
        }
        self.sample_from_top(&top, temperature, top_p, min_p)
            .unwrap_or_else(|| argmax_except(logits, ban_idx))
    }

    /// Samples from pre-extracted top-K `(token_id, logit)` pairs (e.g. from a
    /// GPU top-K kernel) in descending logit order, applying `ban`, `top_k`,
    /// `temperature`, `min_p`, and `top_p`.
    #[expect(
        clippy::too_many_arguments,
        reason = "sampling parameters mirror Sampler::sample_top_k"
    )]
    pub fn sample_candidates(
        &mut self,
        candidates: &[(u32, f32)],
        top_k: usize,
        ban: Option<u32>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        greedy: bool,
    ) -> u32 {
        let limit = if top_k == 0 { candidates.len() } else { top_k };
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(limit.min(candidates.len()));
        for &(tok, l) in candidates {
            if Some(tok) == ban || l.is_nan() || l == f32::NEG_INFINITY {
                continue;
            }
            top.push((tok as usize, l));
            if top.len() == limit {
                break;
            }
        }
        let fallback = top.first().map_or(0, |&(i, _)| id(i));
        if greedy || temperature <= 0.0 || top.len() < 2 {
            return fallback;
        }
        self.sample_from_top(&top, temperature, top_p, min_p)
            .unwrap_or(fallback)
    }

    fn sample_from_top(
        &mut self,
        top: &[(usize, f32)],
        temperature: f32,
        top_p: f32,
        min_p: f32,
    ) -> Option<u32> {
        let max = top
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return None;
        }
        let t = f64::from(temperature);
        let min_p_e = f64::from(min_p).max(0.0);
        let mut probs: Vec<(usize, f64)> = Vec::with_capacity(top.len());
        let mut sum = 0.0_f64;
        for &(i, l) in top {
            let z = (f64::from(l) - f64::from(max)) / t;
            if z < -40.0 {
                continue;
            }
            let e = z.exp();
            sum += e;
            if e >= min_p_e {
                probs.push((i, e));
            }
        }
        if probs.is_empty() {
            return None;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut mass = 0.0;
        let mut keep = 0;
        for &(_, p) in &probs {
            mass += p;
            keep += 1;
            if mass >= f64::from(top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let total: f64 = probs.iter().map(|(_, p)| p).sum();
        let mut r = self.next_f64() * total;
        for &(i, p) in &probs {
            if r < p {
                return Some(id(i));
            }
            r -= p;
        }
        probs.last().map(|&(i, _)| id(i))
    }
}

/// The first index of the largest logit, ignoring NaN and an optional banned index.
fn argmax_except(logits: &[f32], ban: Option<usize>) -> u32 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if Some(i) == ban || l.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, b)| l > b) {
            best = Some((i, l));
        }
    }
    best.map_or(0, |(i, _)| id(i))
}

fn id(i: usize) -> u32 {
    u32::try_from(i).unwrap_or(u32::MAX)
}

/// The first index of the largest logit, ignoring NaN.
fn argmax(logits: &[f32]) -> u32 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, b)| l > b) {
            best = Some((i, l));
        }
    }
    best.map_or(0, |(i, _)| id(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax_and_seeded_sampling_is_deterministic() {
        let logits = [0.1, 3.0, 0.2, 2.9];
        assert_eq!(Sampler::new(1).sample(&logits, 0.8, 0.95, 0.0, true), 1);
        let a: Vec<u32> = {
            let mut s = Sampler::new(9);
            (0..20)
                .map(|_| s.sample(&logits, 1.0, 1.0, 0.0, false))
                .collect()
        };
        let b: Vec<u32> = {
            let mut s = Sampler::new(9);
            (0..20)
                .map(|_| s.sample(&logits, 1.0, 1.0, 0.0, false))
                .collect()
        };
        assert_eq!(a, b);
        // Tokens 0 and 2 still hold ~6.4% of the mass at top_p 1.0, so a
        // correct sampler draws one now and then: "dominate", not "only".
        let top2 = a.iter().filter(|&&t| t == 1 || t == 3).count();
        assert!(top2 >= 16, "top-2 dominate: {a:?}");
    }

    /// Masked logits are never drawn, even by the rounding fallback that
    /// returns the last candidate.
    #[test]
    fn a_masked_logit_is_never_drawn() {
        let mut logits = vec![f32::NEG_INFINITY; 1000];
        logits[3] = 1.0;
        logits[500] = 1.0;
        let mut s = Sampler::new(2);
        for _ in 0..200 {
            let t = s.sample(&logits, 0.6, 1.0, 0.0, false);
            assert!(t == 3 || t == 500, "{t}");
        }
    }

    #[test]
    fn zero_temperature_is_greedy() {
        let logits = [0.1, 3.0, 0.2, 2.9];
        assert_eq!(Sampler::new(3).sample(&logits, 0.0, 1.0, 0.0, false), 1);
    }

    #[test]
    fn min_p_and_top_p_drop_the_tail() {
        // p ~ [0.47, 0.47, 0.06]: min_p 0.5 drops the third; top_p 0.4 keeps
        // only the first.
        let logits = [2.0, 2.0, 0.0];
        let mut s = Sampler::new(5);
        for _ in 0..50 {
            assert_ne!(s.sample(&logits, 1.0, 1.0, 0.5, false), 2);
        }
        let mut s = Sampler::new(5);
        for _ in 0..50 {
            assert_eq!(s.sample(&logits, 1.0, 0.4, 0.0, false), 0);
        }
    }

    #[test]
    fn both_tokens_get_drawn_when_equally_likely() {
        let logits = [1.0, 1.0];
        let mut s = Sampler::new(11);
        let draws: Vec<u32> = (0..64)
            .map(|_| s.sample(&logits, 1.0, 1.0, 0.0, false))
            .collect();
        assert!(draws.contains(&0) && draws.contains(&1), "{draws:?}");
    }

    #[test]
    fn sample_candidates_matches_sample_top_k() {
        let mut logits = vec![-10.0_f32; 500];
        for (i, v) in logits.iter_mut().enumerate() {
            let h = u16::try_from((i.wrapping_mul(2_654_435_761) >> 16) & 0xffff).unwrap_or(0);
            *v = f32::from(h) / 65536.0 * 12.0 - 6.0;
        }
        logits[17] = f32::NAN;
        logits[42] = 6.5;
        logits[99] = 6.5;
        logits[250] = f32::NEG_INFINITY;

        let mut sorted: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| !v.is_nan())
            .map(|(i, &v)| (u32::try_from(i).unwrap(), v))
            .collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        for ban in [None, Some(42), Some(99)] {
            let gpu_k = 20 + usize::from(ban.is_some());
            let candidates = &sorted[..gpu_k];
            for greedy in [false, true] {
                let mut s1 = Sampler::new(77);
                let mut s2 = Sampler::new(77);
                for _ in 0..32 {
                    let a = s1.sample_top_k(&logits, 20, ban, 0.7, 0.95, 0.05, greedy);
                    let b = s2.sample_candidates(candidates, 20, ban, 0.7, 0.95, 0.05, greedy);
                    assert_eq!(a, b, "ban={ban:?} greedy={greedy}");
                }
            }
        }
    }
}
