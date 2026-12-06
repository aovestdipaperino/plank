// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Expert routing of one token, ported from the scalar C in `refs/ds4/ds4.c`:
//! the `sqrt(softplus)` router scores (`layer_router_probs_one`), token-id
//! hash routing for the early layers (`layer_hash_selected_experts`,
//! `layer_hash_router_weights_from_probs`) and biased top-k for the later ones
//! (`layer_topk_selected_experts_from_probs`).

use crate::dense::Dense;
use crate::error::{Error, Result};

/// The floor of the weight normalisation sum (`6.103515625e-5`, 2^-14).
const SUM_FLOOR: f32 = 6.103_515_6e-5;

/// The experts chosen for a token and the weight of each, in slot order.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// Expert ids.
    pub experts: Vec<usize>,
    /// `probs[expert] / sum * scale` per slot.
    pub weights: Vec<f32>,
}

/// `softplus_stable` (ds4.c:12943): `x` above 20, `expf(x)` below -20,
/// `log1pf(expf(x))` between.
#[must_use]
pub fn softplus_stable(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// The router scores `sqrtf(softplus_stable(logit))` for each logit.
#[must_use]
pub fn probs_from_logits(logits: &[f32]) -> Vec<f32> {
    logits.iter().map(|&l| softplus_stable(l).sqrt()).collect()
}

/// `layer_router_probs_one` (ds4.c:13107): project `x` through the router
/// matrix (`n_expert` rows) and score each logit.
#[must_use]
pub fn router_probs(x: &[f32], gate_inp: Dense<'_>, n_expert: usize) -> Vec<f32> {
    probs_from_logits(&gate_inp.matvec(x, n_expert))
}

/// `layer_hash_selected_experts` (ds4.c:13086): the row of the `i32` table
/// (`n_used` ids per token) for `token`.
///
/// # Errors
/// If `token` lies outside the table or an id is negative, which the C
/// rejects (`token id is outside the hash routing table`).
pub fn hash_selected(table: &[i32], n_used: usize, token: usize) -> Result<Vec<usize>> {
    let row = table
        .chunks_exact(n_used)
        .nth(token)
        .ok_or_else(|| Error::Format("token id is outside the hash routing table".into()))?;
    row.iter()
        .map(|&e| {
            usize::try_from(e).map_err(|_| Error::Format("hash-selected expert is negative".into()))
        })
        .collect()
}

/// The shared tail of both routers: gather `probs[selected]`, floor the sum
/// at `2^-14`, and normalise to `scale`.
fn normalised(probs: &[f32], selected: &[usize], scale: f32) -> Vec<f32> {
    let mut weights: Vec<f32> = selected.iter().map(|&e| probs[e]).collect();
    let mut sum = 0.0f32;
    for &w in &weights {
        sum += w;
    }
    if sum < SUM_FLOOR {
        sum = SUM_FLOOR;
    }
    for w in &mut weights {
        *w = *w / sum * scale;
    }
    weights
}

/// `layer_hash_router_weights_from_probs` (ds4.c:13120).
///
/// # Errors
/// If a selected expert is outside `probs` (the C dies with `hash-selected
/// expert is outside router range`).
pub fn hash_weights(probs: &[f32], selected: &[usize], scale: f32) -> Result<Vec<f32>> {
    if selected.iter().any(|&e| e >= probs.len()) {
        return Err(Error::Format(
            "hash-selected expert is outside router range".into(),
        ));
    }
    Ok(normalised(probs, selected, scale))
}

/// `topk_desc` (ds4.c:13167): the indices of the `k` largest scores, largest
/// first. A strict `>` keeps the earlier index on a tie.
#[must_use]
pub fn topk_desc(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<Option<usize>> = vec![None; k];
    for (i, &s) in score.iter().enumerate() {
        for j in 0..k {
            if idx[j].is_none_or(|t| s > score[t]) {
                idx.copy_within(j..k - 1, j + 1);
                idx[j] = Some(i);
                break;
            }
        }
    }
    idx.into_iter().flatten().collect()
}

/// `layer_topk_selected_experts_from_probs` (ds4.c:13189): rank by
/// `probs + bias` (the `noaux_tc` bias, when the layer has one) but weight by
/// the unbiased `probs`.
#[must_use]
pub fn topk_select(probs: &[f32], bias: Option<&[f32]>, k: usize, scale: f32) -> Selection {
    let experts = match bias {
        Some(b) => {
            let sel: Vec<f32> = probs.iter().zip(b).map(|(&p, &b)| p + b).collect();
            topk_desc(&sel, k)
        }
        None => topk_desc(probs, k),
    };
    let weights = normalised(probs, &experts, scale);
    Selection { experts, weights }
}

/// How a layer picks its experts.
#[derive(Debug, Clone, Copy)]
pub enum Routing<'a> {
    /// Early layers: the token id indexes an `i32` table of `n_used` experts.
    Hash {
        /// `ffn_gate_tid2eid`, `vocab` rows of `n_used` ids.
        table: &'a [i32],
        /// The token being decoded.
        token: usize,
    },
    /// Later layers: biased top-k over the router scores.
    TopK {
        /// `ffn_exp_probs_b`, absent on a layer without it.
        bias: Option<&'a [f32]>,
    },
}

/// Score `x` and pick `n_used` experts the way the layer's `routing` says.
///
/// # Errors
/// If a hash lookup falls outside its table or the router range.
pub fn route(
    x: &[f32],
    gate_inp: Dense<'_>,
    n_expert: usize,
    n_used: usize,
    routing: Routing<'_>,
    scale: f32,
) -> Result<Selection> {
    let probs = router_probs(x, gate_inp, n_expert);
    match routing {
        Routing::Hash { table, token } => {
            let experts = hash_selected(table, n_used, token)?;
            let weights = hash_weights(&probs, &experts, scale)?;
            Ok(Selection { experts, weights })
        }
        Routing::TopK { bias } => Ok(topk_select(&probs, bias, n_used, scale)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_branches() {
        assert_eq!(softplus_stable(25.0), 25.0);
        assert_eq!(softplus_stable(-25.0), (-25.0f32).exp());
        let mid = softplus_stable(0.0);
        assert!((mid - 2.0f32.ln()).abs() < 1.0e-6);
    }

    #[test]
    fn topk_prefers_earlier_index_on_ties() {
        assert_eq!(topk_desc(&[1.0, 3.0, 3.0, 2.0], 2), vec![1, 2]);
        assert_eq!(topk_desc(&[1.0, 1.0, 1.0], 2), vec![0, 1]);
    }

    #[test]
    fn bias_ranks_but_does_not_weight() {
        let probs = [1.0, 1.0, 1.0];
        let sel = topk_select(&probs, Some(&[0.0, 5.0, 0.0]), 1, 1.5);
        assert_eq!(sel.experts, vec![1]);
        assert_eq!(sel.weights, vec![1.5]);
    }

    #[test]
    fn hash_lookup_is_bounds_checked() {
        let table = [1, 2, 3, 4];
        assert_eq!(hash_selected(&table, 2, 1).expect("row"), vec![3, 4]);
        assert!(hash_selected(&table, 2, 2).is_err());
        assert!(hash_weights(&[1.0, 1.0], &[0, 2], 1.0).is_err());
    }
}
