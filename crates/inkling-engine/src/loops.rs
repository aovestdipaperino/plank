//! The looped core's message queries, per layout. Mainline stores them per
//! layer (`loop_msg_query`, `[hidden, 4]`); unsloth globally:
//! `loop_res_query` holds Q and FFN, `loop_kv_res_query` K and V, two columns
//! per core layer.

use crate::config::{InklingConfig, Layout};
use crate::layout::{Global, global_name, loop_msg_query_name};
use crate::reflayer0::WeightSource;
use crate::{Result, err};

/// The four message queries (Q, K, V, FFN controllers, in `Ctrl::index`
/// order) of core layer `phys`, each `hidden` wide.
///
/// # Errors
/// `phys` outside the core, a missing tensor or one of the wrong size.
pub fn message_queries(
    cfg: &InklingConfig,
    src: &dyn WeightSource,
    phys: usize,
) -> Result<[Vec<f32>; 4]> {
    if !(cfg.loop_start..cfg.loop_end).contains(&phys) {
        return Err(err(format!("layer {phys} is not in the loop core")));
    }
    let h = cfg.hidden;
    match cfg.layout {
        Layout::Mainline => {
            let n = loop_msg_query_name(phys);
            let q = src.f32s(&n)?;
            if q.len() != 4 * h {
                return Err(err(format!("{n} holds {} values, want {}", q.len(), 4 * h)));
            }
            Ok(std::array::from_fn(|j| q[j * h..(j + 1) * h].to_vec()))
        }
        Layout::Unsloth => {
            // Pinned by an exact column match against mainline's
            // loop_msg_query (plan Facts): Q and FFN in loop_res_query, K and
            // V in loop_kv_res_query, two columns per core layer.
            let core = cfg.loop_end - cfg.loop_start;
            let read = |g: Global| -> Result<Vec<f32>> {
                let n = global_name(g);
                let v = src.f32s(n)?;
                if v.len() == 2 * core * h {
                    Ok(v)
                } else {
                    Err(err(format!(
                        "{n} holds {} values, want {}",
                        v.len(),
                        2 * core * h
                    )))
                }
            };
            let res = read(Global::LoopResQuery)?;
            let kv = read(Global::LoopKvResQuery)?;
            let c = phys - cfg.loop_start;
            let col = |v: &[f32], j: usize| v[j * h..(j + 1) * h].to_vec();
            Ok([
                col(&res, 2 * c),
                col(&kv, 2 * c),
                col(&kv, 2 * c + 1),
                col(&res, 2 * c + 1),
            ])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmodel::{synth_model, tiny_model_cfg};

    #[test]
    fn mainline_queries_are_the_four_columns_of_loop_msg_query() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let q = message_queries(&c, &s, 3).unwrap();
        let all = s.f32s(&loop_msg_query_name(3)).unwrap();
        for (j, col) in q.iter().enumerate() {
            assert_eq!(col.as_slice(), &all[j * c.hidden..(j + 1) * c.hidden]);
        }
        assert!(
            message_queries(&c, &s, 1).is_err(),
            "layer 1 is not in the core"
        );
    }

    // The values are small integers, exact in f32, so `==` is the right test.
    #[allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::many_single_char_names
    )]
    #[test]
    fn unsloth_queries_interleave_the_two_global_tensors() {
        let mut c = tiny_model_cfg();
        c.layout = Layout::Unsloth;
        let (h, core) = (c.hidden, c.loop_end - c.loop_start);
        let mut s = synth_model(&c);
        // column j of each global holds the value 1000 * tensor + j everywhere
        let col = |t: f32| -> Vec<f32> {
            (0..2 * core)
                .flat_map(|j| vec![1000.0 * t + j as f32; h])
                .collect()
        };
        s.set(global_name(Global::LoopResQuery), &[h, 2 * core], col(1.0));
        s.set(
            global_name(Global::LoopKvResQuery),
            &[h, 2 * core],
            col(2.0),
        );
        for ip in c.loop_start..c.loop_end {
            let k = (ip - c.loop_start) as f32;
            let q = message_queries(&c, &s, ip).unwrap();
            assert!(
                q[0].iter().all(|v| *v == 1000.0 + 2.0 * k),
                "Q of layer {ip}"
            );
            assert!(
                q[1].iter().all(|v| *v == 2000.0 + 2.0 * k),
                "K of layer {ip}"
            );
            assert!(
                q[2].iter().all(|v| *v == 2000.0 + 2.0 * k + 1.0),
                "V of layer {ip}"
            );
            assert!(
                q[3].iter().all(|v| *v == 1000.0 + 2.0 * k + 1.0),
                "FFN of layer {ip}"
            );
        }
        s.set(global_name(Global::LoopKvResQuery), &[h, 1], vec![0.0; h]);
        assert!(
            message_queries(&c, &s, c.loop_start).is_err(),
            "a short global is refused"
        );
    }
}
