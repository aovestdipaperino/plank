//! The looped core's message queries, per layout. Mainline stores them per
//! layer (`loop_msg_query`, `[hidden, 4]`); unsloth globally (Task 7).

use crate::config::{InklingConfig, Layout};
use crate::layout::loop_msg_query_name;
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
        Layout::Unsloth => Err(err("the unsloth message queries are wired in plan Task 7")),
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
}
