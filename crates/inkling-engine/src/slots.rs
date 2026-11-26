//! The cache slots and the order the forward pass visits them.
//!
//! llama.cpp `inkling2_loop`: every pass over the core gets its own KV and
//! conv state, so the 24 physical layers become 48 slots. Slot `ip` for pass
//! 0 and every layer outside the core; `physical + (pass - 1) * core + (ip -
//! loop_start)` for the later passes.

use crate::config::InklingConfig;
use crate::{Result, err};

/// One layer visit: the cache slot, the physical layer whose weights it
/// uses, the layer index the block logic reads (`ip`, equal to `phys`), and
/// the pass over the core (0 outside the core).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub slot: usize,
    pub phys: usize,
    pub ip: usize,
    pub pass: usize,
}

/// The slot of physical layer `ip` in `pass`.
///
/// # Errors
/// `ip` outside the physical layers, a pass at or past `c.passes`, or a
/// pass above 0 for a layer outside the core.
pub fn slot_of(c: &InklingConfig, pass: usize, ip: usize) -> Result<usize> {
    if ip >= c.physical_layers || pass >= c.passes {
        return Err(err(format!(
            "no slot for layer {ip} in pass {pass} ({} layers, {} passes)",
            c.physical_layers, c.passes
        )));
    }
    let core = c.loop_start..c.loop_end;
    match pass {
        0 => Ok(ip),
        _ if core.contains(&ip) => {
            Ok(c.physical_layers + (pass - 1) * core.len() + (ip - c.loop_start))
        }
        _ => Err(err(format!("layer {ip} is outside the loop core"))),
    }
}

/// Every layer visit in execution order: prelude, each pass over the core,
/// then the tail.
#[must_use]
pub fn schedule(c: &InklingConfig) -> Vec<Step> {
    let core = c.loop_start..c.loop_end;
    let mut v = Vec::with_capacity(c.slots);
    let step = |pass: usize, ip: usize, slot: usize| Step {
        slot,
        phys: ip,
        ip,
        pass,
    };
    for ip in 0..c.loop_start {
        v.push(step(0, ip, ip));
    }
    for pass in 0..c.passes {
        for ip in core.clone() {
            let slot = if pass == 0 {
                ip
            } else {
                c.physical_layers + (pass - 1) * core.len() + (ip - c.loop_start)
            };
            v.push(step(pass, ip, slot));
        }
    }
    for ip in c.loop_end..c.physical_layers {
        v.push(step(0, ip, ip));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflayer0::tests::tiny_cfg;

    fn real() -> InklingConfig {
        let mut c = tiny_cfg();
        c.physical_layers = 24;
        c.loop_start = 6;
        c.loop_end = 18;
        c.passes = 3;
        c.slots = 48;
        c
    }

    #[test]
    fn the_real_schedule_visits_48_slots_once_each_in_llama_cpp_order() {
        let c = real();
        let s = schedule(&c);
        assert_eq!(s.len(), 48);
        let mut seen: Vec<usize> = s.iter().map(|x| x.slot).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..48).collect::<Vec<_>>());
        // prelude, pass 0, pass 1, pass 2, tail
        assert_eq!(
            s[5],
            Step {
                slot: 5,
                phys: 5,
                ip: 5,
                pass: 0
            }
        );
        assert_eq!(
            s[6],
            Step {
                slot: 6,
                phys: 6,
                ip: 6,
                pass: 0
            }
        );
        assert_eq!(
            s[18],
            Step {
                slot: 24,
                phys: 6,
                ip: 6,
                pass: 1
            }
        );
        assert_eq!(
            s[29],
            Step {
                slot: 35,
                phys: 17,
                ip: 17,
                pass: 1
            }
        );
        assert_eq!(
            s[30],
            Step {
                slot: 36,
                phys: 6,
                ip: 6,
                pass: 2
            }
        );
        assert_eq!(
            s[41],
            Step {
                slot: 47,
                phys: 17,
                ip: 17,
                pass: 2
            }
        );
        assert_eq!(
            s[42],
            Step {
                slot: 18,
                phys: 18,
                ip: 18,
                pass: 0
            }
        );
        assert_eq!(
            s[47],
            Step {
                slot: 23,
                phys: 23,
                ip: 23,
                pass: 0
            }
        );
    }

    #[test]
    fn slot_of_agrees_with_the_schedule_and_refuses_impossible_visits() {
        let c = real();
        for st in schedule(&c) {
            assert_eq!(slot_of(&c, st.pass, st.ip).unwrap(), st.slot);
        }
        assert!(slot_of(&c, 1, 3).is_err());
        assert!(slot_of(&c, 3, 6).is_err());
        assert!(slot_of(&c, 0, 24).is_err());
    }
}
