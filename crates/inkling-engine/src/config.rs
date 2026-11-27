//! Inkling-2-Mini hyperparameters, read from GGUF metadata in either layout.

use flint_engine::gguf::{Header, Value};

use crate::{Result, err};

/// Which of the two known GGUF serializations a file uses, decided by
/// `general.architecture`, never by the file name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// ggml-org: arch `inkling2_loop`, `Q8_0` weights, `loop.start/end/count`.
    Mainline,
    /// unsloth: arch `inkling2`, BF16 plus NVFP4 experts, `loop.core_*`.
    Unsloth,
}

/// The most passes over the loop core a file may declare (the model has 3).
const MAX_PASSES: usize = 8;

/// The model's shape. Field names follow llama.cpp's hparams where they exist.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingConfig {
    pub layout: Layout,
    /// Physical layers (the weights stored), 24.
    pub physical_layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_ffn: usize,
    pub vocab_padded: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub n_relative: usize,
    pub relative_extent: usize,
    pub sliding_window: usize,
    /// `true` where the layer uses the sliding window, one flag per physical layer.
    pub swa: Vec<bool>,
    pub conv_len: usize,
    pub attn_res_block: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub weights_scale: f32,
    pub softcap: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    /// First layer of the looped core.
    pub loop_start: usize,
    /// One past the last layer of the looped core.
    pub loop_end: usize,
    /// Passes over the core (3).
    pub passes: usize,
    pub gate_rank: usize,
    /// The trained context, the largest a session may reserve.
    pub context_length: usize,
    /// Cache slots: the physical layers plus one per extra pass over the core
    /// (48 for Inkling-2-Mini).
    pub slots: usize,
}

impl InklingConfig {
    /// Reads the configuration.
    ///
    /// # Errors
    /// Another architecture, a missing or mistyped key (named in the message),
    /// or dimensions that do not add up.
    #[expect(
        clippy::too_many_lines,
        reason = "one struct literal with a line per hyperparameter; splitting it would only scatter the key names"
    )]
    pub fn from_header(header: &Header) -> Result<Self> {
        let arch = header
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| err("the GGUF has no general.architecture"))?;
        let layout = match arch {
            "inkling2_loop" => Layout::Mainline,
            "inkling2" => Layout::Unsloth,
            other => return Err(err(format!("architecture {other} is not Inkling-2"))),
        };
        let prefix = arch;
        let uint = |name: &str| -> Result<usize> {
            let key = format!("{prefix}.{name}");
            let value = header
                .get(&key)
                .and_then(Value::as_u32)
                .ok_or_else(|| err(format!("missing or mistyped {key}")))?;
            Ok(value as usize)
        };
        let float = |name: &str| -> Result<f32> {
            let key = format!("{prefix}.{name}");
            header
                .get(&key)
                .and_then(Value::as_f32)
                .ok_or_else(|| err(format!("missing or mistyped {key}")))
        };
        let blocks = uint("block_count")?;
        let (loop_start, loop_end, passes) = match layout {
            Layout::Mainline => (uint("loop.start")?, uint("loop.end")?, uint("loop.count")?),
            Layout::Unsloth => (
                uint("loop.core_start")?,
                uint("loop.core_end")?,
                uint("num_loops")?,
            ),
        };
        let core = loop_end.checked_sub(loop_start).filter(|c| *c > 0);
        let core = core.ok_or_else(|| err("the loop core is empty"))?;
        // The model loops 3 times. A zero or one-pass count is no loop, and
        // nothing in the tensors depends on the count, so without an upper
        // bound a hostile header would size the slot table (`State::new`,
        // `DevState::new`) by it and abort on allocation.
        if !(2..=MAX_PASSES).contains(&passes) {
            return Err(err(format!(
                "{prefix}.loop count {passes} is outside 2..={MAX_PASSES}"
            )));
        }
        let physical_layers = match layout {
            Layout::Mainline => blocks,
            Layout::Unsloth => blocks
                .checked_sub((passes - 1) * core)
                .ok_or_else(|| err("block_count is smaller than the unrolled loop"))?,
        };
        if loop_end > physical_layers {
            return Err(err(format!(
                "block_count {blocks} leaves {physical_layers} layers, fewer than the loop end {loop_end}"
            )));
        }
        let gate_rank = uint("loop.gate_rank")?;
        if gate_rank == 0 {
            return Err(err(format!("{prefix}.loop.gate_rank is 0")));
        }
        if loop_start == 0 {
            return Err(err(
                "the loop core starts at layer 0; it must follow a prelude",
            ));
        }
        let block = uint("attn_res.block_size")?;
        if block == 0 || !loop_start.is_multiple_of(block) || !loop_end.is_multiple_of(block) {
            return Err(err(format!(
                "the loop core [{loop_start}, {loop_end}) is not aligned to the residual block size {block}"
            )));
        }
        if header
            .get(&format!("{prefix}.loop.varying"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(err(format!(
                "{prefix}.loop.varying is true; this engine runs a fixed number of passes"
            )));
        }
        // 0 means no cap (llama.cpp `build_output`); a negative or
        // non-finite cap is no meaningful setting
        let softcap = float("final_logit_softcapping")?;
        if !softcap.is_finite() || softcap < 0.0 {
            return Err(err(format!(
                "{prefix}.final_logit_softcapping is {softcap}; it must be finite and not negative (0 means no cap)"
            )));
        }
        // llama.cpp refuses both at load: a zero floor makes the attention
        // temperature divide by log(0), and the conv keeps l_cache - 1
        // positions of history, which must be at least one and stays small
        let log_scale_floor = uint("attention.log_scale_floor")?;
        if log_scale_floor == 0 {
            return Err(err(format!("{prefix}.attention.log_scale_floor is 0")));
        }
        let conv_len = uint("shortconv.l_cache")?;
        if !(2..=64).contains(&conv_len) {
            return Err(err(format!(
                "{prefix}.shortconv.l_cache is {conv_len}; it must be in 2..=64"
            )));
        }
        let slots = physical_layers + (passes - 1) * core;
        let array = |name: &str| -> Result<Vec<Value>> {
            let key = format!("{prefix}.{name}");
            header
                .get(&key)
                .and_then(Value::as_array)
                .map(<[Value]>::to_vec)
                .ok_or_else(|| err(format!("missing or mistyped {key}")))
        };
        let swa: Vec<bool> = array("attention.sliding_window_pattern")?
            .iter()
            .map(|item| {
                item.as_bool()
                    .ok_or_else(|| err("sliding_window_pattern holds a non-bool"))
            })
            .collect::<Result<_>>()?;
        if swa.len() < physical_layers {
            return Err(err("sliding_window_pattern is shorter than the layers"));
        }
        let uniform = |name: &str| -> Result<usize> {
            let values = array(name)?;
            let count = |item: &Value| match item {
                Value::U32(v) => Some(*v),
                Value::I32(v) => u32::try_from(*v).ok(),
                _ => None,
            };
            let first_item = values
                .first()
                .ok_or_else(|| err(format!("{prefix}.{name} is empty")))?;
            let first = count(first_item).filter(|n| *n > 0).ok_or_else(|| {
                err(format!(
                    "{prefix}.{name} holds a negative, zero or non-integer count"
                ))
            })?;
            if values.iter().any(|item| count(item) != Some(first)) {
                return Err(err(format!(
                    "{prefix}.{name} varies per layer, which this engine does not read"
                )));
            }
            Ok(first as usize)
        };
        Ok(Self {
            layout,
            physical_layers,
            hidden: uint("embedding_length")?,
            heads: uniform("attention.head_count")?,
            kv_heads: uniform("attention.head_count_kv")?,
            head_dim: uint("attention.key_length")?,
            experts: uint("expert_count")?,
            experts_used: uint("expert_used_count")?,
            expert_ffn: uint("expert_feed_forward_length")?,
            vocab_padded: uint("vocab_size")?,
            vocab: uint("vocab_size_unpadded")?,
            rms_eps: float("attention.layer_norm_rms_epsilon")?,
            qk_clip: float("attention.qk_clip")?,
            relative_clip: float("attention.relative_clip")?,
            n_relative: uint("attention.relative_length")?,
            relative_extent: uint("attention.relative_extent")?,
            sliding_window: uint("attention.sliding_window")?,
            swa: swa[..physical_layers].to_vec(),
            conv_len,
            attn_res_block: uint("attn_res.block_size")?,
            situ_beta: float("activation.situ_beta")?,
            situ_linear_beta: float("activation.situ_linear_beta")?,
            weights_scale: float("expert_weights_scale")?,
            softcap,
            log_scale_floor,
            log_scale_alpha: float("attention.log_scale_alpha")?,
            loop_start,
            loop_end,
            passes,
            gate_rank,
            context_length: uint("context_length")?,
            slots,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flint_engine::gguf::{Header, Value};
    use flint_engine::testgguf::Builder;

    fn u(v: u32) -> Value {
        Value::U32(v)
    }
    fn f(v: f32) -> Value {
        Value::F32(v)
    }
    /// The real files store the per-layer head counts as `I32`.
    fn arr_u(n: usize, v: u32) -> Value {
        Value::Array(vec![Value::I32(i32::try_from(v).unwrap()); n])
    }

    fn swa_pattern() -> Value {
        Value::Array((0..24).map(|i| Value::Bool(i % 6 != 5)).collect())
    }

    /// Metadata shared by both layouts under `p`.
    fn common(b: Builder, p: &str, arch: &str, blocks: u32) -> Builder {
        let k = |s: &str| format!("{p}.{s}");
        b.kv("general.architecture", &Value::Str(arch.into()))
            .kv(&k("block_count"), &u(blocks))
            .kv(&k("context_length"), &u(1_048_576))
            .kv(&k("embedding_length"), &u(2304))
            .kv(&k("feed_forward_length"), &u(1152))
            .kv(&k("attention.head_count"), &arr_u(24, 24))
            .kv(&k("attention.head_count_kv"), &arr_u(24, 8))
            .kv(&k("attention.layer_norm_rms_epsilon"), &f(1e-6))
            .kv(&k("attention.key_length"), &u(128))
            .kv(&k("attention.value_length"), &u(128))
            .kv(&k("expert_count"), &u(128))
            .kv(&k("expert_used_count"), &u(8))
            .kv(&k("expert_feed_forward_length"), &u(1152))
            .kv(&k("vocab_size"), &u(201_024))
            .kv(&k("vocab_size_unpadded"), &u(200_058))
            .kv(&k("attention.sliding_window"), &u(1024))
            .kv(&k("attention.sliding_window_pattern"), &swa_pattern())
            .kv(&k("shortconv.l_cache"), &u(4))
            .kv(&k("expert_weights_scale"), &f(8.0))
            .kv(&k("activation.situ_beta"), &f(4.0))
            .kv(&k("activation.situ_linear_beta"), &f(25.0))
            .kv(&k("attn_res.block_size"), &u(6))
            .kv(&k("final_logit_softcapping"), &f(30.0))
            .kv(&k("attention.relative_length"), &u(16))
            .kv(&k("attention.relative_extent"), &u(1024))
            .kv(&k("attention.qk_clip"), &f(22.627_417))
            .kv(&k("attention.relative_clip"), &f(8.0))
            .kv(&k("attention.log_scale_floor"), &u(8192))
            .kv(&k("attention.log_scale_alpha"), &f(0.1))
            .kv(&k("loop.gate_rank"), &u(64))
    }

    fn mainline() -> Header {
        let b = common(Builder::new(), "inkling2_loop", "inkling2_loop", 24)
            .kv("inkling2_loop.loop.start", &u(6))
            .kv("inkling2_loop.loop.end", &u(18))
            .kv("inkling2_loop.loop.count", &u(3));
        Header::parse(&b.bytes()).unwrap()
    }

    fn unsloth() -> Header {
        let b = common(Builder::new(), "inkling2", "inkling2", 48)
            .kv("inkling2.loop.core_start", &u(6))
            .kv("inkling2.loop.core_end", &u(18))
            .kv("inkling2.num_loops", &u(3));
        Header::parse(&b.bytes()).unwrap()
    }

    #[test]
    fn reads_the_mainline_layout() {
        let c = InklingConfig::from_header(&mainline()).unwrap();
        assert_eq!(c.layout, Layout::Mainline);
        assert_eq!(c.physical_layers, 24);
        assert_eq!((c.loop_start, c.loop_end, c.passes), (6, 18, 3));
        assert_eq!(
            (c.hidden, c.heads, c.kv_heads, c.head_dim),
            (2304, 24, 8, 128)
        );
        assert_eq!(c.swa.iter().filter(|s| !**s).count(), 4);
        assert!(!c.swa[5] && c.swa[0]);
    }

    #[test]
    fn reads_the_unsloth_layout_with_its_own_loop_keys() {
        let c = InklingConfig::from_header(&unsloth()).unwrap();
        assert_eq!(c.layout, Layout::Unsloth);
        assert_eq!(
            c.physical_layers, 24,
            "48 slots are 24 layers plus 2 passes of 12"
        );
        assert_eq!((c.loop_start, c.loop_end, c.passes), (6, 18, 3));
    }

    #[test]
    fn refuses_a_slot_count_that_does_not_add_up() {
        let b = common(Builder::new(), "inkling2", "inkling2", 40)
            .kv("inkling2.loop.core_start", &u(6))
            .kv("inkling2.loop.core_end", &u(18))
            .kv("inkling2.num_loops", &u(3));
        let h = Header::parse(&b.bytes()).unwrap();
        let e = InklingConfig::from_header(&h).unwrap_err();
        assert!(e.0.contains("block_count"), "{e}");
    }

    #[test]
    fn refuses_another_architecture() {
        let b = Builder::new().kv("general.architecture", &Value::Str("llama".into()));
        let h = Header::parse(&b.bytes()).unwrap();
        let e = InklingConfig::from_header(&h).unwrap_err();
        assert!(e.0.contains("llama"), "{e}");
    }

    #[test]
    fn a_missing_key_is_named() {
        let b = Builder::new().kv("general.architecture", &Value::Str("inkling2".into()));
        let h = Header::parse(&b.bytes()).unwrap();
        let e = InklingConfig::from_header(&h).unwrap_err();
        assert!(e.0.contains("inkling2.block_count"), "{e}");
    }

    fn mainline_with_heads(v: Value) -> Result<InklingConfig> {
        let b = common(Builder::new(), "inkling2_loop", "inkling2_loop", 24)
            .kv("inkling2_loop.loop.start", &u(6))
            .kv("inkling2_loop.loop.end", &u(18))
            .kv("inkling2_loop.loop.count", &u(3))
            .kv(
                "inkling2_loop.attention.head_count",
                &Value::Array(vec![v; 24]),
            );
        InklingConfig::from_header(&Header::parse(&b.bytes()).unwrap())
    }

    #[test]
    fn a_negative_or_zero_head_count_is_rejected_by_name() {
        for bad in [Value::I32(-1), Value::I32(0), Value::U32(0)] {
            let e = mainline_with_heads(bad).unwrap_err();
            assert!(
                e.0.contains("attention.head_count") && e.0.contains("negative, zero"),
                "{e}"
            );
        }
        assert_eq!(mainline_with_heads(Value::I32(24)).unwrap().heads, 24);
    }

    #[test]
    fn slots_and_context_length_are_read() {
        let c = InklingConfig::from_header(&mainline()).unwrap();
        assert_eq!(c.slots, 48);
        assert_eq!(c.context_length, 1_048_576);
        let u = InklingConfig::from_header(&unsloth()).unwrap();
        assert_eq!(u.slots, 48);
    }

    fn mainline_with(extra: &[(&str, Value)]) -> Result<InklingConfig> {
        let mut b = common(Builder::new(), "inkling2_loop", "inkling2_loop", 24)
            .kv("inkling2_loop.loop.start", &u(6))
            .kv("inkling2_loop.loop.end", &u(18))
            .kv("inkling2_loop.loop.count", &u(3));
        for (k, v) in extra {
            b = b.kv(k, v);
        }
        InklingConfig::from_header(&Header::parse(&b.bytes()).unwrap())
    }

    #[test]
    fn a_core_not_aligned_to_the_residual_block_is_refused() {
        let e = mainline_with(&[("inkling2_loop.loop.start", u(7))]).unwrap_err();
        assert!(e.0.contains("block"), "{e}");
        let e = mainline_with(&[("inkling2_loop.loop.end", u(17))]).unwrap_err();
        assert!(e.0.contains("block"), "{e}");
    }

    #[test]
    fn a_zero_gate_rank_or_core_start_is_refused() {
        let e = mainline_with(&[("inkling2_loop.loop.gate_rank", u(0))]).unwrap_err();
        assert!(e.0.contains("gate_rank"), "{e}");
        let e = mainline_with(&[("inkling2_loop.loop.start", u(0))]).unwrap_err();
        assert!(e.0.contains("core"), "{e}");
    }

    #[test]
    fn a_varying_loop_is_refused_and_a_fixed_one_accepted() {
        let e = mainline_with(&[("inkling2_loop.loop.varying", Value::Bool(true))]).unwrap_err();
        assert!(e.0.contains("varying"), "{e}");
        let c = mainline_with(&[("inkling2_loop.loop.varying", Value::Bool(false))]).unwrap();
        assert_eq!(c.passes, 3);
    }

    #[test]
    fn a_negative_or_non_finite_softcap_is_refused_and_zero_accepted() {
        let key = "inkling2_loop.final_logit_softcapping";
        for bad in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = mainline_with(&[(key, f(bad))]).unwrap_err();
            assert!(e.0.contains("final_logit_softcapping"), "{bad}: {e}");
        }
        assert_eq!(mainline_with(&[(key, f(0.0))]).unwrap().softcap, 0.0);
        assert_eq!(mainline_with(&[]).unwrap().softcap, 30.0);
    }

    #[test]
    fn a_zero_log_scale_floor_and_a_conv_length_outside_2_to_64_are_refused() {
        let floor = "inkling2_loop.attention.log_scale_floor";
        let e = mainline_with(&[(floor, u(0))]).unwrap_err();
        assert!(e.0.contains("log_scale_floor is 0"), "{e}");
        assert_eq!(mainline_with(&[(floor, u(1))]).unwrap().log_scale_floor, 1);
        let l_cache = "inkling2_loop.shortconv.l_cache";
        for bad in [0, 1, 65, u32::MAX] {
            let e = mainline_with(&[(l_cache, u(bad))]).unwrap_err();
            assert!(e.0.contains("l_cache is"), "{bad}: {e}");
        }
        for good in [2, 4, 64] {
            assert_eq!(
                mainline_with(&[(l_cache, u(good))]).unwrap().conv_len,
                good as usize
            );
        }
    }

    #[test]
    fn a_zero_one_or_excessive_loop_count_is_refused_and_three_accepted() {
        for bad in [0, 1, 9, 1_000_000, u32::MAX] {
            let e = mainline_with(&[("inkling2_loop.loop.count", u(bad))]).unwrap_err();
            assert!(e.0.contains("loop count"), "{bad}: {e}");
        }
        assert_eq!(mainline_with(&[]).unwrap().passes, 3);
        assert_eq!(mainline_with(&[]).unwrap().slots, 48);
        let b = common(Builder::new(), "inkling2", "inkling2", 48)
            .kv("inkling2.loop.core_start", &u(6))
            .kv("inkling2.loop.core_end", &u(18))
            .kv("inkling2.num_loops", &u(u32::MAX));
        let e = InklingConfig::from_header(&Header::parse(&b.bytes()).unwrap()).unwrap_err();
        assert!(e.0.contains("loop count"), "{e}");
    }

    #[test]
    fn a_missing_context_length_is_named() {
        let b = Builder::new()
            .kv("general.architecture", &Value::Str("inkling2_loop".into()))
            .kv("inkling2_loop.block_count", &u(24))
            .kv("inkling2_loop.loop.start", &u(6))
            .kv("inkling2_loop.loop.end", &u(18))
            .kv("inkling2_loop.loop.count", &u(3));
        let e = InklingConfig::from_header(&Header::parse(&b.bytes()).unwrap()).unwrap_err();
        // block_count is read first, then the loop keys; the next missing key
        // must be named, whichever it is
        assert!(e.0.contains("missing or mistyped inkling2_loop."), "{e}");
    }
}
