//! The ds4 engine's tuning options, as the command line sets them.
//!
//! Lives here rather than in the agent's `config` (which re-exports it) so an
//! engine crate can take its options without depending on the agent.

use std::path::PathBuf;

use crate::native::Backend;

/// Default prefill chunk size (tokens). Non-zero so a long prompt is prefilled
/// in bounded chunks: the engine checks the cancel callback at each chunk
/// boundary, so Ctrl-C during prefill is observed within ~one chunk instead of
/// only after the whole prompt is prefilled. Small enough to feel responsive,
/// large enough that the extra command-buffer overhead stays negligible.
///
/// The floor is set by vision, not by responsiveness: the engine refuses to
/// split a `DeepSeek` image token block across chunks, so a chunk smaller than
/// the largest possible block fails the whole prefill with "malformed or
/// oversized `DeepSeek` image token block". `ds4_deepseek4_image_layout_build`
/// caps a block at 384 tokens, so anything above that is safe — this used to
/// be 256, which broke every image bigger than a thumbnail. (The C reference
/// chunks at 4096 and never notices.)
pub const DEFAULT_PREFILL_CHUNK: u32 = 512;

/// Engine tuning options forwarded to the native ds4 engine, mirroring the
/// engine-relevant fields of the C `agent_config.engine`. Zero/`None` values
/// keep the engine defaults; the whole struct is ignored by `EchoEngine`.
///
/// With the `serde` feature it travels as JSON (the `ds4-plugin` binary's
/// `--tuning-json`). A field left out takes its [`Default`] value, not zero,
/// and an unknown field is ignored, as on every other wire struct here.
// The bools deliberately mirror the C options struct one-to-one.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EngineTuning {
    /// The model's companion GGUF, from `--mtp PATH`.
    ///
    /// One flag, two destinations, chosen by the family of the *main* model:
    /// a `DeepSeek` run passes it as the engine's `mtp_path` (its `DSpark`
    /// draft checkpoint), a Qwen run as `ple_path` (its required n-gram
    /// sidecar). `Ds4Model::open` does the routing, because the engine cannot:
    /// it detects the family while opening, and the path has to be in the
    /// options struct before that.
    pub mtp_path: Option<PathBuf>,
    /// Whether [`EngineTuning::mtp_path`] came from the user naming it
    /// (`--mtp-model PATH`) rather than from plank taking the selected
    /// engine's `mtp` companion (plank's `download::apply_companions`).
    ///
    /// The distinction is what lets a failed open retry without the companion:
    /// a file plank chose itself may be dropped when the checkpoint refuses it,
    /// while one the user named must fail loudly instead of being silently
    /// ignored.
    pub mtp_path_explicit: bool,
    /// The vision encoder for this run: the selected engine's `vision` role,
    /// or `None` for an engine without one and for a bare `--model PATH`.
    pub vision_path: Option<PathBuf>,
    /// Draft tokens per MTP step from `--mtp-draft` (C default: 1).
    pub mtp_draft_tokens: i32,
    /// MTP acceptance margin from `--mtp-margin` (C default: 3.0).
    pub mtp_margin: f32,
    /// Speculative decoding. On by default; `--mtp-off` turns it off.
    ///
    /// One name, one meaning — "predict more than one token per step" — and a
    /// different mechanism per family. A `DeepSeek` run speculates with its
    /// `DSpark` draft checkpoint, taken from `--mtp` when given and otherwise
    /// resolved from the selected engine's `mtp` role and downloaded if
    /// absent; a run with no such companion (a bare `--model PATH`, or an
    /// engine that declares none) has speculation turned off instead. A
    /// Qwen run speculates with the MTP block embedded in its own main GGUF,
    /// so it needs no companion for this at all — its `--mtp` path is the PLE
    /// sidecar, which is required whether speculation is on or off.
    ///
    /// That asymmetry is why the flag governs speculation rather than the
    /// companion file: `--mtp-off` has to stay harmless, and for Qwen
    /// "no sidecar" means the model cannot load.
    ///
    /// `--mtp-confidence` and `--mtp-strict` also imply it, mirroring the C.
    pub mtp: bool,
    /// Load draft support but keep target-only decode, from `--mtp-strict`.
    pub mtp_strict: bool,
    /// Confidence-pruning threshold from `--mtp-confidence F`, `0..=1`.
    ///
    /// `None` leaves the engine's own default in force, which is
    /// backend-dependent (Metal 0.6, CUDA/ROCm 0.7) and has changed with
    /// tuning — so plank does not keep a copy of the number to go stale.
    /// The engine is told explicitly whether the flag was set, because `0`
    /// means "fixed five-token blocks", not "unset".
    pub mtp_confidence: Option<f32>,
    /// Prefill chunk size in tokens, fixed at [`DEFAULT_PREFILL_CHUNK`]. Chunked
    /// so Ctrl-C is observed at chunk boundaries instead of only after the whole
    /// prompt is prefilled. Not user-configurable (no CLI flag), and it must
    /// stay above the 384-token `DeepSeek` image block cap — see the constant.
    pub prefill_chunk: u32,
    /// Quality mode from `--quality`.
    pub quality: bool,
    /// Touch all weights at load from `--warm-weights`.
    pub warm_weights: bool,
    /// Stream experts from SSD from `--ssd-streaming`.
    pub ssd_streaming: bool,
    /// Cold-cache SSD streaming from `--ssd-streaming-cold`.
    pub ssd_streaming_cold: bool,
    /// Expert-count cache bound from `--ssd-streaming-cache-experts N`.
    pub ssd_streaming_cache_experts: u32,
    /// Byte cache bound from `--ssd-streaming-cache-experts <N>GB`.
    pub ssd_streaming_cache_bytes: u64,
    /// Experts preloaded at startup from `--ssd-streaming-preload-experts`.
    pub ssd_streaming_preload_experts: u32,
    /// Pretend this much memory is already used, from `--simulate-used-memory`.
    pub simulate_used_memory_bytes: u64,
    /// The named steering direction from `--dir-steering NAME` (or the
    /// selected engine's `steering.direction`), looked up for the model in
    /// `~/.plank/models/vectors.json`.
    pub dir_steering: Option<String>,
    /// The vector file the engine loads: [`Self::dir_steering`] decoded by
    /// `steervec::materialize` once the model is known. Never set from the
    /// command line; `--dir-steering-file` was removed in favour of names.
    pub dir_steering_file: Option<PathBuf>,
    /// Attention steering scale from `--dir-steering-attn`.
    pub dir_steering_attn: f32,
    /// FFN steering scale from `--dir-steering-ffn`; defaults to 1.0 when a
    /// steering file is given without an explicit scale, like the C.
    pub dir_steering_ffn: f32,
    /// `--dir-steering-from user` (the default): hold the FFN edit at zero
    /// while the system prompt and session-start context prefill, and switch
    /// it on for the user's first message onward. False (`all`) steers every
    /// token. Falls back to `all` when an attention scale is set and the flag
    /// was not given, since only the FFN edit can be deferred.
    pub dir_steering_from_user: bool,
    /// Whether `--dir-steering-from` was given, so an engine entry's own
    /// `from` does not override the command line.
    pub dir_steering_from_explicit: bool,
    /// `--gpu-vram auto|0|N[,N...]`: per-device VRAM budgets in GiB for the
    /// ds4 engine's multi-GPU layer placement, as `ds4-agent` takes it
    /// (`ffi::gpu_placement`). `0` runs on the CPU.
    pub gpu_vram: Option<String>,
    /// `--gpu-devices N[,N...]`: the CUDA devices that placement uses; alone
    /// it implies `--gpu-vram auto`.
    pub gpu_devices: Option<String>,
}

impl EngineTuning {
    /// Whether `--gpu-vram` or `--gpu-devices` asked for multi-GPU placement.
    #[must_use]
    pub fn gpu_placement_requested(&self) -> bool {
        self.gpu_vram.is_some() || self.gpu_devices.is_some()
    }

    /// The ds4 backend `--gpu-vram`/`--gpu-devices` imply, as `ds4-agent`
    /// sets it: the CPU for `--gpu-vram 0`, else CUDA (a `ROCm` core opens as
    /// CUDA too). `choice` is `--metal`/`--cuda`/`--cpu` or `engine.backend`;
    /// `None` without placement, so the caller keeps its own default.
    ///
    /// # Errors
    /// When `choice` names a different backend than the placement needs.
    pub fn placement_backend(&self, choice: Option<Backend>) -> Result<Option<Backend>, String> {
        if !self.gpu_placement_requested() {
            return Ok(choice);
        }
        let implied = if self.gpu_vram.as_deref() == Some("0") {
            Backend::Cpu
        } else {
            Backend::Cuda
        };
        match choice {
            Some(b) if b != implied => Err(format!(
                "--gpu-vram/--gpu-devices {} conflict with the {} backend",
                if implied == Backend::Cpu {
                    "0 runs on the CPU and so"
                } else {
                    "place layers on CUDA GPUs and so"
                },
                format!("{b:?}").to_lowercase()
            )),
            _ => Ok(Some(implied)),
        }
    }

    /// The same tuning with a plank-chosen `DSpark` companion removed, when
    /// there is one to remove.
    ///
    /// Used for the single retry after a model open that failed with a
    /// companion attached: the C refuses to open a checkpoint at all when the
    /// draft model does not match it (V4.1, and the Vision-Exp drafter against
    /// the `0731` language checkpoint), so a run plank auto-paired must be able
    /// to fall back to target-only decode instead of refusing to start.
    ///
    /// `None` when there is nothing to drop, and — deliberately — when the user
    /// named the companion themselves: dropping that silently would hide a
    /// mistyped `--mtp-model` behind a slower run.
    #[must_use]
    pub fn without_auto_companion(&self) -> Option<Self> {
        if self.mtp_path.is_none() || self.mtp_path_explicit {
            return None;
        }
        Some(Self {
            mtp_path: None,
            // Speculation needs the drafter; without it the DSpark runtime
            // would be selected with no support model, which the C rejects
            // outright ("--dspark requires --mtp-model FILE").
            mtp: false,
            mtp_strict: false,
            ..self.clone()
        })
    }
}

impl Default for EngineTuning {
    fn default() -> Self {
        Self {
            mtp_path: None,
            mtp_path_explicit: false,
            vision_path: None,
            mtp_draft_tokens: 1,
            mtp_margin: 3.0,
            mtp: true,
            mtp_strict: false,
            mtp_confidence: None,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            quality: false,
            warm_weights: false,
            ssd_streaming: false,
            ssd_streaming_cold: false,
            ssd_streaming_cache_experts: 0,
            ssd_streaming_cache_bytes: 0,
            ssd_streaming_preload_experts: 0,
            simulate_used_memory_bytes: 0,
            dir_steering: None,
            dir_steering_file: None,
            dir_steering_attn: 0.0,
            dir_steering_ffn: 0.0,
            dir_steering_from_user: true,
            dir_steering_from_explicit: false,
            gpu_vram: None,
            gpu_devices: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EngineTuning;

    #[cfg(feature = "serde")]
    #[test]
    fn tuning_round_trips_through_json() {
        let t = EngineTuning {
            mtp_path: Some("/m/draft.gguf".into()),
            mtp_path_explicit: true,
            vision_path: Some("/m/vision.gguf".into()),
            mtp_confidence: Some(0.5),
            ssd_streaming: true,
            ssd_streaming_cache_bytes: 1 << 33,
            dir_steering_file: Some("/v/dir.f32".into()),
            dir_steering_ffn: 0.75,
            dir_steering_from_user: false,
            gpu_vram: Some("auto".to_owned()),
            ..EngineTuning::default()
        };
        let back: EngineTuning = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        assert_eq!(back, t);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn missing_fields_take_the_defaults_not_zero() {
        let empty: EngineTuning = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, EngineTuning::default());
        let one: EngineTuning = serde_json::from_str(r#"{"ssd_streaming": true}"#).unwrap();
        assert!(one.ssd_streaming);
        // The non-zero defaults survive a partial object.
        assert!(one.mtp);
        assert_eq!(one.prefill_chunk, super::DEFAULT_PREFILL_CHUNK);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn an_unknown_field_is_ignored_like_on_the_other_wire_structs() {
        let t: EngineTuning =
            serde_json::from_str(r#"{"quality": true, "from_a_newer_core": 1}"#).unwrap();
        assert!(t.quality);
        assert!(serde_json::from_str::<EngineTuning>(r#"{"quality": "yes"}"#).is_err());
    }

    #[test]
    fn without_auto_companion_drops_only_a_chosen_companion() {
        let auto = EngineTuning {
            mtp_path: Some("/m/draft.gguf".into()),
            ..EngineTuning::default()
        };
        let solo = auto.without_auto_companion().unwrap();
        assert_eq!((solo.mtp_path, solo.mtp), (None, false));
        let named = EngineTuning {
            mtp_path_explicit: true,
            ..auto
        };
        assert!(named.without_auto_companion().is_none());
    }
}
