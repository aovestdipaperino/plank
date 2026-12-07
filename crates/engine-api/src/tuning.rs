//! The engine tuning options the command line sets: directional steering.
//!
//! Lives here rather than in the agent's `config` (which re-exports it) so an
//! engine crate can take its options without depending on the agent.

use std::path::PathBuf;

/// Directional steering requested for this run (`--dir-steering*`, or a
/// profile's `steering` block). Zero/`None` values mean no steering; the
/// whole struct is ignored by an engine that cannot steer.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EngineTuning {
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
}

impl Default for EngineTuning {
    fn default() -> Self {
        Self {
            dir_steering: None,
            dir_steering_file: None,
            dir_steering_attn: 0.0,
            dir_steering_ffn: 0.0,
            dir_steering_from_user: true,
            dir_steering_from_explicit: false,
        }
    }
}
