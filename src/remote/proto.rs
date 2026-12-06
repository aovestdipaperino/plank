// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Wire types for flavor (a) — hosting plank's own ds4 engine behind an HTTP
//! socket (`plank serve` + `RemoteDs4Engine`).
//!
//! These serde types are the shared contract between the server (`serve.rs`,
//! macOS/ds4-only) and the client (`ds4_client.rs`, all platforms). The
//! transcript sent over the wire is the *exact* `render_transcript` byte string
//! plank would feed a local `Ds4Engine`, so byte parity and DSML framing are
//! untouched: the client is a dumb transport, the server is just `Ds4Engine`.

use serde::{Deserialize, Serialize};

use crate::engine::{EngineEvent, GenerationOptions, GenerationStats, PrefillProgress, ThinkMode};

/// Bumped whenever the wire contract changes incompatibly; the client refuses a
/// server whose major version differs.
pub const PROTOCOL_VERSION: u32 = 1;

/// Reply to `GET /info`, cached by the client at construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfoResponse {
    /// Human-readable model name for the status bar.
    pub model_name: String,
    /// Context window size in tokens.
    pub ctx_size: i32,
    /// Server protocol version; see [`PROTOCOL_VERSION`].
    pub protocol_version: u32,
}

/// Serde mirror of [`ThinkMode`] (the engine enum is not itself serializable).
///
/// The tags are deliberately not the level names: `Medium` still goes out as
/// `"on"`, the tag plank has always sent for ordinary thinking, so a peer from
/// before the levels split still understands it. `"auto"` and `"high"` are
/// accepted inbound for the same reason — the old `Auto` was `On` in all but
/// name. Only `"max"` is new, and a peer that rejects it could not have honored
/// it anyway. `"low"` is newer still, and a peer that does not know it will
/// reject the frame rather than silently thinking at the wrong level.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireThinkMode {
    Off,
    Low,
    #[serde(alias = "auto", alias = "medium", alias = "high")]
    On,
    Max,
    /// An explicit V4.1 reasoning effort, `1..=100`. Newest of all, and a peer
    /// that does not know it rejects the frame rather than thinking at some
    /// other effort — the same bargain `"low"` struck.
    Level(u8),
}

impl From<ThinkMode> for WireThinkMode {
    fn from(m: ThinkMode) -> Self {
        match m {
            ThinkMode::Off => Self::Off,
            ThinkMode::Low => Self::Low,
            ThinkMode::Medium => Self::On,
            ThinkMode::Max => Self::Max,
            ThinkMode::Level(n) => Self::Level(n),
        }
    }
}

impl From<WireThinkMode> for ThinkMode {
    fn from(m: WireThinkMode) -> Self {
        match m {
            // `Level(0)` shares this arm: a peer is not trusted to be us, and
            // zero is off rather than an effort, exactly as `parse` reads it.
            WireThinkMode::Off | WireThinkMode::Level(0) => Self::Off,
            WireThinkMode::Low => Self::Low,
            WireThinkMode::On => Self::Medium,
            WireThinkMode::Max => Self::Max,
            // Out-of-range efforts cannot come from our own `ThinkMode`:
            // clamp rather than build a level the engine would reject.
            WireThinkMode::Level(n) => Self::Level(n.min(100)),
        }
    }
}

/// Serde mirror of [`GenerationOptions`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireOptions {
    pub n_predict: i32,
    pub ctx_size: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub think_mode: WireThinkMode,
    /// Defaulted so an older client that omits the field still parses; it
    /// simply gets the pre-recovery behavior.
    #[serde(default)]
    pub think_tool_recovery: bool,
    /// Defaulted to `true` — an older client that omits the field means the
    /// behavior from before `/dspark` existed, where the temperature gate
    /// alone decided whether the host speculated.
    /// Kept spelled `dspark` on the wire even though plank now calls the
    /// concept `mtp`: a remote peer may be any other plank build, and renaming
    /// a serde field silently turns a peer's value into the default.
    #[serde(default = "dspark_default", rename = "dspark")]
    pub mtp: bool,
    /// Defaulted to `0`, the behavior from before the field existed:
    /// generate to the window's last token.
    #[serde(default)]
    pub ctx_reserve: i32,
    /// Defaulted to `false`: an older peer always opens a new message.
    #[serde(default)]
    pub continue_reply: bool,
}

/// `serde` default for [`WireOptions::dspark`]: the pre-`/dspark` behavior.
fn dspark_default() -> bool {
    true
}

impl From<&GenerationOptions> for WireOptions {
    fn from(o: &GenerationOptions) -> Self {
        Self {
            n_predict: o.n_predict,
            ctx_size: o.ctx_size,
            temperature: o.temperature,
            top_p: o.top_p,
            min_p: o.min_p,
            seed: o.seed,
            think_mode: o.think_mode.into(),
            think_tool_recovery: o.think_tool_recovery,
            mtp: o.mtp,
            ctx_reserve: o.ctx_reserve,
            continue_reply: o.continue_reply,
        }
    }
}

impl From<&WireOptions> for GenerationOptions {
    fn from(o: &WireOptions) -> Self {
        Self {
            n_predict: o.n_predict,
            ctx_size: o.ctx_size,
            temperature: o.temperature,
            top_p: o.top_p,
            min_p: o.min_p,
            seed: o.seed,
            think_mode: o.think_mode.into(),
            think_tool_recovery: o.think_tool_recovery,
            mtp: o.mtp,
            ctx_reserve: o.ctx_reserve,
            continue_reply: o.continue_reply,
        }
    }
}

/// Request body for `POST /generate` and `POST /warm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    /// Opaque per-turn id; the server uses it to route a `DELETE /generate/{id}`
    /// cancel. The client generates a fresh id per `generate` call.
    pub session_id: String,
    /// The full rendered transcript (verbatim `render_transcript` bytes). On
    /// `/warm` this is the system tier's text — what `warm_reset` takes.
    pub transcript: String,
    /// Generation options.
    pub opts: WireOptions,
    /// `/warm` only: the text of every tier below the system one, in order, one
    /// entry per `warm_append`. Framing matters — the server replays them as
    /// separate appends, so each tier stays its own chat-template message and a
    /// tier boundary remains a reproducible token prefix. Absent on `/generate`
    /// and from pre-v2 clients, which is why it defaults rather than being
    /// required.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warm_appends: Vec<String>,
}

/// Request body for `POST /tokenize`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeRequest {
    pub text: String,
}

/// Reply to `POST /tokenize`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeResponse {
    pub n_tokens: i32,
}

/// Serde mirror of [`GenerationStats`], carried in the terminal `Done` event.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireStats {
    pub generated: i32,
    pub tps: f64,
    pub ctx_used: i32,
    pub interrupted: bool,
}

impl From<&GenerationStats> for WireStats {
    fn from(s: &GenerationStats) -> Self {
        Self {
            generated: s.generated,
            tps: s.tps,
            ctx_used: s.ctx_used,
            interrupted: s.interrupted,
        }
    }
}

impl From<WireStats> for GenerationStats {
    fn from(s: WireStats) -> Self {
        Self {
            generated: s.generated,
            tps: s.tps,
            // The wire carries the pass rate only; a remote decode is not
            // this machine's throughput to report as a peak.
            steady_tps: 0.0,
            ctx_used: s.ctx_used,
            interrupted: s.interrupted,
            // The wire does not say why the host's pass ended.
            limit: None,
            usage: None,
            // The wire carries no speculative counters; see
            // `WireEvent::from_engine_event`.
            spec: crate::engine::SpecStats::default(),
            prefill_tokens: 0,
            prefill_secs: 0.0,
        }
    }
}

/// One SSE frame streamed from `/generate` (and prefill frames from `/warm`).
///
/// Serialized as a single JSON object per SSE `data:` line, tagged by `type`.
/// The three streaming variants map 1:1 onto [`EngineEvent`] plus a terminal
/// `Done` carrying [`WireStats`]; `Error` surfaces a server-side failure that
/// the client turns into an `EngineError`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum WireEvent {
    Prefill { done: i32, total: i32, tps: f64 },
    Text { s: String },
    Done { stats: WireStats },
    Error { message: String },
}

impl WireEvent {
    /// Maps a streaming [`EngineEvent`] onto its wire frame, or `None` for an
    /// event the protocol does not carry.
    ///
    /// [`EngineEvent::Spec`] is the only such event: speculative counters are a
    /// local-decode detail, and adding a frame for them would change the wire
    /// format for every peer. A remote client therefore shows no dspark stats,
    /// which is honest — the speculation is not happening on its machine.
    #[must_use]
    pub fn from_engine_event(ev: &EngineEvent) -> Option<Self> {
        Some(match ev {
            EngineEvent::Prefill(p) => Self::Prefill {
                done: p.done,
                total: p.total,
                tps: p.tps,
            },
            // Text, and (defensively) a warm Notice — the serve path warms with
            // checkpoint=None, so a Notice never actually reaches the wire; if
            // that changes, surfacing it as text is a reasonable fallback.
            EngineEvent::Text(s) | EngineEvent::Notice(s) => Self::Text { s: s.clone() },
            EngineEvent::Spec(_) => return None,
        })
    }

    /// Converts a streaming frame into an [`EngineEvent`]. Returns `None` for
    /// the terminal `Done`/`Error` frames, which the caller handles separately.
    #[must_use]
    pub fn to_engine_event(&self) -> Option<EngineEvent> {
        match self {
            Self::Prefill { done, total, tps } => Some(EngineEvent::Prefill(PrefillProgress {
                done: *done,
                total: *total,
                tps: *tps,
            })),
            Self::Text { s } => Some(EngineEvent::Text(s.clone())),
            Self::Done { .. } | Self::Error { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_roundtrips_through_json() {
        let cases = [
            WireEvent::Prefill {
                done: 3,
                total: 10,
                tps: 12.5,
            },
            WireEvent::Text {
                s: "hello <｜DSML｜tool_calls>".to_string(),
            },
            WireEvent::Done {
                stats: WireStats {
                    generated: 7,
                    tps: 4.0,
                    ctx_used: 42,
                    interrupted: false,
                },
            },
            WireEvent::Error {
                message: "boom".to_string(),
            },
        ];
        for ev in cases {
            let json = serde_json::to_string(&ev).unwrap();
            let back: WireEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(serde_json::to_string(&back).unwrap(), json);
        }
    }

    #[test]
    fn engine_event_mapping_is_lossless() {
        let text = EngineEvent::Text("abc".to_string());
        let wire = WireEvent::from_engine_event(&text).expect("text maps to a frame");
        match wire.to_engine_event() {
            Some(EngineEvent::Text(s)) => assert_eq!(s, "abc"),
            other => panic!("unexpected: {other:?}"),
        }
        assert!(
            WireEvent::Done {
                stats: WireStats::default()
            }
            .to_engine_event()
            .is_none()
        );
    }

    /// A server from before the shared engine's removal may still send a
    /// `shared` block in `/info`; the client ignores it rather than refusing.
    #[test]
    fn info_from_an_older_shared_server_still_parses() {
        let info: InfoResponse = serde_json::from_str(
            r#"{"model_name":"m","ctx_size":4096,"protocol_version":1,"shared":{"live_sessions":1}}"#,
        )
        .unwrap();
        assert_eq!(info.model_name, "m");
    }

    #[test]
    fn options_roundtrip_preserves_think_mode() {
        let opts = GenerationOptions {
            think_mode: ThinkMode::Off,
            seed: 99,
            ..GenerationOptions::default()
        };
        let wire = WireOptions::from(&opts);
        let back = GenerationOptions::from(&wire);
        assert_eq!(back.think_mode, ThinkMode::Off);
        assert_eq!(back.seed, 99);
    }
}
