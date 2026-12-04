//! Message types exchanged between plank core and an engine plugin.

use engine_api::decide::{Question, RawVerdict};
use engine_api::engine::{
    AsideStream, EngineError, EngineEvent, GenerationOptions, GenerationStats, KvReuse, ThinkMode,
};
use serde::{Deserialize, Serialize};

/// Signature passed to `KVCache::encode` for KV blobs sent over the pipe.
///
/// Raw-frame contract: after [`Request::SetKv`] the sender writes one
/// `Kind::Raw` frame holding `KVCache::encode(KV_SIGNATURE)`; after
/// [`Response::KvFollows`] the host writes the same.
pub const KV_SIGNATURE: &str = "plank-engine-pipe";

/// First message a plugin sends: who it is and which protocol it speaks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hello {
    /// Protocol version the plugin implements (`PROTOCOL_VERSION`).
    pub protocol: u32,
    /// Plugin name.
    pub plugin: String,
    /// Plugin version.
    pub version: String,
    /// Identifier of the tool-call syntax the model speaks.
    pub syntax_id: String,
    /// Version of the trace-stream format the plugin was built against.
    pub trace_stream_version: String,
}

/// Engine capabilities, sent once the model is loaded.
#[allow(clippy::struct_excessive_bools)] // flat wire struct, one flag per capability
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Caps {
    /// The engine wants structured tool calls rather than raw text.
    pub wants_structured: bool,
    /// The engine's output carries think tags.
    pub emits_think_tags: bool,
    /// The KV cache truncates exactly.
    pub kv_truncates_exactly: bool,
    /// The system prompt splits into a stable head and a tail.
    pub splits_system_tail: bool,
    /// Context window in tokens.
    pub ctx_size: i32,
    /// Model display name.
    pub model_name: String,
    /// The engine runs on this machine.
    pub is_local: bool,
    /// The engine accepts images.
    pub has_vision: bool,
    /// The engine can speculate.
    pub spec_capable: bool,
    /// The engine supports aside generations.
    pub supports_aside: bool,
    /// The engine supports System-1 decisions.
    pub supports_decide: bool,
    /// The engine supports forked aside generations.
    pub supports_forked_aside: bool,
    /// The engine can run a main and an aside generation at once.
    pub supports_multiplexing: bool,
    /// The engine can fan a batch of prompts out across slots.
    pub supports_batch_fanout: bool,
    /// The engine keeps KV snapshots behind plugin-side handles.
    pub supports_handles: bool,
    /// The FFN steering scale the engine starts with; `None` when it has no
    /// steering vector, so steering requests are never sent.
    #[serde(default)]
    pub steering_ffn: Option<f32>,
    /// KV layout variant tag.
    pub kv_variant: String,
    /// Maximum concurrent sessions.
    pub max_parallel: usize,
}

/// A request from plank core to the plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Request {
    /// Start a generation; events and a final `Done` carry the same `id`.
    Generate {
        /// Caller-chosen generation id.
        id: u64,
        /// Prompt text.
        prompt: String,
        /// Sampling and limit options.
        opts: GenerationOptions,
    },
    /// Start a destructive-with-restore aside on the live session; events and
    /// a final `Done` carry the same `id`, like `Generate`.
    GenerateAside {
        /// Caller-chosen generation id.
        id: u64,
        /// Prompt text.
        prompt: String,
        /// Sampling and limit options.
        opts: GenerationOptions,
    },
    /// Start an aside on a forked session; events and a final `Done` carry
    /// the same `id`.
    GenerateAsideForked {
        /// Caller-chosen generation id.
        id: u64,
        /// Prompt text.
        prompt: String,
        /// Sampling and limit options.
        opts: GenerationOptions,
    },
    /// Answer one System-1 `question` about `state`; answered with
    /// `Response::Verdict`.
    Decide {
        /// The state the question is asked against.
        state: String,
        /// The question and its options.
        question: Question,
    },
    /// Decode `prompts` in one batched pass; answered with tagged
    /// `SlotEvent`s and a final `BatchDone`, all under `id`.
    GenerateBatch {
        /// Caller-chosen generation id.
        id: u64,
        /// One prompt per slot.
        prompts: Vec<String>,
        /// Sampling and limit options.
        opts: GenerationOptions,
    },
    /// Run the main task and an aside interleaved; answered with tagged
    /// `StreamEvent`s, a `StreamEnd` per stream and a final `MultiDone`.
    GenerateMultiplexed {
        /// Caller-chosen generation id.
        id: u64,
        /// The main task's prompt.
        main_prompt: String,
        /// The aside's prompt.
        aside_prompt: String,
        /// Sampling and limit options.
        opts: GenerationOptions,
    },
    /// Interrupt the generation (aside, batch or multiplexed run) with this id.
    Cancel {
        /// Generation id.
        id: u64,
    },
    /// Count tokens in `text`; answered with `Response::Count`.
    CountTokens {
        /// Text to tokenize.
        text: String,
    },
    /// Reset the warm session to a fresh system prompt.
    WarmReset {
        /// System prompt.
        system: String,
    },
    /// Append text (or nothing) to the warm session.
    WarmAppend {
        /// Text to append, if any.
        text: Option<String>,
    },
    /// Append to the system tail of the warm session.
    WarmAppendSystem {
        /// Tail text.
        text: String,
    },
    /// Bring the warm session in sync with what was appended.
    WarmSync,
    /// Sync the live session to the longest shared prefix of `transcript`.
    SyncToPrefix {
        /// Transcript to sync to.
        transcript: String,
    },
    /// Ask how much KV a transcript would reuse; answered with `Response::Probe`.
    KvReuseProbe {
        /// Transcript to probe.
        transcript: String,
        /// Think mode the transcript would be rendered with.
        think: ThinkMode,
    },
    /// Set the engine's think mode.
    SetThinkMode {
        /// New mode.
        mode: ThinkMode,
    },
    /// Declare the first `len` bytes of the system prompt trusted.
    SetTrustedSystemPrefix {
        /// Length of the trusted prefix.
        len: usize,
    },
    /// Fetch the KV cache; answered with `KvFollows` or `NoKv`.
    GetKv,
    /// Install a KV cache. Raw-frame contract: the sender then writes one
    /// `Kind::Raw` frame holding `KVCache::encode(KV_SIGNATURE)`.
    SetKv,
    /// Save the KV cache to `path` on the host's filesystem (today the same
    /// machine), tagged with `signature`. No raw frame follows. Answered with
    /// `Saved(true)` (written), `Saved(false)` (no KV to save), or `Failed`.
    SaveKv {
        /// Destination file on the host's filesystem.
        path: String,
        /// Signature the blob is tagged with.
        signature: String,
    },
    /// Restore the KV cache from `path` on the host's filesystem, accepting
    /// only a blob tagged `signature`. No raw frame follows. Answered with
    /// `Loaded(true)` (restored), `Loaded(false)` (a miss), or `Failed` (the
    /// engine refused).
    LoadKv {
        /// Source file on the host's filesystem.
        path: String,
        /// Signature the blob must carry.
        signature: String,
    },
    /// Retarget FFN steering; answered with `Ack`, or `Failed` when refused.
    SetSteeringFfn {
        /// New FFN scale.
        scale: f32,
    },
    /// Steer along the vector in `file` at FFN scale `ffn`; answered with
    /// `Ack`, or `Failed` when refused.
    SetSteeringDirection {
        /// Vector file on the host's filesystem.
        file: String,
        /// FFN scale.
        ffn: f32,
    },
    /// Encode the image at `path`; answered with `Response::Vision`. The
    /// embedding stays in the plugin.
    VisionEncodeFile {
        /// Image file on the host's filesystem.
        path: String,
    },
    /// Hand the engine the images the next generation carries, as (path,
    /// plugin-issued embedding id) pairs; answered with `Ack`, or `Failed`
    /// naming an id the plugin does not hold.
    SetPendingImages {
        /// Path and embedding id of each image.
        images: Vec<(String, u64)>,
    },
    /// Capture the live session behind a new handle; answered with
    /// `Response::Handle`, or `Failed`.
    SnapshotKv,
    /// Return the live session to the snapshot behind `handle`; answered with
    /// `Ack`, or `Failed` for an unknown handle.
    RestoreKv {
        /// Handle from `SnapshotKv`.
        handle: u64,
    },
    /// Release the snapshot behind `handle`; answered with `Ack`.
    DropKv {
        /// Handle from `SnapshotKv`.
        handle: u64,
    },
    /// Reset the session to `system`, then restore `handle`, as one request;
    /// answered with `Ack`, or `Failed` (the session is then unspecified).
    ResetAndLoad {
        /// System prompt.
        system: String,
        /// Handle from `SnapshotKv`.
        handle: u64,
    },
    /// Drop the live session.
    ReleaseSession,
    /// Exit the plugin.
    Shutdown,
}

/// A response from the plugin to plank core.
#[derive(Debug, Serialize, Deserialize)]
pub enum Response {
    /// Handshake.
    Hello(Hello),
    /// Model loaded; here are its capabilities.
    Ready(Caps),
    /// A streamed event of generation `id`.
    Event {
        /// Generation id.
        id: u64,
        /// The event.
        event: EngineEvent,
    },
    /// Generation `id` finished.
    Done {
        /// Generation id.
        id: u64,
        /// Final statistics.
        stats: GenerationStats,
    },
    /// A request failed; `id` is the generation it belongs to, if any.
    Failed {
        /// Generation id, if the failure belongs to one.
        id: Option<u64>,
        /// The error.
        error: EngineError,
    },
    /// Token count.
    Count(i32),
    /// Boolean answer.
    Bool(bool),
    /// KV reuse probe result; `None` when there is no live session.
    Probe(Option<KvReuse>),
    /// Answer to `GetKv`. Raw-frame contract: the host then writes one
    /// `Kind::Raw` frame holding `KVCache::encode(KV_SIGNATURE)`.
    KvFollows,
    /// Answer to `GetKv` when there is no KV to send.
    NoKv,
    /// Answer to `SaveKv`: `true` when written, `false` when there was no KV.
    /// No raw frame follows.
    Saved(bool),
    /// Answer to `LoadKv`: `true` when restored, `false` on a miss. No raw
    /// frame follows.
    Loaded(bool),
    /// Answer to `Decide`.
    Verdict(RawVerdict),
    /// One event of batch slot `slot` of request `id`.
    SlotEvent {
        /// Generation id.
        id: u64,
        /// Index into the request's prompts.
        slot: usize,
        /// The event.
        event: EngineEvent,
    },
    /// One event of a multiplexed request, tagged with its stream in the
    /// frame, never inferred from order.
    StreamEvent {
        /// Generation id.
        id: u64,
        /// Which stream the event belongs to.
        stream: AsideStream,
        /// The event.
        event: EngineEvent,
    },
    /// A stream of a multiplexed request finished; sent as soon as it does,
    /// before `MultiDone`.
    StreamEnd {
        /// Generation id.
        id: u64,
        /// The stream that ended.
        stream: AsideStream,
    },
    /// A batch finished: one result per prompt, in order.
    BatchDone {
        /// Generation id.
        id: u64,
        /// Each slot's text and statistics, or its error.
        results: Vec<Result<(String, GenerationStats), EngineError>>,
    },
    /// A multiplexed run finished.
    MultiDone {
        /// Generation id.
        id: u64,
        /// The main stream's statistics.
        main: GenerationStats,
        /// The aside stream's statistics.
        aside: GenerationStats,
    },
    /// Answer to `VisionEncodeFile`: the plugin-issued id of the embedding it
    /// keeps, and its visual token count.
    Vision {
        /// Embedding id.
        id: u64,
        /// Number of visual tokens.
        tokens: usize,
    },
    /// Answer to `SnapshotKv`.
    Handle(u64),
    /// Request completed with nothing to return.
    Ack,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{read_json, write_json};
    use engine_api::engine::{
        EngineError, EngineEvent, GenLimit, GenerationOptions, GenerationStats, KvReuse,
        PrefillProgress, SpecStats, ThinkMode, TokenUsage,
    };
    use std::io::Cursor;

    fn round<T: serde::Serialize + serde::de::DeserializeOwned>(v: &T) -> T {
        let mut buf = Vec::new();
        write_json(&mut buf, v).unwrap();
        read_json(&mut Cursor::new(buf)).unwrap().unwrap()
    }

    fn json<T: serde::Serialize>(v: &T) -> String {
        serde_json::to_string(v).unwrap()
    }

    fn opts() -> GenerationOptions {
        GenerationOptions {
            n_predict: 77,
            ctx_size: 4096,
            temperature: 0.5,
            seed: 42,
            think_mode: ThinkMode::Max,
            mtp: true,
            ..GenerationOptions::default()
        }
    }

    fn stats() -> GenerationStats {
        GenerationStats {
            generated: 11,
            ctx_used: 99,
            interrupted: true,
            limit: Some(GenLimit::Context),
            usage: Some(TokenUsage {
                input_tokens: 1,
                output_tokens: 2,
                cache_read_tokens: 3,
                cache_write_tokens: 4,
            }),
            spec: SpecStats {
                steps: 5,
                committed: 6,
                drafted: 7,
            },
            ..GenerationStats::default()
        }
    }

    fn all_requests() -> Vec<Request> {
        vec![
            Request::Generate {
                id: 1,
                prompt: "p".into(),
                opts: opts(),
            },
            Request::GenerateAside {
                id: 2,
                prompt: "btw".into(),
                opts: opts(),
            },
            Request::GenerateAsideForked {
                id: 3,
                prompt: "fork".into(),
                opts: opts(),
            },
            Request::Decide {
                state: "st".into(),
                question: Question::choice("q?", &["a", "b", "c"]),
            },
            Request::GenerateBatch {
                id: 4,
                prompts: vec!["a".into(), "b".into()],
                opts: opts(),
            },
            Request::GenerateMultiplexed {
                id: 5,
                main_prompt: "m".into(),
                aside_prompt: "s".into(),
                opts: opts(),
            },
            Request::Cancel { id: 9 },
            Request::CountTokens {
                text: "count me".into(),
            },
            Request::WarmReset {
                system: "sys".into(),
            },
            Request::WarmAppend {
                text: Some("more".into()),
            },
            Request::WarmAppend { text: None },
            Request::WarmAppendSystem {
                text: "tail".into(),
            },
            Request::WarmSync,
            Request::SyncToPrefix {
                transcript: "tr".into(),
            },
            Request::KvReuseProbe {
                transcript: "t".into(),
                think: ThinkMode::Level(7),
            },
            Request::SetThinkMode {
                mode: ThinkMode::Low,
            },
            Request::SetTrustedSystemPrefix { len: 123 },
            Request::GetKv,
            Request::SetKv,
            Request::SaveKv {
                path: "/tmp/ké dir/a b.kv".into(),
                signature: "sig é".into(),
            },
            Request::LoadKv {
                path: "/tmp/ké dir/a b.kv".into(),
                signature: "sig é".into(),
            },
            Request::SetSteeringFfn { scale: 0.5 },
            Request::SetSteeringDirection {
                file: "/tmp/v é.bin".into(),
                ffn: 1.5,
            },
            Request::VisionEncodeFile {
                path: "/tmp/i.png".into(),
            },
            Request::SetPendingImages {
                images: vec![("/tmp/i.png".into(), 7), ("b".into(), 8)],
            },
            Request::SnapshotKv,
            Request::RestoreKv { handle: 4 },
            Request::DropKv { handle: 5 },
            Request::ResetAndLoad {
                system: "sys".into(),
                handle: 6,
            },
            Request::ReleaseSession,
            Request::Shutdown,
        ]
    }

    #[test]
    fn every_request_round_trips() {
        let reqs = all_requests();
        assert_eq!(
            reqs.len(),
            31,
            "30 variants, WarmAppend covered with Some and None"
        );
        for r in &reqs {
            let back: Request = round(r);
            assert_eq!(json(&back), json(r), "{r:?}");
        }
    }

    #[test]
    fn request_payloads_survive() {
        let rt = |r: Request| round(&r);
        match rt(Request::Generate {
            id: 1,
            prompt: "p".into(),
            opts: opts(),
        }) {
            Request::Generate {
                id,
                prompt,
                opts: o,
            } => {
                assert_eq!((id, prompt.as_str()), (1, "p"));
                assert_eq!(o.n_predict, 77);
                assert_eq!(o.ctx_size, 4096);
                assert_eq!(o.seed, 42);
                assert_eq!(o.think_mode, ThinkMode::Max);
                assert!(o.mtp);
            }
            other => panic!("wrong variant {other:?}"),
        }
        assert!(matches!(
            rt(Request::Cancel { id: 9 }),
            Request::Cancel { id: 9 }
        ));
        assert!(matches!(rt(Request::CountTokens { text: "c".into() }),
            Request::CountTokens { text } if text == "c"));
        assert!(matches!(rt(Request::WarmReset { system: "s".into() }),
            Request::WarmReset { system } if system == "s"));
        assert!(matches!(rt(Request::WarmAppend { text: Some("a".into()) }),
            Request::WarmAppend { text: Some(t) } if t == "a"));
        assert!(matches!(
            rt(Request::WarmAppend { text: None }),
            Request::WarmAppend { text: None }
        ));
        assert!(matches!(rt(Request::WarmAppendSystem { text: "x".into() }),
            Request::WarmAppendSystem { text } if text == "x"));
        assert!(matches!(rt(Request::WarmSync), Request::WarmSync));
        assert!(
            matches!(rt(Request::SyncToPrefix { transcript: "tr".into() }),
            Request::SyncToPrefix { transcript } if transcript == "tr")
        );
        match rt(Request::KvReuseProbe {
            transcript: "t".into(),
            think: ThinkMode::Level(7),
        }) {
            Request::KvReuseProbe { transcript, think } => {
                assert_eq!(transcript, "t");
                assert_eq!(think, ThinkMode::Level(7));
            }
            other => panic!("wrong variant {other:?}"),
        }
        assert!(matches!(
            rt(Request::SetThinkMode {
                mode: ThinkMode::Low
            }),
            Request::SetThinkMode {
                mode: ThinkMode::Low
            }
        ));
        assert!(matches!(
            rt(Request::SetTrustedSystemPrefix { len: 123 }),
            Request::SetTrustedSystemPrefix { len: 123 }
        ));
        assert!(matches!(rt(Request::GetKv), Request::GetKv));
        assert!(matches!(rt(Request::SetKv), Request::SetKv));
        match rt(Request::SaveKv {
            path: "/tmp/ké dir/a b.kv".into(),
            signature: "sig é".into(),
        }) {
            Request::SaveKv { path, signature } => {
                assert_eq!(path, "/tmp/ké dir/a b.kv");
                assert_eq!(signature, "sig é");
            }
            other => panic!("wrong variant {other:?}"),
        }
        match rt(Request::LoadKv {
            path: "/tmp/ké dir/a b.kv".into(),
            signature: "sig é".into(),
        }) {
            Request::LoadKv { path, signature } => {
                assert_eq!(path, "/tmp/ké dir/a b.kv");
                assert_eq!(signature, "sig é");
            }
            other => panic!("wrong variant {other:?}"),
        }
        assert!(matches!(
            rt(Request::ReleaseSession),
            Request::ReleaseSession
        ));
        assert!(matches!(rt(Request::Shutdown), Request::Shutdown));
    }

    fn hello() -> Hello {
        Hello {
            protocol: crate::PROTOCOL_VERSION,
            plugin: "gemma".into(),
            version: "1".into(),
            syntax_id: "gemma-syntax".into(),
            trace_stream_version: "0.1.9".into(),
        }
    }

    fn caps() -> Caps {
        Caps {
            wants_structured: true,
            emits_think_tags: true,
            kv_truncates_exactly: true,
            splits_system_tail: true,
            ctx_size: 8192,
            model_name: "m".into(),
            is_local: true,
            has_vision: true,
            spec_capable: true,
            supports_aside: true,
            supports_decide: true,
            supports_forked_aside: true,
            supports_multiplexing: true,
            supports_batch_fanout: true,
            supports_handles: true,
            steering_ffn: Some(0.75),
            kv_variant: "f16".into(),
            max_parallel: 3,
        }
    }

    #[test]
    fn hello_and_caps_round_trip_with_every_field_set() {
        assert_eq!(round(&hello()), hello());
        assert_eq!(round(&caps()), caps());
        // Every bool true and distinct non-default numbers: a dropped field would
        // come back as its default and fail PartialEq.
        let c = round(&caps());
        assert!(c.wants_structured && c.emits_think_tags && c.kv_truncates_exactly);
        assert!(c.splits_system_tail && c.is_local && c.has_vision);
        assert!(c.spec_capable && c.supports_aside && c.supports_decide);
        assert!(c.supports_forked_aside && c.supports_multiplexing);
        assert!(c.supports_batch_fanout && c.supports_handles);
        assert_eq!((c.ctx_size, c.max_parallel), (8192, 3));
        assert_eq!(c.steering_ffn, Some(0.75));
    }

    fn all_responses() -> Vec<Response> {
        vec![
            Response::Hello(hello()),
            Response::Ready(caps()),
            Response::Event {
                id: 4,
                event: EngineEvent::Text("hi".into()),
            },
            Response::Event {
                id: 5,
                event: EngineEvent::Prefill(PrefillProgress {
                    done: 1,
                    total: 2,
                    tps: 3.5,
                }),
            },
            Response::Event {
                id: 6,
                event: EngineEvent::Notice("n".into()),
            },
            Response::Event {
                id: 7,
                event: EngineEvent::Spec(SpecStats {
                    steps: 1,
                    committed: 2,
                    drafted: 3,
                }),
            },
            Response::Done {
                id: 8,
                stats: stats(),
            },
            Response::Failed {
                id: Some(3),
                error: EngineError::new("boom"),
            },
            Response::Failed {
                id: None,
                error: EngineError::unsupported(),
            },
            Response::Count(5),
            Response::Bool(true),
            Response::Probe(Some(KvReuse {
                live: 10,
                common: 4,
            })),
            Response::Probe(None),
            Response::KvFollows,
            Response::NoKv,
            Response::Saved(true),
            Response::Saved(false),
            Response::Loaded(true),
            Response::Loaded(false),
            Response::Verdict(verdict()),
            Response::SlotEvent {
                id: 4,
                slot: 1,
                event: EngineEvent::Text("s".into()),
            },
            Response::StreamEvent {
                id: 5,
                stream: AsideStream::Aside,
                event: EngineEvent::Text("a".into()),
            },
            Response::StreamEnd {
                id: 5,
                stream: AsideStream::Main,
            },
            Response::BatchDone {
                id: 4,
                results: vec![
                    Ok(("t".into(), GenerationStats::default())),
                    Err(EngineError::new("slot failed")),
                ],
            },
            Response::MultiDone {
                id: 5,
                main: GenerationStats::default(),
                aside: GenerationStats::default(),
            },
            Response::Vision { id: 7, tokens: 64 },
            Response::Handle(9),
            Response::Ack,
        ]
    }

    fn verdict() -> RawVerdict {
        RawVerdict {
            index: 1,
            p: 0.75,
            runner_up: Some((0, 0.125)),
            abstained: true,
            letter_mass: 0.5,
        }
    }

    #[test]
    fn aside_and_decide_payloads_survive() {
        match round(&Request::GenerateAside {
            id: 2,
            prompt: "btw".into(),
            opts: opts(),
        }) {
            Request::GenerateAside {
                id,
                prompt,
                opts: o,
            } => {
                assert_eq!((id, prompt.as_str(), o.seed), (2, "btw", 42));
            }
            other => panic!("wrong variant {other:?}"),
        }
        match round(&Request::GenerateAsideForked {
            id: 3,
            prompt: "fork".into(),
            opts: opts(),
        }) {
            Request::GenerateAsideForked {
                id,
                prompt,
                opts: o,
            } => {
                assert_eq!((id, prompt.as_str(), o.n_predict), (3, "fork", 77));
            }
            other => panic!("wrong variant {other:?}"),
        }
        let q = Question::choice("q?", &["a", "b", "c"]);
        match round(&Request::Decide {
            state: "st".into(),
            question: q.clone(),
        }) {
            Request::Decide { state, question } => {
                assert_eq!(state, "st");
                assert_eq!(question, q);
            }
            other => panic!("wrong variant {other:?}"),
        }
        assert!(matches!(round(&Response::Verdict(verdict())),
            Response::Verdict(v) if v == verdict()));
    }

    #[test]
    fn batch_and_multiplexed_payloads_survive() {
        match round(&Request::GenerateBatch {
            id: 4,
            prompts: vec!["a".into(), "b".into()],
            opts: opts(),
        }) {
            Request::GenerateBatch { id, prompts, .. } => {
                assert_eq!((id, prompts), (4, vec!["a".to_string(), "b".to_string()]));
            }
            other => panic!("wrong variant {other:?}"),
        }
        match round(&Response::StreamEvent {
            id: 5,
            stream: AsideStream::Aside,
            event: EngineEvent::Text("a".into()),
        }) {
            Response::StreamEvent { id, stream, event } => {
                assert_eq!((id, stream), (5, AsideStream::Aside));
                assert!(matches!(event, EngineEvent::Text(t) if t == "a"));
            }
            other => panic!("wrong variant {other:?}"),
        }
        match round(&Response::BatchDone {
            id: 4,
            results: vec![
                Ok(("t".into(), GenerationStats::default())),
                Err(EngineError::new("slot failed")),
            ],
        }) {
            Response::BatchDone { results, .. } => {
                assert_eq!(results.len(), 2);
                assert!(matches!(&results[0], Ok((t, _)) if t == "t"));
                assert!(matches!(&results[1], Err(e) if e.to_string().contains("slot failed")));
            }
            other => panic!("wrong variant {other:?}"),
        }
    }

    #[test]
    fn every_response_round_trips() {
        let rs = all_responses();
        assert_eq!(
            rs.len(),
            28,
            "19 variants, with Event/Failed/Probe/Saved/Loaded in several shapes"
        );
        for r in &rs {
            let back: Response = round(r);
            assert_eq!(json(&back), json(r), "{r:?}");
        }
    }

    #[test]
    fn response_payloads_survive() {
        let rt = |r: Response| round(&r);
        assert!(matches!(rt(Response::Hello(hello())), Response::Hello(h) if h == hello()));
        assert!(matches!(rt(Response::Ready(caps())), Response::Ready(c) if c == caps()));
        assert!(matches!(
            rt(Response::Event { id: 4, event: EngineEvent::Text("hi".into()) }),
            Response::Event { id: 4, event: EngineEvent::Text(t) } if t == "hi"
        ));
        assert!(matches!(
            rt(Response::Event {
                id: 5,
                event: EngineEvent::Prefill(PrefillProgress { done: 1, total: 2, tps: 3.5 })
            }),
            Response::Event { id: 5, event: EngineEvent::Prefill(p) }
                if p.done == 1 && p.total == 2 && (p.tps - 3.5).abs() < f64::EPSILON
        ));
        assert!(matches!(
            rt(Response::Event { id: 6, event: EngineEvent::Notice("n".into()) }),
            Response::Event { id: 6, event: EngineEvent::Notice(t) } if t == "n"
        ));
        assert!(matches!(
            rt(Response::Event {
                id: 7,
                event: EngineEvent::Spec(SpecStats { steps: 1, committed: 2, drafted: 3 })
            }),
            Response::Event { id: 7, event: EngineEvent::Spec(s) }
                if s == SpecStats { steps: 1, committed: 2, drafted: 3 }
        ));
        match rt(Response::Done {
            id: 8,
            stats: stats(),
        }) {
            Response::Done { id, stats: s } => {
                assert_eq!(id, 8);
                assert_eq!(s.generated, 11);
                assert_eq!(s.ctx_used, 99);
                assert!(s.interrupted);
                assert_eq!(s.limit, Some(GenLimit::Context));
                assert_eq!(s.usage.unwrap().cache_write_tokens, 4);
                assert_eq!(s.spec.drafted, 7);
            }
            other => panic!("wrong variant {other:?}"),
        }
        match rt(Response::Failed {
            id: Some(3),
            error: EngineError::new("boom"),
        }) {
            Response::Failed { id: Some(3), error } => {
                assert_eq!(error.to_string(), "boom");
                assert!(!error.is_unsupported());
            }
            other => panic!("wrong variant {other:?}"),
        }
        match rt(Response::Failed {
            id: None,
            error: EngineError::unsupported(),
        }) {
            Response::Failed { id: None, error } => assert!(error.is_unsupported()),
            other => panic!("wrong variant {other:?}"),
        }
        assert!(matches!(rt(Response::Count(5)), Response::Count(5)));
        assert!(matches!(rt(Response::Bool(true)), Response::Bool(true)));
        assert!(matches!(
            rt(Response::Probe(Some(KvReuse { live: 10, common: 4 }))),
            Response::Probe(Some(k)) if k.live == 10 && k.common == 4
        ));
        assert!(matches!(rt(Response::Probe(None)), Response::Probe(None)));
        assert!(matches!(rt(Response::KvFollows), Response::KvFollows));
        assert!(matches!(rt(Response::NoKv), Response::NoKv));
        assert!(matches!(rt(Response::Saved(true)), Response::Saved(true)));
        assert!(matches!(rt(Response::Saved(false)), Response::Saved(false)));
        assert!(matches!(rt(Response::Loaded(true)), Response::Loaded(true)));
        assert!(matches!(
            rt(Response::Loaded(false)),
            Response::Loaded(false)
        ));
        assert!(matches!(rt(Response::Ack), Response::Ack));
        assert!(matches!(
            rt(Response::Vision { id: 7, tokens: 64 }),
            Response::Vision { id: 7, tokens: 64 }
        ));
        assert!(matches!(rt(Response::Handle(9)), Response::Handle(9)));
    }

    #[test]
    fn steering_vision_and_handle_requests_keep_their_payloads() {
        let rt = |r: Request| round(&r);
        assert!(matches!(
            rt(Request::SetSteeringFfn { scale: 0.5 }),
            Request::SetSteeringFfn { scale } if (scale - 0.5).abs() < f32::EPSILON
        ));
        assert!(matches!(
            rt(Request::SetSteeringDirection { file: "f é".into(), ffn: 1.5 }),
            Request::SetSteeringDirection { file, ffn } if file == "f é" && (ffn - 1.5).abs() < f32::EPSILON
        ));
        assert!(matches!(
            rt(Request::SetPendingImages { images: vec![("p".into(), 3)] }),
            Request::SetPendingImages { images } if images == vec![("p".to_string(), 3)]
        ));
        assert!(matches!(
            rt(Request::ResetAndLoad { system: "s".into(), handle: 6 }),
            Request::ResetAndLoad { system, handle: 6 } if system == "s"
        ));
        assert!(matches!(
            rt(Request::RestoreKv { handle: 4 }),
            Request::RestoreKv { handle: 4 }
        ));
        assert!(matches!(
            rt(Request::DropKv { handle: 5 }),
            Request::DropKv { handle: 5 }
        ));
    }

    #[test]
    fn a_caps_frame_without_steering_reads_as_none() {
        let mut v = serde_json::to_value(caps()).unwrap();
        v.as_object_mut().unwrap().remove("steering_ffn");
        let c: Caps = serde_json::from_value(v).unwrap();
        assert_eq!(c.steering_ffn, None);
    }

    #[test]
    fn path_kv_requests_carry_exactly_path_and_signature() {
        // No raw frame follows these: if a follow-up payload field ever appears,
        // this fails and the framing contract must be revisited.
        for r in [
            Request::SaveKv {
                path: "p".into(),
                signature: "s".into(),
            },
            Request::LoadKv {
                path: "p".into(),
                signature: "s".into(),
            },
        ] {
            let v: serde_json::Value = serde_json::from_str(&json(&r)).unwrap();
            let (tag, body) = v.as_object().unwrap().iter().next().unwrap();
            assert!(tag == "SaveKv" || tag == "LoadKv");
            let mut keys: Vec<&str> = body
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, ["path", "signature"], "{tag}");
        }
    }

    #[test]
    fn unknown_request_variant_is_an_error() {
        let ok = json(&Request::Cancel { id: 9 });
        assert_eq!(ok, r#"{"Cancel":{"id":9}}"#, "externally tagged");
        assert!(serde_json::from_str::<Request>(r#"{"Nope":{}}"#).is_err());
        assert!(serde_json::from_str::<Request>(r#""Nope""#).is_err());
        assert!(serde_json::from_str::<Request>(r#"{"Cancel":{}}"#).is_err());
        assert!(serde_json::from_str::<Response>(r#"{"Nope":1}"#).is_err());
    }

    #[test]
    fn kv_signature_is_pinned() {
        assert_eq!(KV_SIGNATURE, "plank-engine-pipe");
    }
}
