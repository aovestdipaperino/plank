//! The seam between plank's agent core and an inference engine.
//!
//! The [`engine::Engine`] trait, the prompt, event and option types it
//! exchanges, the in-memory KV snapshot ([`kvcache::KVCache`]) and the
//! System-1 decision types ([`decide`]), plus what an engine crate needs from
//! the agent without depending on it: the shared-host traits ([`host`]), the
//! ds4 tuning options ([`tuning`]), the GGUF header reader ([`gguf`]) and the
//! registered call-outs ([`hooks`]). Nothing depends on the C engine, a GPU
//! backend or the `plank` package, so an engine host process can link this
//! crate alone.

pub mod decide;
pub mod ds4tokens;
pub mod engine;
pub mod gguf;
pub mod hooks;
pub mod host;
pub mod kvcache;
pub mod native;
pub mod tuning;
pub mod util;

pub use native::{
    Backend, FLINT_TOOLS_CLOSE, FLINT_TOOLS_OPEN, INKLING_TOOLS_CLOSE, INKLING_TOOLS_OPEN,
    NATIVE_KV_RAM_DIVISOR, NATIVE_MIN_CTX, inkling_backend_flag,
};
