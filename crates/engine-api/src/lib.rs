//! The seam between plank's agent core and an inference engine.
//!
//! Everything here is engine-agnostic: the [`engine::Engine`] trait, the
//! prompt, event and option types it exchanges, the in-memory KV snapshot
//! ([`kvcache::KVCache`]) and the System-1 decision types ([`decide`]). Nothing
//! depends on the C engine, a GPU backend or the `plank` package, so an engine
//! host process can link this crate alone.

pub mod decide;
pub mod ds4tokens;
pub mod engine;
pub mod kvcache;
