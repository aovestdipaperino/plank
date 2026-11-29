//! Inkling-2-Mini inference in native Rust.
//!
//! The pure modules (config, layout tables, weight resolver, quant readers,
//! scalar reference) compile everywhere and are tested without a model.
//! Anything that needs candle sits behind the `candle` feature. The library is
//! candle-free by default, but `cargo test -p inkling-engine` still compiles
//! candle: the dev-dependency `flint-engine` with `testgguf` enables flint's
//! candle.

#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod api;
pub mod chat;
pub mod config;
#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod decode;
#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod devweights;
pub mod fixture;
#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod kernels;
pub mod layout;
pub mod loops;
#[cfg(feature = "candle")]
pub mod metal;
#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod metalbackend;
#[cfg(feature = "candle")]
pub mod prefill;
#[cfg(feature = "candle")]
#[doc(hidden)]
pub mod prof;
pub mod quant;
pub mod reflayer;
pub mod reflayer0;
pub mod refmodel;
pub mod refops;
pub mod session;
pub mod slots;
#[cfg(all(feature = "candle", target_os = "macos"))]
mod snapshot;
pub mod state;
#[cfg(any(feature = "testgguf", all(test, feature = "candle")))]
pub mod testgguf;
#[cfg(any(test, feature = "testgguf"))]
mod testmodel;
#[cfg(feature = "candle")]
pub mod tokenizer;
pub mod weights;

#[cfg(all(feature = "candle", target_os = "macos"))]
pub use api::InklingModel;
pub use config::{InklingConfig, Layout};
pub use session::Session;

/// Every failure this crate reports. A message, never a panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<flint_engine::Error> for Error {
    fn from(e: flint_engine::Error) -> Self {
        Self(e.0)
    }
}

#[cfg(feature = "candle")]
impl From<candle_core::Error> for Error {
    fn from(e: candle_core::Error) -> Self {
        Self(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Bytes a position adds to a session snapshot (`api::OwnedSession::snapshot`,
/// the `PLIK` layout) on Inkling-2-Mini: 393,216 of f32 K/V, 59,904 of conv
/// checkpoints amortized over their 64-position interval, and the 4-byte
/// token. Measured on both real files by `tests/snapshot_real.rs`, which
/// asserts it.
pub const SNAPSHOT_BYTES_PER_POSITION: usize = 453_124;

/// A snapshot's bytes beside its positions on Inkling-2-Mini (the header and
/// signature, the position-0 checkpoint, the conv history at the position
/// and the last logits), on the mainline file. The signature carries the
/// config's `Debug` text, whose layout name is one byte shorter on the
/// Unsloth file (`Unsloth` against `Mainline`), so this is the larger of the
/// two. Measured on both real files by `tests/snapshot_real.rs`, which
/// asserts it as the upper bound, within that one byte.
pub const SNAPSHOT_FIXED_BYTES: usize = 8_468_766;

pub(crate) fn err(msg: impl Into<String>) -> Error {
    Error(msg.into())
}
