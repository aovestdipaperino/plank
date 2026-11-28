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

pub(crate) fn err(msg: impl Into<String>) -> Error {
    Error(msg.into())
}
