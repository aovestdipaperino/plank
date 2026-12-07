// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The crate error.

use std::fmt;
use std::io;

/// Why a GGUF could not be read or a vocabulary could not be built.
#[derive(Debug)]
pub enum Error {
    /// The file could not be read.
    Io(io::Error),
    /// The bytes are not a GGUF this reader understands.
    Format(String),
    /// A token the chat format requires is absent from the vocabulary.
    MissingToken(String),
    /// A model family, shape or tensor layout this crate does not run: GLM,
    /// or a Qwen4 file outside the A3B shape, with fused tensors, or with
    /// expert or n-gram types other than the two M2 files carry.
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Format(m) => write!(f, "invalid GGUF: {m}"),
            Self::MissingToken(t) => write!(f, "required tokenizer token is missing: {t}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// `Result` with the crate [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
