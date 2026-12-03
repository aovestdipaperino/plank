//! The wire protocol between plank core and an engine plugin process.

pub mod frame;
pub mod msg;

/// Bumped on any incompatible change to framing or messages.
pub const PROTOCOL_VERSION: u32 = 1;
