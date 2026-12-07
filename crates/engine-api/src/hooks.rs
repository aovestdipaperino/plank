//! Facilities an engine calls out to but only the agent owns.
//!
//! An engine crate cannot name the agent (that would be a dependency cycle),
//! yet a few of its paths report into agent-side state: the decoded token
//! that feeds the status bar's expert-routing glyph, the error log, and the
//! installed-manifest checks behind a failed model open. Each is a function
//! pointer the agent registers once at startup, beside its interrupt handler;
//! until then every call is a no-op
//! so a test or a tool that never registers anything behaves
//! as if nothing were listening.
//! The first registration wins; later ones are ignored.

use std::sync::OnceLock;

/// Receives each token the local decode loop commits.
static ROUTED_TOKEN: OnceLock<fn(i32)> = OnceLock::new();

/// Receives an error entry as `(source, detail)`.
static ERROR_LOG: OnceLock<fn(&str, &str)> = OnceLock::new();

/// Registers the receiver of [`note_routed_token`].
pub fn set_routed_token_hook(hook: fn(i32)) {
    let _ = ROUTED_TOKEN.set(hook);
}

/// Reports the token just decoded, to whatever draws its routing.
pub fn note_routed_token(token: i32) {
    if let Some(hook) = ROUTED_TOKEN.get() {
        hook(token);
    }
}

/// Registers the receiver of [`log_error`].
pub fn set_error_log_hook(hook: fn(&str, &str)) {
    let _ = ERROR_LOG.set(hook);
}

/// Appends one entry to the agent's error log: `source` names the failing
/// subsystem, `detail` is the full error text.
pub fn log_error(source: &str, detail: &str) {
    if let Some(hook) = ERROR_LOG.get() {
        hook(source, detail);
    }
}
