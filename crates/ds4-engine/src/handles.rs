// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Plugin-side KV handles: the in-memory table behind
//! `Ds4Session::snapshot_handle` and friends.
//!
//! A handle names a snapshot (the same bytes `capture_bytes` produces: the
//! token transcript followed by the `SessionSnapshot` payload) held in this
//! process's RAM. Handles are ephemeral: nothing here is ever written to disk,
//! and a caller always keeps a durable fallback (`get_kv`, `kv_save_to`).
//!
//! The table is pure bookkeeping, no FFI, so its tests run with or without the
//! C engine. Live handles are capped by bytes: a snapshot that would take the
//! total over the budget is refused, which the protocol reports as `Failed`
//! on `SnapshotKv` and the client answers by falling back to the path snapshot.

use std::collections::HashMap;

use engine_api::engine::EngineError;

/// Environment variable overriding the handle budget, in bytes. `0` refuses
/// every snapshot; a value that does not parse is ignored.
pub(crate) const HANDLE_BYTES_ENV: &str = "DS4_HANDLE_BYTES";

/// Share of physical RAM the handle budget defaults to, as a divisor (a
/// quarter).
const RAM_DIVISOR: u64 = 4;

/// The budget when physical RAM cannot be read: 8 GiB.
const FALLBACK_CAP: usize = 8 << 30;

/// The handle budget in bytes: `env` (the value of [`HANDLE_BYTES_ENV`]) when
/// it parses as a byte count, else a quarter of `ram`, else
/// [`FALLBACK_CAP`] when RAM is unknown.
pub(crate) fn handle_cap(env: Option<&str>, ram: Option<u64>) -> usize {
    if let Some(n) = env.and_then(|v| v.trim().parse::<usize>().ok()) {
        return n;
    }
    ram.and_then(|r| usize::try_from(r / RAM_DIVISOR).ok())
        .unwrap_or(FALLBACK_CAP)
}

/// The handle budget for this process: [`handle_cap`] over the environment
/// and this machine's physical RAM.
#[cfg(ds4_engine)]
pub(crate) fn default_handle_cap() -> usize {
    let env = std::env::var(HANDLE_BYTES_ENV).ok();
    handle_cap(env.as_deref(), physical_memory())
}

/// Bytes of physical RAM, or `None` when the OS will not say. The same probe
/// as `native-engine`'s `sys::physical_memory`, which this crate may not
/// depend on.
#[cfg(ds4_engine)]
fn physical_memory() -> Option<u64> {
    #[cfg(unix)]
    {
        // SAFETY: sysconf only reads system configuration.
        let (pages, size) = unsafe {
            (
                libc::sysconf(libc::_SC_PHYS_PAGES),
                libc::sysconf(libc::_SC_PAGESIZE),
            )
        };
        let (p, s) = (u64::try_from(pages).ok()?, u64::try_from(size).ok()?);
        Some(p.saturating_mul(s)).filter(|&n| n > 0)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// The session settings a handle's transcript was tokenized under: the parts
/// of the prompt prefix a snapshot's bytes do not record themselves.
///
/// Each field is the session's own notion of that setting, as its KV
/// bookkeeping already keys on it: `kv_variant` is
/// [`Engine::kv_variant`](engine_api::engine::Engine::kv_variant) (the
/// steering digest and scales), `trusted_system_len` the trusted control-text
/// prefix of the system prompt (`set_trusted_system_prefix`), and
/// `effort_prefix` the think level's preamble (`ThinkMode::effort_prefix`,
/// the identity `set_think_mode` compares). A change to any of them drops the
/// live transcript, so a handle taken before it must not bring it back.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HandleSettings {
    /// The session's `kv_variant()` at snapshot time.
    pub(crate) kv_variant: String,
    /// The trusted system-prefix length, in bytes, at snapshot time.
    pub(crate) trusted_system_len: usize,
    /// The effort preamble in force at snapshot time; `None` when the level
    /// carries none.
    pub(crate) effort_prefix: Option<String>,
}

impl HandleSettings {
    /// The names of the settings that differ between `self` (taken) and
    /// `live`, in a fixed order; empty when a restore is safe.
    pub(crate) fn differences(&self, live: &Self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.kv_variant != live.kv_variant {
            out.push("steering");
        }
        if self.trusted_system_len != live.trusted_system_len {
            out.push("trusted system prefix");
        }
        if self.effort_prefix != live.effort_prefix {
            out.push("think preamble");
        }
        out
    }
}

/// Refuses restoring handle `id`, taken under `taken`, into a session whose
/// settings are now `live`; `Ok` when they agree.
///
/// # Errors
/// Returns [`EngineError`] naming every setting that changed.
pub(crate) fn check_settings(
    id: u64,
    taken: &HandleSettings,
    live: &HandleSettings,
) -> Result<(), EngineError> {
    let diff = taken.differences(live);
    if diff.is_empty() {
        return Ok(());
    }
    Err(EngineError::new(format!(
        "KV handle {id} was taken under different settings: {}",
        diff.join(", ")
    )))
}

/// One live handle: its snapshot bytes and the settings they were taken under.
#[derive(Debug)]
struct Entry {
    bytes: Vec<u8>,
    settings: HandleSettings,
}

/// Live KV handles, capped by their total size.
///
/// Ids start at 1 and are never reused by the table, even after a
/// [`remove`](Self::remove), so a stale id can never name a newer snapshot.
#[derive(Debug)]
pub(crate) struct HandleTable {
    /// The id the next insert gets.
    next: u64,
    /// Total bytes of every live snapshot.
    bytes: usize,
    /// The budget `bytes` may not exceed.
    cap: usize,
    /// Live snapshots by id.
    map: HashMap<u64, Entry>,
}

impl HandleTable {
    /// An empty table holding at most `cap` bytes of snapshots.
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            next: 1,
            bytes: 0,
            cap,
            map: HashMap::new(),
        }
    }

    /// Stores `snapshot`, taken under `settings`, behind a new id.
    ///
    /// # Errors
    /// Returns [`EngineError`] naming the budget when the snapshot would take
    /// the live total over it; the table is left unchanged.
    pub(crate) fn insert(
        &mut self,
        snapshot: Vec<u8>,
        settings: HandleSettings,
    ) -> Result<u64, EngineError> {
        let total = self.fits(snapshot.len())?;
        let id = self.next;
        self.next = id
            .checked_add(1)
            .ok_or_else(|| EngineError::new("KV handle ids exhausted"))?;
        self.bytes = total;
        self.map.insert(
            id,
            Entry {
                bytes: snapshot,
                settings,
            },
        );
        Ok(id)
    }

    /// Checks that a `size`-byte snapshot fits the budget beside the live
    /// ones, returning the new live total, so a caller can refuse before it
    /// builds a multi-GiB buffer.
    ///
    /// # Errors
    /// Returns [`EngineError`] naming the budget when it does not fit.
    pub(crate) fn fits(&self, size: usize) -> Result<usize, EngineError> {
        self.bytes
            .checked_add(size)
            .filter(|&t| t <= self.cap)
            .ok_or_else(|| {
                EngineError::new(format!(
                    "KV handle budget exceeded: a {size}-byte snapshot on top of {} live bytes \
                     is over the {}-byte budget (set {HANDLE_BYTES_ENV} to change it)",
                    self.bytes, self.cap
                ))
            })
    }

    /// The snapshot behind `id`, or `None` for an unknown or removed id.
    pub(crate) fn get(&self, id: u64) -> Option<&[u8]> {
        self.map.get(&id).map(|e| e.bytes.as_slice())
    }

    /// The settings the snapshot behind `id` was taken under, or `None` for
    /// an unknown or removed id.
    pub(crate) fn settings(&self, id: u64) -> Option<&HandleSettings> {
        self.map.get(&id).map(|e| &e.settings)
    }

    /// Releases the snapshot behind `id`; `false` when it was not held.
    pub(crate) fn remove(&mut self, id: u64) -> bool {
        match self.map.remove(&id) {
            Some(entry) => {
                self.bytes -= entry.bytes.len();
                true
            }
            None => false,
        }
    }

    /// Total bytes of every live snapshot.
    #[cfg(test)]
    fn live_bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_start_at_one_and_increase() {
        let mut t = HandleTable::new(1024);
        let a = t.insert(vec![1; 4], HandleSettings::default()).unwrap();
        let b = t.insert(vec![2; 4], HandleSettings::default()).unwrap();
        let c = t.insert(vec![3; 4], HandleSettings::default()).unwrap();
        assert_eq!((a, b, c), (1, 2, 3));
    }

    #[test]
    fn an_id_is_never_reused_after_remove() {
        let mut t = HandleTable::new(1024);
        let a = t.insert(vec![0; 4], HandleSettings::default()).unwrap();
        assert!(t.remove(a));
        let b = t.insert(vec![0; 4], HandleSettings::default()).unwrap();
        assert_ne!(a, b);
        assert!(b > a);
        assert!(t.get(a).is_none());
    }

    #[test]
    fn get_returns_the_stored_bytes_and_none_for_unknown_ids() {
        let mut t = HandleTable::new(1024);
        let a = t.insert(vec![7, 8, 9], HandleSettings::default()).unwrap();
        assert_eq!(t.get(a), Some(&[7_u8, 8, 9][..]));
        assert!(t.get(0).is_none());
        assert!(t.get(a + 1).is_none());
        assert!(t.get(u64::MAX).is_none());
    }

    #[test]
    fn the_cap_refuses_with_the_budget_in_the_message_and_changes_nothing() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 6], HandleSettings::default()).unwrap();
        let err = t
            .insert(vec![0; 5], HandleSettings::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("10-byte budget"), "{err}");
        assert!(err.contains(HANDLE_BYTES_ENV), "{err}");
        assert_eq!(t.live_bytes(), 6);
        // The refused insert consumed no id.
        assert_eq!(
            t.insert(vec![0; 4], HandleSettings::default()).unwrap(),
            a + 1
        );
        assert_eq!(t.live_bytes(), 10);
    }

    #[test]
    fn a_snapshot_exactly_at_the_cap_fits() {
        let mut t = HandleTable::new(8);
        assert!(t.insert(vec![0; 8], HandleSettings::default()).is_ok());
        assert!(t.insert(Vec::new(), HandleSettings::default()).is_ok());
        assert!(t.insert(vec![0; 1], HandleSettings::default()).is_err());
    }

    #[test]
    fn remove_frees_the_bytes_so_a_later_insert_fits() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 8], HandleSettings::default()).unwrap();
        assert!(t.insert(vec![0; 8], HandleSettings::default()).is_err());
        assert!(t.remove(a));
        assert_eq!(t.live_bytes(), 0);
        assert!(t.insert(vec![0; 8], HandleSettings::default()).is_ok());
    }

    #[test]
    fn removing_an_unknown_id_is_false_and_harmless() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 3], HandleSettings::default()).unwrap();
        assert!(!t.remove(a + 1));
        assert!(t.remove(a));
        assert!(!t.remove(a));
        assert_eq!(t.live_bytes(), 0);
    }

    #[test]
    fn fits_agrees_with_insert_and_changes_nothing() {
        let mut t = HandleTable::new(10);
        assert_eq!(t.fits(10).unwrap(), 10);
        t.insert(vec![0; 4], HandleSettings::default()).unwrap();
        assert_eq!(t.fits(6).unwrap(), 10);
        let err = t.fits(7).unwrap_err().to_string();
        assert!(err.contains("10-byte budget"), "{err}");
        assert_eq!(t.live_bytes(), 4);
    }

    #[test]
    fn a_zero_cap_refuses_every_non_empty_snapshot() {
        let mut t = HandleTable::new(0);
        assert!(t.insert(vec![0; 1], HandleSettings::default()).is_err());
    }

    #[test]
    fn the_cap_does_not_overflow() {
        let mut t = HandleTable::new(usize::MAX);
        t.bytes = usize::MAX;
        assert!(t.insert(vec![0; 1], HandleSettings::default()).is_err());
    }

    #[test]
    fn the_cap_defaults_to_a_quarter_of_ram() {
        assert_eq!(handle_cap(None, Some(64 << 30)), 16 << 30);
    }

    #[test]
    fn the_env_overrides_the_cap() {
        assert_eq!(handle_cap(Some("12345"), Some(64 << 30)), 12345);
        assert_eq!(handle_cap(Some(" 77 "), None), 77);
        assert_eq!(handle_cap(Some("0"), Some(64 << 30)), 0);
    }

    #[test]
    fn a_garbage_env_value_is_ignored() {
        assert_eq!(handle_cap(Some("lots"), Some(64 << 30)), 16 << 30);
        assert_eq!(handle_cap(Some("-1"), Some(64 << 30)), 16 << 30);
        assert_eq!(handle_cap(Some(""), Some(64 << 30)), 16 << 30);
    }

    #[test]
    fn unknown_ram_falls_back_to_a_fixed_cap() {
        assert_eq!(handle_cap(None, None), FALLBACK_CAP);
    }

    fn settings(variant: &str, trusted: usize, effort: Option<&str>) -> HandleSettings {
        HandleSettings {
            kv_variant: variant.to_owned(),
            trusted_system_len: trusted,
            effort_prefix: effort.map(str::to_owned),
        }
    }

    #[test]
    fn the_table_keeps_each_handles_settings() {
        let mut t = HandleTable::new(1024);
        let s = settings("steer:ab:ffn=1:attn=0", 12, Some("Reasoning Effort: 3"));
        let a = t.insert(vec![1], s.clone()).unwrap();
        assert_eq!(t.settings(a), Some(&s));
        assert!(t.settings(a + 1).is_none());
        t.remove(a);
        assert!(t.settings(a).is_none());
    }

    #[test]
    fn equal_settings_allow_a_restore() {
        let s = settings("steer:ab:ffn=1:attn=0", 12, Some("max"));
        assert!(s.differences(&s.clone()).is_empty());
        assert!(check_settings(4, &s, &s.clone()).is_ok());
        let none = HandleSettings::default();
        assert!(check_settings(4, &none, &none.clone()).is_ok());
    }

    #[test]
    fn each_changed_setting_is_named() {
        let base = settings("", 0, None);
        let err = |live: &HandleSettings| check_settings(7, &base, live).unwrap_err().to_string();
        assert_eq!(
            err(&settings("steer:ab:ffn=1:attn=0", 0, None)),
            "KV handle 7 was taken under different settings: steering"
        );
        assert_eq!(
            err(&settings("", 40, None)),
            "KV handle 7 was taken under different settings: trusted system prefix"
        );
        assert_eq!(
            err(&settings("", 0, Some("Reasoning Effort: 1"))),
            "KV handle 7 was taken under different settings: think preamble"
        );
    }

    #[test]
    fn several_changed_settings_are_all_named_in_order() {
        let taken = settings("steer:ab:ffn=1:attn=0", 12, Some("a"));
        let live = settings("steer:ab:ffn=0.5:attn=0", 0, Some("b"));
        assert_eq!(
            check_settings(2, &taken, &live).unwrap_err().to_string(),
            "KV handle 2 was taken under different settings: steering, \
             trusted system prefix, think preamble"
        );
        // A preamble appearing or disappearing is a change too.
        assert_eq!(
            settings("", 0, Some("a")).differences(&settings("", 0, None)),
            ["think preamble"]
        );
    }

    #[cfg(all(unix, ds4_engine))]
    #[test]
    fn physical_memory_is_known_on_unix() {
        assert!(matches!(physical_memory(), Some(n) if n > 0));
    }
}
