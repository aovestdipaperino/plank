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
    map: HashMap<u64, Vec<u8>>,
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

    /// Stores `snapshot` behind a new id.
    ///
    /// # Errors
    /// Returns [`EngineError`] naming the budget when the snapshot would take
    /// the live total over it; the table is left unchanged.
    pub(crate) fn insert(&mut self, snapshot: Vec<u8>) -> Result<u64, EngineError> {
        let total = self.fits(snapshot.len())?;
        let id = self.next;
        self.next = id
            .checked_add(1)
            .ok_or_else(|| EngineError::new("KV handle ids exhausted"))?;
        self.bytes = total;
        self.map.insert(id, snapshot);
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
        self.map.get(&id).map(Vec::as_slice)
    }

    /// Releases the snapshot behind `id`; `false` when it was not held.
    pub(crate) fn remove(&mut self, id: u64) -> bool {
        match self.map.remove(&id) {
            Some(snap) => {
                self.bytes -= snap.len();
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
        let a = t.insert(vec![1; 4]).unwrap();
        let b = t.insert(vec![2; 4]).unwrap();
        let c = t.insert(vec![3; 4]).unwrap();
        assert_eq!((a, b, c), (1, 2, 3));
    }

    #[test]
    fn an_id_is_never_reused_after_remove() {
        let mut t = HandleTable::new(1024);
        let a = t.insert(vec![0; 4]).unwrap();
        assert!(t.remove(a));
        let b = t.insert(vec![0; 4]).unwrap();
        assert_ne!(a, b);
        assert!(b > a);
        assert!(t.get(a).is_none());
    }

    #[test]
    fn get_returns_the_stored_bytes_and_none_for_unknown_ids() {
        let mut t = HandleTable::new(1024);
        let a = t.insert(vec![7, 8, 9]).unwrap();
        assert_eq!(t.get(a), Some(&[7_u8, 8, 9][..]));
        assert!(t.get(0).is_none());
        assert!(t.get(a + 1).is_none());
        assert!(t.get(u64::MAX).is_none());
    }

    #[test]
    fn the_cap_refuses_with_the_budget_in_the_message_and_changes_nothing() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 6]).unwrap();
        let err = t.insert(vec![0; 5]).unwrap_err().to_string();
        assert!(err.contains("10-byte budget"), "{err}");
        assert!(err.contains(HANDLE_BYTES_ENV), "{err}");
        assert_eq!(t.live_bytes(), 6);
        // The refused insert consumed no id.
        assert_eq!(t.insert(vec![0; 4]).unwrap(), a + 1);
        assert_eq!(t.live_bytes(), 10);
    }

    #[test]
    fn a_snapshot_exactly_at_the_cap_fits() {
        let mut t = HandleTable::new(8);
        assert!(t.insert(vec![0; 8]).is_ok());
        assert!(t.insert(Vec::new()).is_ok());
        assert!(t.insert(vec![0; 1]).is_err());
    }

    #[test]
    fn remove_frees_the_bytes_so_a_later_insert_fits() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 8]).unwrap();
        assert!(t.insert(vec![0; 8]).is_err());
        assert!(t.remove(a));
        assert_eq!(t.live_bytes(), 0);
        assert!(t.insert(vec![0; 8]).is_ok());
    }

    #[test]
    fn removing_an_unknown_id_is_false_and_harmless() {
        let mut t = HandleTable::new(10);
        let a = t.insert(vec![0; 3]).unwrap();
        assert!(!t.remove(a + 1));
        assert!(t.remove(a));
        assert!(!t.remove(a));
        assert_eq!(t.live_bytes(), 0);
    }

    #[test]
    fn fits_agrees_with_insert_and_changes_nothing() {
        let mut t = HandleTable::new(10);
        assert_eq!(t.fits(10).unwrap(), 10);
        t.insert(vec![0; 4]).unwrap();
        assert_eq!(t.fits(6).unwrap(), 10);
        let err = t.fits(7).unwrap_err().to_string();
        assert!(err.contains("10-byte budget"), "{err}");
        assert_eq!(t.live_bytes(), 4);
    }

    #[test]
    fn a_zero_cap_refuses_every_non_empty_snapshot() {
        let mut t = HandleTable::new(0);
        assert!(t.insert(vec![0; 1]).is_err());
    }

    #[test]
    fn the_cap_does_not_overflow() {
        let mut t = HandleTable::new(usize::MAX);
        t.bytes = usize::MAX;
        assert!(t.insert(vec![0; 1]).is_err());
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

    #[cfg(all(unix, ds4_engine))]
    #[test]
    fn physical_memory_is_known_on_unix() {
        assert!(matches!(physical_memory(), Some(n) if n > 0));
    }
}
