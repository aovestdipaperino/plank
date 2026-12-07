// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The OS probes the native adapter sizes its default context with. The
//! plank root re-exports them from `platform`, so there is one definition.

/// The VM page size in bytes, or `None` when the OS will not say.
#[must_use]
pub fn page_size() -> Option<u64> {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(n).ok().filter(|&n| n > 0)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        // SAFETY: SYSTEM_INFO is plain-old-data that GetSystemInfo fills in.
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is a valid out-parameter.
        unsafe { GetSystemInfo(&raw mut info) };
        Some(u64::from(info.dwPageSize)).filter(|&n| n > 0)
    }
}

/// Bytes of physical RAM, or `None` when the OS will not say.
#[must_use]
pub fn physical_memory() -> Option<u64> {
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
        Some(p.saturating_mul(s))
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: MEMORYSTATUSEX is plain-old-data; dwLength must be set first.
        let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        st.dwLength = u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()).ok()?;
        // SAFETY: `st` is a valid, initialized out-parameter.
        (unsafe { GlobalMemoryStatusEx(&raw mut st) } != 0).then_some(st.ullTotalPhys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn physical_memory_is_known_and_nonzero_on_unix() {
        assert!(matches!(physical_memory(), Some(n) if n > 0));
    }

    #[test]
    fn page_size_is_a_power_of_two() {
        let n = page_size().expect("page size");
        assert!(n.is_power_of_two(), "{n}");
    }
}
