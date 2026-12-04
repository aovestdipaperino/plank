//! Installing a downloadable engine plugin binary named by the catalog's
//! `plugins` section.
//!
//! The binary lands at `<root>/plugins/engines/<name>/<binary>` with an
//! `installed.json` record written last. [`installed_in`] re-hashes the file
//! every time, so a swapped or edited binary reads as "not installed".
//! There is an unavoidable window between that check and the caller's exec in
//! which a same-user process could swap the binary.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::engines::PluginEntry;

/// The Rust target triple this build runs on, for the supported targets.
#[must_use]
pub fn current_target() -> &'static str {
    if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        "aarch64-apple-darwin"
    } else if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        "x86_64-apple-darwin"
    } else if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        "x86_64-unknown-linux-gnu"
    } else if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        "aarch64-unknown-linux-gnu"
    } else if cfg!(all(target_arch = "x86_64", target_os = "windows")) {
        "x86_64-pc-windows-msvc"
    } else {
        "unsupported"
    }
}

/// Makes temp names unique within this process.
static SEQ: AtomicU64 = AtomicU64::new(0);

fn has_ext(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// `<root>/plugins/engines/<name>`.
#[must_use]
pub fn install_dir_in(root: &Path, name: &str) -> PathBuf {
    root.join("plugins").join("engines").join(name)
}

/// The installed binary's path: `.exe` appended on Windows.
#[must_use]
pub fn binary_path_in(root: &Path, entry: &PluginEntry) -> PathBuf {
    let dir = install_dir_in(root, &entry.name);
    if cfg!(windows) && !has_ext(&entry.binary, "exe") {
        dir.join(format!("{}.exe", entry.binary))
    } else {
        dir.join(&entry.binary)
    }
}

/// Whether `s` is usable as the plugin binary's file name: a plain name that
/// cannot collide with the install record or a temp file.
#[must_use]
pub fn valid_binary_name(s: &str) -> bool {
    !s.is_empty()
        && !s.contains(['/', '\\', ':'])
        && s != "."
        && s != ".."
        && s != "installed.json"
        && !has_ext(s, "part")
        && !has_ext(s, "tmp")
}

/// A source of bytes for a URL.
pub trait Fetch {
    /// Opens `url` for reading.
    ///
    /// # Errors
    /// A message on any transport or status failure.
    fn get(&self, url: &str) -> Result<Box<dyn Read + Send>, String>;
}

/// [`Fetch`] over `ureq`: 3 s connect timeout, redirects followed, https only.
#[derive(Debug, Clone, Copy)]
pub struct UreqFetch;

impl Fetch for UreqFetch {
    fn get(&self, url: &str) -> Result<Box<dyn Read + Send>, String> {
        if !url.starts_with("https://") {
            return Err(format!("unsupported url `{url}`: only https:// is fetched"));
        }
        let agent = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_connect(Some(Duration::from_secs(3)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .timeout_global(Some(Duration::from_mins(15)))
            .build()
            .new_agent();
        let resp = agent
            .get(url)
            .header("User-Agent", concat!("plank/", env!("CARGO_PKG_VERSION")))
            .call()
            .map_err(|e| format!("{url}: {e}"))?;
        Ok(Box::new(resp.into_body().into_reader()))
    }
}

/// Why an install failed.
#[derive(Debug)]
pub enum InstallError {
    /// The catalog has no build for this machine's target triple.
    NoTarget(String),
    /// The fetch failed.
    Fetch(String),
    /// The body was longer than the catalog's `bytes`.
    TooLarge,
    /// The body's length differs from the catalog's `bytes`.
    BadSize { expected: u64, got: u64 },
    /// The body's SHA-256 differs from the catalog's.
    BadHash { expected: String, got: String },
    /// A filesystem failure.
    Io(String),
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTarget(t) => write!(f, "no build of this plugin for {t}"),
            Self::Fetch(e) => write!(f, "download failed: {e}"),
            Self::TooLarge => write!(f, "download is larger than the catalog says"),
            Self::BadSize { expected, got } => {
                write!(f, "download is {got} bytes, expected {expected}")
            }
            Self::BadHash { expected, got } => {
                write!(f, "sha256 mismatch: expected {expected}, got {got}")
            }
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for InstallError {}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn io<E: std::fmt::Display>(what: &str, e: E) -> InstallError {
    InstallError::Io(format!("{what}: {e}"))
}

/// Streams `reader` into `part`, hashing as it goes and refusing more than
/// `limit` bytes. Returns the byte count and hex digest.
fn stream_to(
    reader: &mut dyn Read,
    part: &Path,
    limit: u64,
) -> Result<(u64, String), InstallError> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(part)
        .map_err(|e| io("create", e))?;
    // Never read more than one byte past the limit.
    let mut reader = reader.take(limit.saturating_add(1));
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| InstallError::Fetch(e.to_string()))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > limit {
            return Err(InstallError::TooLarge);
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n]).map_err(|e| io("write", e))?;
    }
    file.sync_all().map_err(|e| io("sync", e))?;
    Ok((total, hex(&hasher.finalize())))
}

/// Downloads and installs `entry` for this target under `root`.
///
/// # Errors
/// See [`InstallError`]; the `.part` file is removed on every failure.
pub fn install_in(
    root: &Path,
    entry: &PluginEntry,
    fetch: &dyn Fetch,
) -> Result<PathBuf, InstallError> {
    let target = entry
        .targets
        .get(current_target())
        .ok_or_else(|| InstallError::NoTarget(current_target().to_string()))?;
    if !crate::engines::valid_name(&entry.name) || !valid_binary_name(&entry.binary) {
        return Err(InstallError::Io(
            "invalid plugin name or binary".to_string(),
        ));
    }
    let dir = install_dir_in(root, &entry.name);
    fs::create_dir_all(&dir).map_err(|e| io("create dir", e))?;
    let dest = binary_path_in(root, entry);
    let part = dir.join(format!(
        "{}.{}.{}.part",
        entry.binary,
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));

    let result = (|| {
        let mut reader = fetch.get(&target.url).map_err(InstallError::Fetch)?;
        let (got, digest) = stream_to(&mut reader, &part, target.bytes)?;
        if got != target.bytes {
            return Err(InstallError::BadSize {
                expected: target.bytes,
                got,
            });
        }
        if digest != target.sha256 {
            return Err(InstallError::BadHash {
                expected: target.sha256.clone(),
                got: digest,
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&part, fs::Permissions::from_mode(0o755))
                .map_err(|e| io("chmod", e))?;
        }
        fs::rename(&part, &dest).map_err(|e| io("rename", e))
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(&part);
        return Err(e);
    }
    let record = serde_json::json!({"version": entry.version, "sha256": target.sha256});
    let tmp = dir.join(format!(
        "installed.json.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&tmp, record.to_string())
        .and_then(|()| fs::rename(&tmp, dir.join("installed.json")))
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            io("record", e)
        })?;
    Ok(dest)
}

/// An installed plugin that still matches the catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledPlugin {
    /// The binary.
    pub path: PathBuf,
    /// Its SHA-256, freshly computed.
    pub sha256: String,
    /// The version recorded at install time.
    pub version: u32,
}

fn hash_file(path: &Path) -> Option<String> {
    let mut f = fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hex(&hasher.finalize()))
}

/// The installed plugin when the binary exists, its fresh SHA-256 equals the
/// record's, and the record's equals the catalog target's; `None` otherwise.
#[must_use]
pub fn installed_in(root: &Path, entry: &PluginEntry) -> Option<InstalledPlugin> {
    let target = entry.targets.get(current_target())?;
    let path = binary_path_in(root, entry);
    let record: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(install_dir_in(root, &entry.name).join("installed.json")).ok()?,
    )
    .ok()?;
    let recorded = record.get("sha256")?.as_str()?;
    let version = u32::try_from(record.get("version")?.as_u64()?).ok()?;
    let actual = hash_file(&path)?;
    (actual == recorded && recorded == target.sha256).then_some(InstalledPlugin {
        path,
        sha256: actual,
        version,
    })
}

/// The user's decisions about which plugin binaries may run, by exact SHA-256.
///
/// Lives at `<root>/plugins/engines/trust.json` beside the per-plugin
/// directories; plugin names are `[a-z0-9-]`, so none can be called
/// `trust.json`, and the temp names carry dots no plugin name can.
#[derive(Debug, Default, Clone)]
pub struct TrustStore {
    map: std::collections::BTreeMap<String, String>,
}

fn trust_path_in(root: &Path) -> PathBuf {
    root.join("plugins").join("engines").join("trust.json")
}

impl TrustStore {
    /// Reads the record; a missing or corrupt file is empty.
    #[must_use]
    pub fn load_in(root: &Path) -> Self {
        let map = fs::read_to_string(trust_path_in(root))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        Self { map }
    }

    /// Whether `name` is trusted at exactly `sha256`.
    #[must_use]
    pub fn trusted(&self, name: &str, sha256: &str) -> bool {
        self.map.get(name).is_some_and(|h| h == sha256)
    }

    fn previous(&self, name: &str) -> Option<String> {
        self.map.get(name).cloned()
    }
}

/// Records that `name` is trusted at `sha256`, keeping the other names.
///
/// # Errors
/// Any filesystem failure; the temp file is removed.
pub fn trust_in(root: &Path, name: &str, sha256: &str) -> std::io::Result<()> {
    let mut store = TrustStore::load_in(root);
    store.map.insert(name.to_string(), sha256.to_string());
    let path = trust_path_in(root);
    let dir = path.parent().unwrap_or(root);
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        "trust.json.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let body = serde_json::to_string(&store.map).map_err(std::io::Error::other)?;
    fs::write(&tmp, body)
        .and_then(|()| fs::rename(&tmp, &path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
}

/// What a launch must do before the plugin can run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Launch {
    /// Installed, intact and trusted: run this binary.
    Ready(PathBuf),
    /// Not installed, or the binary no longer matches its record.
    NeedsInstall,
    /// Installed but this exact hash was never trusted.
    NeedsTrust {
        /// The binary's fresh SHA-256.
        sha256: String,
        /// The hash trusted earlier for this name, when there is one.
        previously_trusted: Option<String>,
    },
}

/// Decides the launch state, re-hashing the binary on disk.
#[must_use]
pub fn resolve_in(root: &Path, entry: &PluginEntry) -> Launch {
    let Some(inst) = installed_in(root, entry) else {
        return Launch::NeedsInstall;
    };
    let store = TrustStore::load_in(root);
    if store.trusted(&entry.name, &inst.sha256) {
        Launch::Ready(inst.path)
    } else {
        Launch::NeedsTrust {
            previously_trusted: store.previous(&entry.name),
            sha256: inst.sha256,
        }
    }
}

/// The yes/no question shown before a plugin binary is trusted.
#[must_use]
pub fn trust_question(
    entry: &PluginEntry,
    sha256: &str,
    previously_trusted: Option<&str>,
) -> String {
    let short = &sha256[..sha256.len().min(12)];
    let size = entry.targets.get(current_target()).map_or_else(
        || "unknown size".to_string(),
        |t| format!("{} bytes", t.bytes),
    );
    let what = if previously_trusted.is_some() {
        "has changed since you last trusted it"
    } else {
        "has not been trusted yet"
    };
    format!(
        "Engine plugin {} (sha256 {short}, {size}) {what}. It runs as a process with your \
         user permissions and no sandbox. Trust it?",
        entry.name
    )
}

/// Installs `entry` when needed, asks once when its hash is untrusted, and
/// records trust on a yes. Prints nothing itself.
///
/// # Errors
/// The install failure, or `plugin <name> not trusted` on a no.
pub fn ensure_ready_in(
    root: &Path,
    entry: &PluginEntry,
    fetch: &dyn Fetch,
    ask: &mut dyn FnMut(&str) -> bool,
) -> Result<PathBuf, String> {
    if matches!(resolve_in(root, entry), Launch::NeedsInstall) {
        install_in(root, entry, fetch).map_err(|e| e.to_string())?;
    }
    match resolve_in(root, entry) {
        Launch::Ready(p) => Ok(p),
        Launch::NeedsInstall => Err(format!("plugin {} did not install", entry.name)),
        Launch::NeedsTrust {
            sha256,
            previously_trusted,
        } => {
            if !ask(&trust_question(
                entry,
                &sha256,
                previously_trusted.as_deref(),
            )) {
                return Err(format!("plugin {} not trusted", entry.name));
            }
            trust_in(root, &entry.name, &sha256).map_err(|e| format!("trust record: {e}"))?;
            Ok(binary_path_in(root, entry))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::PluginTarget;
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Fake(Vec<u8>);
    impl Fetch for Fake {
        fn get(&self, _: &str) -> Result<Box<dyn Read + Send>, String> {
            Ok(Box::new(Cursor::new(self.0.clone())))
        }
    }

    /// Endless zeros that panic if more than 11 bytes are requested in total,
    /// so a missing cap fails the test instead of hanging it.
    struct Endless(Arc<AtomicU64>);
    impl Read for Endless {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let total = self.0.fetch_add(buf.len() as u64, Ordering::SeqCst) + buf.len() as u64;
            assert!(total <= 64 * 1024, "read past the cap: {total}");
            buf.fill(0);
            Ok(buf.len())
        }
    }
    struct Failing;
    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("reset"))
        }
    }
    struct FailFetch;
    impl Fetch for FailFetch {
        fn get(&self, _: &str) -> Result<Box<dyn Read + Send>, String> {
            Ok(Box::new(Failing))
        }
    }
    struct EndlessFetch(Arc<AtomicU64>);
    impl Fetch for EndlessFetch {
        fn get(&self, _: &str) -> Result<Box<dyn Read + Send>, String> {
            Ok(Box::new(Endless(self.0.clone())))
        }
    }

    fn root(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("plank-engineplugin-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn sha(data: &[u8]) -> String {
        hex(&Sha256::digest(data))
    }

    fn entry(data: &[u8], version: u32) -> PluginEntry {
        let mut targets = BTreeMap::new();
        targets.insert(
            current_target().to_string(),
            PluginTarget {
                url: "https://h/p".to_string(),
                bytes: data.len() as u64,
                sha256: sha(data),
            },
        );
        PluginEntry {
            name: "flint".to_string(),
            version,
            binary: "flint-plugin".to_string(),
            syntax_id: "flint".to_string(),
            targets,
        }
    }

    fn no_part(root: &Path, e: &PluginEntry) {
        let dir = install_dir_in(root, &e.name);
        let parts: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|f| f.file_name().to_string_lossy().ends_with(".part"))
            .collect();
        assert!(parts.is_empty(), "leftover .part: {parts:?}");
    }

    #[test]
    fn a_good_install_lands_the_binary_and_record() {
        let r = root("good");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 3);
        let p = install_in(&r, &e, &Fake(data.clone())).unwrap();
        assert_eq!(p, binary_path_in(&r, &e));
        assert_eq!(fs::read(&p).unwrap(), data);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o755
            );
        }
        let rec = fs::read_to_string(install_dir_in(&r, &e.name).join("installed.json")).unwrap();
        assert!(
            rec.contains("\"version\":3") && rec.contains(&sha(&data)),
            "{rec}"
        );
        let got = installed_in(&r, &e).unwrap();
        assert_eq!((got.version, got.sha256), (3, sha(&data)));
        no_part(&r, &e);
    }

    #[test]
    fn a_wrong_hash_leaves_no_part_and_no_binary() {
        let r = root("badhash");
        let e = entry(b"expected-bytes", 1);
        let err = install_in(&r, &e, &Fake(b"expectXd-bytes".to_vec())).unwrap_err();
        assert!(matches!(err, InstallError::BadHash { .. }), "{err}");
        assert!(!binary_path_in(&r, &e).exists());
        no_part(&r, &e);
        assert!(installed_in(&r, &e).is_none());
    }

    #[test]
    fn a_short_body_is_a_bad_size() {
        let r = root("short");
        let e = entry(b"0123456789", 1);
        let err = install_in(&r, &e, &Fake(b"0123".to_vec())).unwrap_err();
        assert!(
            matches!(
                err,
                InstallError::BadSize {
                    expected: 10,
                    got: 4
                }
            ),
            "{err}"
        );
        no_part(&r, &e);
    }

    #[test]
    fn an_oversize_body_is_refused_after_at_most_bytes_plus_one() {
        let r = root("big");
        let e = entry(b"0123456789", 1);
        let read = Arc::new(AtomicU64::new(0));
        let err = install_in(&r, &e, &EndlessFetch(read.clone())).unwrap_err();
        assert!(matches!(err, InstallError::TooLarge), "{err}");
        // One buffer read overshoots by at most its own size.
        assert!(
            read.load(Ordering::SeqCst) <= 64 * 1024,
            "{}",
            read.load(Ordering::SeqCst)
        );
        assert!(!binary_path_in(&r, &e).exists());
        no_part(&r, &e);
    }

    #[test]
    fn a_missing_target_is_no_target() {
        let r = root("notarget");
        let mut e = entry(b"x", 1);
        e.targets.clear();
        assert!(matches!(
            install_in(&r, &e, &Fake(vec![])),
            Err(InstallError::NoTarget(_))
        ));
    }

    #[test]
    fn a_second_install_replaces_the_first() {
        let r = root("again");
        let one = b"version-one".to_vec();
        let two = b"version-two!".to_vec();
        install_in(&r, &entry(&one, 1), &Fake(one)).unwrap();
        let e2 = entry(&two, 2);
        let p = install_in(&r, &e2, &Fake(two.clone())).unwrap();
        assert_eq!(fs::read(&p).unwrap(), two);
        assert_eq!(installed_in(&r, &e2).unwrap().version, 2);
        no_part(&r, &e2);
    }

    #[test]
    fn an_edited_binary_is_not_installed() {
        let r = root("edited");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 1);
        let p = install_in(&r, &e, &Fake(data.clone())).unwrap();
        assert!(installed_in(&r, &e).is_some());
        let mut edited = data;
        edited[0] ^= 1;
        fs::write(&p, edited).unwrap();
        assert!(installed_in(&r, &e).is_none());
    }

    #[test]
    fn a_catalog_hash_that_moved_is_not_installed() {
        let r = root("moved");
        let data = b"binary-bytes".to_vec();
        install_in(&r, &entry(&data, 1), &Fake(data)).unwrap();
        assert!(installed_in(&r, &entry(b"other-bytes!", 2)).is_none());
    }

    #[test]
    fn a_missing_record_is_not_installed() {
        let r = root("norecord");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 1);
        install_in(&r, &e, &Fake(data)).unwrap();
        fs::remove_file(install_dir_in(&r, &e.name).join("installed.json")).unwrap();
        assert!(installed_in(&r, &e).is_none());
    }

    #[test]
    fn a_mid_stream_read_error_cleans_the_part() {
        let r = root("readerr");
        let e = entry(b"0123456789", 1);
        let err = install_in(&r, &e, &FailFetch).unwrap_err();
        assert!(matches!(err, InstallError::Fetch(_)), "{err}");
        no_part(&r, &e);
        assert!(!binary_path_in(&r, &e).exists());
    }

    #[test]
    fn a_garbage_record_is_not_installed() {
        let r = root("garbage");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 1);
        install_in(&r, &e, &Fake(data)).unwrap();
        fs::write(
            install_dir_in(&r, &e.name).join("installed.json"),
            "{not json",
        )
        .unwrap();
        assert!(installed_in(&r, &e).is_none());
    }

    #[test]
    fn reserved_binary_names_are_refused() {
        for bad in ["installed.json", "x.part", "C:x", "a/b", "..", "x.tmp"] {
            assert!(!valid_binary_name(bad), "{bad}");
        }
        assert!(valid_binary_name("flint-plugin"));
        let r = root("reserved");
        let mut e = entry(b"x", 1);
        e.binary = "installed.json".to_string();
        assert!(install_in(&r, &e, &Fake(b"x".to_vec())).is_err());
    }

    #[test]
    fn ureq_fetch_refuses_http_urls() {
        assert!(UreqFetch.get("http://127.0.0.1:1/x").is_err());
    }

    #[test]
    fn ureq_fetch_refuses_file_urls() {
        assert!(UreqFetch.get("file:///etc/passwd").is_err());
    }

    fn installed(r: &Path, data: &[u8], version: u32) -> PluginEntry {
        let e = entry(data, version);
        install_in(r, &e, &Fake(data.to_vec())).unwrap();
        e
    }

    #[test]
    fn launch_walks_install_trust_and_update() {
        let r = root("launch");
        let one = b"version-one".to_vec();
        let e1 = entry(&one, 1);
        assert_eq!(resolve_in(&r, &e1), Launch::NeedsInstall);
        install_in(&r, &e1, &Fake(one.clone())).unwrap();
        assert_eq!(
            resolve_in(&r, &e1),
            Launch::NeedsTrust {
                sha256: sha(&one),
                previously_trusted: None
            }
        );
        trust_in(&r, &e1.name, &sha(&one)).unwrap();
        assert_eq!(resolve_in(&r, &e1), Launch::Ready(binary_path_in(&r, &e1)));
        let two = b"version-two!".to_vec();
        let e2 = entry(&two, 2);
        install_in(&r, &e2, &Fake(two.clone())).unwrap();
        assert_eq!(
            resolve_in(&r, &e2),
            Launch::NeedsTrust {
                sha256: sha(&two),
                previously_trusted: Some(sha(&one))
            }
        );
    }

    /// The two catalog entries of the one `ds4-plugin` binary (a test
    /// fixture; the shipped catalog has none until a release exists).
    fn ds4_entry(name: &str, syntax_id: &str, data: &[u8]) -> PluginEntry {
        PluginEntry {
            name: name.to_string(),
            syntax_id: syntax_id.to_string(),
            binary: "ds4-plugin".to_string(),
            ..entry(data, 1)
        }
    }

    #[test]
    fn the_two_ds4_entries_install_and_trust_apart_under_one_binary_name() {
        assert!(valid_binary_name("ds4-plugin"));
        let r = root("ds4-entries");
        let data = b"ds4-plugin-bytes".to_vec();
        let deepseek = ds4_entry("ds4-deepseek", "dsml41", &data);
        let qwen = ds4_entry("ds4-qwen", "qwen", &data);
        // Each entry has a build for this target, so either can be selected.
        for e in [&deepseek, &qwen] {
            assert!(e.targets.contains_key(current_target()), "{}", e.name);
        }
        for e in [&deepseek, &qwen] {
            install_in(&r, e, &Fake(data.clone())).unwrap();
        }
        let leaf = if cfg!(windows) {
            "ds4-plugin.exe"
        } else {
            "ds4-plugin"
        };
        assert_eq!(
            binary_path_in(&r, &deepseek),
            install_dir_in(&r, "ds4-deepseek").join(leaf)
        );
        assert_eq!(
            binary_path_in(&r, &qwen),
            install_dir_in(&r, "ds4-qwen").join(leaf)
        );
        // Trust is by entry name, even for identical bytes.
        trust_in(&r, "ds4-deepseek", &sha(&data)).unwrap();
        assert_eq!(
            resolve_in(&r, &deepseek),
            Launch::Ready(binary_path_in(&r, &deepseek))
        );
        assert_eq!(
            resolve_in(&r, &qwen),
            Launch::NeedsTrust {
                sha256: sha(&data),
                previously_trusted: None
            }
        );
    }

    #[test]
    fn an_edited_binary_needs_install_not_ready() {
        let r = root("trustedit");
        let data = b"binary-bytes".to_vec();
        let e = installed(&r, &data, 1);
        trust_in(&r, &e.name, &sha(&data)).unwrap();
        let mut edited = data;
        edited[0] ^= 1;
        fs::write(binary_path_in(&r, &e), edited).unwrap();
        assert_eq!(resolve_in(&r, &e), Launch::NeedsInstall);
    }

    #[test]
    fn trust_keeps_other_names_and_survives_corruption() {
        let r = root("trustfile");
        trust_in(&r, "a", "aa").unwrap();
        trust_in(&r, "b", "bb").unwrap();
        let t = TrustStore::load_in(&r);
        assert!(t.trusted("a", "aa") && t.trusted("b", "bb"));
        assert!(!t.trusted("a", "bb") && !t.trusted("c", "aa"));
        let dir = r.join("plugins").join("engines");
        let tmps: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|f| f.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(tmps.is_empty(), "{tmps:?}");
        fs::write(dir.join("trust.json"), "{not json").unwrap();
        let t = TrustStore::load_in(&r);
        assert!(!t.trusted("a", "aa"));
        trust_in(&r, "c", "cc").unwrap();
        assert!(TrustStore::load_in(&r).trusted("c", "cc"));
    }

    #[test]
    fn ensure_ready_asks_once_and_records_on_yes() {
        let r = root("ensureyes");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 1);
        let mut asked = Vec::new();
        let p = ensure_ready_in(&r, &e, &Fake(data.clone()), &mut |q| {
            asked.push(q.to_string());
            true
        })
        .unwrap();
        assert_eq!(p, binary_path_in(&r, &e));
        assert_eq!(asked.len(), 1);
        assert!(asked[0].contains(&sha(&data)[..12]), "{}", asked[0]);
        let p = ensure_ready_in(&r, &e, &FailFetch, &mut |_| panic!("asked again")).unwrap();
        assert_eq!(p, binary_path_in(&r, &e));
    }

    #[test]
    fn ensure_ready_refuses_on_no_and_records_nothing() {
        let r = root("ensureno");
        let data = b"binary-bytes".to_vec();
        let e = entry(&data, 1);
        let mut n = 0;
        let err = ensure_ready_in(&r, &e, &Fake(data.clone()), &mut |_| {
            n += 1;
            false
        })
        .unwrap_err();
        assert_eq!(err, "plugin flint not trusted");
        assert_eq!(n, 1);
        assert!(!TrustStore::load_in(&r).trusted(&e.name, &sha(&data)));
    }

    #[test]
    fn ensure_ready_reports_install_failure() {
        let r = root("ensurefail");
        let e = entry(b"0123456789", 1);
        let err = ensure_ready_in(&r, &e, &FailFetch, &mut |_| panic!("asked")).unwrap_err();
        assert!(err.contains("download failed"), "{err}");
    }

    #[test]
    fn the_question_names_plugin_hash_size_and_risk() {
        let e = entry(b"0123456789", 1);
        let q = trust_question(&e, &"ab".repeat(32), None);
        assert!(q.contains("flint") && q.contains("abababababab"), "{q}");
        assert!(!q.contains("abababababab "), "{q}");
        assert!(q.contains("10 bytes") && q.contains("no sandbox"), "{q}");
        assert!(!q.contains("changed"));
        let q = trust_question(&e, &"ab".repeat(32), Some("cd".repeat(32)).as_deref());
        assert!(q.contains("changed"), "{q}");
    }
}
