//! Which catalog engines this machine can run, and the reason when one cannot.
//!
//! Pure: RAM, free disk, the build's engines and file existence are all passed
//! in, so every rule is tested without a machine. The menu (`enginepick`) and
//! the engines' own open-time checks read the same constants, so the menu
//! never offers a model the load would then refuse.

use std::path::{Path, PathBuf};

use crate::engines::{Catalog, Choice, EngineEntry};

/// One binary gigabyte.
pub const GIB: u64 = 1024 * 1024 * 1024;

/// RAM a native-engine family (Gemma, Flint, Inkling) needs beyond its weights when
/// its catalog entry does not say: generous on purpose (4 GiB holds 8K tokens
/// of KV at up to ~500 KB a token). An entry's `kvBytesPerToken` replaces it.
pub const NATIVE_KV_RESERVE_BYTES: u64 = 4 * GIB;

pub use engine_api::{NATIVE_KV_RAM_DIVISOR, NATIVE_MIN_CTX};

/// Free space a download must leave behind, so the disk is not filled to the
/// last byte by a model.
pub const DISK_MARGIN_BYTES: u64 = GIB;

/// Bytes of Qwen4's BF16 n-gram PLE table (`160_003_584 * 128 * 2`), read on
/// demand by `pread` and never kept resident in RAM.
pub const QWEN4_NGRAM_BYTES: u64 = 160_003_584 * 128 * 2;

/// Fixed recurrent state bytes for Qwen4 (~63.1 MiB, rounded to 64 MiB).
pub const QWEN4_RECURRENT_BYTES: u64 = 64 * 1024 * 1024;

/// Fixed recurrent state bytes for `NemoChonk` (the engine's own figure).
#[cfg(feature = "nemochonk")]
pub const NEMOCHONK_RECURRENT_BYTES: u64 = crate::nemochonkengine::RECURRENT_BYTES;
/// What a `NemoChonk` CPU session's recurrent checkpoints may hold in all
/// (the engine's own budget): resident memory on top of the weights and the KV.
#[cfg(feature = "nemochonk")]
pub const NEMOCHONK_CKPT_BYTES: u64 = crate::nemochonkengine::CKPT_BUDGET_BYTES as u64;
/// The same for a Metal session, whose checkpoints are GPU buffers.
#[cfg(feature = "nemochonk")]
pub const NEMOCHONK_METAL_CKPT_BYTES: u64 = crate::nemochonkengine::METAL_CKPT_BUDGET_BYTES as u64;
/// Bytes of KV one token takes on the CPU (f32), where the catalog's
/// `kvBytesPerToken` is Metal's (f16 K/V).
#[cfg(feature = "nemochonk")]
pub const NEMOCHONK_CPU_KV_BYTES_PER_TOKEN: u64 = crate::nemochonkengine::KV_BYTES_PER_TOKEN;
/// The share of RAM a `NemoChonk` Metal launch may count on as the GPU's
/// working set (`recommendedMaxWorkingSetSize` is about 75% of RAM on a
/// 64 GB Mac).
pub const NEMOCHONK_METAL_WORKING_SET_PERCENT: u64 = 75;
/// The same figures for a build without the engine, where the family is
/// refused first (`unsupported_family`) and the rule is never reached.
#[cfg(not(feature = "nemochonk"))]
pub const NEMOCHONK_RECURRENT_BYTES: u64 = 32 << 20;
/// See [`NEMOCHONK_RECURRENT_BYTES`].
#[cfg(not(feature = "nemochonk"))]
pub const NEMOCHONK_CKPT_BYTES: u64 = 3 << 30;
/// See [`NEMOCHONK_RECURRENT_BYTES`].
#[cfg(not(feature = "nemochonk"))]
pub const NEMOCHONK_METAL_CKPT_BYTES: u64 = 2 << 30;
/// See [`NEMOCHONK_RECURRENT_BYTES`].
#[cfg(not(feature = "nemochonk"))]
pub const NEMOCHONK_CPU_KV_BYTES_PER_TOKEN: u64 = 20_480;

/// The engines this binary was built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per engine family this build can run"
)]
pub struct BuildCaps {
    /// The native Gemma engine (`feature = "gemma"`).
    pub gemma: bool,
    /// The native Flint engine (`feature = "flint"`).
    pub flint: bool,
    /// The native Inkling engine (`feature = "inkling"`, macOS only: it has
    /// Metal kernels alone).
    pub inkling: bool,
    /// The native Qwen4 engine (`feature = "qwen4"`).
    pub qwen4: bool,
    /// The native `NemoChonk` engine (`feature = "nemochonk"`: Metal on
    /// macOS, the CPU elsewhere).
    pub nemochonk: bool,
}

impl BuildCaps {
    /// What this binary can run.
    #[must_use]
    pub fn current() -> Self {
        Self {
            gemma: cfg!(feature = "gemma"),
            flint: cfg!(feature = "flint"),
            inkling: cfg!(all(feature = "inkling", target_os = "macos")),
            qwen4: cfg!(feature = "qwen4"),
            nemochonk: cfg!(feature = "nemochonk"),
        }
    }
}

/// The facts about this machine the rules read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Machine {
    /// Installed RAM, when known.
    pub ram: Option<u64>,
    /// Free bytes on the volume downloads land on, when known.
    pub free_disk: Option<u64>,
    /// The engines this build can run.
    pub caps: BuildCaps,
    /// The largest buffer the Metal device makes, when known (Flint and
    /// Inkling builds on a Mac with a device only). A model file larger than this cannot run.
    pub metal_max_buffer: Option<u64>,
    /// The backend flag the launch was given (`--metal`, `--cuda`, `--cpu`),
    /// `None` for none. An engine with no kernels for it is dimmed, so the
    /// menu never downloads a model the open then refuses for the flag.
    pub backend: Option<crate::config::Backend>,
    /// The explicit `-c` the launch was given, `None` for none. Inkling is
    /// dimmed under one its open refuses (below its floor, or more than the
    /// RAM holds), so the menu never downloads a model for a doomed window.
    pub ctx: Option<u64>,
}

/// This machine, with downloads landing under `root`.
#[must_use]
pub fn machine(root: &Path) -> Machine {
    Machine {
        ram: crate::download::total_ram_bytes(),
        free_disk: free_bytes(root),
        caps: BuildCaps::current(),
        metal_max_buffer: metal_max_buffer(),
        backend: None,
        ctx: None,
    }
}

pub use engine_api::inkling_backend_flag;

/// `MTLDevice::maxBufferLength`, probed at most once per process: opening a
/// Metal device is not free, and the menu asks on every evaluation.
#[cfg(any(feature = "flint", feature = "inkling"))]
fn metal_max_buffer() -> Option<u64> {
    static CACHE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CACHE.get_or_init(flint_engine::metal_max_buffer_len)
}

#[cfg(not(any(feature = "flint", feature = "inkling")))]
fn metal_max_buffer() -> Option<u64> {
    None
}

/// Whether and how an engine can be used here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fit {
    /// Every file it declares is on disk.
    Installed,
    /// It fits; `bytes` is the size of the missing files, `None` when unknown.
    Download { bytes: Option<u64> },
    /// The background downloader is fetching it now, `percent` of the way.
    /// Selectable: picking it waits for the download already under way.
    Downloading { percent: u8 },
    /// Its whole set was downloaded in the background and verified, and is
    /// waiting in staging: picking it installs it with no further download,
    /// so the disk rule does not apply.
    Staged,
    /// It cannot run here, for `reason`.
    Disabled { reason: String },
}

/// One menu row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineRow {
    /// The engine name, what `engine.model` will be set to.
    pub name: String,
    /// The catalog's `notes`, or empty.
    pub notes: String,
    /// Its state on this machine.
    pub fit: Fit,
}

impl EngineRow {
    /// Whether the menu may pick it.
    #[must_use]
    pub fn selectable(&self) -> bool {
        !matches!(self.fit, Fit::Disabled { .. })
    }
}

/// The KV a native-engine family (Gemma, Flint, Inkling) needs at the smallest window
/// it opens by default: the entry's `kvBytesPerToken` times
/// [`NATIVE_MIN_CTX`], else [`NATIVE_KV_RESERVE_BYTES`]. A larger machine gets
/// a larger window, so this is the floor that decides whether the engine runs
/// at all.
///
/// Declared per engine because it varies six-fold across the catalog's native
/// engines (about 115 KB a token on Gemma E4B, which shares KV across 18
/// layers; 688 KB on Gemma 12B, which keeps 8 heads on 40 sliding layers;
/// 100 KB on Flint) and cannot be read from a file that has not been
/// downloaded yet. Inkling's figure counts its conv checkpoints too (59,904 of
/// the 453,120 bytes), since both grow with the window; Inkling reads only
/// the per-position share from here ([`inkling_per_position`]) and sizes its
/// own floor (`inklingbudget::MIN_WINDOW`).
fn native_kv_reserve(entry: &EngineEntry) -> u64 {
    serde_json::from_str::<serde_json::Value>(&entry.raw)
        .ok()
        .and_then(|v| v["kvBytesPerToken"].as_u64())
        .map_or(NATIVE_KV_RESERVE_BYTES, |b| {
            b.saturating_mul(NATIVE_MIN_CTX as u64)
        })
}

/// The window an Inkling open is checked at for RAM: the explicit `-c`
/// (`ctx`, 0 or `None` for none), else `inklingbudget::MIN_WINDOW`, since
/// with no `-c` the engine opens the default window, which fits wherever
/// the floor does. The trained context is not known before the download;
/// both shipped files are trained far past any window plank opens.
fn inkling_window(ctx: Option<u64>) -> u64 {
    ctx.filter(|&c| c > 0)
        .unwrap_or(crate::inklingbudget::MIN_WINDOW)
}

/// The RAM an Inkling engine needs at the window it would open
/// ([`inkling_window`]), or `None` when `ram` holds it: the engine's own
/// rule (`inklingbudget::ram_shortfall`, which `inklingengine` refuses an
/// open with), not the 80% rule of the other native families. A position
/// costs the entry's `kvBytesPerToken` (the share of
/// [`NATIVE_KV_RESERVE_BYTES`] when absent).
fn inkling_ram_shortfall(
    entry: &EngineEntry,
    main_bytes: u64,
    ram: u64,
    ctx: Option<u64>,
) -> Option<u64> {
    crate::inklingbudget::ram_shortfall(
        ram,
        main_bytes,
        inkling_per_position(entry),
        inkling_window(ctx),
    )
}

/// The bytes an Inkling position costs by the entry's `kvBytesPerToken`
/// (dividing by [`NATIVE_MIN_CTX`] because [`native_kv_reserve`] multiplies
/// by it, not by Inkling's floor).
fn inkling_per_position(entry: &EngineEntry) -> u64 {
    native_kv_reserve(entry) / NATIVE_MIN_CTX as u64
}

/// Why the managed Inkling engine `sel` names must not be downloaded on this
/// machine, or `None` when it may (or `sel` is not one, or its main file is
/// already on disk).
///
/// The engine refuses an open the RAM cannot hold
/// (`inklingbudget::open_refusal`), but only once the file exists, which
/// for a managed engine means after a 23-28 GB download. This is the same
/// refusal, the same text, read from the catalog's byte count instead of
/// the file, so the launch can refuse before `download::ensure_model`.
/// `ctx` is the explicit `-c` (0 or less for none): one below
/// `inklingbudget::MIN_WINDOW` is refused as too small for the tools
/// system prompt (`inklingbudget::window_refusal`, the engine's own text,
/// whatever the RAM), and otherwise the RAM is checked at that `-c`, or at
/// the floor with none, the window the engine checks it at
/// (`inklingbudget::open_refusal`).
#[must_use]
pub fn inkling_refusal_before_download(
    sel: &crate::engines::Selection,
    ctx: i32,
) -> Option<String> {
    if !sel.managed_main || sel.id.is_none() || sel.main.exists() {
        return None;
    }
    let mut warn = Vec::new();
    inkling_refusal_before_download_in(
        &crate::engines::load(&mut warn),
        sel,
        crate::download::total_ram_bytes(),
        ctx,
    )
}

/// [`inkling_refusal_before_download`] against an explicit catalog and RAM
/// (`None` when unknown, which never refuses), without looking at the disk.
#[must_use]
pub fn inkling_refusal_before_download_in(
    catalog: &Catalog,
    sel: &crate::engines::Selection,
    ram: Option<u64>,
    ctx: i32,
) -> Option<String> {
    if !sel.managed_main {
        return None;
    }
    let entry = catalog.get(sel.id?.as_str())?;
    if raw_str(entry, "family").as_deref() != Some("inkling") {
        return None;
    }
    let main = entry.files.get("main")?;
    // The trained context is not known before the download; both shipped
    // files are trained far past any window plank opens.
    crate::inklingbudget::open_refusal(
        ram.unwrap_or(0),
        main.bytes,
        inkling_per_position(entry),
        inkling_window(u64::try_from(ctx).ok()),
        u64::MAX,
    )
}

/// A top-level string field of the engine's verbatim JSON.
fn raw_str(entry: &EngineEntry, key: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(&entry.raw)
        .ok()
        .and_then(|v| v[key].as_str().map(str::to_owned))
}

/// A top-level unsigned integer field of the engine's verbatim JSON.
fn raw_u64(entry: &EngineEntry, key: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(&entry.raw)
        .ok()
        .and_then(|v| v[key].as_u64())
}

/// One decimal gigabyte: file sizes and disk figures count in powers of 1000.
const GB: u64 = 1_000_000_000;

/// Whole binary gigabytes of a RAM requirement, rounded up.
fn need_gb(bytes: u64) -> u64 {
    bytes.div_ceil(GIB)
}

/// Whole binary gigabytes of the machine's RAM, rounded down, so a machine
/// never reads as large as a requirement it falls short of.
fn have_gb(bytes: u64) -> u64 {
    bytes / GIB
}

/// A download size for display: one decimal in decimal units, or
/// `size unknown`.
#[must_use]
pub fn size_label(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "size unknown".to_owned(), |b| human_bytes(b, 1000))
}

/// `bytes` with one decimal in the largest unit it reaches, counting in
/// powers of `base` (1024 for binary sizes, 1000 for decimal ones): KB below
/// `base`², MB below `base`³, else GB.
#[must_use]
pub fn human_bytes(bytes: u64, base: u64) -> String {
    let (div, unit) = if bytes < base * base {
        (base, "KB")
    } else if bytes < base * base * base {
        (base * base, "MB")
    } else {
        (base * base * base, "GB")
    };
    #[allow(clippy::cast_precision_loss)]
    let v = bytes as f64 / div as f64;
    format!("{v:.1} {unit}")
}

/// Evaluates every engine in `catalog`, in name order.
///
/// `downloading` names the engine the background downloader is fetching and
/// how far along it is, when one is. `staged` says whether an engine's whole
/// set is verified and waiting in staging.
#[must_use]
pub fn evaluate(
    root: &Path,
    catalog: &Catalog,
    m: &Machine,
    exists: &dyn Fn(&Path) -> bool,
    downloading: Option<(&str, u8)>,
    staged: &dyn Fn(&str) -> bool,
) -> Vec<EngineRow> {
    catalog
        .engines
        .iter()
        .filter_map(|(name, entry)| {
            let sel = crate::engines::resolve_in(root, catalog, Choice::Named(name)).ok()?;
            Some(EngineRow {
                name: name.clone(),
                notes: raw_str(entry, "notes").unwrap_or_default(),
                fit: fit_of(
                    entry,
                    &sel,
                    m,
                    exists,
                    downloading.and_then(|(d, pct)| (d == name.as_str()).then_some(pct)),
                    staged(name),
                ),
            })
        })
        .collect()
}

/// Adds the engine-plugin state to the menu rows of the engines whose family
/// a catalog plugin serves (`syntax_id` equal to the engine's `family`), for
/// `PLANK_ENGINE_PLUGINS=1` only: `plugin not installed (<n> MiB)` or
/// `plugin needs trust` after the catalog's own notes, from `launch_of`.
/// When the plugin has no build for `target`, nothing changes unless this
/// build cannot run the engine in-process either, which dims it as
/// `no plugin for this platform`. Engines without a `family` hint are left
/// alone.
pub fn annotate_plugins(
    rows: &mut [EngineRow],
    catalog: &Catalog,
    caps: BuildCaps,
    target: &str,
    launch_of: &dyn Fn(&crate::engines::PluginEntry) -> crate::engineplugin::Launch,
) {
    use crate::engineplugin::Launch;
    for row in rows {
        let Some(engine) = catalog.engines.get(&row.name) else {
            continue;
        };
        let family = raw_str(engine, "family");
        let Some(key) = family.clone() else {
            continue;
        };
        let Some(plugin) = catalog.plugins.values().find(|p| p.syntax_id == key) else {
            continue;
        };
        let Some(build) = plugin.targets.get(target) else {
            if unsupported_family(family.as_deref(), caps).is_some() {
                row.fit = Fit::Disabled {
                    reason: "no plugin for this platform".to_owned(),
                };
            }
            continue;
        };
        let note = match launch_of(plugin) {
            Launch::Ready(_) => continue,
            Launch::NeedsInstall => {
                format!(
                    "plugin not installed ({} MiB)",
                    build.bytes.div_ceil(1 << 20)
                )
            }
            Launch::NeedsTrust { .. } => "plugin needs trust".to_owned(),
        };
        row.notes = if row.notes.is_empty() {
            note
        } else {
            format!("{}; {note}", row.notes)
        };
    }
}

/// The page a Metal no-copy buffer is bound in on Apple silicon. The open-time
/// check (`flintengine`) compares the mapping rounded up to whole pages, so
/// the menu rounds the same way and never offers a file the open refuses.
const METAL_PAGE_BYTES: u64 = 16 * 1024;

/// What the menu says of an unsupported legacy engine family.
pub const NOT_RUST: &str = "not supported by this build";

/// Why this build cannot run an engine of catalog `family`, or `None` when it
/// can. No hint or a removed legacy family (`ds4`, `ds41`, `qwen`, `glm`) is
/// refused. A hint this build does not know is refused: a newer catalog can
/// name a family a released binary has never heard of, and offering it would
/// download the file only for the open to fail.
fn unsupported_family(family: Option<&str>, caps: BuildCaps) -> Option<String> {
    let (supported, feature) = match family {
        None | Some("ds4" | "ds41" | "qwen" | "glm") => return Some(NOT_RUST.to_owned()),
        Some("gemma") => (caps.gemma, "gemma"),
        Some("flint") => (caps.flint, "flint"),
        Some("inkling") => (caps.inkling, "inkling"),
        Some("qwen4") => (caps.qwen4, "qwen4"),
        Some("nemochonk") => (caps.nemochonk, "nemochonk"),
        Some(other) => {
            return Some(format!(
                "needs a newer plank (unknown engine family \"{other}\")"
            ));
        }
    };
    if supported {
        return None;
    }
    // The feature is a default, so every Linux and Windows build lists these
    // entries: say what is missing, not that a feature was left out.
    if family == Some("inkling") && cfg!(feature = "inkling") && !cfg!(target_os = "macos") {
        return Some("needs macOS (Metal)".to_owned());
    }
    Some(format!("built without {feature}"))
}

/// Why the Metal device cannot take an engine of `family`, or `None`: Inkling
/// needs a device at all (on a Mac with none the entry is dimmed; for Flint
/// the same case falls through to the open-time check), and Flint needs the
/// main file, rounded up to whole pages, within `maxBufferLength`.
///
/// Inkling has no buffer rule: its engine binds a file larger than one
/// Metal buffer by copying each tensor into a buffer of its own
/// (`DevModel::new_copied`) instead of refusing, and its RAM rule already
/// counts the whole file as resident, mapped or copied
/// (`inklingbudget::positions_that_fit`), so the RAM check is the only one.
fn metal_refusal(entry: &EngineEntry, family: Option<&str>, m: &Machine) -> Option<String> {
    if family == Some("inkling") && cfg!(target_os = "macos") && m.metal_max_buffer.is_none() {
        return Some("needs a Metal GPU".to_owned());
    }
    if family == Some("flint")
        && let (Some(lim), Some(main)) = (m.metal_max_buffer, entry.files.get("main"))
        && main.bytes.div_ceil(METAL_PAGE_BYTES) * METAL_PAGE_BYTES > lim
    {
        return Some(format!(
            "needs a {} GB GPU buffer (this Mac allows {} GB)",
            need_gb(main.bytes),
            have_gb(lim)
        ));
    }
    None
}

/// Why the launch's flags rule Inkling out, before its RAM is looked at: a
/// backend it has no kernels for, or an explicit `-c` below its floor.
fn inkling_flag_refusal(m: &Machine) -> Option<String> {
    if let Some(flag) = inkling_backend_flag(m.backend) {
        return Some(format!("Metal only (drop {flag})"));
    }
    let c = m.ctx.filter(|&c| c > 0)?;
    crate::inklingbudget::window_refusal(c, u64::MAX).map(|_| {
        format!(
            "-c {c} is below its {}-token floor",
            crate::inklingbudget::MIN_WINDOW
        )
    })
}

/// Why the machine's RAM cannot hold `entry`, or `None` when it fits (or RAM is
/// unknown).
fn ram_refusal(
    entry: &EngineEntry,
    family: Option<&str>,
    native: bool,
    m: &Machine,
) -> Option<String> {
    let ram = m.ram?;
    let need = if family == Some("inkling") {
        entry
            .files
            .get("main")
            .and_then(|f| inkling_ram_shortfall(entry, f.bytes, ram, m.ctx))
    } else if family == Some("qwen4") {
        entry.files.get("main").map(|f| {
            let resident = raw_u64(entry, "residentBytes")
                .unwrap_or_else(|| f.bytes.saturating_sub(QWEN4_NGRAM_BYTES));
            resident
                .saturating_add(native_kv_reserve(entry))
                .saturating_add(QWEN4_RECURRENT_BYTES)
                .saturating_mul(100)
                .div_ceil(crate::download::SSD_STREAMING_RAM_PERCENT)
        })
    } else if family == Some("nemochonk") {
        // Qwen4's rule: the token embedding is read a row at a time, never
        // resident, so the entry's `residentBytes` (file minus `token_embd`)
        // is what the weights hold, plus the minimum window's KV and the
        // recurrent state; the session's checkpoints are resident too. On
        // the CPU that sum (f32 KV, the CPU's checkpoint budget) must sit
        // within 80% of RAM, as Qwen4's. On Metal (macOS, no `--cpu`) the KV
        // is the catalog's f16 figure and the checkpoints Metal's budget,
        // and the sum must sit within the GPU's working set, which the
        // engine checks before it loads: `recommendedMaxWorkingSetSize` is
        // about 75% of RAM on a 64 GB Mac (84% on this 128 GB one), so the
        // rule takes 75%, and a 64 GB Mac, whose working set cannot hold
        // the 49 GiB of weights, is dimmed rather than offered a 53 GB
        // download its open then refuses.
        entry.files.get("main").map(|f| {
            let resident = raw_u64(entry, "residentBytes").unwrap_or(f.bytes);
            let (kv, ckpts, percent) = if nemochonk_on_metal(m) {
                (
                    native_kv_reserve(entry),
                    NEMOCHONK_METAL_CKPT_BYTES,
                    NEMOCHONK_METAL_WORKING_SET_PERCENT,
                )
            } else {
                (
                    NEMOCHONK_CPU_KV_BYTES_PER_TOKEN.saturating_mul(NATIVE_MIN_CTX as u64),
                    NEMOCHONK_CKPT_BYTES,
                    crate::download::SSD_STREAMING_RAM_PERCENT,
                )
            };
            resident
                .saturating_add(kv)
                .saturating_add(NEMOCHONK_RECURRENT_BYTES)
                .saturating_add(ckpts)
                .saturating_mul(100)
                .div_ceil(percent)
        })
    } else if native {
        entry.files.get("main").map(|f| {
            f.bytes.saturating_add(native_kv_reserve(entry))
                / crate::download::SSD_STREAMING_RAM_PERCENT
                * 100
        })
    } else {
        // `DeepSeek` V4.1 on the Rust engine streams its experts through
        // a cache sized by RAM: no floor.
        None
    };
    let need = need.filter(|&n| ram < n)?;
    // An Inkling row checked at an explicit `-c` says so.
    let window = m
        .ctx
        .filter(|&c| c > 0 && family == Some("inkling"))
        .map_or_else(String::new, |c| format!(" for -c {c}"));
    Some(format!(
        "needs {} GB RAM{window} (this machine: {} GB)",
        need_gb(need),
        have_gb(ram)
    ))
}

/// Whether a `NemoChonk` launch on `m` runs on Metal: on macOS unless
/// `--cpu` was given (a Mac without a usable GPU falls back to the CPU at
/// open, which the smaller Metal reserve then undercounts by about 1 GiB).
fn nemochonk_on_metal(m: &Machine) -> bool {
    cfg!(target_os = "macos") && m.backend != Some(crate::config::Backend::Cpu)
}

fn fit_of(
    entry: &EngineEntry,
    sel: &crate::engines::Selection,
    m: &Machine,
    exists: &dyn Fn(&Path) -> bool,
    downloading: Option<u8>,
    staged: bool,
) -> Fit {
    let mut roles: Vec<(&str, Option<&PathBuf>)> = Vec::with_capacity(3 + sel.main_shards.len());
    roles.push(("main", Some(&sel.main)));
    for (r, p) in &sel.main_shards {
        roles.push((r.as_str(), Some(p)));
    }
    roles.push(("mtp", sel.mtp.as_ref()));
    roles.push(("vision", sel.vision.as_ref()));
    let mut missing = 0u64;
    let mut size_known = true;
    // The main file (and any split-GGUF shards) is what makes an engine
    // installed: a missing companion is never fetched by the helper, whose
    // full manifest would re-fetch the main.
    let installed = exists(&sel.main) && sel.main_shards.iter().all(|(_, p)| exists(p));
    for (role, path) in roles {
        if installed {
            break;
        }
        let Some(path) = path else { continue };
        if exists(path) {
            continue;
        }
        if let Some(f) = entry.files.get(role) {
            missing += f.bytes;
        } else if sel.urls.contains_key(role) {
            size_known = false;
        } else {
            return Fit::Disabled {
                reason: format!("file missing at {}", path.display()),
            };
        }
    }
    // An untagged engine whose file is on disk is classified by its own
    // header, so a local V4.1 entry needs no hint.
    let family = raw_str(entry, "family").or_else(|| {
        (installed && sel.main.is_file())
            .then(|| crate::gguf::family_of(&sel.main).as_str().to_owned())
    });
    let native = matches!(family.as_deref(), Some("gemma" | "flint" | "inkling"));
    // NemoChonk has its own rule in `ram_refusal` (Qwen4's, by backend) and
    // no buffer rule: its Metal weights are one buffer per tensor.
    if let Some(reason) = unsupported_family(family.as_deref(), m.caps) {
        return Fit::Disabled { reason };
    }
    if family.as_deref() == Some("inkling")
        && let Some(reason) = inkling_flag_refusal(m)
    {
        return Fit::Disabled { reason };
    }
    if let Some(reason) = ram_refusal(entry, family.as_deref(), native, m) {
        return Fit::Disabled { reason };
    }
    if let Some(reason) = metal_refusal(entry, family.as_deref(), m) {
        return Fit::Disabled { reason };
    }
    if installed {
        return Fit::Installed;
    }
    // Already committed to, with part of its bytes on disk: the disk rule,
    // which counts every missing byte as still to come, no longer applies.
    if let Some(percent) = downloading {
        return Fit::Downloading { percent };
    }
    // Every byte is already on disk, in staging: installing it is a rename.
    if staged {
        return Fit::Staged;
    }
    if let Some(free) = m.free_disk
        && size_known
        && missing + DISK_MARGIN_BYTES > free
    {
        return Fit::Disabled {
            reason: format!(
                "needs {} GB free disk (have {} GB)",
                (missing + DISK_MARGIN_BYTES).div_ceil(GB),
                free / GB
            ),
        };
    }
    Fit::Download {
        bytes: size_known.then_some(missing),
    }
}

/// Free bytes available to this user on the volume holding `path`, or on its
/// nearest existing ancestor (a fresh machine has no `~/.plank` yet).
#[must_use]
pub fn free_bytes(path: &Path) -> Option<u64> {
    let dir = path.ancestors().find(|p| p.exists())?;
    crate::platform::free_bytes(dir)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::engineplugin::Launch;
    use crate::engines::{Layer, parse};
    use std::path::{Path, PathBuf};

    const CATALOG: &str = r#"{
      "version": 3, "default": "qwen4fast",
      "engines": {
        "qwen4fast": {"version": 1, "notes": "Qwen4-35B-A3B (Q4_K)", "family": "qwen4", "kvBytesPerToken": 26240,
          "main": {"name": "m.gguf", "url": "https://h/m", "bytes": 63000000000, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
          "mtp": {"name": "t.gguf", "url": "https://h/t", "bytes": 6000000000, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
        "gemma4-e4b": {"version": 1, "notes": "Gemma 4 E4B", "family": "gemma",
          "main": {"name": "g.gguf", "url": "https://h/g", "bytes": 4977171584, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}
      }}"#;

    fn catalog() -> Catalog {
        let mut w = Vec::new();
        parse(CATALOG, Layer::Published, &mut w).expect("parses")
    }

    fn machine(ram_gib: Option<u64>, free_gib: Option<u64>) -> Machine {
        Machine {
            ram: ram_gib.map(|g| g * GIB),
            free_disk: free_gib.map(|g| g * GIB),
            caps: BuildCaps {
                gemma: true,
                flint: true,
                inkling: true,
                qwen4: true,
                nemochonk: true,
            },
            metal_max_buffer: None,
            backend: None,
            ctx: None,
        }
    }

    const FLINT: &str = r#"{"version": 3, "engines": {"flint": {"version": 1,
      "family": "flint", "kvBytesPerToken": 100352,
      "main": {"name": "flint-nvfp4.gguf", "url": "https://h/f", "bytes": 22863084160,
        "sha256": "97cc8009ff9b132d5cf3c488e6767962bb5a5dc158a90ed661bbbddf876b8bde"}}}}"#;

    fn flint_row(m: &Machine) -> EngineRow {
        let mut w = Vec::new();
        let cat = parse(FLINT, Layer::Published, &mut w).expect("parses");
        let rows = evaluate(Path::new("/r"), &cat, m, &none, None, &no_staged);
        row(&rows, "flint").clone()
    }

    #[test]
    fn flint_is_selectable_when_ram_and_gpu_buffer_allow() {
        let mut m = machine(Some(64), Some(500));
        m.metal_max_buffer = Some(48 << 30);
        assert!(flint_row(&m).selectable());
    }

    #[test]
    fn flint_larger_than_the_gpu_buffer_is_disabled() {
        let mut m = machine(Some(64), Some(500));
        m.metal_max_buffer = Some(16 << 30);
        assert_eq!(
            flint_row(&m).fit,
            Fit::Disabled {
                reason: "needs a 22 GB GPU buffer (this Mac allows 16 GB)".into()
            }
        );
    }

    #[test]
    fn flint_needs_its_file_and_kv_within_eighty_percent_of_ram() {
        let mut m = machine(Some(24), Some(500));
        m.metal_max_buffer = Some(48 << 30);
        let Fit::Disabled { reason } = flint_row(&m).fit else {
            panic!("selectable at 24 GB");
        };
        assert!(
            reason.starts_with("needs ") && reason.contains("RAM"),
            "{reason}"
        );
    }

    #[test]
    fn flint_is_unsupported_without_the_build_cap() {
        let mut m = machine(Some(64), Some(500));
        m.caps.flint = false;
        assert_eq!(
            flint_row(&m).fit,
            Fit::Disabled {
                reason: "built without flint".into()
            }
        );
    }

    /// The open-time check rounds the file up to whole 16 KiB pages; a file
    /// whose raw size fits but whose rounded size does not is refused here
    /// too, not offered and then refused at open.
    #[test]
    fn flint_within_a_page_of_the_gpu_buffer_is_disabled() {
        let mut m = machine(Some(64), Some(500));
        // The FLINT main is 22863084160 bytes, not a multiple of 16 KiB.
        m.metal_max_buffer = Some(22_863_084_160);
        assert!(!flint_row(&m).selectable());
        m.metal_max_buffer = Some(22_863_084_160_u64.div_ceil(16 * 1024) * 16 * 1024);
        assert!(flint_row(&m).selectable());
    }

    const INKLING: &str = r#"{"version": 2, "engines": {
      "inkling2-mini": {"version": 1, "family": "inkling", "kvBytesPerToken": 453120,
        "main": {"name": "u.gguf", "url": "https://h/u", "bytes": 22867451616,
          "sha256": "dfb04bf37bee457f98800989dedf93ec442ede8636dbea9433992f1e527e9a41"}},
      "inkling2-mini-q8": {"version": 1, "family": "inkling", "kvBytesPerToken": 453120,
        "main": {"name": "q.gguf", "url": "https://h/q", "bytes": 27820099264,
          "sha256": "d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da"}}}}"#;

    fn fit_named(name: &str, m: &Machine) -> Fit {
        let mut w = Vec::new();
        let cat = parse(INKLING, Layer::Published, &mut w).expect("parses");
        let rows = evaluate(Path::new("/r"), &cat, m, &none, None, &no_staged);
        row(&rows, name).fit.clone()
    }

    fn inkling_machine(ram_gib: u64) -> Machine {
        let mut m = machine(Some(ram_gib), Some(500));
        m.metal_max_buffer = Some(48 << 30);
        m
    }

    #[test]
    fn inkling_needs_its_weights_the_floor_window_the_dense_upload_and_macos() {
        // The engine's rule (`inklingbudget`): the file, the 1.4e9 dense
        // upload and 13,312 positions of 453,120 bytes within 70% of RAM, and
        // with two snapshots of them within 90%. The floor needs 43.9 GiB on
        // the Unsloth file and 49.0 GiB on mainline, named rounded up.
        for (name, short, enough) in [("inkling2-mini", 43, 44), ("inkling2-mini-q8", 48, 49)] {
            assert!(
                offered(&fit_named(name, &inkling_machine(enough))),
                "{name} at {enough} GiB"
            );
            assert_eq!(
                fit_named(name, &inkling_machine(short)),
                Fit::Disabled {
                    reason: format!("needs {enough} GB RAM (this machine: {short} GB)")
                },
                "{name} at {short} GiB"
            );
        }
        let mut m = inkling_machine(128);
        m.caps.inkling = false;
        let Fit::Disabled { reason } = fit_named("inkling2-mini", &m) else {
            panic!("offered without the cap");
        };
        assert_eq!(reason, no_inkling_reason());
        m.caps.inkling = true;
        // A Mac on which no Metal device was found: dimmed, with the reason.
        m.metal_max_buffer = None;
        if cfg!(target_os = "macos") {
            assert_eq!(
                fit_named("inkling2-mini", &m),
                Fit::Disabled {
                    reason: "needs a Metal GPU".into()
                }
            );
        }
        // A buffer smaller than the file is no refusal: the engine copies
        // the tensors into buffers of their own (`metal_refusal`), and the
        // RAM rule already counts the whole file.
        m.metal_max_buffer = Some(16 << 30);
        assert!(offered(&fit_named("inkling2-mini", &m)));
        assert!(offered(&fit_named("inkling2-mini-q8", &m)));
        // The Flint rule is untouched: no Metal device is no refusal there.
        let mut m = machine(Some(64), Some(500));
        m.metal_max_buffer = None;
        assert!(flint_row(&m).selectable());
    }

    #[test]
    fn inkling_without_the_cap_says_why_per_platform() {
        let caps = BuildCaps {
            gemma: true,
            flint: true,
            inkling: false,
            qwen4: true,
            nemochonk: true,
        };
        let reason = unsupported_family(Some("inkling"), caps).expect("refused");
        assert_eq!(reason, no_inkling_reason());
        let on = BuildCaps {
            inkling: true,
            ..caps
        };
        assert_eq!(unsupported_family(Some("inkling"), on), None);
    }

    /// Whether the menu may pick an engine of this fit.
    fn offered(f: &Fit) -> bool {
        !matches!(f, Fit::Disabled { .. })
    }

    /// What a build without the Inkling cap says, per build: a build with
    /// the feature lacks the cap only off macOS.
    fn no_inkling_reason() -> &'static str {
        if cfg!(feature = "inkling") && !cfg!(target_os = "macos") {
            "needs macOS (Metal)"
        } else {
            "built without inkling"
        }
    }

    /// The menu dims an Inkling row exactly where the engine refuses to open
    /// it, byte for byte at the boundary, on both shipped files.
    #[cfg(feature = "inkling")]
    #[test]
    fn the_menu_dims_inkling_exactly_where_the_engine_refuses() {
        for (name, file) in [
            ("inkling2-mini", 22_867_451_616_u64),
            ("inkling2-mini-q8", 27_820_099_264),
        ] {
            let floor = crate::inklingbudget::MIN_WINDOW;
            let need = crate::inklingbudget::ram_shortfall(0, file, 453_120, floor)
                .expect("0 bytes holds nothing");
            let probes = (16..=64).map(|g| g * GIB).chain([need - 1, need, need + 1]);
            for ram in probes {
                let mut m = inkling_machine(0);
                m.ram = Some(ram);
                let refused = crate::inklingengine::memory_refusal(
                    usize::try_from(ram).unwrap(),
                    file,
                    453_120,
                    usize::try_from(floor).unwrap(),
                )
                .is_some();
                assert_eq!(
                    !offered(&fit_named(name, &m)),
                    refused,
                    "{name} at {ram} bytes"
                );
            }
        }
    }

    /// Under `--cpu` or `--cuda` the menu dims Inkling, naming the flag, so
    /// picking it never downloads a model the open refuses; `--metal` and no
    /// flag leave it offered, and other families are untouched.
    #[test]
    fn inkling_is_dimmed_under_a_backend_it_has_no_kernels_for() {
        use crate::config::Backend;
        for (backend, flag) in [(Backend::Cpu, "--cpu"), (Backend::Cuda, "--cuda")] {
            let mut m = inkling_machine(128);
            m.backend = Some(backend);
            for name in ["inkling2-mini", "inkling2-mini-q8"] {
                assert_eq!(
                    fit_named(name, &m),
                    Fit::Disabled {
                        reason: format!("Metal only (drop {flag})")
                    },
                    "{name} under {flag}"
                );
            }
            let mut f = machine(Some(64), Some(500));
            f.backend = Some(backend);
            assert!(flint_row(&f).selectable(), "flint under {flag}");
        }
        for backend in [None, Some(Backend::Metal)] {
            let mut m = inkling_machine(128);
            m.backend = backend;
            assert!(offered(&fit_named("inkling2-mini", &m)), "{backend:?}");
        }
    }

    /// An explicit `-c` dims Inkling where its open refuses that window:
    /// below the floor whatever the RAM, and past what the RAM holds (on
    /// 48 GiB the Unsloth file holds its 15,360 default, not 32,768); no
    /// `-c`, or one that fits, leaves it offered, and other families ignore
    /// it.
    #[test]
    fn inkling_is_dimmed_under_a_ctx_its_open_refuses() {
        let mut m = inkling_machine(128);
        m.ctx = Some(8_192);
        for name in ["inkling2-mini", "inkling2-mini-q8"] {
            assert_eq!(
                fit_named(name, &m),
                Fit::Disabled {
                    reason: "-c 8192 is below its 13312-token floor".into()
                },
                "{name}"
            );
        }
        let mut f = machine(Some(64), Some(500));
        f.ctx = Some(8_192);
        assert!(
            flint_row(&f).selectable(),
            "flint ignores the Inkling floor"
        );
        let mut m = inkling_machine(48);
        for ctx in [None, Some(13_312), Some(15_360)] {
            m.ctx = ctx;
            assert!(offered(&fit_named("inkling2-mini", &m)), "{ctx:?}");
        }
        m.ctx = Some(32_768);
        let Fit::Disabled { reason } = fit_named("inkling2-mini", &m) else {
            panic!("-c 32768 offered on 48 GiB");
        };
        assert!(
            reason.starts_with("needs ")
                && reason.ends_with("GB RAM for -c 32768 (this machine: 48 GB)"),
            "{reason}"
        );
        // the menu and the pre-download refusal agree on it
        let (cat, sel) = inkling_selection("inkling2-mini");
        for ctx in [13_312_i32, 15_360, 16_384, 32_768] {
            m.ctx = Some(u64::try_from(ctx).unwrap());
            assert_eq!(
                offered(&fit_named("inkling2-mini", &m)),
                inkling_refusal_before_download_in(&cat, &sel, m.ram, ctx).is_none(),
                "-c {ctx}"
            );
        }
    }

    /// The selection `--model inkling2-mini` resolves to on the fixture.
    fn inkling_selection(name: &str) -> (Catalog, crate::engines::Selection) {
        let cat = parse(INKLING, Layer::Published, &mut Vec::new()).expect("parses");
        let sel = crate::engines::resolve_in(Path::new("/r"), &cat, Choice::Spec(name))
            .expect("resolves");
        assert!(sel.managed_main, "{name}");
        (cat, sel)
    }

    /// A small Mac is refused from the catalog's byte count, before any
    /// download, with the engine's own sentence; 64 GiB is not.
    #[test]
    fn inkling_is_refused_before_the_download_from_the_catalog_size() {
        let refused = |name: &str, gib: u64| {
            let (cat, sel) = inkling_selection(name);
            inkling_refusal_before_download_in(&cat, &sel, Some(gib * GIB), 0)
        };
        assert_eq!(
            refused("inkling2-mini", 24),
            crate::inklingbudget::memory_refusal(24 * GIB, 22_867_451_616, 453_120, 13_312)
        );
        for (name, file, need) in [
            ("inkling2-mini", 22_867_451_616_u64, "43.9"),
            ("inkling2-mini-q8", 27_820_099_264, "49.0"),
        ] {
            for gib in [24, 32, 36, 40, 43] {
                let why = refused(name, gib).unwrap_or_else(|| panic!("{name} at {gib} GiB"));
                assert!(
                    why.starts_with(&format!(
                        "Inkling needs {need} GiB of RAM for a 13312-token window"
                    )) && why.ends_with(&format!("this Mac has {gib}.0 GiB")),
                    "{name} at {gib} GiB: {why}"
                );
                // The engine's refusal at open, from the same size, is the
                // same text.
                #[cfg(feature = "inkling")]
                assert_eq!(
                    Some(why),
                    crate::inklingengine::memory_refusal(
                        usize::try_from(gib * GIB).unwrap(),
                        file,
                        453_120,
                        13_312,
                    ),
                    "{name} at {gib} GiB"
                );
                #[cfg(not(feature = "inkling"))]
                let _ = file;
            }
            assert_eq!(refused(name, 64), None, "{name} at 64 GiB");
        }
        assert_eq!(refused("inkling2-mini", 48), None, "Unsloth at 48 GiB");
        assert!(
            refused("inkling2-mini-q8", 48).is_some(),
            "mainline at 48 GiB"
        );
        // The shipped catalog's entries give the same verdicts.
        let shipped = parse(
            crate::engines::COMPILED_IN,
            Layer::Published,
            &mut Vec::new(),
        )
        .expect("parses");
        for name in ["inkling2", "inkling2-fast"] {
            let sel = crate::engines::resolve_in(Path::new("/r"), &shipped, Choice::Spec(name))
                .expect("resolves");
            for gib in [16, 24] {
                assert!(
                    inkling_refusal_before_download_in(&shipped, &sel, Some(gib * GIB), 0)
                        .is_some(),
                    "shipped {name} at {gib} GiB"
                );
            }
            assert_eq!(
                inkling_refusal_before_download_in(&shipped, &sel, Some(64 * GIB), 0),
                None,
                "shipped {name} at 64 GiB"
            );
        }
    }

    /// An explicit `-c` below the floor is refused before the download as
    /// too small, whatever the RAM (unknown included), with the text the
    /// engine refuses it with at open; a larger `-c` is checked for RAM at
    /// that `-c`, as the open checks it; unknown RAM, a bare path and
    /// another family never refuse otherwise.
    #[test]
    fn the_pre_download_refusal_follows_ctx_and_stays_out_of_other_paths() {
        let (cat, sel) = inkling_selection("inkling2-mini");
        let too_small = "a 8192-token window is too small for Inkling: its tools system prompt is \
                         about 6421 tokens and compaction needs room beside it; use -c 13312 or \
                         more, or leave -c out";
        for ram in [Some(24 * GIB), Some(128 * GIB), None] {
            assert_eq!(
                inkling_refusal_before_download_in(&cat, &sel, ram, 8_192).as_deref(),
                Some(too_small),
                "{ram:?}"
            );
            assert!(
                inkling_refusal_before_download_in(&cat, &sel, ram, 13_311).is_some(),
                "{ram:?}"
            );
        }
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &sel, Some(128 * GIB), 13_312),
            None
        );
        let huge = inkling_refusal_before_download_in(&cat, &sel, Some(24 * GIB), 1 << 20)
            .expect("refused");
        assert!(huge.contains("for a 1048576-token window"), "{huge}");
        // 48 GiB holds the Unsloth file's 15,360-token default window, not
        // an explicit 32,768: refused before the download, with the text the
        // engine's open prints for the same `-c`.
        let ram48 = Some(48 * GIB);
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &sel, ram48, 0),
            None
        );
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &sel, ram48, 15_360),
            None
        );
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &sel, ram48, 32_768),
            crate::inklingbudget::memory_refusal(48 * GIB, 22_867_451_616, 453_120, 32_768)
        );
        assert!(inkling_refusal_before_download_in(&cat, &sel, ram48, 32_768).is_some());
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &sel, None, 0),
            None
        );
        let mut by_path = sel.clone();
        by_path.managed_main = false;
        assert_eq!(
            inkling_refusal_before_download_in(&cat, &by_path, Some(24 * GIB), 0),
            None
        );
        let flint = parse(FLINT, Layer::Published, &mut Vec::new()).expect("parses");
        let fsel = crate::engines::resolve_in(Path::new("/r"), &flint, Choice::Spec("flint"))
            .expect("resolves");
        assert_eq!(
            inkling_refusal_before_download_in(&flint, &fsel, Some(GIB), 0),
            None
        );
    }

    /// The shipped catalog's Inkling byte counts give the thresholds the
    /// engine's rule names: dimmed at 43 / 48 GiB, offered at 44 / 49.
    #[test]
    fn the_shipped_inkling_entries_need_44_and_49_gib() {
        let cat = parse(
            crate::engines::COMPILED_IN,
            Layer::Published,
            &mut Vec::new(),
        )
        .expect("parses");
        let fit = |name: &str, gib: u64| {
            let rows = evaluate(
                Path::new("/r"),
                &cat,
                &inkling_machine(gib),
                &none,
                None,
                &no_staged,
            );
            row(&rows, name).fit.clone()
        };
        for (name, short, enough) in [("inkling2-fast", 26, 27), ("inkling2", 39, 40)] {
            assert!(offered(&fit(name, enough)), "{name} at {enough} GiB");
            assert_eq!(
                fit(name, short),
                Fit::Disabled {
                    reason: format!("needs {enough} GB RAM (this machine: {short} GB)")
                },
                "{name} at {short} GiB"
            );
        }
    }

    fn family_row(family: &str, caps: BuildCaps) -> EngineRow {
        let json = format!(
            r#"{{"version": 9, "engines": {{"future": {{"version": 1, "family": "{family}",
              "main": {{"name": "f.gguf", "url": "https://h/f", "bytes": 1000,
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}}}}}}"#
        );
        let mut w = Vec::new();
        let cat = parse(&json, Layer::Published, &mut w).expect("parses");
        let mut m = machine(Some(512), Some(500));
        m.caps = caps;
        let rows = evaluate(Path::new("/r"), &cat, &m, &none, None, &no_staged);
        row(&rows, "future").clone()
    }

    /// A family hint this build does not know is refused, never routed to the
    /// C engine, even on a machine that has it and the RAM for it.
    #[test]
    fn an_unknown_family_needs_a_newer_plank() {
        let all = BuildCaps {
            gemma: true,
            flint: true,
            inkling: true,
            qwen4: true,
            nemochonk: true,
        };
        assert_eq!(
            family_row("nova", all).fit,
            Fit::Disabled {
                reason: "needs a newer plank (unknown engine family \"nova\")".into()
            }
        );
    }

    #[test]
    fn a_compiled_out_native_family_names_its_feature() {
        let no_gemma = BuildCaps {
            gemma: false,
            flint: true,
            inkling: true,
            qwen4: true,
            nemochonk: true,
        };
        assert_eq!(
            family_row("gemma", no_gemma).fit,
            Fit::Disabled {
                reason: "built without gemma".into()
            }
        );
        let none_built = BuildCaps {
            gemma: false,
            flint: false,
            inkling: false,
            qwen4: false,
            nemochonk: false,
        };
        assert_eq!(
            family_row("flint", none_built).fit,
            Fit::Disabled {
                reason: "built without flint".into()
            }
        );
    }

    fn row<'a>(rows: &'a [EngineRow], name: &str) -> &'a EngineRow {
        rows.iter().find(|r| r.name == name).expect("row")
    }

    fn none(_: &Path) -> bool {
        false
    }

    fn no_staged(_: &str) -> bool {
        false
    }

    #[test]
    fn a_large_machine_offers_every_engine_as_a_download() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Download {
                bytes: Some(69_000_000_000)
            }
        );
        assert_eq!(
            row(&rows, "gemma4-e4b").fit,
            Fit::Download {
                bytes: Some(4_977_171_584)
            }
        );
        assert_eq!(row(&rows, "gemma4-e4b").notes, "Gemma 4 E4B");
    }

    /// Qwen4 `Q4_K` fits comfortably on a 64 GiB machine because the 38.15 GiB
    /// n-gram PLE table stays on disk.
    #[test]
    fn qwen4fast_fits_in_64_gib_ram() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(64), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert!(row(&rows, "qwen4fast").selectable());
        assert!(row(&rows, "gemma4-e4b").selectable());
    }

    /// Unsupported legacy families (no family hint, `ds4`, `ds41`, `qwen`,
    /// `glm`) are dimmed with the reason, never offered.
    #[test]
    fn legacy_families_are_not_supported_by_this_build() {
        for family in [
            "",
            r#""family": "ds4","#,
            r#""family": "ds41","#,
            r#""family": "qwen","#,
            r#""family": "glm","#,
        ] {
            let rows = family_row_json(family);
            assert_eq!(
                rows.fit,
                Fit::Disabled {
                    reason: NOT_RUST.into()
                },
                "{family}"
            );
        }
    }

    fn family_row_json(family: &str) -> EngineRow {
        let json = format!(
            r#"{{"version": 9, "engines": {{"old": {{"version": 1, {family}
              "main": {{"name": "o.gguf", "url": "https://h/o", "bytes": 1,
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}}}}}}"#
        );
        let cat = parse(&json, Layer::Published, &mut Vec::new()).expect("parses");
        let rows = evaluate(
            Path::new("/r"),
            &cat,
            &machine(Some(512), Some(500)),
            &none,
            None,
            &no_staged,
        );
        row(&rows, "old").clone()
    }

    #[test]
    fn gemma_needs_its_file_and_kv_within_eighty_percent_of_ram() {
        // 4.98 GB + 4 GiB = ~8.6 GiB, needing ~10.8 GiB of RAM at 80%.
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(8), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "gemma4-e4b").fit,
            Fit::Disabled {
                reason: "needs 11 GB RAM (this machine: 8 GB)".into()
            }
        );
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(16), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert!(row(&rows, "gemma4-e4b").selectable());
    }

    /// Gemma 4 12B keeps ~688 KB of f32 KV per token (40 sliding layers of 8
    /// heads at 512 values, 8 global layers of 1 head at 1024). The engine
    /// sizes its window from the RAM down to an 8K floor, so the machine has
    /// to hold the weights plus 8K of KV (~5.6 GB): ~15 GB at 80%.
    #[test]
    fn a_catalog_kv_cost_sizes_the_gemma_reserve() {
        let mut w = Vec::new();
        let cat = parse(
            &format!(
                r#"{{"version": 2, "engines": {{"gemma4-12b": {{"version": 1, "family": "gemma",
                  "kvBytesPerToken": 688128,
                  "main": {{"name": "g.gguf", "url": "https://h/g", "bytes": 6975879296, "sha256": "{}"}}}}}}}}"#,
                "a".repeat(64)
            ),
            Layer::Published,
            &mut w,
        )
        .expect("parses");
        let at = |ram| {
            evaluate(
                Path::new("/r"),
                &cat,
                &machine(Some(ram), Some(500)),
                &none,
                None,
                &no_staged,
            )
        };
        assert_eq!(
            row(&at(8), "gemma4-12b").fit,
            Fit::Disabled {
                reason: "needs 15 GB RAM (this machine: 8 GB)".into()
            }
        );
        assert!(row(&at(16), "gemma4-12b").selectable());
    }

    #[test]
    fn a_download_that_does_not_fit_the_disk_is_disabled() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(50)),
            &none,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Disabled {
                reason: "needs 71 GB free disk (have 53 GB)".into()
            }
        );
        assert!(row(&rows, "gemma4-e4b").selectable());
    }

    #[test]
    fn an_installed_engine_ignores_the_disk_rule() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(1)),
            &|_| true,
            None,
            &no_staged,
        );
        assert_eq!(row(&rows, "qwen4fast").fit, Fit::Installed);
    }

    #[test]
    fn an_engine_whose_main_exists_is_installed_even_without_a_companion() {
        // A missing companion does not make the engine a download; reading
        // it as one would make the helper re-fetch the whole main into
        // staging.
        let main = PathBuf::from("/r/qwen4fast.gguf");
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(500)),
            &|p| p == main,
            None,
            &no_staged,
        );
        assert_eq!(row(&rows, "qwen4fast").fit, Fit::Installed);
    }

    #[test]
    fn only_missing_roles_count_towards_the_download() {
        let mtp = PathBuf::from("/r/qwen4fast.mtp.gguf");
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(500)),
            &|p| p == mtp,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Download {
                bytes: Some(63_000_000_000)
            }
        );
    }

    #[test]
    fn the_machine_ram_rounds_down_while_the_need_rounds_up() {
        // 10.5 GiB against gemma4-e4b's ~10.8 GiB need.
        let mut m = machine(None, Some(500));
        m.ram = Some(10 * GIB + GIB / 2);
        let rows = evaluate(Path::new("/r"), &catalog(), &m, &none, None, &no_staged);
        assert_eq!(
            row(&rows, "gemma4-e4b").fit,
            Fit::Disabled {
                reason: "needs 11 GB RAM (this machine: 10 GB)".into()
            }
        );
    }

    #[test]
    fn unknown_ram_and_disk_never_disable() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(None, None),
            &none,
            None,
            &no_staged,
        );
        assert!(rows.iter().all(EngineRow::selectable));
    }

    #[test]
    fn an_engine_this_build_cannot_run_is_disabled_first() {
        let mut m = machine(Some(16), Some(500));
        m.caps = BuildCaps {
            gemma: true,
            flint: true,
            inkling: true,
            qwen4: false,
            nemochonk: false,
        };
        let rows = evaluate(Path::new("/r"), &catalog(), &m, &none, None, &no_staged);
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Disabled {
                reason: "built without qwen4".into()
            }
        );
    }

    #[test]
    fn a_local_engine_without_its_file_is_a_download_only_with_a_url() {
        let mut w = Vec::new();
        let local = parse(
            r#"{"engines": {
                 "mine": {"main": {"path": "/x/mine.gguf"}},
                 "fetchable": {"family": "gemma",
                   "main": {"path": "/x/f.gguf", "url": "https://h/f.gguf"}}}}"#,
            Layer::Local,
            &mut w,
        )
        .expect("parses");
        let cat = crate::engines::layer(catalog(), local);
        let rows = evaluate(
            Path::new("/r"),
            &cat,
            &machine(Some(128), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "mine").fit,
            Fit::Disabled {
                reason: "file missing at /x/mine.gguf".into()
            }
        );
        assert_eq!(row(&rows, "fetchable").fit, Fit::Download { bytes: None });
    }

    #[test]
    fn the_engine_being_downloaded_reads_downloading_and_stays_selectable() {
        // 50 GB free would fail the disk rule, but the download already holds
        // part of its bytes on disk, so the rule no longer applies to it.
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(50)),
            &none,
            Some(("qwen4fast", 43)),
            &no_staged,
        );
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Downloading { percent: 43 }
        );
        assert!(row(&rows, "qwen4fast").selectable());
        // Every other engine is evaluated as before.
        assert_eq!(
            row(&rows, "gemma4-e4b").fit,
            Fit::Download {
                bytes: Some(4_977_171_584)
            }
        );
    }

    #[test]
    fn a_download_does_not_override_the_build_or_ram_rules() {
        let mut m = machine(Some(128), Some(500));
        m.caps.qwen4 = false;
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &m,
            &none,
            Some(("qwen4fast", 43)),
            &no_staged,
        );
        assert_eq!(
            row(&rows, "qwen4fast").fit,
            Fit::Disabled {
                reason: "built without qwen4".into()
            }
        );
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(8), Some(500)),
            &none,
            Some(("gemma4-e4b", 43)),
            &no_staged,
        );
        assert!(!row(&rows, "gemma4-e4b").selectable());
    }

    #[test]
    fn a_staged_engine_reads_ready_to_install_and_skips_the_disk_rule() {
        // 50 GB free fails the disk rule for qwen4fast, but its whole set is
        // already staged on disk: installing it needs no more space.
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(50)),
            &none,
            None,
            &|n| n == "qwen4fast",
        );
        assert_eq!(row(&rows, "qwen4fast").fit, Fit::Staged);
        assert!(row(&rows, "qwen4fast").selectable());
        assert_eq!(
            row(&rows, "gemma4-e4b").fit,
            Fit::Download {
                bytes: Some(4_977_171_584)
            }
        );
    }

    #[test]
    fn a_staged_engine_still_obeys_the_ram_rule() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(4), Some(500)),
            &none,
            None,
            &|n| n == "gemma4-e4b",
        );
        assert!(!row(&rows, "gemma4-e4b").selectable());
    }

    #[test]
    fn size_labels_read_in_decimal_gigabytes() {
        assert_eq!(size_label(Some(4_977_171_584)), "5.0 GB");
        assert_eq!(size_label(Some(93_600_000_000)), "93.6 GB");
        assert_eq!(size_label(None), "size unknown");
    }

    #[test]
    fn sizes_below_a_gigabyte_read_in_megabytes_or_kilobytes() {
        assert_eq!(size_label(Some(512_000_000)), "512.0 MB");
        assert_eq!(size_label(Some(1_000_000_000)), "1.0 GB");
        assert_eq!(size_label(Some(28_467)), "28.5 KB");
        assert_eq!(size_label(Some(1_000_000)), "1.0 MB");
        assert_eq!(size_label(Some(0)), "0.0 KB");
    }

    #[test]
    fn free_bytes_walks_up_to_an_existing_directory() {
        let missing = std::env::temp_dir().join("plank-enginefit-no-such-dir/a/b");
        assert!(free_bytes(&missing).is_some_and(|b| b > 0));
    }

    const QWEN4: &str = r#"{"version": 3, "engines": {
      "qwen4fast": {"version": 1, "family": "qwen4", "kvBytesPerToken": 26240,
        "main": {"name": "Qwen4-35B-A3B-qwen4exp-Q4K.gguf", "url": "https://h/q4",
          "bytes": 63017779200,
          "sha256": "08c681c782ed49766a8963d2d910ce25e9302cc6461e15d44aeb0852f232c81b"}},
      "qwen4": {"version": 1, "family": "qwen4", "kvBytesPerToken": 26240,
        "main": {"name": "Qwen4-35B-A3B-qwen4exp-Q8_0.gguf", "url": "https://h/q8",
          "bytes": 79526559744,
          "sha256": "75e3cd8f3fca448378ab464ba89344fc7be3a983318f9c26b16fc39fdf6a7a7e"}}}}"#;

    fn qwen4_row(name: &str, m: &Machine) -> EngineRow {
        let mut w = Vec::new();
        let cat = parse(QWEN4, Layer::Published, &mut w).expect("parses");
        let rows = evaluate(Path::new("/r"), &cat, m, &none, None, &no_staged);
        row(&rows, name).clone()
    }

    #[test]
    fn qwen4_uses_resident_weights_minus_ngram_table() {
        let mut m32 = machine(Some(32), Some(500));
        m32.metal_max_buffer = Some(16 << 30);
        assert!(qwen4_row("qwen4fast", &m32).selectable());
        let Fit::Disabled { reason } = qwen4_row("qwen4", &m32).fit else {
            panic!("qwen4 Q8 selectable at 32 GiB");
        };
        assert!(
            reason.starts_with("needs ") && reason.contains("RAM"),
            "{reason}"
        );

        let mut m24 = machine(Some(24), Some(500));
        m24.metal_max_buffer = Some(16 << 30);
        let Fit::Disabled { reason } = qwen4_row("qwen4fast", &m24).fit else {
            panic!("qwen4fast selectable at 24 GiB");
        };
        assert!(
            reason.starts_with("needs ") && reason.contains("RAM"),
            "{reason}"
        );

        let mut m48 = machine(Some(48), Some(500));
        m48.metal_max_buffer = Some(16 << 30);
        assert!(qwen4_row("qwen4", &m48).selectable());
    }

    #[test]
    fn qwen4_is_unsupported_without_the_build_cap() {
        let mut m = machine(Some(64), Some(500));
        m.caps.qwen4 = false;
        assert_eq!(
            qwen4_row("qwen4fast", &m).fit,
            Fit::Disabled {
                reason: "built without qwen4".into()
            }
        );
    }

    /// A catalog of the FLINT engine plus a `flint` plugin built for `target`
    /// (`bytes` long).
    fn flint_with_plugin(target: &str, bytes: u64) -> Catalog {
        let sha = "a".repeat(64);
        let text = format!(
            r#"{{"version": 3, "engines": {{"flint": {{"version": 1,
              "family": "flint", "kvBytesPerToken": 100352,
              "main": {{"name": "flint-nvfp4.gguf", "url": "https://h/f", "bytes": 22863084160,
                "sha256": "97cc8009ff9b132d5cf3c488e6767962bb5a5dc158a90ed661bbbddf876b8bde"}}}}}},
              "plugins": {{"flint": {{"version": 1, "binary": "flint-plugin",
                "syntax_id": "flint", "targets": {{"{target}": {{"url": "https://h/p",
                "bytes": {bytes}, "sha256": "{sha}"}}}}}}}}}}"#
        );
        parse(&text, Layer::Published, &mut Vec::new()).expect("parses")
    }

    fn plugin_rows(cat: &Catalog, m: &Machine, launch: &Launch) -> Vec<EngineRow> {
        let mut rows = evaluate(Path::new("/r"), cat, m, &none, None, &no_staged);
        annotate_plugins(
            &mut rows,
            cat,
            m.caps,
            crate::engineplugin::current_target(),
            &|_| launch.clone(),
        );
        rows
    }

    /// Pins today's menu rows: a `plugins` section changes nothing unless
    /// `annotate_plugins` is called (it is only under `PLANK_ENGINE_PLUGINS=1`).
    #[test]
    fn the_menu_rows_ignore_a_plugins_section() {
        let m = machine(Some(64), Some(500));
        let with = flint_with_plugin(crate::engineplugin::current_target(), 5 << 20);
        let without = parse(FLINT, Layer::Published, &mut Vec::new()).expect("parses");
        let a = evaluate(Path::new("/r"), &with, &m, &none, None, &no_staged);
        let b = evaluate(Path::new("/r"), &without, &m, &none, None, &no_staged);
        assert_eq!(a, b);
        assert_eq!(
            b,
            vec![EngineRow {
                name: "flint".into(),
                notes: String::new(),
                fit: Fit::Download {
                    bytes: Some(22_863_084_160)
                },
            }]
        );
    }

    #[test]
    fn legacy_qwen_without_qwen4_hint_stays_not_rust() {
        assert_eq!(
            family_row_json(r#""family": "qwen","#).fit,
            Fit::Disabled {
                reason: NOT_RUST.into()
            }
        );
    }

    #[cfg(feature = "qwen4")]
    #[test]
    fn the_menu_dims_qwen4_where_the_engine_refuses() {
        for (name, file_bytes) in [
            ("qwen4fast", 63_017_779_200_u64),
            ("qwen4", 79_526_559_744_u64),
        ] {
            let resident = file_bytes - QWEN4_NGRAM_BYTES;
            let min_kv = 26_240_u64 * NATIVE_MIN_CTX as u64;
            let need = resident
                .saturating_add(min_kv)
                .saturating_add(QWEN4_RECURRENT_BYTES)
                .saturating_mul(100)
                .div_ceil(crate::download::SSD_STREAMING_RAM_PERCENT);
            let probes = (16..=64).map(|g| g * GIB).chain([need - 1, need, need + 1]);
            for ram in probes {
                let mut m = machine(None, Some(500));
                m.ram = Some(ram);
                let refused =
                    crate::qwen4engine::ram_refusal(usize::try_from(ram).unwrap(), resident)
                        .is_some();
                assert_eq!(
                    !qwen4_row(name, &m).selectable(),
                    refused,
                    "{name} at {ram} bytes"
                );
            }
        }
    }

    fn nemochonk_row(m: &Machine) -> EngineRow {
        let cat = parse(
            crate::engines::COMPILED_IN,
            Layer::Published,
            &mut Vec::new(),
        )
        .expect("parses");
        let rows = evaluate(Path::new("/r"), &cat, m, &none, None, &no_staged);
        row(&rows, "nemochonk-nano").clone()
    }

    /// The bytes a `NemoChonk` row needs on `m`'s backend, as the engine counts
    /// them: 52.53 GB resident weights + 8K tokens of KV + the recurrent
    /// state + the checkpoint budget, over the backend's share of RAM.
    #[cfg(feature = "nemochonk")]
    fn nemochonk_need(metal: bool) -> u64 {
        let (kv, ckpts, percent) = if metal {
            (
                12_288,
                NEMOCHONK_METAL_CKPT_BYTES,
                NEMOCHONK_METAL_WORKING_SET_PERCENT,
            )
        } else {
            (
                20_480,
                NEMOCHONK_CKPT_BYTES,
                crate::download::SSD_STREAMING_RAM_PERCENT,
            )
        };
        (52_527_002_016_u64 + kv * NATIVE_MIN_CTX as u64 + NEMOCHONK_RECURRENT_BYTES + ckpts) * 100
            / percent
    }

    /// On a Mac it runs on Metal: weights, f16 KV, state and 2 GiB of
    /// checkpoints within 75% of RAM (the GPU's working set), about 69 GB.
    /// Elsewhere, and under `--cpu`, the CPU rule: f32 KV and the 3 GiB
    /// checkpoint budget within 80%, about 66 GB.
    #[cfg(feature = "nemochonk")]
    #[test]
    fn nemochonk_needs_about_69_gb_on_metal_and_66_on_the_cpu() {
        let metal = cfg!(target_os = "macos");
        for (backend, on_metal, gb) in [
            (None, metal, if metal { 69 } else { 66 }),
            (Some(crate::config::Backend::Cpu), false, 66),
        ] {
            let mut m = machine(None, Some(500));
            m.backend = backend;
            m.ram = Some(64 * GIB);
            let Fit::Disabled { reason } = nemochonk_row(&m).fit else {
                panic!("selectable at 64 GiB ({backend:?})");
            };
            assert_eq!(reason, format!("needs {gb} GB RAM (this machine: 64 GB)"));
            m.ram = Some(128 * GIB);
            assert!(nemochonk_row(&m).selectable());
            // the exact boundary: no buffer rule, so only RAM decides
            let need = nemochonk_need(on_metal);
            m.ram = Some(need + 1);
            assert!(nemochonk_row(&m).selectable(), "{backend:?}");
            m.ram = Some(need - 1_000);
            assert!(!nemochonk_row(&m).selectable(), "{backend:?}");
        }
    }

    /// Its Metal weights are one buffer per tensor: a small buffer limit (or
    /// none known) does not dim it.
    #[cfg(feature = "nemochonk")]
    #[test]
    fn nemochonk_is_not_dimmed_for_a_small_metal_buffer() {
        let mut m = machine(Some(128), Some(500));
        m.metal_max_buffer = Some(1 << 30);
        assert!(nemochonk_row(&m).selectable());
        m.metal_max_buffer = None;
        assert!(nemochonk_row(&m).selectable());
    }

    #[test]
    fn an_unbuilt_nemochonk_reads_needs_a_newer_plank() {
        let mut m = machine(Some(128), Some(500));
        m.caps.nemochonk = false;
        assert_eq!(
            nemochonk_row(&m).fit,
            Fit::Disabled {
                reason: "built without nemochonk".into()
            }
        );
        assert_eq!(
            family_row_json(r#""family": "nemochonk2","#).fit,
            Fit::Disabled {
                reason: "needs a newer plank (unknown engine family \"nemochonk2\")".into()
            }
        );
    }

    #[test]
    fn an_uninstalled_plugin_notes_its_size_in_mib() {
        let m = machine(Some(64), Some(500));
        let cat = flint_with_plugin(crate::engineplugin::current_target(), 5 << 20);
        let rows = plugin_rows(&cat, &m, &Launch::NeedsInstall);
        assert_eq!(rows[0].notes, "plugin not installed (5 MiB)");
        // A partial MiB rounds up.
        let cat = flint_with_plugin(crate::engineplugin::current_target(), (5 << 20) + 1);
        let rows = plugin_rows(&cat, &m, &Launch::NeedsInstall);
        assert_eq!(rows[0].notes, "plugin not installed (6 MiB)");
    }

    #[test]
    fn an_untrusted_plugin_notes_it_needs_trust_and_a_ready_one_is_silent() {
        let m = machine(Some(64), Some(500));
        let cat = flint_with_plugin(crate::engineplugin::current_target(), 5 << 20);
        let trust = Launch::NeedsTrust {
            sha256: "b".repeat(64),
            previously_trusted: None,
        };
        assert_eq!(plugin_rows(&cat, &m, &trust)[0].notes, "plugin needs trust");
        let ready = Launch::Ready(PathBuf::from("/p"));
        assert_eq!(plugin_rows(&cat, &m, &ready)[0].notes, "");
    }

    #[test]
    fn a_note_follows_the_catalog_notes() {
        let mut rows = vec![EngineRow {
            name: "flint".into(),
            notes: "Flint".into(),
            fit: Fit::Installed,
        }];
        let cat = flint_with_plugin(crate::engineplugin::current_target(), 1 << 20);
        let m = machine(Some(64), Some(500));
        annotate_plugins(
            &mut rows,
            &cat,
            m.caps,
            crate::engineplugin::current_target(),
            &|_| Launch::NeedsInstall,
        );
        assert_eq!(rows[0].notes, "Flint; plugin not installed (1 MiB)");
    }

    #[test]
    fn no_plugin_target_leaves_a_runnable_engine_alone_and_dims_an_unrunnable_one() {
        let m = machine(Some(64), Some(500));
        let cat = flint_with_plugin("riscv64-unknown-none", 5 << 20);
        let rows = plugin_rows(&cat, &m, &Launch::NeedsInstall);
        assert_eq!(rows[0].notes, "");
        assert!(rows[0].selectable());
        let mut no_flint = m;
        no_flint.caps.flint = false;
        let rows = plugin_rows(&cat, &no_flint, &Launch::NeedsInstall);
        assert_eq!(
            rows[0].fit,
            Fit::Disabled {
                reason: "no plugin for this platform".into()
            }
        );
        // Another engine family is untouched.
        let ds4 = parse(CATALOG, Layer::Published, &mut Vec::new()).expect("parses");
        let mut rows = evaluate(Path::new("/r"), &ds4, &m, &none, None, &no_staged);
        let before = rows.clone();
        annotate_plugins(&mut rows, &cat, m.caps, "riscv64-unknown-none", &|_| {
            Launch::NeedsInstall
        });
        assert_eq!(rows, before);
    }
}
