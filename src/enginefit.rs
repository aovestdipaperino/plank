//! Which catalog engines this machine can run, and the reason when one cannot.
//!
//! Pure: RAM, free disk, the build's engines and file existence are all passed
//! in, so every rule is tested without a machine. The menu (`enginepick`) and
//! the launch gate (`require_min_ram` in `main.rs`, through
//! [`ds4_memory_verdict`]) read the same constants, so
//! the menu never offers a model the load would then refuse.

use std::path::{Path, PathBuf};

use crate::engines::{Catalog, Choice, EngineEntry};

/// One binary gigabyte.
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Minimum physical RAM for an engine served by the C engine (`ds4`, `ds41`,
/// `qwen`). Above it SSD streaming covers any model size, so this floor is the
/// whole of "runs at all" for those families.
pub const MIN_RAM_BYTES: u64 = 96 * GIB;

/// RAM a native-engine family (Gemma, Flint, Inkling) needs beyond its weights when
/// its catalog entry does not say: generous on purpose (4 GiB holds 8K tokens
/// of KV at up to ~500 KB a token). An entry's `kvBytesPerToken` replaces it.
pub const NATIVE_KV_RESERVE_BYTES: u64 = 4 * GIB;

pub use engine_api::{NATIVE_KV_RAM_DIVISOR, NATIVE_MIN_CTX};

/// Free space a download must leave behind, so the disk is not filled to the
/// last byte by a model.
pub const DISK_MARGIN_BYTES: u64 = GIB;

/// The engines this binary was built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // one flag per engine this build can run
pub struct BuildCaps {
    /// The C engine (`cfg(ds4_engine)`): `DeepSeek` and Qwen.
    pub ds4: bool,
    /// The native Gemma engine (`feature = "gemma"`).
    pub gemma: bool,
    /// The native Flint engine (`feature = "flint"`).
    pub flint: bool,
    /// The native Inkling engine (`feature = "inkling"`, macOS only: it has
    /// Metal kernels alone).
    pub inkling: bool,
}

impl BuildCaps {
    /// What this binary can run.
    #[must_use]
    pub fn current() -> Self {
        Self {
            ds4: cfg!(ds4_engine),
            gemma: cfg!(feature = "gemma"),
            flint: cfg!(feature = "flint"),
            inkling: cfg!(all(feature = "inkling", target_os = "macos")),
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
    /// The total VRAM of the GPUs a CUDA or `ROCm` ds4 core can place layers on
    /// ([`gpu_memory_total`]), when there are any.
    pub gpu_memory: Option<u64>,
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
        gpu_memory: gpu_memory_total(),
        backend: None,
        ctx: None,
    }
}

pub use engine_api::inkling_backend_flag;

/// What the ds4 launch does about memory ([`ds4_memory_verdict`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ds4Memory {
    /// Open as asked: RAM meets [`MIN_RAM_BYTES`], RAM is unknown, or
    /// `--gpu-vram`/`--gpu-devices` asked for a placement the C will judge.
    Open,
    /// RAM is short but the GPUs together hold the floor: place the layers
    /// on them, as `--gpu-vram auto` does.
    PlaceOnGpus,
    /// Neither RAM nor VRAM is enough, for this reason.
    Refuse(String),
}

/// Whether a ds4 model can open here. `gpu_memory` counts only on a core
/// that can place layers on GPUs; on unified memory (DGX Spark, Strix Halo)
/// the RAM figure already holds what the GPU can use.
#[must_use]
pub fn ds4_memory_verdict(
    ram: Option<u64>,
    gpu_memory: Option<u64>,
    placement_requested: bool,
) -> Ds4Memory {
    if placement_requested || ram.is_none_or(|r| r >= MIN_RAM_BYTES) {
        return Ds4Memory::Open;
    }
    if gpu_memory.is_some_and(|g| g >= MIN_RAM_BYTES) {
        return Ds4Memory::PlaceOnGpus;
    }
    let have = ram.map_or(0, have_gb);
    let gpus = gpu_memory.map_or_else(String::new, |g| {
        format!(" and {} GB of GPU memory", have_gb(g))
    });
    Ds4Memory::Refuse(format!(
        "plank needs at least 96 GB of RAM (or of GPU memory) to run DeepSeek V4 Flash; \
         this machine has {have} GB of RAM{gpus}"
    ))
}

/// The summed VRAM of this machine's GPUs, when the ds4 core can place
/// layers on them (a CUDA or `ROCm` build): `nvidia-smi`, or `rocm-smi` on a
/// `ROCm` core. Probed once per process, since each is a subprocess.
#[must_use]
pub fn gpu_memory_total() -> Option<u64> {
    static CACHE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let built = crate::ffi::built_backend()?;
        if built != crate::ffi::Ds4Backend::Cuda {
            return None;
        }
        let rocm = built.label() == "rocm";
        let (tool, args): (&str, &[&str]) = if rocm {
            ("rocm-smi", &["--showmeminfo", "vram", "--csv"])
        } else {
            (
                "nvidia-smi",
                &["--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            )
        };
        let out = std::process::Command::new(tool).args(args).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        if rocm {
            parse_rocm_smi_total(&text)
        } else {
            parse_nvidia_smi_total(&text)
        }
    })
}

/// Sums `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`:
/// one MiB figure per GPU. A unified-memory GPU (GB10) reports `[N/A]`,
/// which is skipped; `None` when no line parses.
#[must_use]
pub fn parse_nvidia_smi_total(text: &str) -> Option<u64> {
    let mibs: Vec<u64> = text
        .lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .collect();
    (!mibs.is_empty()).then(|| mibs.iter().map(|m| m * 1024 * 1024).sum())
}

/// Sums the `VRAM Total Memory (B)` column of `rocm-smi --showmeminfo vram
/// --csv`; `None` when there is no such column or no row parses.
#[must_use]
pub fn parse_rocm_smi_total(text: &str) -> Option<u64> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.find(|l| l.contains("VRAM Total Memory (B)"))?;
    let col = header
        .split(',')
        .position(|h| h.trim() == "VRAM Total Memory (B)")?;
    let bytes: Vec<u64> = lines
        .filter_map(|l| l.split(',').nth(col)?.trim().parse().ok())
        .collect();
    (!bytes.is_empty()).then(|| bytes.iter().sum())
}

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
/// alone; [`annotate_plugins_with`] also places those.
pub fn annotate_plugins(
    rows: &mut [EngineRow],
    catalog: &Catalog,
    caps: BuildCaps,
    target: &str,
    launch_of: &dyn Fn(&crate::engines::PluginEntry) -> crate::engineplugin::Launch,
) {
    annotate_plugins_with(rows, catalog, caps, target, launch_of, &|_| None);
}

/// [`annotate_plugins`], plus the engines without a `family` hint, which
/// are the C engine's (`DeepSeek`, Qwen): `syntax_of` names the dialect of
/// such an engine's model from its file on disk (`None` when it is not
/// there), and the ds4 plugin entry for that dialect
/// ([`crate::pluginroute::DS4`]) is the one annotated, as the launch route
/// selects it. The catalog cannot say which dialect a hintless engine
/// speaks before its file exists, so such an engine is left alone until
/// then, as the route then runs it in-process.
pub fn annotate_plugins_with(
    rows: &mut [EngineRow],
    catalog: &Catalog,
    caps: BuildCaps,
    target: &str,
    launch_of: &dyn Fn(&crate::engines::PluginEntry) -> crate::engineplugin::Launch,
    syntax_of: &dyn Fn(&str) -> Option<&'static str>,
) {
    use crate::engineplugin::Launch;
    for row in rows {
        let Some(engine) = catalog.engines.get(&row.name) else {
            continue;
        };
        let family = raw_str(engine, "family");
        let key = match &family {
            Some(family) => family.clone(),
            None => match syntax_of(&row.name) {
                Some(id) if crate::pluginroute::DS4.catalog_syntax_ids.contains(&id) => {
                    id.to_owned()
                }
                _ => continue,
            },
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

/// Why this build cannot run an engine of catalog `family`, or `None` when it
/// can. No hint means the C engine. A hint this build does not know is
/// refused rather than handed to the C engine: a newer catalog can name a
/// family a released binary has never heard of, and treating it as `DeepSeek`
/// would download the file only for the open to fail.
fn unsupported_family(family: Option<&str>, caps: BuildCaps) -> Option<String> {
    let (supported, feature) = match family {
        None => (caps.ds4, None),
        Some("gemma") => (caps.gemma, Some("gemma")),
        Some("flint") => (caps.flint, Some("flint")),
        Some("inkling") => (caps.inkling, Some("inkling")),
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
    Some(feature.map_or_else(
        || "not supported by this build".to_owned(),
        |f| format!("built without {f}"),
    ))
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

fn fit_of(
    entry: &EngineEntry,
    sel: &crate::engines::Selection,
    m: &Machine,
    exists: &dyn Fn(&Path) -> bool,
    downloading: Option<u8>,
    staged: bool,
) -> Fit {
    let roles: [(&str, Option<&PathBuf>); 3] = [
        ("main", Some(&sel.main)),
        ("mtp", sel.mtp.as_ref()),
        ("vision", sel.vision.as_ref()),
    ];
    let mut missing = 0u64;
    let mut size_known = true;
    // The main file is what makes an engine installed: a missing companion is
    // fetched at load by `ensure_side_artifacts`, as on the launch path, and
    // never by the helper, whose full manifest would re-fetch the main.
    let installed = exists(&sel.main);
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
    let family = raw_str(entry, "family");
    let native = matches!(family.as_deref(), Some("gemma" | "flint" | "inkling"));
    if let Some(reason) = unsupported_family(family.as_deref(), m.caps) {
        return Fit::Disabled { reason };
    }
    if family.as_deref() == Some("inkling")
        && let Some(reason) = inkling_flag_refusal(m)
    {
        return Fit::Disabled { reason };
    }
    if let Some(ram) = m.ram {
        let need = if family.as_deref() == Some("inkling") {
            entry
                .files
                .get("main")
                .and_then(|f| inkling_ram_shortfall(entry, f.bytes, ram, m.ctx))
        } else if native {
            entry.files.get("main").map(|f| {
                f.bytes.saturating_add(native_kv_reserve(entry))
                    / crate::download::SSD_STREAMING_RAM_PERCENT
                    * 100
            })
        } else if m.gpu_memory.is_some_and(|g| g >= MIN_RAM_BYTES) {
            // The launch places the layers on the GPUs (`ds4_memory_verdict`).
            None
        } else {
            Some(MIN_RAM_BYTES)
        };
        if let Some(need) = need.filter(|&n| ram < n) {
            // An Inkling row checked at an explicit `-c` says so.
            let window = m
                .ctx
                .filter(|&c| c > 0 && family.as_deref() == Some("inkling"))
                .map_or_else(String::new, |c| format!(" for -c {c}"));
            return Fit::Disabled {
                reason: format!(
                    "needs {} GB RAM{window} (this machine: {} GB)",
                    need_gb(need),
                    have_gb(ram)
                ),
            };
        }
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
      "version": 2, "default": "ds4vision",
      "engines": {
        "ds4vision": {"version": 1, "notes": "DeepSeek V4 Flash Vision",
          "main": {"name": "m.gguf", "url": "https://h/m", "bytes": 86000000000, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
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
                ds4: true,
                gemma: true,
                flint: true,
                inkling: true,
            },
            metal_max_buffer: None,
            gpu_memory: None,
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
            ds4: true,
            gemma: true,
            flint: true,
            inkling: false,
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
            ds4: true,
            gemma: true,
            flint: true,
            inkling: true,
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
            ds4: true,
            gemma: false,
            flint: true,
            inkling: true,
        };
        assert_eq!(
            family_row("gemma", no_gemma).fit,
            Fit::Disabled {
                reason: "built without gemma".into()
            }
        );
        let only_ds4 = BuildCaps {
            ds4: true,
            gemma: false,
            flint: false,
            inkling: false,
        };
        assert_eq!(
            family_row("flint", only_ds4).fit,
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
            row(&rows, "ds4vision").fit,
            Fit::Download {
                bytes: Some(92_000_000_000)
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

    #[test]
    fn deepseek_below_the_ram_floor_is_disabled_and_says_why() {
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(64), Some(500)),
            &none,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "ds4vision").fit,
            Fit::Disabled {
                reason: "needs 96 GB RAM (this machine: 64 GB)".into()
            }
        );
        assert!(row(&rows, "gemma4-e4b").selectable());
    }

    #[test]
    fn deepseek_below_the_ram_floor_runs_when_the_gpus_hold_it() {
        let mut m = machine(Some(64), Some(500));
        m.gpu_memory = Some(4 * 48 * GIB);
        let rows = evaluate(Path::new("/r"), &catalog(), &m, &none, None, &no_staged);
        assert!(row(&rows, "ds4vision").selectable());
        m.gpu_memory = Some(24 * GIB);
        let rows = evaluate(Path::new("/r"), &catalog(), &m, &none, None, &no_staged);
        assert!(!row(&rows, "ds4vision").selectable());
    }

    #[test]
    fn the_ds4_launch_places_on_gpus_only_when_ram_is_short() {
        let (r64, r128) = (Some(64 * GIB), Some(128 * GIB));
        let gpus = Some(192 * GIB);
        assert_eq!(ds4_memory_verdict(r128, None, false), Ds4Memory::Open);
        assert_eq!(ds4_memory_verdict(None, None, false), Ds4Memory::Open);
        assert_eq!(ds4_memory_verdict(r128, gpus, false), Ds4Memory::Open);
        assert_eq!(ds4_memory_verdict(r64, gpus, false), Ds4Memory::PlaceOnGpus);
        // An explicit placement is the C's to judge.
        assert_eq!(ds4_memory_verdict(r64, None, true), Ds4Memory::Open);
        let Ds4Memory::Refuse(msg) = ds4_memory_verdict(r64, Some(24 * GIB), false) else {
            panic!("expected a refusal");
        };
        assert!(
            msg.ends_with("this machine has 64 GB of RAM and 24 GB of GPU memory"),
            "{msg}"
        );
        let Ds4Memory::Refuse(msg) = ds4_memory_verdict(r64, None, false) else {
            panic!("expected a refusal");
        };
        assert!(msg.ends_with("this machine has 64 GB of RAM"), "{msg}");
    }

    #[test]
    fn nvidia_smi_totals_sum_and_skip_unified_memory() {
        assert_eq!(
            parse_nvidia_smi_total("49140\n49140\n"),
            Some(2 * 49140 * 1024 * 1024)
        );
        assert_eq!(parse_nvidia_smi_total("[N/A]\n"), None);
        assert_eq!(parse_nvidia_smi_total(""), None);
    }

    #[test]
    fn rocm_smi_totals_read_the_vram_total_column() {
        let csv = "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n\
                   card0,103079215104,1048576\n\
                   card1,1000,0\n";
        assert_eq!(parse_rocm_smi_total(csv), Some(103_079_215_104 + 1000));
        assert_eq!(parse_rocm_smi_total("device,GTT\ncard0,5\n"), None);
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
            row(&rows, "ds4vision").fit,
            Fit::Disabled {
                reason: "needs 94 GB free disk (have 53 GB)".into()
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
        assert_eq!(row(&rows, "ds4vision").fit, Fit::Installed);
    }

    #[test]
    fn an_engine_whose_main_exists_is_installed_even_without_a_companion() {
        // A missing companion is fetched at load by `ensure_side_artifacts`,
        // exactly as on the launch path; reading it as a download would make
        // the helper re-fetch the whole main into staging.
        let main = PathBuf::from("/r/ds4vision.gguf");
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(500)),
            &|p| p == main,
            None,
            &no_staged,
        );
        assert_eq!(row(&rows, "ds4vision").fit, Fit::Installed);
    }

    #[test]
    fn only_missing_roles_count_towards_the_download() {
        let mtp = PathBuf::from("/r/ds4vision.mtp.gguf");
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(500)),
            &|p| p == mtp,
            None,
            &no_staged,
        );
        assert_eq!(
            row(&rows, "ds4vision").fit,
            Fit::Download {
                bytes: Some(86_000_000_000)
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
            ds4: false,
            gemma: true,
            flint: true,
            inkling: true,
        };
        let rows = evaluate(Path::new("/r"), &catalog(), &m, &none, None, &no_staged);
        assert_eq!(
            row(&rows, "ds4vision").fit,
            Fit::Disabled {
                reason: "not supported by this build".into()
            }
        );
    }

    #[test]
    fn a_local_engine_without_its_file_is_a_download_only_with_a_url() {
        let mut w = Vec::new();
        let local = parse(
            r#"{"engines": {
                 "mine": {"main": {"path": "/x/mine.gguf"}},
                 "fetchable": {"main": {"path": "/x/f.gguf", "url": "https://h/f.gguf"}}}}"#,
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
            Some(("ds4vision", 43)),
            &no_staged,
        );
        assert_eq!(
            row(&rows, "ds4vision").fit,
            Fit::Downloading { percent: 43 }
        );
        assert!(row(&rows, "ds4vision").selectable());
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
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(64), Some(500)),
            &none,
            Some(("ds4vision", 43)),
            &no_staged,
        );
        assert_eq!(
            row(&rows, "ds4vision").fit,
            Fit::Disabled {
                reason: "needs 96 GB RAM (this machine: 64 GB)".into()
            }
        );
    }

    #[test]
    fn a_staged_engine_reads_ready_to_install_and_skips_the_disk_rule() {
        // 50 GB free fails the disk rule for ds4vision, but its whole set is
        // already staged on disk: installing it needs no more space.
        let rows = evaluate(
            Path::new("/r"),
            &catalog(),
            &machine(Some(128), Some(50)),
            &none,
            None,
            &|n| n == "ds4vision",
        );
        assert_eq!(row(&rows, "ds4vision").fit, Fit::Staged);
        assert!(row(&rows, "ds4vision").selectable());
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
            &machine(Some(64), Some(500)),
            &none,
            None,
            &|n| n == "ds4vision",
        );
        assert!(!row(&rows, "ds4vision").selectable());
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

    /// Three hintless C-engine engines (V4, V4.1, Qwen) and the two catalog
    /// entries of one `ds4-plugin` binary, built for `target`.
    fn ds4_with_plugins(target: &str) -> Catalog {
        let sha = "a".repeat(64);
        let engine = |file: &str| {
            format!(
                r#"{{"version": 1, "main": {{"name": "{file}", "url": "https://h/{file}",
                  "bytes": 1000, "sha256": "{sha}"}}}}"#
            )
        };
        let plugin = |id: &str| {
            format!(
                r#"{{"version": 1, "binary": "ds4-plugin", "syntax_id": "{id}",
                  "targets": {{"{target}": {{"url": "https://h/d", "bytes": 3145728,
                  "sha256": "{sha}"}}}}}}"#
            )
        };
        let text = format!(
            r#"{{"version": 3, "engines": {{"ds4vision": {}, "ds41": {}, "qwen": {}}},
              "plugins": {{"ds4-deepseek": {}, "ds4-qwen": {}}}}}"#,
            engine("v4.gguf"),
            engine("v41.gguf"),
            engine("q.gguf"),
            plugin("dsml41"),
            plugin("qwen")
        );
        parse(&text, Layer::Published, &mut Vec::new()).expect("parses")
    }

    /// The dialect each engine's file would report, as if all were on disk.
    fn on_disk(name: &str) -> Option<&'static str> {
        match name {
            "ds4vision" => Some("dsml"),
            "ds41" => Some("dsml41"),
            "qwen" => Some("qwen"),
            _ => None,
        }
    }

    fn ds4_rows(
        cat: &Catalog,
        m: &Machine,
        target: &str,
        syntax_of: &dyn Fn(&str) -> Option<&'static str>,
    ) -> Vec<EngineRow> {
        let mut rows = evaluate(Path::new("/r"), cat, m, &none, None, &no_staged);
        annotate_plugins_with(
            &mut rows,
            cat,
            m.caps,
            target,
            &|p| {
                if p.name == "ds4-qwen" {
                    Launch::NeedsTrust {
                        sha256: "b".repeat(64),
                        previously_trusted: None,
                    }
                } else {
                    Launch::NeedsInstall
                }
            },
            syntax_of,
        );
        rows
    }

    fn notes_of<'r>(rows: &'r [EngineRow], name: &str) -> &'r str {
        &rows.iter().find(|r| r.name == name).unwrap().notes
    }

    #[test]
    fn a_hintless_engine_takes_the_ds4_plugin_of_its_file_s_dialect() {
        let here = crate::engineplugin::current_target();
        let m = machine(Some(256), Some(5000));
        let rows = ds4_rows(&ds4_with_plugins(here), &m, here, &on_disk);
        assert_eq!(notes_of(&rows, "ds41"), "plugin not installed (3 MiB)");
        assert_eq!(notes_of(&rows, "qwen"), "plugin needs trust");
        // DeepSeek V4 speaks `dsml`, which no entry serves.
        assert_eq!(notes_of(&rows, "ds4vision"), "");
    }

    #[test]
    fn a_hintless_engine_not_on_disk_is_left_alone() {
        let here = crate::engineplugin::current_target();
        let m = machine(Some(256), Some(5000));
        let cat = ds4_with_plugins(here);
        let before = evaluate(Path::new("/r"), &cat, &m, &none, None, &no_staged);
        assert_eq!(ds4_rows(&cat, &m, here, &|_| None), before);
        // Nor does a hintless engine ever take a plugin outside the ds4
        // family's dialects.
        assert_eq!(ds4_rows(&cat, &m, here, &|_| Some("flint")), before);
        // And without the lookup, as for Flint, the ds4 rows do not change.
        let mut rows = before.clone();
        annotate_plugins(&mut rows, &cat, m.caps, here, &|_| Launch::NeedsInstall);
        assert_eq!(rows, before);
    }

    #[test]
    fn no_ds4_plugin_build_dims_only_a_build_without_the_c_engine() {
        let m = machine(Some(256), Some(5000));
        let cat = ds4_with_plugins("riscv64-unknown-none");
        let here = crate::engineplugin::current_target();
        let before = evaluate(Path::new("/r"), &cat, &m, &none, None, &no_staged);
        assert_eq!(ds4_rows(&cat, &m, here, &on_disk), before);
        let mut no_ds4 = m;
        no_ds4.caps.ds4 = false;
        let rows = ds4_rows(&cat, &no_ds4, here, &on_disk);
        let fit = |n: &str| rows.iter().find(|r| r.name == n).unwrap().fit.clone();
        let dimmed = Fit::Disabled {
            reason: "no plugin for this platform".into(),
        };
        assert_eq!(fit("ds41"), dimmed);
        assert_eq!(fit("qwen"), dimmed);
        // V4 has no plugin to lack: its row is whatever `evaluate` said.
        let unchanged = evaluate(Path::new("/r"), &cat, &no_ds4, &none, None, &no_staged);
        assert_eq!(
            fit("ds4vision"),
            unchanged
                .iter()
                .find(|r| r.name == "ds4vision")
                .unwrap()
                .fit
        );
    }
}
