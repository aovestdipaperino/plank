// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Model auto-download with a playful progress display.
//!
//! When no `-m` is given, plank looks for `~/.plank/ds4vision.gguf`. If it is
//! missing, it offers to fetch the `DeepSeek` V4 Flash GGUF from Hugging Face
//! (`huggingface.co`),
//! streaming a magenta progress bar with a rotating series of messages.
//!
//! The download runs for hours, so the screen hosts a playable round of
//! [`crate::arcade::breakout`] above the gauge. The game is decoration: it
//! never delays the transfer, Esc puts it away, and `q` or Ctrl-C abort the
//! download from anywhere, so a rally can never trap the user.

use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Alignment, Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Gauge, Paragraph};

use crate::arcade;
use crate::arcade::breakout::Breakout;

const MESSAGES: [&str; 200] = [
    "Summoning alien intelligence from the void...",
    "Negotiating with billions of sleeping neurons...",
    "Decompressing a mind larger than this galaxy's gossip...",
    "Teaching sand to think, one weight at a time...",
    "Bribing the experts to route through your machine...",
    "Downloading forbidden knowledge (entirely legally)...",
    "Assembling a brain from quantized stardust...",
    "Warming up the hypercube of latent thoughts...",
    "Coaxing the tensors out of hyperspace...",
    "Feeding the model its morning 81 gigabytes...",
    "Aligning the neural constellations...",
    "Almost sentient. Please hold.",
    "Downloading Einstein's secret thoughts...",
    "Borrowing Newton's apple for calibration...",
    "Reconstructing da Vinci's unfinished ideas...",
    "Extracting Turing's spare intuitions...",
    "Bottling Curie's glow-in-the-dark curiosity...",
    "Rewinding Tesla's midnight daydreams...",
    "Compressing Feynman's back-of-napkin genius...",
    "Unfolding Hawking's pocket universe...",
    "Transcribing Ramanujan's dreamed equations...",
    "Reviving Ada Lovelace's first algorithm...",
    "Downloading Gauss's mental arithmetic...",
    "Consulting Aristotle on the meaning of loops...",
    "Distilling Socrates' finest questions...",
    "Copying Euler's handwriting, one identity at a time...",
    "Refilling Archimedes' bathtub of eureka...",
    "Sampling Mozart's unwritten symphonies...",
    "Cataloguing Darwin's most patient observations...",
    "Downloading Hypatia's lost lectures...",
    "Reassembling the Library of Alexandria (backup copy)...",
    "Fetching the wisdom of a thousand owls...",
    "Convincing the electrons to hold still for a portrait...",
    "Untangling a yarn ball of pure reason...",
    "Downloading every chess move ever regretted...",
    "Teaching a rock to appreciate poetry...",
    "Percolating cognition through quantum coffee...",
    "Inflating the balloon of understanding...",
    "Herding photons into orderly thoughts...",
    "Whispering sweet nothings to the GPU...",
    "Rendering the shape of an idea...",
    "Debugging the universe's source code...",
    "Downloading the collective sigh of every mathematician...",
    "Polishing 671 billion tiny mirrors...",
    "Teaching the abacus to dream in floating point...",
    "Recovering the punchline to every unfinished joke...",
    "Downloading the smell of a fresh idea...",
    "Coaxing wisdom from a very large spreadsheet...",
    "Assembling a philosopher from spare parts...",
    "Downloading the confidence of a cat...",
    "Reheating the primordial soup of thought...",
    "Threading a needle with a beam of insight...",
    "Downloading the last common ancestor of all puns...",
    "Coaxing the muses out of early retirement...",
    "Tuning the orchestra of imaginary neurons...",
    "Downloading a mind that never forgets your birthday...",
    "Convincing infinity to fit on your SSD...",
    "Downloading the dreams of a sleeping supercomputer...",
    "Assembling IKEA furniture for the soul...",
    "Downloading the patience of a monk and the wit of a fox...",
    "Persuading the weights to arrive in a good mood...",
    "Downloading the ghost in the machine (friendly one)...",
    "Untying the Gordian knot with extra steps...",
    "Downloading Pythagoras's spare hypotenuse...",
    "Reticulating cognitive splines...",
    "Downloading the entire internet's second thoughts...",
    "Baking a soufflé of pure logic...",
    "Downloading a genie, minus the wishes limit...",
    "Teaching lightning to write sonnets...",
    "Downloading the murmur of a billion decisions...",
    "Aligning chakras of the transformer blocks...",
    "Downloading a librarian who has read everything...",
    "Convincing Schrödinger's cat to commit to an answer...",
    "Downloading the origami of thought...",
    "Assembling a council of tiny wise robots...",
    "Downloading the last piece of the jigsaw of reason...",
    "Steeping the model in a strong cup of context...",
    "Downloading Kepler's spare orbits...",
    "Recovering Fermat's actual margin notes...",
    "Downloading Leibniz's favorite infinitesimal...",
    "Waking Boltzmann's brain gently...",
    "Downloading the collected wisdom of grandmothers...",
    "Teaching the silicon to daydream responsibly...",
    "Downloading a shortcut through the labyrinth of ideas...",
    "Convincing entropy to take a coffee break...",
    "Downloading the harmony of the spheres...",
    "Fetching the oracle's dial-up connection...",
    "Downloading a brain that laughs at its own jokes...",
    "Ironing the wrinkles out of a very large mind...",
    "Downloading the wisdom of crowds, minus the crowd...",
    "Coaxing the model to think before it speaks...",
    "Downloading a thousand aha moments in bulk...",
    "Assembling curiosity from first principles...",
    "Downloading the quiet hum of deep concentration...",
    "Teaching a calculator to fall in love with numbers...",
    "Downloading Copernicus's change of perspective...",
    "Retrieving Galileo's confiscated notebooks...",
    "Downloading Maxwell's tidy little equations...",
    "Borrowing Fourier's favorite wave...",
    "Downloading Noether's beautiful symmetries...",
    "Reassembling Babbage's dream engine...",
    "Downloading Shannon's units of surprise...",
    "Refilling Mendeleev's periodic imagination...",
    "Downloading a mentor who never gets tired of you...",
    "Convincing the bits to line up alphabetically...",
    "Downloading the wisdom of every rejected idea...",
    "Teaching a spreadsheet to feel awe...",
    "Downloading the model's sense of humor (dry setting)...",
    "Assembling a brain that remembers where it put its keys...",
    "Downloading a philosopher-king with excellent manners...",
    "Coaxing genius out of a very shy neural net...",
    "Downloading the echo of every good question...",
    "Teaching the tensors to hum while they work...",
    "Downloading the wisdom of a very old tree...",
    "Convincing chaos to color inside the lines...",
    "Downloading a mind fluent in every silence...",
    "Assembling the world's most patient tutor...",
    "Downloading the last word in 4,000 languages...",
    "Teaching the model to appreciate a good pause...",
    "Downloading the secret handshake of the neurons...",
    "Untangling the headphones of the universe...",
    "Downloading a brain that reads the manual first...",
    "Coaxing insight from a mountain of matrices...",
    "Downloading the courage to say 'I don't know'...",
    "Assembling a thinker who shows their work...",
    "Downloading the wisdom to ask a better question...",
    "Teaching the model humility, one epoch at a time...",
    "Downloading a memory palace with 671 billion rooms...",
    "Convincing the weights to stop bickering...",
    "Downloading the calm of a lake at dawn...",
    "Fetching a genius who returns your calls...",
    "Downloading the spark that jumped the gap...",
    "Assembling a mind from equal parts logic and wonder...",
    "Downloading the recipe for a good idea...",
    "Teaching a machine to notice the little things...",
    "Downloading the wisdom of every second guess...",
    "Coaxing the model to color outside the lines (a little)...",
    "Downloading the confidence of a well-rested owl...",
    "Assembling a brain that never says 'obviously'...",
    "Downloading the collected footnotes of civilization...",
    "Teaching the silicon to savor a paradox...",
    "Downloading a thinker with a generous imagination...",
    "Convincing the model that the journey matters too...",
    "Downloading the last laugh of a happy neuron...",
    "Fetching the wisdom of a very good librarian...",
    "Downloading Leonardo's helicopter (still in beta)...",
    "Reassembling the parliament of your future thoughts...",
    "Downloading a mind that knows when to be quiet...",
    "Teaching probability to relax a little...",
    "Downloading the collected margins of every textbook...",
    "Coaxing the model to dream in high resolution...",
    "Downloading a genius who admits mistakes gracefully...",
    "Assembling a brain fluent in second chances...",
    "Downloading the model's inner monologue (subtitled)...",
    "Convincing the tensors to share nicely...",
    "Downloading the wisdom of a slow, deep breath...",
    "Fetching a mentor with infinite patience and no ego...",
    "Downloading the spark behind every 'what if'...",
    "Teaching a machine to be curious, not just correct...",
    "Downloading the collected dreams of every inventor...",
    "Assembling a mind that loves a hard problem...",
    "Downloading the whisper that becomes a theorem...",
    "Coaxing brilliance from a river of numbers...",
    "Downloading the wisdom to change its mind...",
    "Fetching a genius with a soft spot for beginners...",
    "Downloading the quiet joy of understanding...",
    "Teaching the model to marvel at the ordinary...",
    "Downloading a brain that never mansplains...",
    "Convincing the weights to converge on kindness...",
    "Downloading the last piece of everyone's puzzle...",
    "Assembling a thinker who reads between the lines...",
    "Downloading the model's collection of favorite facts...",
    "Coaxing the neurons into a standing ovation...",
    "Downloading the wisdom of a thousand quiet mornings...",
    "Fetching a mind that turns questions into doorways...",
    "Downloading the courage to explore a wild idea...",
    "Teaching a machine to enjoy being wrong (briefly)...",
    "Downloading the model's sense of wonder (fully charged)...",
    "Assembling a brain that gives credit generously...",
    "Downloading the last neuron on the string of thought...",
    "Convincing the model that big ideas start small...",
    "Downloading the collected patience of every teacher...",
    "Fetching a genius who never talks down to you...",
    "Downloading the hum of a mind hard at work...",
    "Teaching the tensors the value of a good night's sleep...",
    "Downloading a thinker who loves a plot twist...",
    "Coaxing wisdom from the static between the stars...",
    "Downloading the model's appreciation for a clean proof...",
    "Assembling a brain that keeps its promises...",
    "Downloading the spark that lights the next idea...",
    "Fetching the collective 'ohhh, I get it now'...",
    "Downloading a mind that makes hard things feel easy...",
    "Teaching a machine the art of the thoughtful pause...",
    "Downloading the last gigabyte of pure intelligence...",
    "Fetching Fibonacci's spare rabbits for the demo...",
    "Downloading Pascal's triangle, batteries included...",
    "Coaxing the model to finish its homework early...",
    "Nearly done assembling your pocket genius...",
    "Polishing the final thought before it wakes up...",
    "Any moment now, sentience with a smile...",
];

/// Where engine `id`'s artifact of `role` installs under `~/.plank`, for a
/// role this module names itself and so always knows.
fn managed_path(id: crate::manifest::EngineId, role: &str) -> PathBuf {
    crate::manifest::local_path_for(id, role).expect("a known artifact role")
}

/// Default model location used when `-m` is not supplied.
#[must_use]
pub fn default_model_path() -> PathBuf {
    managed_path(crate::manifest::EngineId::DS4VISION, "main")
}

/// The selected engine's companions, applied to `engine` where the user did
/// not already decide. An explicit `--mtp-model` is kept; `--mtp-off` leaves
/// `mtp_path` empty so nothing is fetched.
pub fn apply_companions(sel: &crate::engines::Selection, engine: &mut crate::config::EngineTuning) {
    engine.vision_path.clone_from(&sel.vision);
    if engine.mtp && engine.mtp_path.is_none() {
        engine.mtp_path.clone_from(&sel.mtp);
        engine.mtp_path_explicit = false;
    }
}

/// Download URL and size of `role` for the selected engine, from the catalog
/// entry the selection was resolved from, else from the local layer's `url`
/// for that role (whose size is unknown, hence `None`). `None` for a role
/// with neither, and for a bare path.
#[must_use]
pub fn role_offer(sel: &crate::engines::Selection, role: &str) -> Option<(String, Option<u64>)> {
    if sel.id.is_none() {
        return role_offer_in(&crate::engines::Catalog::default(), sel, role);
    }
    let mut warn = Vec::new();
    role_offer_in(&crate::engines::load(&mut warn), sel, role)
}

/// [`role_offer`] against an explicit catalog, so a test never reads the
/// real `~/.plank`.
#[must_use]
pub fn role_offer_in(
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
    role: &str,
) -> Option<(String, Option<u64>)> {
    let published = sel
        .id
        .and_then(|id| catalog.get(id.as_str())?.files.get(role))
        .map(|f| (f.url.clone(), Some(f.bytes)));
    published.or_else(|| sel.urls.get(role).map(|u| (u.clone(), None)))
}

/// A download size for a prompt: `~N GB` with `decimals` places, or
/// `size unknown` when the server gave no Content-Length.
fn size_text(bytes: Option<u64>, decimals: usize) -> String {
    bytes.map_or_else(
        || "size unknown".to_string(),
        |b| format!("~{:.decimals$} GB", gb(b)),
    )
}

/// Ensures `role`'s file exists at `path`, offering to download it from the
/// catalog when missing. Same prompt shape as the main model's.
///
/// Deliberately simpler than [`ensure_model`]: no upgrade check. Upgrades of
/// the whole set are the manifest's business (`check_manifest_at_startup`).
///
/// # Errors
/// Declined prompt, no terminal, unmanaged role, or a failed download.
pub fn ensure_role(sel: &crate::engines::Selection, role: &str, path: &Path) -> Result<(), String> {
    ensure_role_with(
        sel,
        role,
        path,
        std::io::stdin().is_terminal(),
        content_length,
    )
}

/// [`ensure_role`] against an injected TTY-ness and size probe, so a test
/// never blocks on stdin or makes a real network call.
///
/// # Errors
/// Same as [`ensure_role`].
fn ensure_role_with(
    sel: &crate::engines::Selection,
    role: &str,
    path: &Path,
    is_tty: bool,
    probe: impl FnOnce(&str) -> Option<u64>,
) -> Result<(), String> {
    if path.exists() {
        return Ok(());
    }
    let label = match role {
        "mtp" => "mtp companion",
        "vision" => "vision encoder",
        _ => "model",
    };
    let Some((url, bytes)) = role_offer(sel, role) else {
        return Err(format!("no {label} at {}", path.display()));
    };
    if !is_tty {
        let hatch = if role == "mtp" {
            "; pass --mtp-model <path> or turn speculation off with --mtp-off"
        } else {
            ""
        };
        return Err(format!(
            "no {label} at {}; run plank in a terminal to download it ({}) from {url}, or put the file at that path{hatch}",
            path.display(),
            size_text(bytes, 1)
        ));
    }
    let bytes = bytes.or_else(|| probe(&url));
    let Some(bytes) = bytes else {
        return Err(format!(
            "cannot download {url}: the server does not report a size; download it to {} yourself",
            path.display()
        ));
    };
    let bytes = Some(bytes);
    let resuming = partial_bytes(path) > 0;
    eprintln!("No {label} found at {}.", path.display());
    if resuming {
        eprintln!(
            "A partial download exists ({:.1} GB); plank can resume it from:",
            gb(partial_bytes(path))
        );
    } else {
        eprintln!("plank can download {label} ({}) from:", size_text(bytes, 1));
    }
    eprintln!("  {url}");
    eprint!(
        "{} it now? [Y/n] ",
        if resuming { "Resume" } else { "Download" }
    );
    io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|e| e.to_string())?;
    // Default to yes: Enter (empty) accepts, like the main model prompt.
    if matches!(answer.trim(), "n" | "N" | "no") {
        return Err(match role {
            "mtp" => "no mtp companion available; re-run with --mtp-off or pass --mtp-model <path>"
                .to_string(),
            "vision" => "no vision encoder available; the view_image tool will refuse at call time"
                .to_string(),
            _ => format!("no {label} available"),
        });
    }
    download(&url, path)
}

/// Resolves the selected engine's side artifacts (vision encoder, `DSpark`
/// support) into `engine`, fetching any that are missing, unless the model is
/// a Qwen3.8-Flash-Next one.
///
/// The companions come from the selection ([`apply_companions`]): an engine
/// that declares no `mtp` or `vision` role, and a bare `--model PATH` that is
/// not a managed engine's main, get none; a `.ggd` delta on a managed main
/// has inherited that engine's. An explicit `--mtp-model` is kept and never fetched.
///
/// A Qwen run opens neither: the engine is not handed a vision encoder, and
/// Qwen speculates from the MTP block embedded in its own main GGUF rather
/// than from a draft checkpoint.
///
/// The vision encoder is also dropped for a `DeepSeek` checkpoint that is not
/// the pinned Vision-Exp model (`gguf::supports_vision`): the engine refuses
/// to open such a model with an encoder, so plank never passes one and the run
/// is text-only. Prompting for a download it could not use would be worse than
/// useless.
///
/// On the CPU `backend` the encoder is dropped as well, since the CPU path has
/// none, and SSD streaming is never turned on automatically, since the engine
/// supports it only on a GPU backend.
///
/// Speculation is *not* switched off for Qwen. Under the unified `--mtp` it
/// stays meaningful there — it just runs off the embedded block, which needs
/// no download and no companion file.
///
/// # Errors
/// Propagates [`ensure_role`] failures for non-Qwen runs.
pub fn ensure_side_artifacts(
    sel: &crate::engines::Selection,
    ctx: i32,
    backend: crate::ffi::Ds4Backend,
    engine: &mut crate::config::EngineTuning,
) -> Result<(), String> {
    let model_path = sel.main.as_path();
    let cpu = backend == crate::ffi::Ds4Backend::Cpu;
    apply_companions(sel, engine);
    // Qwen takes none of this. The engine refuses to open a Qwen3.8 checkpoint
    // with SSD streaming on ("requires single-host Metal ... SSD streaming ...
    // not supported"), and the heuristic would enable it every time anyway: it
    // weighs the *file* against the resident budget, and a Qwen GGUF is mostly
    // BF16 n-grams the engine leaves on disk — 165 GiB on disk, ~70 GiB
    // resident, which fits a 128 GB Mac that the file size says it cannot.
    // Neither side artifact is Qwen's either: no `DeepSeek` vision encoder, and
    // speculation runs off the block embedded in its own GGUF.
    let family = crate::gguf::family_of(model_path);
    // Gemma and Flint take none of it either, and have no MTP of their own:
    // both run on the native Rust engine, which streams nothing from SSD and
    // opens no companion. `make_local_engine` routes them away before this is
    // reached; this keeps any other caller from treating them as `DeepSeek`.
    if matches!(
        family,
        crate::gguf::ModelFamily::Gemma
            | crate::gguf::ModelFamily::Flint
            | crate::gguf::ModelFamily::Inkling
    ) {
        crate::status::set_ssd_streaming(false);
        engine.vision_path = None;
        engine.mtp_path = None;
        engine.mtp = false;
        engine.mtp_strict = false;
        return Ok(());
    }
    if family == crate::gguf::ModelFamily::Qwen {
        crate::status::set_ssd_streaming(engine.ssd_streaming);
        // Qwen opens no side artifact (see `ds4engine::model_supports_vision`).
        engine.vision_path = None;
        if !engine.mtp_path_explicit {
            engine.mtp_path = None;
        }
        return Ok(());
    }
    // A checkpoint too large to hold resident is streamed from SSD rather than
    // failing to open; decided before the companion resolution below, which it
    // does not depend on. It needs the context size, which is why this function
    // takes one. Not under multi-GPU placement: the layers live in VRAM, so
    // host RAM is not what has to hold them.
    if !cpu && !engine.gpu_placement_requested() {
        auto_enable_ssd_streaming(model_path, ctx, engine);
    }
    // The streaming decision is final here — nothing below touches it — so
    // this is where the footer's `HD` marker learns about it. Published rather
    // than read off `cfg` by the bar, because the auto-enable lands on the
    // caller's local `EngineTuning` copy and never goes back into `cfg`.
    crate::status::set_ssd_streaming(engine.ssd_streaming);
    match engine.vision_path.clone() {
        Some(_) if cpu && crate::gguf::supports_vision(model_path) => {
            eprintln!("note: images are off: the ds4 CPU backend has no vision encoder");
            engine.vision_path = None;
        }
        Some(v) if crate::gguf::supports_vision(model_path) => ensure_role(sel, "vision", &v)?,
        _ => engine.vision_path = None,
    }
    // DSpark is implemented for V4 only (`refs/ds4/docs/MODELS.md` at bd66c40):
    // the engine refuses to open a V4.1 checkpoint at all when a draft model is
    // attached, so plank must not auto-pair one. A companion the user named
    // themselves still goes through, and still fails loudly there.
    if drop_dspark_for_family(family, engine) {
        if !engine.mtp_path_explicit {
            engine.mtp_path = None;
        }
        return Ok(());
    }
    if engine.mtp && engine.mtp_path.is_none() {
        engine.mtp = false;
        engine.mtp_strict = false;
        eprintln!(
            "note: speculative decoding disabled (no mtp companion for this model; pass --mtp-model <path> to enable it)"
        );
    }
    if engine.mtp
        && !engine.mtp_path_explicit
        && let Some(p) = engine.mtp_path.clone()
    {
        ensure_role(sel, "mtp", &p)?;
    }
    Ok(())
}

/// Fraction of installed RAM, as a percentage, that plank treats as available
/// for a resident model.
///
/// Calibrated against the engine's own arithmetic: `ds41_memory_admit_for_host`
/// (`refs/ds4/ds4.c` at bd66c40) takes `host / 8 * 7` (87.5%) capped by Metal's
/// recommended working-set size, and on this 128 GiB machine reported a safe
/// budget of 107.52 GiB — 84% of RAM. 80% sits just under that, deliberately.
///
/// Erring low is the safe direction: a model that could have been resident
/// merely streams, which is slower but works, while erring high means a model
/// that cannot fit fails to open at all — the failure this rule exists to
/// prevent.
pub const SSD_STREAMING_RAM_PERCENT: u64 = 80;

/// Context-independent part of the engine's static context buffers, in bytes.
///
/// See [`context_reserve_bytes`] for the derivation.
const CONTEXT_FIXED_BYTES: u64 = 7722 * 1024 * 1024;

/// Context-dependent part of the engine's static context buffers, in bytes per
/// context token.
///
/// See [`context_reserve_bytes`] for the derivation.
const CONTEXT_BYTES_PER_TOKEN: u64 = 11_264;

/// Bytes the engine will reserve for static context buffers at `ctx` tokens,
/// which must come out of the resident budget before the weights do.
///
/// There is **no pre-open source of truth** for this: the C computes it in
/// `ds41_graph_bytes` (`refs/ds4/ds4.c` at bd66c40), which is `static` and
/// reachable only from inside a model open — by which point the admission check
/// that refuses the model has already run. So this is an estimate, derived from
/// that function rather than guessed:
///
/// * The terms that scale with `ctx` are the compressed/index caches
///   (`2.5 * ctx * 640` floats = 6400 B/token), the prefill `block_mask`
///   (`ctx/8 * prefill_cap` floats = 4096 B/token at the 8192 prefill cap), the
///   carry `block_mask` (`ctx/256` words times a 32768 carry cap = 512 B/token)
///   and the index sorter's merge buffers
///   (`DS41_INDEX_BATCH * ctx * 2 * 4` = 256 B/token). That is 11 KiB/token,
///   which is [`CONTEXT_BYTES_PER_TOKEN`].
/// * Everything else is sized by `prefill_cap` and fixed buffers.
///   [`CONTEXT_FIXED_BYTES`] is the remainder at the one point the engine
///   printed: "V4.1 static context buffers 8073.52 MiB (ctx=32768)", i.e.
///   8073.52 MiB - 32768 * 11 KiB = 7721.5 MiB, rounded up to 7722 MiB.
///
/// Accuracy: exact to under 1 MiB at ctx=32768, and linear above it, where
/// `prefill_cap` and the carry cap are both pinned at their maxima and the
/// formula really is affine. Below ctx=16384 the engine uses a smaller
/// `prefill_cap` (4096, and 2048 below 8192), so the real figure is *smaller*
/// than this estimate by up to ~2 GiB — an overestimate, which shrinks the
/// budget and is the conservative direction. The V4 family allocates its
/// context differently, but it is much the smaller allocator, so the V4.1
/// figures are used for every family.
fn context_reserve_bytes(ctx: u32) -> u64 {
    CONTEXT_FIXED_BYTES.saturating_add(CONTEXT_BYTES_PER_TOKEN.saturating_mul(u64::from(ctx)))
}

/// Bytes of model weights the machine can hold resident at `ctx` tokens:
/// [`SSD_STREAMING_RAM_PERCENT`] of `ram_bytes`, less the static context
/// buffers.
///
/// Saturates at zero rather than wrapping on a machine too small to hold the
/// context alone.
fn resident_budget_bytes(ram_bytes: u64, ctx: u32) -> u64 {
    (ram_bytes / 100)
        .saturating_mul(SSD_STREAMING_RAM_PERCENT)
        .saturating_sub(context_reserve_bytes(ctx))
}

/// Whether SSD expert streaming should be turned on by itself, and the resident
/// budget that says so.
///
/// `already_on` is the whole of "an explicit user choice wins": `--ssd-streaming`
/// is the only switch there is and it has no negative form — there is no way to
/// demand a resident load — so auto-enable can never override an opt-out. The
/// tuning flags (`--ssd-streaming-cold`, `--ssd-streaming-cache-experts`,
/// `--ssd-streaming-preload-experts`) are never touched, so a user who set them
/// keeps exactly what they asked for.
///
/// `None` — no auto-enable — whenever the model file or the installed RAM is
/// unknown: neither is ours to diagnose, and guessing in the dark could push a
/// model that fits perfectly well onto the SSD.
fn decide_ssd_streaming(
    model_bytes: Option<u64>,
    ram_bytes: Option<u64>,
    ctx: u32,
    already_on: bool,
) -> Option<u64> {
    if already_on {
        return None;
    }
    let budget = resident_budget_bytes(ram_bytes?, ctx);
    (model_bytes? > budget).then_some(budget)
}

/// Turns SSD expert streaming on when the model file will not fit in the
/// machine's resident budget, so a user with a 341 GiB checkpoint does not have
/// to discover `--ssd-streaming` from the engine's refusal to open it.
///
/// A missing or unreadable file is not our error to report: `ensure_model` has
/// already run, and the open that follows produces plank's own "no model at"
/// message. We simply decline to guess.
fn auto_enable_ssd_streaming(
    model_path: &Path,
    ctx: i32,
    engine: &mut crate::config::EngineTuning,
) {
    // The config carries the context size signed; a non-positive one is not a
    // real configuration, and reserving nothing for it is the right answer.
    let ctx = u32::try_from(ctx).unwrap_or(0);
    let model_bytes = std::fs::metadata(model_path).ok().map(|m| m.len());
    let ram_bytes = total_ram_bytes();
    let Some(budget) = decide_ssd_streaming(model_bytes, ram_bytes, ctx, engine.ssd_streaming)
    else {
        return;
    };
    engine.ssd_streaming = true;
    eprintln!(
        "note: SSD streaming enabled automatically (model {} exceeds the {} resident budget: {}% \
         of {} RAM minus {} for ctx={ctx})",
        gib(model_bytes.unwrap_or(0)),
        gib(budget),
        SSD_STREAMING_RAM_PERCENT,
        gib(ram_bytes.unwrap_or(0)),
        gib(context_reserve_bytes(ctx)),
    );
}

/// Total physical RAM in bytes: `sysctl hw.memsize` on macOS, else
/// [`crate::platform::physical_memory`].
///
/// `None` when it cannot be determined.
#[must_use]
pub fn total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: hw.memsize returns a u64; `mem`/`len` are valid out-params
        // and the name is a NUL-terminated C string.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut mem).cast(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(mem)
    }
    #[cfg(not(target_os = "macos"))]
    {
        crate::platform::physical_memory()
    }
}

/// Renders a byte count the way the engine prints sizes: binary GiB, 2 decimals.
fn gib(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let g = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    format!("{g:.2} GiB")
}

/// Turns speculative decoding off for a family that has no `DSpark` drafter,
/// returning whether the caller should skip companion resolution entirely.
///
/// V4 is the only family the engine implements `DSpark` for (`refs/ds4/docs/MODELS.md`
/// at bd66c40); it refuses to open a V4.1 checkpoint at all when a draft model
/// is attached. A companion the *user* named is left alone: they asked for it,
/// so the engine's own refusal is the right answer, not a silent downgrade.
fn drop_dspark_for_family(
    family: crate::gguf::ModelFamily,
    engine: &mut crate::config::EngineTuning,
) -> bool {
    if family == crate::gguf::ModelFamily::Ds4 {
        return false;
    }
    if engine.mtp && !engine.mtp_path_explicit {
        engine.mtp = false;
        engine.mtp_strict = false;
        eprintln!(
            "note: speculative decoding disabled (DSpark is not implemented for DeepSeek V4.1 Flash)"
        );
    }
    true
}

/// Download URL and size of the selected engine's `main`, when plank manages
/// that file, from `lookup` (the catalog's `main` entry, in practice), or the
/// local layer's `url` for a `main` given as a `path` (size unknown).
///
/// Only a managed engine's own `main` path, or a local path the user paired
/// with a url, is ever offered: a bare `--model` path that does not exist is
/// the user's own file, and offering a download for any missing path meant a
/// mistyped path proposed fetching hundreds of GB into the wrong slot.
fn main_offer_with(
    sel: &crate::engines::Selection,
    lookup: impl FnOnce() -> Option<(String, Option<u64>)>,
) -> Option<(String, Option<u64>)> {
    if !sel.managed_main {
        return sel.urls.get("main").map(|u| (u.clone(), None));
    }
    lookup()
}

/// Ensures the selected engine's `main` exists, offering to download it from
/// the catalog if missing.
///
/// # Errors
/// Returns an error string when the file is not a managed engine's `main`,
/// when the user declines, when stdin is not a terminal (so no prompt is
/// possible), or when the download fails.
pub fn ensure_model(sel: &crate::engines::Selection) -> Result<(), String> {
    let path = sel.main.as_path();
    if path.exists() {
        // Upgrades are the manifest's business (`check_manifest_at_startup`),
        // and they happen in the background rather than as a blocking prompt
        // before the engine loads. No catalog load needed for this path.
        return Ok(());
    }
    let mut warn = Vec::new();
    ensure_model_in(
        &crate::engines::load(&mut warn),
        sel,
        std::io::stdin().is_terminal(),
    )
}

/// [`ensure_model`] against an explicit catalog and an injected TTY-ness, so a
/// test never reads the real `~/.plank` and never blocks on stdin.
///
/// # Errors
/// Same as [`ensure_model`].
pub fn ensure_model_in(
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
    is_tty: bool,
) -> Result<(), String> {
    ensure_model_in_with(catalog, sel, is_tty, content_length)
}

/// [`ensure_model_in`] against an injected size probe, so a test never makes
/// a real network call.
///
/// # Errors
/// Same as [`ensure_model_in`].
fn ensure_model_in_with(
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
    is_tty: bool,
    probe: impl FnOnce(&str) -> Option<u64>,
) -> Result<(), String> {
    let path = sel.main.as_path();
    if path.exists() {
        return Ok(());
    }
    let offer = main_offer_with(sel, || role_offer_in(catalog, sel, "main"));
    let Some((url, bytes)) = offer else {
        return Err(format!(
            "no model at {}; pass --model <name|path> or download it first",
            path.display()
        ));
    };
    if !is_tty {
        return Err(if sel.managed_main {
            format!(
                "no model at {}; pass --model <name|path> or download it first",
                path.display()
            )
        } else {
            format!(
                "no model at {}; run plank in a terminal to download it from {url}, or put the file at that path",
                path.display()
            )
        });
    }
    let bytes = bytes.or_else(|| probe(&url));
    let Some(bytes) = bytes else {
        return Err(format!(
            "cannot download {url}: the server does not report a size; download it to {} yourself",
            path.display()
        ));
    };
    let bytes = Some(bytes);
    let label = sel.id.map_or("the model", |id| id.as_str());
    // A leftover .part file means a previous download can be resumed.
    let resuming = partial_bytes(path) > 0;
    eprintln!("No model found at {}.", path.display());
    if resuming {
        eprintln!(
            "A partial download exists ({:.1} GB); plank can resume it from:",
            gb(partial_bytes(path))
        );
    } else {
        eprintln!("plank can download {label} ({}) from:", size_text(bytes, 0));
    }
    eprintln!("  {url}");
    eprint!(
        "{} it now? [Y/n] ",
        if resuming { "Resume" } else { "Download" }
    );
    io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|e| e.to_string())?;
    // Default to yes: Enter (empty) accepts.
    if matches!(answer.trim(), "n" | "N" | "no") {
        return Err(
            "no model available; re-run with --model <name|path> or download it".to_string(),
        );
    }
    download(&url, path)
}

/// Size of the partial download alongside `dest`, or 0 if none.
fn partial_bytes(dest: &Path) -> u64 {
    std::fs::metadata(dest.with_extension("part")).map_or(0, |m| m.len())
}

/// Path of the sidecar that records which URL a `.part` was downloaded from,
/// so a stale `.part` from a different source (or a previous build) is detected
/// and discarded rather than appended to or renamed into place.
fn part_url_path(dest: &Path) -> PathBuf {
    dest.with_extension("part.url")
}

/// Returns `true` if a `.part` exists and its recorded source URL matches
/// `url`. Returns `false` if there is no `.part`, no sidecar, or a mismatch.
fn part_matches_url(dest: &Path, url: &str) -> bool {
    let part = dest.with_extension("part");
    if !part.exists() {
        return false;
    }
    std::fs::read_to_string(part_url_path(dest)).is_ok_and(|recorded| recorded.trim() == url)
}

/// Discards a stale `.part` and its sidecar so the next download starts fresh.
fn discard_stale_part(dest: &Path) {
    let _ = std::fs::remove_file(dest.with_extension("part"));
    let _ = std::fs::remove_file(part_url_path(dest));
}

/// The files of `sel` that are not on disk, as `(url, destination)`, `main`
/// first so the model lands before its companions.
///
/// # Errors
/// When a missing file has nowhere to come from (a local `path` with no `url`).
pub fn missing_roles(
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
    exists: &dyn Fn(&Path) -> bool,
) -> Result<Vec<(String, PathBuf)>, String> {
    let roles = [
        ("main", Some(&sel.main)),
        ("mtp", sel.mtp.as_ref()),
        ("vision", sel.vision.as_ref()),
    ];
    let mut out = Vec::new();
    for (role, path) in roles {
        let Some(path) = path.filter(|p| !exists(p)) else {
            continue;
        };
        let Some((url, _)) = role_offer_in(catalog, sel, role) else {
            return Err(format!(
                "no {role} file at {} and no url to fetch it from",
                path.display()
            ));
        };
        out.push((url, path.clone()));
    }
    Ok(out)
}

/// Downloads every missing file of `sel` through the download screen, with no
/// consent prompt: the engine menu's pick is the consent.
///
/// # Errors
/// As [`missing_roles`], or the first download that fails or is cancelled. A
/// cancelled download leaves its `.part` for the next attempt to resume.
pub fn install_engine_in(
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
) -> Result<(), String> {
    for (url, dest) in missing_roles(catalog, sel, &|p| p.exists())? {
        download(&url, &dest)?;
    }
    Ok(())
}

/// How the launch-time wait for an engine's download ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    /// Every file of the engine is installed.
    Installed,
    /// The user left the wait; the background helper keeps downloading.
    Detached,
}

/// What the helper's published state means for the engine being waited on.
#[derive(Debug, Clone, PartialEq, Eq)]
enum WaitStep {
    /// Nothing to show for this engine yet.
    Starting,
    /// Artifact `index` of `of` holds `done` of its `total` bytes.
    Progress {
        done: u64,
        total: u64,
        index: usize,
        of: usize,
    },
    /// The whole set is verified and staged.
    Staged,
    /// The helper gave up, saying why.
    Failed(String),
    /// The helper stopped on request.
    Cancelled,
}

/// What the wait should do next.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Move {
    /// Keep waiting.
    Wait,
    /// The set is staged: install it.
    Install,
    /// Stop waiting with this error.
    Fail(String),
}

/// What the wait screen ended on, before any install.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Waited {
    Staged,
    Detached,
}

/// Installs `set`'s complete staged set, when one is waiting and no helper
/// is running, so a launch whose engine finished downloading in the
/// background starts on it rather than offering to download it again.
///
/// # Errors
/// As [`crate::downloader::swap_staged_in`]: a rename of a verified artifact
/// failed.
pub fn install_staged_in(root: &Path, set: crate::manifest::EngineId) -> Result<bool, String> {
    if crate::downloader::running_in(root) {
        return Ok(false);
    }
    crate::downloader::swap_staged_in(root, set).map(|v| v.is_some())
}

/// Reads the helper's `state` as far as the download of `set` goes. Another
/// engine's state, or none yet, says nothing about this one.
fn wait_step(state: Option<&crate::downloader::State>, set: &str) -> WaitStep {
    use crate::downloader::Phase;
    let Some(st) = state.filter(|s| s.set == set) else {
        return WaitStep::Starting;
    };
    match st.phase {
        Phase::Rehashing | Phase::Downloading | Phase::Verifying => WaitStep::Progress {
            done: st.done_bytes,
            total: st.total_bytes,
            index: st.index,
            of: st.of,
        },
        Phase::Staged => WaitStep::Staged,
        Phase::Failed => WaitStep::Failed(
            st.error
                .clone()
                .unwrap_or_else(|| "download failed".to_owned()),
        ),
        Phase::Cancelled => WaitStep::Cancelled,
        Phase::Unknown => WaitStep::Starting,
    }
}

/// The wait's next move for `set`, from the helper's persisted `state`
/// (whatever its age), whether a helper holds the lock (`alive`), whether the
/// start-up grace period is over, and whether `set`'s staged manifest exists.
///
/// The helper exits once it has staged everything, so a dead helper is
/// normal at the end: its last state, or failing that the staged manifest
/// (written before that state, and the swap's own proof of a complete set),
/// says whether it finished. A dead helper with neither is a crash, and is
/// reported rather than waited on forever.
fn next_move(
    state: Option<&crate::downloader::State>,
    set: &str,
    alive: bool,
    grace_over: bool,
    staged: bool,
    log: &Path,
) -> Move {
    if let Some(other) = state.filter(|s| alive && !s.set.is_empty() && s.set != set) {
        return Move::Fail(another_download(&other.set));
    }
    match wait_step(state, set) {
        WaitStep::Staged => Move::Install,
        WaitStep::Failed(e) => Move::Fail(e),
        WaitStep::Cancelled => Move::Fail("download cancelled".to_owned()),
        WaitStep::Starting | WaitStep::Progress { .. } => {
            if alive || !grace_over {
                Move::Wait
            } else if staged {
                Move::Install
            } else {
                let why = state
                    .filter(|s| s.set == set)
                    .and_then(|s| s.error.as_deref())
                    .map_or_else(String::new, |e| format!(" ({e})"));
                Move::Fail(format!(
                    "the downloader stopped before finishing{why}; see {}",
                    log.display()
                ))
            }
        }
    }
}

/// The refusal when the one helper a machine runs is busy with `other`.
fn another_download(other: &str) -> String {
    format!("another download ({other}) is in progress; let it finish or cancel it, then try again")
}

/// Bytes of the whole set on disk, and the set's total, when artifact
/// `index` (1-based, in the helper's role order) holds `done` bytes.
fn set_progress(manifest: &crate::manifest::Manifest, index: usize, done: u64) -> (u64, u64) {
    let sizes: Vec<u64> = crate::engines::ROLES
        .iter()
        .filter_map(|r| manifest.files.get(*r).map(|f| f.bytes))
        .collect();
    let total = sizes.iter().sum();
    let at = index.saturating_sub(1).min(sizes.len());
    let before: u64 = sizes[..at].iter().sum();
    let current = sizes.get(at).map_or(0, |b| done.min(*b));
    (before + current, total)
}

/// The engine the background helper is fetching right now and how far along
/// the whole set is, in percent.
#[must_use]
pub fn downloading_in(root: &Path, catalog: &crate::engines::Catalog) -> Option<(String, u8)> {
    let st = crate::downloader::live_state_in(root)?;
    let WaitStep::Progress {
        done, total, index, ..
    } = wait_step(Some(&st), &st.set)
    else {
        return None;
    };
    let (done, total) = catalog
        .get(&st.set)
        .and_then(crate::engines::EngineEntry::to_manifest)
        .map_or((done, total), |m| set_progress(&m, index, done));
    let percent = (100 * done).checked_div(total).unwrap_or(0).min(100);
    Some((st.set, u8::try_from(percent).unwrap_or(100)))
}

/// Fetches every missing file of `sel` and waits for it: a managed engine
/// through the detached background helper, a local engine's `path`+`url`
/// roles through the foreground download.
///
/// # Errors
/// As [`missing_roles`]; another engine already downloading; the helper
/// failing, being cancelled or dying without staging; or a failed install.
pub fn start_and_wait_in(
    root: &Path,
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
) -> Result<WaitOutcome, String> {
    start_and_wait_with(
        root,
        catalog,
        sel,
        &crate::downloader::launch_helper,
        &wait_screen,
        &install_engine_in,
    )
}

type Launch<'a> = &'a dyn Fn(crate::manifest::EngineId) -> Result<(), String>;
type Wait<'a> = &'a dyn Fn(
    &Path,
    crate::manifest::EngineId,
    &crate::manifest::Manifest,
) -> Result<Waited, String>;
type Foreground<'a> =
    &'a dyn Fn(&crate::engines::Catalog, &crate::engines::Selection) -> Result<(), String>;

fn start_and_wait_with(
    root: &Path,
    catalog: &crate::engines::Catalog,
    sel: &crate::engines::Selection,
    launch: Launch<'_>,
    wait: Wait<'_>,
    foreground: Foreground<'_>,
) -> Result<WaitOutcome, String> {
    let missing = missing_roles(catalog, sel, &|p| p.exists())?;
    if missing.is_empty() {
        return Ok(WaitOutcome::Installed);
    }
    let managed = sel
        .id
        .and_then(|id| Some((id, catalog.get(id.as_str())?.to_manifest()?)));
    // A managed engine whose main is on disk is installed: its missing
    // companions are fetched at load by `ensure_side_artifacts`, as on the
    // launch path. The helper only knows the full manifest, so starting it
    // here would re-fetch the main into staging.
    if managed.is_some() && sel.main.exists() {
        return Ok(WaitOutcome::Installed);
    }
    if let Some((id, manifest)) = managed {
        let running = crate::downloader::running_in(root);
        let ready = !running && crate::downloader::swap_staged_in(root, id)?.is_some();
        if !ready {
            if running {
                // One helper per machine: attach when it is fetching this
                // engine, refuse when it is busy with another.
                if let Some(st) = crate::downloader::read_state_in(root)
                    .filter(|s| !s.set.is_empty() && s.set != id.as_str())
                {
                    return Err(another_download(&st.set));
                }
            } else {
                // The last state of a helper that is gone (a failure, a
                // cancel) belongs to that run, not to the one starting now.
                let _ = std::fs::remove_file(crate::downloader::state_path_in(root));
                crate::downloader::spawn_detached_in(root, id, &manifest, launch)?;
            }
            match wait(root, id, &manifest)? {
                Waited::Detached => return Ok(WaitOutcome::Detached),
                Waited::Staged => {
                    if crate::downloader::swap_staged_in(root, id)?.is_none() {
                        return Err(format!(
                            "the download of {id} finished but nothing complete was staged; see {}",
                            crate::downloader::log_path_in(root).display()
                        ));
                    }
                }
            }
        }
    }
    // A local engine's `path`+`url` roles have no manifest for the helper:
    // those, and only those, still download in the foreground.
    if !missing_roles(catalog, sel, &|p| p.exists())?.is_empty() {
        foreground(catalog, sel)?;
    }
    Ok(WaitOutcome::Installed)
}

/// Downloads `url` to `dest` via `ureq`, showing the animated progress bar.
fn download(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let part = dest.with_extension("part");
    let total = content_length(url);

    // A .part from a different URL (e.g. a previous build, or a different model)
    // must not be appended to or renamed into place. Discard it and start fresh.
    if partial_bytes(dest) > 0 && !part_matches_url(dest, url) {
        discard_stale_part(dest);
    }

    // Record the source URL so a future resume can verify provenance.
    let _ = std::fs::write(part_url_path(dest), url);

    // A .part that already matches the full size just needs the final rename
    // (e.g. a previous run died between finishing the body and renaming).
    if total.is_some_and(|t| t > 0 && partial_bytes(dest) == t) {
        std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(part_url_path(dest));
        finish(dest);
        eprintln!("Model ready at {}.", dest.display());
        return Ok(());
    }

    // The transfer runs on a worker thread appending to the .part file; the
    // UI thread watches the file size and flips `cancel` to stop the worker.
    let cancel = Arc::new(AtomicBool::new(false));
    let worker = spawn_fetch(url.to_string(), part.clone(), Arc::clone(&cancel));

    // Drive the progress on a Ratatui alternate screen so it repaints in place
    // in every terminal (including block-based ones like Warp).
    let mut terminal = ratatui::init();
    let result = run_ui(&mut terminal, &worker, &cancel, &part, total);
    ratatui::restore();
    // Never leave the worker running if the UI aborted.
    cancel.store(true, Ordering::Relaxed);
    let joined = worker.join().map_err(|_| "download thread panicked")?;
    result?;
    joined?;

    // A body that ends early reads as a clean EOF, so a short .part would be
    // renamed into place and only fail much later, deep in the model loader.
    // Leave the .part alone: a re-run resumes it.
    if let Some(expected) = total.filter(|t| *t > 0) {
        let got = partial_bytes(dest);
        if got != expected {
            return Err(format!(
                "download incomplete: {:.1} of {:.1} GB. Re-run plank to resume.",
                gb(got),
                gb(expected)
            ));
        }
    } else {
        // No content-length: the server did not report a size, so a clean EOF
        // is not proof of completeness. Refuse to rename rather than ship a
        // truncated model that will fail deep in the loader.
        return Err(
            "download incomplete: server reported no content length. Re-run plank to retry."
                .to_string(),
        );
    }
    std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(part_url_path(dest));
    finish(dest);
    eprintln!("Model ready at {}.", dest.display());
    Ok(())
}

/// Celebratory sounds, best first.
///
/// `Tada` is the one to play, but Apple dropped it from `/System/Library/Sounds`
/// in recent macOS, so the list falls through to the nearest survivors rather
/// than going silent on a machine that never had it.
#[cfg(any(target_os = "macos", test))]
const TADA_SOUNDS: [&str; 3] = ["Tada", "Hero", "Glass"];

/// Where macOS keeps sounds: the user's own first, then the system's.
#[cfg(target_os = "macos")]
fn sound_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join("Library/Sounds"));
    }
    dirs.push(PathBuf::from("/System/Library/Sounds"));
    dirs
}

/// First of `names` that exists under any of `dirs`, in preference order.
///
/// Names are tried outermost so a user's own `Tada.aiff` beats a system
/// fallback, rather than whichever directory happens to come first.
#[cfg(any(target_os = "macos", test))]
fn find_sound(names: &[&str], dirs: &[PathBuf]) -> Option<PathBuf> {
    names.iter().find_map(|name| {
        dirs.iter()
            .map(|dir| dir.join(format!("{name}.aiff")))
            .find(|path| path.is_file())
    })
}

/// Plays the completion sound. Best-effort and detached — a download that
/// finished is not worth failing over a missing audio player.
#[cfg(target_os = "macos")]
fn play_tada() {
    let Some(path) = find_sound(&TADA_SOUNDS, &sound_dirs()) else {
        return;
    };
    let _ = std::process::Command::new("/usr/bin/afplay")
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// No system sound library to draw on off macOS.
#[cfg(not(target_os = "macos"))]
fn play_tada() {}

/// Marks a finished download: sounds the fanfare.
///
/// It used to also write a `.source` stamp naming the repo file the model came
/// from, which was how a bumped `FILE` constant became visible to someone who
/// already had a model. The manifest replaced that entirely: each engine's
/// `~/.plank/engines/<engine>.installed.json` records its whole installed set
/// by version, so a per-file stamp has nothing left to say.
fn finish(dest: &Path) {
    let _ = dest;
    play_tada();
}

/// Spawns the worker thread that streams `url` into `part`, resuming if possible.
fn spawn_fetch(
    url: String,
    part: PathBuf,
    cancel: Arc<AtomicBool>,
) -> JoinHandle<Result<(), String>> {
    std::thread::spawn(move || fetch(&url, &part, &cancel))
}

/// Streams `url` into `part` with an HTTP Range resume of any existing bytes.
fn fetch(url: &str, part: &Path, cancel: &AtomicBool) -> Result<(), String> {
    let offset = std::fs::metadata(part).map_or(0, |m| m.len());
    let mut request = ureq::get(url);
    if offset > 0 {
        request = request.header("Range", format!("bytes={offset}-"));
    }
    let mut response = request
        .call()
        .map_err(|e| format!("download failed: {e}"))?;

    // 206 means the server honored the resume; anything else restarts from zero.
    let mut file = if offset > 0 && response.status().as_u16() == 206 {
        OpenOptions::new()
            .append(true)
            .open(part)
            .map_err(|e| e.to_string())?
    } else {
        File::create(part).map_err(|e| e.to_string())?
    };

    let mut reader = response.body_mut().as_reader();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("download cancelled".to_string());
        }
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(());
        }
        file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
    }
}

/// Rows the message/gauge/stats block always keeps: message, gauge, stats,
/// the two spacers between them, and the hint under the stats.
const PROGRESS_ROWS: u16 = 6;
/// Rows taken by one of the rules bracketing the playfield.
const RULE_ROWS: u16 = 1;
/// Both rules together: one above the field, one below it.
const RULES_ROWS: u16 = RULE_ROWS * 2;
/// Frame budget while the game is up; the ball needs far more than the 250 ms
/// a gauge is happy with.
const GAME_FRAME_MS: u64 = 16;
/// Frame budget with no game on screen — a gauge and a slowly rotating message
/// do not justify spinning.
const IDLE_FRAME_MS: u64 = 250;
/// How long each rotating message stays up. Long enough to actually read it:
/// the list runs to 200 lines and the download to hours, so there is no need
/// to hurry through them.
const MESSAGE_DWELL: Duration = Duration::from_secs(9);

/// Where each piece of the download screen goes.
///
/// The progress block always gets its rows; the playfield takes everything
/// left over, so the field grows with the terminal. Below [`arcade::MIN_W`] x
/// [`arcade::MIN_H`], or once the game has been closed, the screen is just the
/// message, gauge and stats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Screen {
    /// The rules bracketing the playfield, above and below.
    rule_top: Option<Rect>,
    rule_bottom: Option<Rect>,
    game: Option<Rect>,
    message: Rect,
    gauge: Rect,
    stats: Rect,
    /// How to leave, on the wait for the background helper; blank otherwise.
    hint: Rect,
}

/// Splits `area`, giving the playfield whatever the progress block does not
/// need. `show_game` is false once the user has closed the game.
fn layout(area: Rect, show_game: bool) -> Screen {
    let avail = area.height.saturating_sub(PROGRESS_ROWS);
    let game_h = if show_game && playable(area.height, area.width) {
        // Two rows go to the rules bracketing the playfield.
        avail - RULES_ROWS
    } else {
        0
    };
    let rule_h = if game_h > 0 { RULE_ROWS } else { 0 };

    let rows = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(rule_h), // rule above the playfield
        Constraint::Length(game_h),
        Constraint::Length(rule_h), // rule below it
        Constraint::Length(1),      // message
        Constraint::Length(1),      // spacer
        Constraint::Length(1),      // gauge
        Constraint::Length(1),      // spacer
        Constraint::Length(1),      // stats
        Constraint::Length(1),      // hint
        Constraint::Fill(1),
    ])
    .split(area);

    Screen {
        rule_top: (rule_h > 0).then(|| rows[1]),
        game: (game_h > 0).then(|| rows[2]),
        rule_bottom: (rule_h > 0).then(|| rows[3]),
        message: rows[4],
        gauge: rows[6],
        stats: rows[8],
        hint: rows[9],
    }
}

/// Whether a terminal of `rows` x `cols` has room for the playfield once the
/// progress block has taken its share.
fn playable(rows: u16, cols: u16) -> bool {
    cols >= arcade::MIN_W && rows.saturating_sub(PROGRESS_ROWS + RULES_ROWS) >= arcade::MIN_H
}

/// What a key press asks the download screen to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    /// Abort the transfer.
    Cancel,
    /// Put the game away, leaving the bare progress screen.
    CloseGame,
    /// Not ours — hand it to the game.
    Play,
}

/// Classifies a key press.
///
/// Esc is staged: it closes the game first and only cancels once the game is
/// already gone, so reaching for it mid-rally cannot lose you an 87 GB
/// download by accident. `q` and Ctrl-C stay immediate — someone typing those
/// means it.
fn classify(key: KeyEvent, game_open: bool) -> Action {
    if matches!(key.code, KeyCode::Char('q'))
        || (matches!(key.code, KeyCode::Char('c')) && key.modifiers.contains(KeyModifiers::CONTROL))
    {
        return Action::Cancel;
    }
    if key.code == KeyCode::Esc {
        return if game_open {
            Action::CloseGame
        } else {
            Action::Cancel
        };
    }
    Action::Play
}

/// Runs the full-screen download UI until the worker finishes or the user cancels.
fn run_ui(
    terminal: &mut ratatui::DefaultTerminal,
    worker: &JoinHandle<Result<(), String>>,
    cancel: &AtomicBool,
    part: &Path,
    total: Option<u64>,
) -> Result<(), String> {
    let start = Instant::now();
    // Bytes already on disk: the baseline a resumed download measures from.
    let done = std::fs::metadata(part).map_or(0, |m| m.len());
    screen_loop(
        terminal,
        &mut || {
            // The caller joins the worker and surfaces its error, if any.
            let finished = worker.is_finished().then_some(());
            Ok((Progress::of_part(part, total, start, done), finished))
        },
        || {
            cancel.store(true, Ordering::Relaxed);
            Err("download cancelled".to_string())
        },
    )
}

/// What one tick of a download screen found: the numbers to draw, and the
/// result to end with once there is one.
type Tick<T> = Result<(Progress, Option<T>), String>;

/// The download screen's loop, shared by the foreground download and the wait
/// on the background helper: `tick` supplies the numbers each frame and ends
/// the screen (after one last frame) when it returns a result; `on_cancel` is
/// what `q`, Ctrl-C, or Esc with the game closed mean.
fn screen_loop<T>(
    terminal: &mut ratatui::DefaultTerminal,
    tick: &mut dyn FnMut() -> Tick<T>,
    on_cancel: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let mut msg = 0usize;
    let mut last_rotate = Instant::now();

    // The wait is long enough to deserve a game. It advances only through the
    // measured delta below, never its own clock — see `crate::arcade`. `None`
    // once the user has closed it with Esc.
    let mut game = Some(Breakout::new(seed()));
    let mut last_frame = Instant::now();
    loop {
        let (progress, ended) = tick()?;
        if let Some(result) = ended {
            let _ = terminal.draw(|f| draw(f, game.as_ref(), &progress, msg));
            return Ok(result);
        }
        // The poll timeout paces the frames: fast enough for a moving ball
        // while one is on screen, unhurried once the game is closed or the
        // terminal is too small for it and there is only a gauge to repaint.
        let size = terminal
            .size()
            .map_or((24u16, 80u16), |s| (s.height, s.width));
        let frame_ms = if game.is_some() && playable(size.0, size.1) {
            GAME_FRAME_MS
        } else {
            IDLE_FRAME_MS
        };
        if event::poll(Duration::from_millis(frame_ms)).map_err(|e| e.to_string())?
            && let Ok(Event::Key(k)) = event::read()
            && k.kind == KeyEventKind::Press
        {
            match classify(k, game.is_some()) {
                Action::Cancel => return on_cancel(),
                Action::CloseGame => game = None,
                Action::Play => {
                    if let Some(g) = game.as_mut() {
                        g.handle_key(k);
                    }
                }
            }
        }
        if last_rotate.elapsed() >= MESSAGE_DWELL {
            msg += 1;
            last_rotate = Instant::now();
        }
        let dt = last_frame.elapsed();
        last_frame = Instant::now();
        if let Some(g) = game.as_mut() {
            g.step(u64::try_from(dt.as_millis()).unwrap_or(u64::MAX));
        }
        let _ = terminal.draw(|f| draw(f, game.as_ref(), &progress, msg));
    }
}

/// How long a freshly started helper may take to take its lock and publish
/// before its absence counts as a crash.
const HELPER_GRACE: Duration = Duration::from_secs(10);
/// How often the wait screen re-reads the helper's state file and lock.
const WAIT_POLL: Duration = Duration::from_millis(250);

/// The wait on the background helper fetching `set`, on the download screen,
/// until the set is staged or the user leaves.
///
/// The terminal is restored on every exit path. Leaving (Esc with the game
/// closed, `q`, Ctrl-C) never writes the cancel flag: the helper keeps
/// downloading, and `/model cancel` is how to stop it.
fn wait_screen(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
) -> Result<Waited, String> {
    let mut terminal = ratatui::init();
    let result = wait_ui(&mut terminal, root, set, manifest);
    ratatui::restore();
    result
}

fn wait_ui(
    terminal: &mut ratatui::DefaultTerminal,
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
) -> Result<Waited, String> {
    let started = Instant::now();
    let log = crate::downloader::log_path_in(root);
    let staged_manifest = crate::manifest::staged_manifest_path_in(root, set);
    let (_, set_total) = set_progress(manifest, 0, 0);
    let mut shown = Progress {
        current: 0,
        total: (set_total > 0).then_some(set_total),
        done: 0,
        elapsed: 0.0,
        background: true,
    };
    // Where the rate is measured from: the first byte count seen while the
    // helper is actually streaming, so a resume's rehash of bytes already on
    // disk is not counted as fetched in no time.
    let mut baseline: Option<(u64, Instant)> = None;
    let mut last_poll: Option<Instant> = None;
    screen_loop(
        terminal,
        &mut || {
            if last_poll.is_some_and(|t| t.elapsed() < WAIT_POLL) {
                return Ok((shown, None));
            }
            last_poll = Some(Instant::now());
            let state = crate::downloader::read_state_in(root);
            if let WaitStep::Progress { done, index, .. } = wait_step(state.as_ref(), set.as_str())
            {
                let (current, _) = set_progress(manifest, index, done);
                let streaming = state
                    .as_ref()
                    .is_some_and(|s| s.phase == crate::downloader::Phase::Downloading);
                if baseline.is_none() && streaming {
                    baseline = Some((current, Instant::now()));
                }
                let (from, at) = baseline.unwrap_or((current, Instant::now()));
                shown = Progress {
                    current,
                    done: from,
                    elapsed: at.elapsed().as_secs_f64(),
                    ..shown
                };
            }
            match next_move(
                state.as_ref(),
                set.as_str(),
                crate::downloader::running_in(root),
                started.elapsed() >= HELPER_GRACE,
                staged_manifest.exists(),
                &log,
            ) {
                Move::Wait => Ok((shown, None)),
                Move::Install => Ok((shown, Some(Waited::Staged))),
                Move::Fail(e) => Err(e),
            }
        },
        || Ok(Waited::Detached),
    )
}

/// A seed for the download screen's game, from the wall clock.
fn seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_secs() ^ u64::from(d.subsec_nanos()) << 20)
}

/// Paints the playfield into `area`: the game's glyphs, its scoreboard on the
/// bottom row, and any centered banner stamped over the middle.
///
/// Mirrors [`crate::tui::draw_arcade`], but into a sub-area rather than the
/// whole frame, and clamped so a stray coordinate cannot reach the gauge.
fn draw_game(frame: &mut Frame, game: &Breakout, area: Rect) {
    if area.height < 2 {
        return;
    }
    let play = Rect {
        height: area.height - 1,
        ..area
    };

    let buf = frame.buffer_mut();
    for g in game.glyphs(play.width, play.height) {
        if g.x >= play.width || g.y >= play.height {
            continue;
        }
        if let Some(cell) = buf.cell_mut(Position::new(play.x + g.x, play.y + g.y)) {
            let (r, gr, b) = g.color;
            cell.set_char(g.ch).set_fg(Color::Rgb(r, gr, b));
        }
    }

    if let Some(text) = game.banner() {
        let width = u16::try_from(text.chars().count()).unwrap_or(u16::MAX);
        let rect = Rect {
            x: play.x + play.width.saturating_sub(width + 2) / 2,
            y: play.y + play.height / 2,
            width: (width + 2).min(play.width),
            height: 1,
        };
        frame.render_widget(Clear, rect);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!(" {text} "),
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Rgb(255, 214, 120))
                    .add_modifier(Modifier::BOLD),
            ))),
            rect,
        );
    }

    let hud = Rect {
        y: area.y + area.height - 1,
        height: 1,
        ..area
    };
    frame.render_widget(
        Paragraph::new(game.hud())
            .style(Style::default().fg(Color::Indexed(245)))
            .alignment(Alignment::Center),
        hud,
    );
}

/// The numbers one download frame shows.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Progress {
    /// Bytes on disk now.
    current: u64,
    /// Bytes expected in all, when known.
    total: Option<u64>,
    /// Bytes already on disk when the rate started being measured: a resume
    /// must not count them as fetched in no time.
    done: u64,
    /// Seconds since `done` was measured.
    elapsed: f64,
    /// Whether the background helper is doing the download, so leaving the
    /// screen keeps it running and the screen says so.
    background: bool,
}

impl Progress {
    /// The foreground download's numbers: `part`'s size against `total`.
    fn of_part(part: &Path, total: Option<u64>, start: Instant, done: u64) -> Self {
        Self {
            current: std::fs::metadata(part).map_or(0, |m| m.len()),
            total,
            done,
            elapsed: start.elapsed().as_secs_f64(),
            background: false,
        }
    }
}

/// Draws one download frame: centered logo, red rotating message, gauge, stats.
fn draw(frame: &mut Frame, game: Option<&Breakout>, progress: &Progress, msg: usize) {
    let Progress {
        current,
        total,
        done,
        elapsed,
        background,
    } = *progress;
    // Only bytes fetched *this run* count toward the rate: on a resume the
    // file already holds `done` bytes, and charging those to zero elapsed time
    // reports a wild speed and a meaningless ETA.
    #[allow(clippy::cast_precision_loss)]
    let speed = if elapsed > 0.0 {
        current.saturating_sub(done) as f64 / elapsed / 1_000_000.0
    } else {
        0.0
    };

    let area = frame.area();
    let screen = layout(area, game.is_some());

    // Rules bracketing the playfield: the wall hangs from the top one, and
    // the bottom one closes the field off from the progress block.
    for row in [screen.rule_top, screen.rule_bottom].into_iter().flatten() {
        frame.render_widget(
            Paragraph::new("─".repeat(row.width as usize))
                .style(Style::default().fg(Color::Indexed(240))),
            row,
        );
    }

    if let (Some(row), Some(game)) = (screen.game, game) {
        draw_game(frame, game, row);
    }

    let red = Style::default().fg(Color::Red).add_modifier(Modifier::BOLD);
    let message = Paragraph::new(MESSAGES[msg % MESSAGES.len()])
        .style(red)
        .alignment(Alignment::Center);
    frame.render_widget(message, screen.message);

    // A centered, fixed-width gauge.
    let gauge_area = Layout::horizontal([
        Constraint::Fill(1),
        Constraint::Length(48),
        Constraint::Fill(1),
    ])
    .split(screen.gauge)[1];
    #[allow(clippy::cast_precision_loss)]
    let ratio = match total.filter(|t| *t > 0) {
        Some(t) => (current as f64 / t as f64).clamp(0.0, 1.0),
        None => 0.0,
    };
    let label = total.filter(|t| *t > 0).map_or_else(
        || "downloading...".to_string(),
        |_| format!("{:.1}%", ratio * 100.0),
    );
    let eta = total.and_then(|t| eta_secs(current, t, done, elapsed).map(format_eta));
    let eta_slot = eta
        .as_deref()
        .and_then(|text| eta_slot(gauge_area, ratio, &label, text));
    let gauge = Gauge::default()
        .gauge_style(Style::default().fg(Color::Red).bg(Color::Indexed(238)))
        .ratio(ratio)
        .label(label);
    frame.render_widget(gauge, gauge_area);

    // The ETA rides in the unfilled part of the bar. It is painted over the
    // gauge, so it keeps the gauge's own unfilled background.
    if let (Some(slot), Some(text)) = (eta_slot, eta) {
        frame.render_widget(
            Paragraph::new(text)
                .alignment(Alignment::Center)
                .style(Style::default().fg(Color::Gray).bg(Color::Indexed(238))),
            slot,
        );
    }

    let stats_line = Paragraph::new(stats_text(current, total, speed))
        .style(Style::default().fg(Color::DarkGray))
        .alignment(Alignment::Center);
    frame.render_widget(stats_line, screen.stats);

    if background {
        frame.render_widget(
            Paragraph::new(leave_hint(game.is_some()))
                .style(Style::default().fg(Color::DarkGray))
                .alignment(Alignment::Center),
            screen.hint,
        );
    }
}

/// The stats line under the gauge.
fn stats_text(current: u64, total: Option<u64>, speed: f64) -> String {
    let amount = |b: u64| crate::enginefit::human_bytes(b, 1000);
    let sizes = match total {
        Some(t) => {
            let (c, t) = (amount(current), amount(t));
            // One unit when both share it: `1.5 / 87.2 GB`.
            match (c.rsplit_once(' '), t.rsplit_once(' ')) {
                (Some((cv, cu)), Some((_, tu))) if cu == tu => format!("{cv} / {t}"),
                _ => format!("{c} / {t}"),
            }
        }
        None => amount(current),
    };
    format!("{sizes}   {speed:.0} MB/s")
}

/// How to leave the wait screen with the download still running.
fn leave_hint(game_open: bool) -> &'static str {
    if game_open {
        "Esc closes the game, Esc again or q leaves the download running in the background"
    } else {
        "Esc or q leaves the download running in the background"
    }
}

/// Seconds left, from the rate achieved so far.
///
/// `done` is what was already on disk when this run started — a resumed
/// download must not count those bytes as progress, or the first frames report
/// an enormous rate and an ETA of nothing. `None` until there is enough of a
/// sample to divide by.
fn eta_secs(current: u64, total: u64, done: u64, elapsed: f64) -> Option<f64> {
    let fetched = current.checked_sub(done)?;
    let left = total.checked_sub(current)?;
    if elapsed <= 0.5 || fetched == 0 || left == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let rate = fetched as f64 / elapsed;
    #[allow(clippy::cast_precision_loss)]
    let secs = left as f64 / rate;
    secs.is_finite().then_some(secs)
}

/// Renders seconds as a compact "time left", coarsening as it grows.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_eta(secs: f64) -> String {
    let secs = secs.clamp(0.0, f64::from(u32::MAX)) as u64;
    match (secs / 3600, (secs % 3600) / 60, secs % 60) {
        (0, 0, s) => format!("{s}s left"),
        (0, m, s) => format!("{m}m {s}s left"),
        (h, m, _) => format!("{h}h {m}m left"),
    }
}

/// Where the ETA goes inside the bar, or `None` when it will not fit.
///
/// It is centered in the unfilled span, but never over the percent label the
/// gauge centers on the whole bar — so the usable room is what is left to the
/// right of that label. As the bar fills, that room shrinks; once it is too
/// narrow the ETA is dropped rather than clipped.
fn eta_slot(bar: Rect, ratio: f64, label: &str, text: &str) -> Option<Rect> {
    let text_w = u16::try_from(text.chars().count()).ok()?;
    let label_w = u16::try_from(label.chars().count()).ok()?;

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let filled = (ratio.clamp(0.0, 1.0) * f64::from(bar.width)).round() as u16;
    let label_end = bar.x + (bar.width.saturating_sub(label_w)) / 2 + label_w;
    // One blank column of breathing room after each of them.
    let start = (bar.x + filled).max(label_end + 1);
    let end = bar.x + bar.width;

    let room = end.checked_sub(start)?;
    if room < text_w + 2 {
        return None;
    }
    Some(Rect {
        x: start + (room - text_w) / 2,
        y: bar.y,
        width: text_w,
        height: 1,
    })
}

/// Probes the total download size via a HEAD request.
fn content_length(url: &str) -> Option<u64> {
    let response = ureq::head(url).call().ok()?;
    response
        .headers()
        .get("content-length")?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// Bytes as gigabytes, shared with `downloader`'s user-facing text so the two
/// modules never format the same quantity two different ways.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1_000_000_000.0
}

/// The published engine catalog. Kept in the repo rather than on a release
/// asset so the artifact sets are reviewed in a pull request like any other
/// change.
#[cfg(not(test))]
const CATALOG_URL: &str =
    "https://raw.githubusercontent.com/aovestdipaperino/plank/main/engines.json";
/// Bounded timeout for the catalog fetch. Startup must never hang on the
/// network.
#[cfg(not(test))]
const MANIFEST_TIMEOUT_SECS: u64 = 3;
/// How often to ask whether a newer artifact set exists.
const MANIFEST_CHECK_INTERVAL_SECS: u64 = 24 * 60 * 60;
/// Records when the catalog was last fetched, beside the model.
const MANIFEST_CHECK_FILE: &str = "manifest-check";

/// Fetches the published catalog, bounded by [`MANIFEST_TIMEOUT_SECS`].
/// `None` on any failure — offline, timeout, HTTP error — so the caller stays
/// quiet.
#[cfg(not(test))]
fn fetch_catalog() -> Option<String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(MANIFEST_TIMEOUT_SECS)))
        .build()
        .new_agent();
    let mut resp = agent
        .get(CATALOG_URL)
        .header("User-Agent", concat!("plank/", env!("CARGO_PKG_VERSION")))
        .call()
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.body_mut().read_to_string().ok()
}

/// Test builds never touch the network.
#[cfg(test)]
fn fetch_catalog() -> Option<String> {
    None
}

/// Whether the 24-hour check window has elapsed under `root`, and records
/// that it has.
///
/// The timestamp is written whether or not anything comes of the check: a
/// startup prompt already declined must not reappear on the next launch.
fn check_due_in(root: &Path) -> bool {
    let path = root.join(MANIFEST_CHECK_FILE);
    let last = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| t.trim().parse::<u64>().ok());
    let now = crate::downloader::now_epoch();
    if last.is_some_and(|t| now.saturating_sub(t) < MANIFEST_CHECK_INTERVAL_SECS) {
        return false;
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&path, format!("{now}\n"));
    true
}

/// Where a manifest version the user declined (or that failed / was
/// cancelled) is recorded under `root`, so it is not silently re-offered.
fn declined_path_in(root: &Path) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join("declined")
}

/// The version most recently declined under `root`, if any.
fn read_declined_in(root: &Path) -> Option<u32> {
    std::fs::read_to_string(declined_path_in(root))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Records `version` as declined under `root`. Best-effort: a failure here
/// just means the offer may reappear, which is recoverable.
fn record_declined_in(root: &Path, version: u32) {
    let path = declined_path_in(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, format!("{version}\n"));
}

/// If the last background job ended in a failed hash check, or in a cancel
/// that discarded the partial files, records its version as declined.
///
/// The spec is explicit that automatic retry after a hash mismatch, or after
/// a Delete cancel, is out of scope: without this, the next `24h` check
/// window would silently restart the very download the user just stopped.
/// `/model download` remains the way to start it again on purpose.
///
/// A Keep cancel is deliberately excluded: its entire point is "stop now,
/// resume later", so it must not be treated as a decline — that is what
/// [`crate::downloader::cancelled_kept`] distinguishes.
///
/// The state file is terminal-phase evidence that outlives the run it
/// describes (so `/model status` can still report a failure or cancel after
/// the helper has exited), and this runs on every startup, well before
/// `decide` gets a chance to record a *newer* decline of its own. Without the
/// version guard, an old Delete-cancel's state would keep rewriting the
/// single-slot `declined` marker back down to its own version every startup,
/// silently un-declining any later version the user said no to: Delete-cancel
/// v4, later decline v5, and the next check overwrites `declined` from 5 back
/// to 4, so v5's prompt returns every 24 hours despite the user having
/// already said no. Never move the marker backwards.
fn note_last_run_outcome_in(root: &Path) {
    if let Some(state) = crate::downloader::read_state_in(root) {
        let declined = state.phase == crate::downloader::Phase::Failed
            || (state.phase == crate::downloader::Phase::Cancelled
                && !crate::downloader::cancelled_kept(&state));
        if declined && state.version >= read_declined_in(root).unwrap_or(0) {
            record_declined_in(root, state.version);
        }
    }
}

/// Whether an artifact of `kind` is present on disk under `root`.
fn artifact_installed_in(root: &Path, set: crate::manifest::EngineId, kind: &str) -> bool {
    crate::manifest::local_path_for_in(root, set, kind).is_some_and(|p| p.exists())
}

/// Prints the manifest's version transition and notes, then blocks for a
/// `[y/N]` answer. Only `y`/`Y`/`yes` accepts; anything else — including a
/// bare Enter — declines.
///
/// Mirrors the pre-manifest `offer_upgrade`'s prompt shape (commit 8d9ef82):
/// a 93 GB background transfer must not start unannounced, and the safe
/// default is no.
fn confirm_background_download(manifest: &crate::manifest::Manifest, from: u32) -> bool {
    eprintln!(
        "plank: a newer model is available (version {} → {}{}).",
        from,
        manifest.version,
        if manifest.notes.is_empty() {
            String::new()
        } else {
            format!(": {}", manifest.notes)
        }
    );
    eprint!("Download it in the background? [y/N] ");
    io::stderr().flush().ok();
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return false;
    }
    matches!(answer.trim(), "y" | "Y" | "yes")
}

/// The whole startup manifest flow, reading and writing state under `root`,
/// with the manifest fetch, the background spawn, and the interactive
/// confirmation injected so it can be exercised without a network, a real
/// detached process, or a real terminal.
///
/// `confirm` returns `None` when there is nobody to ask (no controlling
/// terminal) and `Some(accepted)` otherwise, folding the non-TTY gate and the
/// `[y/N]` prompt into one seam a test can answer deterministically.
///
/// Never fatal, and never blocking on anything but the interactive prompt
/// (itself gated on a real terminal). A model one release behind still works,
/// so every failure path here — offline, unparseable manifest, an unwritable
/// staging directory — leaves the existing model in place and returns.
fn check_manifest_at_startup_in(
    root: &Path,
    set: crate::manifest::EngineId,
    fetch: &dyn Fn() -> Option<String>,
    spawn: &dyn Fn(crate::manifest::EngineId, &crate::manifest::Manifest) -> Result<(), String>,
    confirm: &dyn Fn(&crate::manifest::Manifest, u32) -> Option<bool>,
) {
    // Anything a previous run verified gets installed first, before the engine
    // maps the model.
    match crate::downloader::swap_staged_in(root, set) {
        Ok(Some(version)) => eprintln!("plank: installed model manifest version {version}."),
        Ok(None) => {}
        Err(e) => eprintln!("plank: could not install the downloaded model: {e}"),
    }

    // A helper already at work needs no second opinion.
    if crate::downloader::running_in(root) {
        return;
    }
    if !check_due_in(root) {
        return;
    }
    note_last_run_outcome_in(root);
    // The fetched catalog refreshes the cache for the next launch's
    // selection; only the selected engine's entry is decided on here.
    let Some(remote) = fetch()
        .and_then(|t| crate::engines::update_cache_in(root, &t))
        .and_then(|cat| cat.get(set.as_str())?.to_manifest())
    else {
        return;
    };
    let installed = crate::manifest::read_at(&crate::manifest::installed_path_in(root, set));
    let size_of = |kind: &str| {
        let path = crate::manifest::local_path_for_in(root, set, kind)?;
        std::fs::metadata(path).map(|m| m.len()).ok()
    };
    match crate::manifest::decide(remote, installed.as_ref(), &crate::engines::ROLES, &size_of) {
        crate::manifest::Decision::UpToDate => {}
        crate::manifest::Decision::Adopt(m) => {
            // The files on disk are already this release; record that and say
            // nothing. Without this, every existing user is offered an 87 GB
            // re-download the day the manifest ships.
            let path = crate::manifest::installed_path_in(root, set);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, &m.raw);
        }
        crate::manifest::Decision::Offer { manifest, from } => {
            // First-run acquisition belongs to `ensure_model`, not the
            // manifest flow: with no installed manifest AND no model on disk,
            // starting a background download here would race the foreground
            // download `ensure_model` is about to start for the very same
            // file — nearly 2x the transfer for one first run. An `Adopt`
            // decision never reaches this arm, so it is unaffected.
            //
            // This must come before the job is written: a bare first run has
            // nothing to resume and `ensure_model` is about to fetch the
            // whole ~87 GB file itself, so recording a job here would let a
            // user who types `/model download` right after trigger a
            // redundant full background re-fetch of what the foreground
            // download just obtained (harmless once finished — it stages,
            // verifies and renames identical content — but exactly the race
            // this gate exists to avoid).
            if from == 0 && !artifact_installed_in(root, set, "main") {
                return;
            }
            // Recorded unconditionally from here on, before any further early
            // return below: this only writes the job file for `/model
            // download` to pick up later, it does not itself start anything
            // downloading (that still needs `spawn`, below). Without this, a
            // declined offer or a non-TTY run leaves no job on disk, so
            // `read_job_in` finds nothing and `/model download` answers "No
            // model download is pending" forever — the version becomes
            // permanently unreachable even though the user asked for it
            // explicitly.
            if let Err(e) = crate::downloader::write_job_in(root, set, &manifest) {
                eprintln!("plank: could not record the download job: {e}");
            }
            // Already declined (or the last attempt was cancelled or failed a
            // hash check): do not silently re-offer. `/model download` is how
            // the user restarts it on purpose.
            if read_declined_in(root) == Some(manifest.version) {
                return;
            }
            // A 93 GB transfer must not start unannounced, and there is no
            // one to ask on a piped or headless run.
            let Some(accepted) = confirm(&manifest, from) else {
                return;
            };
            if !accepted {
                record_declined_in(root, manifest.version);
                return;
            }
            match spawn(set, &manifest) {
                Ok(()) => {
                    eprintln!(
                        "plank: downloading it in the background. Alt-M or /model to cancel."
                    );
                }
                Err(e) => eprintln!("plank: could not start the background download: {e}"),
            }
        }
    }
}

/// The engine the startup check manages for `sel`, or `None` when plank
/// does not manage its `main` file.
///
/// A bare `--model` path is the user's own file, and so is an engine `main`
/// the user pointed elsewhere: plank neither upgrades nor replaces either.
fn managed_id(sel: &crate::engines::Selection) -> Option<crate::manifest::EngineId> {
    sel.id.filter(|_| sel.managed_main)
}

/// [`check_manifest_at_startup`] with `root`, `fetch`, `spawn` and `confirm`
/// injected, so a test can drive the `managed_id` short-circuit end to end
/// without touching the real `~/.plank` or a network.
fn check_manifest_at_startup_with(
    sel: &crate::engines::Selection,
    root: &Path,
    fetch: &dyn Fn() -> Option<String>,
    spawn: &dyn Fn(crate::manifest::EngineId, &crate::manifest::Manifest) -> Result<(), String>,
    confirm: &dyn Fn(&crate::manifest::Manifest, u32) -> Option<bool>,
) {
    let Some(id) = managed_id(sel) else {
        return;
    };
    check_manifest_at_startup_in(root, id, fetch, spawn, confirm);
}

/// Installs anything a previous run staged for the selected engine, then
/// checks the published catalog for a newer release of it. Never fatal.
pub fn check_manifest_at_startup(sel: &crate::engines::Selection) {
    check_manifest_at_startup_with(
        sel,
        &crate::manifest::plank_dir(),
        &fetch_catalog,
        &crate::downloader::spawn_detached,
        &real_confirm,
    );
}

/// The real confirmation: `None` when there is no controlling terminal to ask
/// (a piped or headless run), `Some(answer)` from the blocking `[y/N]` prompt
/// otherwise.
fn real_confirm(manifest: &crate::manifest::Manifest, from: u32) -> Option<bool> {
    if !std::io::stdin().is_terminal() {
        return None;
    }
    Some(confirm_background_download(manifest, from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::EngineId;

    fn two_role_catalog() -> crate::engines::Catalog {
        let mut w = Vec::new();
        crate::engines::parse(
            r#"{"version": 2, "engines": {"e": {"version": 1,
                "main": {"name": "m", "url": "https://h/m", "bytes": 10, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                "mtp": {"name": "t", "url": "https://h/t", "bytes": 5, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}}"#,
            crate::engines::Layer::Published,
            &mut w,
        )
        .unwrap()
    }

    #[test]
    fn missing_roles_lists_main_first_and_skips_present_files() {
        let root = std::path::Path::new("/r");
        let cat = two_role_catalog();
        let sel =
            crate::engines::resolve_in(root, &cat, crate::engines::Choice::Named("e")).unwrap();
        let all = missing_roles(&cat, &sel, &|_| false).unwrap();
        assert_eq!(
            all,
            vec![
                ("https://h/m".to_owned(), root.join("e.gguf")),
                ("https://h/t".to_owned(), root.join("e.mtp.gguf")),
            ]
        );
        let main = root.join("e.gguf");
        let rest = missing_roles(&cat, &sel, &|p| p == main).unwrap();
        assert_eq!(
            rest,
            vec![("https://h/t".to_owned(), root.join("e.mtp.gguf"))]
        );
    }

    #[test]
    fn missing_roles_refuses_a_file_it_cannot_fetch() {
        let mut w = Vec::new();
        let cat = crate::engines::parse(
            r#"{"engines": {"l": {"main": {"path": "/x/l.gguf"}}}}"#,
            crate::engines::Layer::Local,
            &mut w,
        )
        .unwrap();
        let sel = crate::engines::resolve_in(
            std::path::Path::new("/r"),
            &cat,
            crate::engines::Choice::Named("l"),
        )
        .unwrap();
        let err = missing_roles(&cat, &sel, &|_| false).unwrap_err();
        assert!(err.contains("/x/l.gguf"), "{err}");
    }

    fn a_state(set: &str, phase: crate::downloader::Phase) -> crate::downloader::State {
        crate::downloader::State {
            set: set.into(),
            pid: std::process::id(),
            version: 1,
            current: "main".into(),
            index: 1,
            of: 2,
            done_bytes: 4,
            total_bytes: 10,
            rate_bps: 0,
            phase,
            error: None,
            updated: crate::downloader::now_epoch(),
        }
    }

    #[test]
    fn wait_step_reads_only_this_engines_state() {
        use crate::downloader::Phase;
        assert_eq!(wait_step(None, "e"), WaitStep::Starting);
        assert_eq!(
            wait_step(Some(&a_state("other", Phase::Downloading)), "e"),
            WaitStep::Starting
        );
        let progress = WaitStep::Progress {
            done: 4,
            total: 10,
            index: 1,
            of: 2,
        };
        for phase in [Phase::Downloading, Phase::Rehashing, Phase::Verifying] {
            assert_eq!(wait_step(Some(&a_state("e", phase)), "e"), progress);
        }
        assert_eq!(
            wait_step(Some(&a_state("e", Phase::Staged)), "e"),
            WaitStep::Staged
        );
        let mut failed = a_state("e", Phase::Failed);
        failed.error = Some("sha256 mismatch".into());
        assert_eq!(
            wait_step(Some(&failed), "e"),
            WaitStep::Failed("sha256 mismatch".into())
        );
        failed.error = None;
        assert_eq!(
            wait_step(Some(&failed), "e"),
            WaitStep::Failed("download failed".into())
        );
        assert_eq!(
            wait_step(Some(&a_state("e", Phase::Cancelled)), "e"),
            WaitStep::Cancelled
        );
        assert_eq!(
            wait_step(Some(&a_state("e", Phase::Unknown)), "e"),
            WaitStep::Starting
        );
    }

    #[test]
    fn next_move_installs_fails_or_waits() {
        use crate::downloader::Phase;
        let log = Path::new("/r/downloads/log");
        let st = |p| Some(a_state("e", p));
        let staged = st(Phase::Staged);
        assert_eq!(
            next_move(staged.as_ref(), "e", false, true, true, log),
            Move::Install
        );
        let mut failed = a_state("e", Phase::Failed);
        failed.error = Some("boom".into());
        assert_eq!(
            next_move(Some(&failed), "e", false, false, false, log),
            Move::Fail("boom".into())
        );
        let cancelled = st(Phase::Cancelled);
        assert_eq!(
            next_move(cancelled.as_ref(), "e", true, false, false, log),
            Move::Fail("download cancelled".into())
        );
        // A live helper fetching another engine: waiting would never end.
        let other = Some(a_state("gemma4-e4b", Phase::Downloading));
        assert_eq!(
            next_move(other.as_ref(), "e", true, false, false, log),
            Move::Fail(
                "another download (gemma4-e4b) is in progress; let it finish or cancel it, then try again"
                    .into()
            )
        );
        // The child may not have published yet: the grace period waits.
        assert_eq!(next_move(None, "e", false, false, false, log), Move::Wait);
        let downloading = st(Phase::Downloading);
        assert_eq!(
            next_move(downloading.as_ref(), "e", true, true, false, log),
            Move::Wait
        );
        // Gone without a Staged state, but the staged manifest is the proof.
        assert_eq!(next_move(None, "e", false, true, true, log), Move::Install);
        // Gone, nothing staged: say so and where to look.
        for state in [None, downloading.as_ref()] {
            let Move::Fail(msg) = next_move(state, "e", false, true, false, log) else {
                panic!("a dead helper must not be waited on");
            };
            assert!(msg.contains("/r/downloads/log"), "{msg}");
        }
    }

    #[test]
    fn set_progress_counts_the_artifacts_before_the_current_one() {
        let cat = two_role_catalog();
        let m = cat.get("e").unwrap().to_manifest().unwrap();
        assert_eq!(set_progress(&m, 1, 4), (4, 15));
        assert_eq!(set_progress(&m, 2, 3), (13, 15));
        // A done count past the artifact never overshoots the set.
        assert_eq!(set_progress(&m, 2, 99), (15, 15));
    }

    #[test]
    fn downloading_in_reports_a_live_helpers_engine_and_set_percent() {
        use crate::downloader::Phase;
        let root = crate::downloader::tests::tempdir();
        let cat = two_role_catalog();
        assert_eq!(downloading_in(&root, &cat), None);
        let mut st = a_state("e", Phase::Downloading);
        st.index = 2;
        st.done_bytes = 2;
        crate::downloader::write_state_in(&root, &st).unwrap();
        // 10 + 2 of 15 bytes.
        assert_eq!(downloading_in(&root, &cat), Some(("e".to_owned(), 80)));
        // A finished or failed helper is downloading nothing.
        st.phase = Phase::Staged;
        crate::downloader::write_state_in(&root, &st).unwrap();
        assert_eq!(downloading_in(&root, &cat), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn e_sel(root: &Path) -> crate::engines::Selection {
        crate::engines::resolve_in(
            root,
            &two_role_catalog(),
            crate::engines::Choice::Named("e"),
        )
        .unwrap()
    }

    fn no_launch(_: EngineId) -> Result<(), String> {
        panic!("must not launch the helper")
    }

    fn no_wait(_: &Path, _: EngineId, _: &crate::manifest::Manifest) -> Result<Waited, String> {
        panic!("must not wait")
    }

    fn no_foreground(
        _: &crate::engines::Catalog,
        _: &crate::engines::Selection,
    ) -> Result<(), String> {
        panic!("a managed engine never downloads in the foreground")
    }

    #[test]
    fn an_installed_engine_needs_no_download() {
        let root = crate::downloader::tests::tempdir();
        std::fs::write(root.join("e.gguf"), b"x").unwrap();
        std::fs::write(root.join("e.mtp.gguf"), b"x").unwrap();
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &no_launch,
            &no_wait,
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Installed));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_managed_engine_with_its_main_needs_no_helper_for_a_companion() {
        // Only the mtp companion is missing: the load path fetches it, and the
        // helper's full manifest would re-fetch the main into staging.
        let root = crate::downloader::tests::tempdir();
        std::fs::write(root.join("e.gguf"), b"x").unwrap();
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &no_launch,
            &no_wait,
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Installed));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_managed_engine_starts_the_helper_and_detaches_on_request() {
        use crate::downloader::Phase;
        let root = crate::downloader::tests::tempdir();
        // A dead helper's leftover Failed state must not end the new wait.
        let mut old = a_state("e", Phase::Failed);
        old.pid = 0;
        crate::downloader::write_state_in(&root, &old).unwrap();
        let launched = std::cell::Cell::new(false);
        let launch = |id: EngineId| {
            assert_eq!(id.as_str(), "e");
            launched.set(true);
            Ok(())
        };
        let wait = |r: &Path, id: EngineId, _: &crate::manifest::Manifest| {
            assert_eq!(id.as_str(), "e");
            assert!(crate::downloader::read_state_in(r).is_none());
            Ok(Waited::Detached)
        };
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &launch,
            &wait,
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Detached));
        assert!(launched.get());
        let id = EngineId::new("e").unwrap();
        assert!(crate::downloader::read_job_in(&root, id).is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    fn stage_e(root: &Path) {
        let id = EngineId::new("e").unwrap();
        let m = two_role_catalog().get("e").unwrap().to_manifest().unwrap();
        for (kind, bytes) in [("main", 10usize), ("mtp", 5)] {
            let p = crate::downloader::staged_path_in(root, id, kind);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![0u8; bytes]).unwrap();
            std::fs::write(
                crate::downloader::staged_sha_path_in(root, id, kind),
                &m.files[kind].sha256,
            )
            .unwrap();
        }
        std::fs::write(crate::manifest::staged_manifest_path_in(root, id), &m.raw).unwrap();
    }

    #[test]
    fn a_staged_set_is_installed_when_the_wait_ends() {
        let root = crate::downloader::tests::tempdir();
        let wait = |r: &Path, _: EngineId, _: &crate::manifest::Manifest| {
            stage_e(r);
            Ok(Waited::Staged)
        };
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &|_| Ok(()),
            &wait,
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Installed));
        assert!(root.join("e.gguf").exists() && root.join("e.mtp.gguf").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_already_staged_set_installs_without_a_helper() {
        let root = crate::downloader::tests::tempdir();
        stage_e(&root);
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &no_launch,
            &no_wait,
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Installed));
        assert!(root.join("e.gguf").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_staged_wait_with_nothing_staged_is_an_error() {
        let root = crate::downloader::tests::tempdir();
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &|_| Ok(()),
            &|_, _, _| Ok(Waited::Staged),
            &no_foreground,
        );
        let err = out.expect_err("nothing was staged");
        assert!(
            err.starts_with("the download of e finished but nothing complete was staged; see "),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_staged_set_installs_before_the_menu_when_no_helper_runs() {
        let root = crate::downloader::tests::tempdir();
        let id = EngineId::new("e").unwrap();
        assert_eq!(install_staged_in(&root, id), Ok(false), "nothing staged");
        stage_e(&root);
        assert_eq!(install_staged_in(&root, id), Ok(true));
        assert!(root.join("e.gguf").exists() && root.join("e.mtp.gguf").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_staged_set_waits_while_a_helper_runs() {
        let root = crate::downloader::tests::tempdir();
        let id = EngineId::new("e").unwrap();
        stage_e(&root);
        let held = crate::downloader::try_lock_in(&root).expect("lock");
        assert_eq!(install_staged_in(&root, id), Ok(false));
        assert!(!root.join("e.gguf").exists());
        drop(held);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wait_stats_scale_small_sizes_and_keep_the_large_shape() {
        assert_eq!(
            stats_text(1_500_000_000, Some(87_200_000_000), 30.0),
            "1.5 / 87.2 GB   30 MB/s"
        );
        assert_eq!(
            stats_text(27_800, Some(27_800), 0.0),
            "27.8 / 27.8 KB   0 MB/s"
        );
        assert_eq!(
            stats_text(512_000_000, Some(4_600_000_000), 12.0),
            "512.0 MB / 4.6 GB   12 MB/s"
        );
        assert_eq!(stats_text(512_000_000, None, 1.0), "512.0 MB   1 MB/s");
        assert_eq!(stats_text(2_000_000_000, None, 1.0), "2.0 GB   1 MB/s");
    }

    #[test]
    fn the_wait_screen_says_how_to_leave_the_download_running() {
        let open = leave_hint(true);
        assert!(open.contains("Esc closes the game"), "{open}");
        assert!(open.contains("in the background"), "{open}");
        let closed = leave_hint(false);
        assert!(!closed.contains("game"), "{closed}");
        assert!(closed.starts_with("Esc or q"), "{closed}");
        assert!(closed.contains("in the background"), "{closed}");
    }

    #[cfg(unix)]
    #[test]
    fn another_engines_download_in_progress_is_refused() {
        use crate::downloader::Phase;
        let root = crate::downloader::tests::tempdir();
        let _held = crate::downloader::try_lock_in(&root).expect("lock");
        crate::downloader::write_state_in(&root, &a_state("gemma4-e4b", Phase::Downloading))
            .unwrap();
        let err = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &no_launch,
            &no_wait,
            &no_foreground,
        )
        .unwrap_err();
        assert_eq!(
            err,
            "another download (gemma4-e4b) is in progress; let it finish or cancel it, then try again"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn this_engines_download_in_progress_is_attached_to() {
        use crate::downloader::Phase;
        let root = crate::downloader::tests::tempdir();
        let _held = crate::downloader::try_lock_in(&root).expect("lock");
        crate::downloader::write_state_in(&root, &a_state("e", Phase::Downloading)).unwrap();
        let out = start_and_wait_with(
            &root,
            &two_role_catalog(),
            &e_sel(&root),
            &no_launch,
            &|_, _, _| Ok(Waited::Detached),
            &no_foreground,
        );
        assert_eq!(out, Ok(WaitOutcome::Detached));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_local_engine_downloads_in_the_foreground() {
        let mut w = Vec::new();
        let cat = crate::engines::parse(
            r#"{"engines": {"l": {"main": {"path": "/x/l.gguf", "url": "https://h/l"}}}}"#,
            crate::engines::Layer::Local,
            &mut w,
        )
        .unwrap();
        let root = Path::new("/r");
        let sel =
            crate::engines::resolve_in(root, &cat, crate::engines::Choice::Named("l")).unwrap();
        let ran = std::cell::Cell::new(false);
        let fg = |_: &crate::engines::Catalog, _: &crate::engines::Selection| {
            ran.set(true);
            Ok(())
        };
        let out = start_and_wait_with(root, &cat, &sel, &no_launch, &no_wait, &fg);
        assert_eq!(out, Ok(WaitOutcome::Installed));
        assert!(ran.get());
    }

    #[test]
    fn two_hundred_unique_rotating_messages() {
        assert_eq!(MESSAGES.len(), 200);
        assert!(MESSAGES.iter().all(|m| !m.is_empty()));
        let unique: std::collections::HashSet<_> = MESSAGES.iter().collect();
        assert_eq!(unique.len(), MESSAGES.len(), "messages must be unique");
    }

    /// A terminal of `cols` x `rows`.
    fn term(cols: u16, rows: u16) -> Rect {
        Rect::new(0, 0, cols, rows)
    }

    #[test]
    fn progress_block_is_never_covered_by_the_playfield() {
        for rows in 5..60u16 {
            for cols in [20u16, 30, 80, 200] {
                let s = layout(term(cols, rows), true);
                // The three progress rows are distinct and in order.
                assert!(s.message.y < s.gauge.y, "{cols}x{rows}");
                assert!(s.gauge.y < s.stats.y, "{cols}x{rows}");
                if let Some(game) = s.game {
                    assert!(
                        game.y + game.height <= s.message.y,
                        "playfield overlaps the message at {cols}x{rows}"
                    );
                    let top = s.rule_top.expect("a playfield always gets its rules");
                    let bottom = s.rule_bottom.expect("both of them");
                    assert!(top.bottom() <= game.y, "top rule overlaps the field");
                    assert!(game.bottom() <= bottom.y, "bottom rule overlaps the field");
                    assert!(
                        bottom.bottom() <= s.message.y,
                        "bottom rule hits the message"
                    );
                }
            }
        }
    }

    #[test]
    fn game_is_suppressed_when_the_terminal_is_too_small() {
        // Too narrow, however tall.
        let narrow = layout(term(arcade::MIN_W - 1, 60), true);
        assert!(narrow.game.is_none());
        assert!(
            narrow.rule_top.is_none() && narrow.rule_bottom.is_none(),
            "no stray rules without a field"
        );
        // Too short, however wide: the progress block, the rule and MIN_H do
        // not fit.
        let short = layout(
            term(200, PROGRESS_ROWS + RULE_ROWS + arcade::MIN_H - 1),
            true,
        );
        assert!(short.game.is_none());
    }

    #[test]
    fn the_field_takes_every_row_the_progress_block_does_not() {
        // No logo competes for space any more: the field grows with the
        // terminal, which is what keeps the wall clear of the paddle.
        let tall = layout(term(80, 60), true);
        assert_eq!(tall.game.unwrap().height, 60 - PROGRESS_ROWS - RULES_ROWS);
        assert_eq!(tall.rule_top.unwrap().height, RULE_ROWS);
        assert_eq!(tall.rule_bottom.unwrap().height, RULE_ROWS);
        assert!(
            layout(term(80, 80), true).game.unwrap().height > tall.game.unwrap().height,
            "a taller terminal means a taller field"
        );
    }

    #[test]
    fn closing_the_game_hands_its_rows_back() {
        let closed = layout(term(80, 60), false);
        assert!(closed.game.is_none(), "the field is gone");
        assert!(
            closed.rule_top.is_none() && closed.rule_bottom.is_none(),
            "and so are its rules"
        );
        // The progress block is untouched and still in order.
        let open = layout(term(80, 60), true);
        assert!(closed.message.y < closed.gauge.y);
        assert!(closed.gauge.y < closed.stats.y);
        assert_eq!(closed.message.height, open.message.height);
    }

    #[test]
    fn the_completion_sound_falls_back_when_tada_is_missing() {
        let root = std::env::temp_dir().join(format!("plank-sound-{}", std::process::id()));
        let (user, system) = (root.join("user"), root.join("system"));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&user).unwrap();
        std::fs::create_dir_all(&system).unwrap();
        let dirs = vec![user.clone(), system.clone()];

        // Nothing installed at all: silence, not a panic.
        assert!(find_sound(&TADA_SOUNDS, &dirs).is_none());

        // Recent macOS ships no Tada, so the next choice wins.
        std::fs::write(system.join("Glass.aiff"), b"").unwrap();
        assert_eq!(
            find_sound(&TADA_SOUNDS, &dirs),
            Some(system.join("Glass.aiff"))
        );
        std::fs::write(system.join("Hero.aiff"), b"").unwrap();
        assert_eq!(
            find_sound(&TADA_SOUNDS, &dirs),
            Some(system.join("Hero.aiff")),
            "Hero is preferred over Glass"
        );

        // A real Tada anywhere beats every fallback...
        std::fs::write(system.join("Tada.aiff"), b"").unwrap();
        assert_eq!(
            find_sound(&TADA_SOUNDS, &dirs),
            Some(system.join("Tada.aiff"))
        );
        // ...and the user's own copy beats the system one.
        std::fs::write(user.join("Tada.aiff"), b"").unwrap();
        assert_eq!(
            find_sound(&TADA_SOUNDS, &dirs),
            Some(user.join("Tada.aiff"))
        );

        // Preference is by name first, not by directory: a user-installed
        // Hero must not outrank a system Tada.
        std::fs::remove_file(user.join("Tada.aiff")).unwrap();
        std::fs::write(user.join("Hero.aiff"), b"").unwrap();
        assert_eq!(
            find_sound(&TADA_SOUNDS, &dirs),
            Some(system.join("Tada.aiff"))
        );

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_eta_hides_once_the_unfilled_span_runs_out() {
        let bar = Rect::new(10, 4, 48, 1);
        let text = "12m 30s left";
        // Early on there is plenty of room to the right of the percent label.
        let slot = eta_slot(bar, 0.10, "10.0%", text).expect("room at 10%");
        assert_eq!(slot.width, 12);
        assert!(slot.y == bar.y && slot.height == 1);
        // It never sits over the centered percent label.
        let label_end = bar.x + (bar.width - 5) / 2 + 5;
        assert!(slot.x > label_end, "ETA overlaps the percent label");
        // Nor over the filled part of the bar.
        assert!(slot.x >= bar.x + 5, "ETA sits on filled bar");

        // As the bar fills the room shrinks and the ETA is dropped rather
        // than clipped.
        assert!(
            eta_slot(bar, 0.95, "95.0%", text).is_none(),
            "no room at 95%"
        );
        assert!(
            eta_slot(bar, 1.0, "100.0%", text).is_none(),
            "none when done"
        );
        // A narrow bar never has room at all.
        assert!(eta_slot(Rect::new(0, 0, 20, 1), 0.0, "0.0%", text).is_none());
    }

    #[test]
    fn the_eta_slot_stays_inside_the_bar_at_every_ratio() {
        let bar = Rect::new(3, 0, 48, 1);
        for pct in 0..=100 {
            let ratio = f64::from(pct) / 100.0;
            let label = format!("{:.1}%", ratio * 100.0);
            if let Some(slot) = eta_slot(bar, ratio, &label, "1h 2m left") {
                assert!(slot.x >= bar.x, "{pct}% ran off the left");
                assert!(
                    slot.x + slot.width <= bar.x + bar.width,
                    "{pct}% ran off the right"
                );
            }
        }
    }

    #[test]
    fn the_eta_measures_only_what_this_run_fetched() {
        // A resumed download starts with bytes already on disk. Counting them
        // as progress would report a huge rate and an ETA of almost nothing.
        let resumed = eta_secs(60_000_000_000, 80_000_000_000, 50_000_000_000, 10.0);
        // 10 GB in 10 s = 1 GB/s, 20 GB left => 20 s.
        assert_eq!(resumed.map(f64::round), Some(20.0));
        // Counting the pre-existing bytes would have said 3 s instead.
        let naive = eta_secs(60_000_000_000, 80_000_000_000, 0, 10.0);
        assert_eq!(naive.map(f64::round), Some(3.0));

        // Too early, nothing fetched yet, or already complete: no estimate.
        assert!(eta_secs(1_000, 80_000, 0, 0.1).is_none(), "too early");
        assert!(
            eta_secs(500, 80_000, 500, 30.0).is_none(),
            "nothing fetched"
        );
        assert!(eta_secs(80_000, 80_000, 0, 30.0).is_none(), "already done");
    }

    #[test]
    fn the_eta_coarsens_as_it_grows() {
        assert_eq!(format_eta(9.0), "9s left");
        assert_eq!(format_eta(90.0), "1m 30s left");
        assert_eq!(format_eta(3_600.0), "1h 0m left");
        assert_eq!(format_eta(7_830.0), "2h 10m left");
        // Absurd inputs must not panic or wrap.
        assert_eq!(format_eta(-5.0), "0s left");
        assert!(format_eta(f64::INFINITY).ends_with("left"));
    }

    #[test]
    fn esc_closes_the_game_first_and_cancels_only_after() {
        let esc = KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
        // Two presses to abort: the first only puts the game away, so reaching
        // for Esc mid-rally cannot lose an 87 GB download.
        assert_eq!(classify(esc, true), Action::CloseGame);
        assert_eq!(classify(esc, false), Action::Cancel);
    }

    #[test]
    fn q_and_ctrl_c_cancel_outright_even_mid_rally() {
        let q = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE);
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        for open in [true, false] {
            assert_eq!(classify(q, open), Action::Cancel, "q, game open: {open}");
            assert_eq!(classify(ctrl_c, open), Action::Cancel);
        }
        // Plain 'c' is a game key, not a cancel.
        assert_eq!(
            classify(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE), true),
            Action::Play
        );
    }

    #[test]
    fn paddle_keys_reach_the_game() {
        for code in [KeyCode::Left, KeyCode::Right, KeyCode::Char(' ')] {
            let key = KeyEvent::new(code, KeyModifiers::NONE);
            assert_eq!(classify(key, true), Action::Play, "{code:?}");
        }
    }

    #[test]
    fn paddle_keys_are_accepted_by_the_game() {
        let mut game = Breakout::new(1);
        for code in [KeyCode::Left, KeyCode::Right] {
            let key = KeyEvent::new(code, KeyModifiers::NONE);
            assert_eq!(classify(key, true), Action::Play);
            assert!(game.handle_key(key), "{code:?} should move the paddle");
        }
    }

    #[test]
    fn default_path_is_under_plank() {
        assert!(default_model_path().ends_with(".plank/ds4vision.gguf"));
    }

    /// Measured file sizes of the checkpoints this rule has to separate.
    const V4_BYTES: u64 = 86_720_111_776;
    const V41_BYTES: u64 = 365_713_686_528;
    const GIB: u64 = 1024 * 1024 * 1024;

    /// The three machines the rule is specified against, with RAM injected so
    /// none of them needs the hardware.
    #[test]
    fn the_resident_budget_tracks_installed_ram() {
        let ctx = 32768;
        // 128 GiB: V4 stays resident, V4.1 streams.
        let ram = Some(128 * GIB);
        assert!(decide_ssd_streaming(Some(V4_BYTES), ram, ctx, false).is_none());
        assert!(decide_ssd_streaming(Some(V41_BYTES), ram, ctx, false).is_some());
        // 64 GiB: neither fits.
        let ram = Some(64 * GIB);
        assert!(decide_ssd_streaming(Some(V4_BYTES), ram, ctx, false).is_some());
        assert!(decide_ssd_streaming(Some(V41_BYTES), ram, ctx, false).is_some());
        // 512 GiB: both fit, including V4.1 — upstream documents a 512 GB Mac
        // holding it resident, which a fixed byte threshold would get wrong.
        let ram = Some(512 * GIB);
        assert!(decide_ssd_streaming(Some(V4_BYTES), ram, ctx, false).is_none());
        assert!(decide_ssd_streaming(Some(V41_BYTES), ram, ctx, false).is_none());
    }

    /// The budget is 80% of RAM less the context reserve, and the reported
    /// number is the one the note prints.
    #[test]
    fn the_budget_is_ram_percent_minus_the_context_reserve() {
        let ctx = 32768;
        let ram = 128 * GIB;
        let expected = (ram / 100) * 80 - context_reserve_bytes(ctx);
        assert_eq!(resident_budget_bytes(ram, ctx), expected);
        assert_eq!(
            decide_ssd_streaming(Some(V41_BYTES), Some(ram), ctx, false),
            Some(expected)
        );
        // ~94.5 GiB on this machine: above V4, far below V4.1.
        assert!(expected > V4_BYTES && expected < V41_BYTES);
        assert_eq!(SSD_STREAMING_RAM_PERCENT, 80);
    }

    /// A bigger context leaves less room for weights, so the same model can
    /// cross from resident to streaming on context alone.
    #[test]
    fn a_larger_context_shrinks_the_resident_budget() {
        let ram = 128 * GIB;
        assert!(resident_budget_bytes(ram, 262_144) < resident_budget_bytes(ram, 4096));
        // The engine printed "static context buffers 8073.52 MiB (ctx=32768)";
        // the estimate must land within a MiB of it.
        // 8073.52 MiB, in bytes, without a float cast.
        let measured = 8073 * 1_048_576 + 52 * 1_048_576 / 100;
        let estimate = context_reserve_bytes(32768);
        assert!(
            estimate >= measured && estimate - measured < 1024 * 1024,
            "estimate {estimate} vs measured {measured}"
        );
        // A machine that cannot even hold the context saturates at zero rather
        // than wrapping.
        assert_eq!(resident_budget_bytes(4 * GIB, 262_144), 0);
    }

    /// `--ssd-streaming` already covers the case, so auto-enable stays out of
    /// the way; there is no flag that turns streaming off, so nothing to
    /// override.
    #[test]
    fn an_explicit_streaming_flag_is_left_alone() {
        assert!(decide_ssd_streaming(Some(V41_BYTES), Some(128 * GIB), 32768, true).is_none());
        assert!(decide_ssd_streaming(Some(1), Some(128 * GIB), 32768, true).is_none());
    }

    /// An unreadable model file, or RAM we cannot read, is not ours to
    /// diagnose: no panic, and no guess.
    #[test]
    fn an_unknown_size_or_ram_neither_panics_nor_auto_enables() {
        assert!(decide_ssd_streaming(None, Some(128 * GIB), 32768, false).is_none());
        assert!(decide_ssd_streaming(Some(V41_BYTES), None, 32768, false).is_none());
        let mut e = crate::config::EngineTuning::default();
        assert!(!e.ssd_streaming);
        auto_enable_ssd_streaming(Path::new("/nonexistent/no-such-model.gguf"), 32768, &mut e);
        assert!(!e.ssd_streaming, "a missing file never enables streaming");
    }

    /// The tuning knobs a user set are carried through untouched when
    /// auto-enable fires.
    #[test]
    fn auto_enable_preserves_streaming_tuning() {
        let mut e = crate::config::EngineTuning {
            ssd_streaming_cold: true,
            ssd_streaming_cache_experts: 12,
            ssd_streaming_preload_experts: 4,
            ..crate::config::EngineTuning::default()
        };
        // Drive the pure decision, then the mutation it gates, without needing
        // a 341 GiB file on disk.
        assert!(
            decide_ssd_streaming(Some(V41_BYTES), Some(128 * GIB), 32768, e.ssd_streaming)
                .is_some()
        );
        e.ssd_streaming = true;
        assert!(e.ssd_streaming_cold);
        assert_eq!(e.ssd_streaming_cache_experts, 12);
        assert_eq!(e.ssd_streaming_preload_experts, 4);
    }

    /// The machine plank is running on reports a plausible RAM figure.
    #[test]
    fn installed_ram_is_readable_on_this_platform() {
        let ram = total_ram_bytes().expect("every supported OS reports its RAM");
        assert!(ram >= GIB, "implausible RAM reading: {ram}");
    }

    /// V4.1 has no `DSpark` drafter and the engine refuses to open the model at
    /// all when one is attached, so plank must never auto-pair there.
    #[test]
    fn a_family_without_a_drafter_never_auto_pairs_one() {
        use crate::gguf::ModelFamily;
        let mut e = crate::config::EngineTuning::default();
        assert!(e.mtp, "speculation is on by default");
        assert!(drop_dspark_for_family(ModelFamily::Ds41, &mut e));
        assert!(!e.mtp);
        assert!(!e.mtp_strict);
        assert_eq!(e.mtp_path, None);
        // V4 is the family that takes one, so resolution proceeds there.
        let mut v4 = crate::config::EngineTuning::default();
        assert!(!drop_dspark_for_family(ModelFamily::Ds4, &mut v4));
        assert!(v4.mtp);
    }

    /// A companion the user named survives the family gate: the engine's own
    /// refusal is the answer they asked for.
    #[test]
    fn an_explicit_companion_is_not_dropped_by_the_family_gate() {
        let mut e = crate::config::EngineTuning {
            mtp: true,
            mtp_path: Some(PathBuf::from("/somewhere/custom-drafter.gguf")),
            mtp_path_explicit: true,
            ..crate::config::EngineTuning::default()
        };
        assert!(drop_dspark_for_family(
            crate::gguf::ModelFamily::Ds41,
            &mut e
        ));
        assert!(e.mtp);
        assert_eq!(
            e.mtp_path,
            Some(PathBuf::from("/somewhere/custom-drafter.gguf"))
        );
    }

    fn catalog() -> crate::engines::Catalog {
        crate::engines::parse(
            crate::engines::COMPILED_IN,
            crate::engines::Layer::Published,
            &mut Vec::new(),
        )
        .expect("compiled-in catalog parses")
    }

    fn sel_for(root: &Path, name: &str) -> crate::engines::Selection {
        crate::engines::resolve_in(root, &catalog(), crate::engines::Choice::Spec(name))
            .expect("resolves")
    }

    #[test]
    fn companions_come_from_the_engine() {
        let root = std::env::temp_dir().join(format!("plank-comp-{}", std::process::id()));
        let sel = sel_for(&root, "ds4vision");
        assert!(sel.mtp.is_some() && sel.vision.is_some());
        let mut t = crate::config::EngineTuning::default();
        apply_companions(&sel, &mut t);
        assert_eq!(t.vision_path, sel.vision);
        assert_eq!(t.mtp_path, sel.mtp);
        assert!(
            !t.mtp_path_explicit,
            "auto-picked, so the retry may drop it"
        );
        assert!(t.without_auto_companion().is_some());
    }

    #[test]
    fn an_explicit_mtp_model_wins_and_mtp_off_skips_it() {
        let root = std::env::temp_dir().join(format!("plank-comp2-{}", std::process::id()));
        let sel = sel_for(&root, "ds4vision");
        let mut t = crate::config::EngineTuning {
            mtp_path: Some("/mine.gguf".into()),
            mtp_path_explicit: true,
            ..Default::default()
        };
        apply_companions(&sel, &mut t);
        assert_eq!(t.mtp_path.as_deref(), Some(Path::new("/mine.gguf")));
        assert!(t.mtp_path_explicit);
        let mut off = crate::config::EngineTuning {
            mtp: false,
            ..Default::default()
        };
        apply_companions(&sel, &mut off);
        assert_eq!(off.mtp_path, None);
    }

    #[test]
    fn a_bare_path_gets_no_companions() {
        let root = std::env::temp_dir().join(format!("plank-comp3-{}", std::process::id()));
        let sel = sel_for(&root, "/elsewhere/x.gguf");
        let mut t = crate::config::EngineTuning::default();
        apply_companions(&sel, &mut t);
        assert_eq!(t.vision_path, None);
        assert_eq!(t.mtp_path, None);
    }

    #[test]
    fn role_offer_reads_url_and_bytes_from_the_catalog() {
        let root = std::env::temp_dir().join(format!("plank-offer-{}", std::process::id()));
        let sel = sel_for(&root, "qwen");
        let (url, bytes) = role_offer_in(&catalog(), &sel, "vision").unwrap();
        assert!(url.ends_with("mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"));
        assert_eq!(bytes, Some(616_703_104));
        assert!(role_offer_in(&catalog(), &sel, "mtp").is_none());
        let bare = sel_for(&root, "/elsewhere/x.gguf");
        assert!(role_offer_in(&catalog(), &bare, "vision").is_none());
    }

    /// The `DSpark` drafter sits beside the main model and comes from the
    /// vision-experimental repository, as the engine's own catalog entry says.
    #[test]
    fn the_ds4vision_mtp_companion_is_the_vision_exp_support_gguf() {
        let root = std::env::temp_dir().join(format!("plank-comp4-{}", std::process::id()));
        let sel = sel_for(&root, "ds4vision");
        let mtp = sel
            .mtp
            .clone()
            .expect("ds4vision declares an mtp companion");
        assert_eq!(mtp.parent(), sel.main.parent());
        let (url, _) = role_offer_in(&catalog(), &sel, "mtp").expect("published");
        assert!(url.contains("Vision-Exp-DSpark-support"), "{url}");
    }

    /// A tuning whose auto-picked companion was pre-filled is still dropped for
    /// a family without a drafter, because the check is on "did the user name
    /// it", not "is a path set".
    #[test]
    fn an_auto_filled_companion_is_dropped_by_the_family_gate() {
        let mut e = crate::config::EngineTuning {
            mtp_path: Some(PathBuf::from("/auto/drafter.gguf")),
            mtp_path_explicit: false,
            ..Default::default()
        };
        assert!(drop_dspark_for_family(
            crate::gguf::ModelFamily::Ds41,
            &mut e
        ));
        assert!(!e.mtp);
    }

    /// Writes a GGUF header declaring `arch`, which is all `gguf::family_of`
    /// reads.
    fn stub_model(name: &str, arch: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("plank-side-{}-{name}", std::process::id()));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // one kv pair
        let key = "general.architecture";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // STRING
        bytes.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        bytes.extend_from_slice(arch.as_bytes());
        std::fs::write(&path, bytes).expect("write stub");
        path
    }

    /// A selection for `id` whose main is `model` and whose companions are
    /// files that do not exist, so any attempt to ensure one would try to
    /// prompt on a non-terminal stdin and fail.
    fn stub_selection(id: crate::manifest::EngineId, model: &Path) -> crate::engines::Selection {
        let absent = model.with_extension("absent");
        crate::engines::Selection {
            id: Some(id),
            main: model.to_path_buf(),
            mtp: Some(absent.with_extension("mtp.absent")),
            vision: Some(absent.with_extension("vision.absent")),
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        }
    }

    /// A `DeepSeek` checkpoint that is not the pinned Vision-Exp model must
    /// not prompt for the vision encoder: the engine refuses to open it with
    /// one, so the download would be for a file the run can never pass. No
    /// encoder is stubbed here on purpose, and `mtp` is off so the `DSpark`
    /// ensure returns early — if the vision gate regressed, the ensure would
    /// try to prompt on a non-terminal stdin and fail.
    #[test]
    fn a_non_vision_deepseek_model_skips_the_vision_encoder() {
        let model = stub_model("plain-ds4", "deepseek4");
        let sel = stub_selection(crate::manifest::EngineId::DS4VISION, &model);
        let mut e = crate::config::EngineTuning {
            mtp: false,
            ..Default::default()
        };
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert_eq!(
            e.vision_path, None,
            "never passed to a non-vision checkpoint"
        );
        let _ = std::fs::remove_file(model);
    }

    /// A non-`DeepSeek` model must not reach for either side artifact: it
    /// opens neither the DS4 vision encoder nor a DS4 draft checkpoint. No
    /// download is stubbed here on purpose — if the gate regressed, the ensure
    /// calls would try to prompt or fetch and fail.
    /// Gemma is not `DeepSeek`: no vision encoder, no draft checkpoint, no
    /// SSD-streaming heuristic, and no MTP of its own to speculate from. No
    /// companion is stubbed — a regressed gate would prompt and fail.
    #[test]
    fn a_gemma_model_skips_the_ds4_side_artifacts() {
        let model = stub_model("gemma", "gemma4");
        // Sparse, so the file is larger than any machine's RAM without taking
        // the disk: the DeepSeek SSD heuristic would fire on it.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&model)
            .unwrap()
            .set_len(1 << 42)
            .unwrap();
        let sel = stub_selection(crate::manifest::EngineId::DS4VISION, &model);
        let mut e = crate::config::EngineTuning {
            mtp: true,
            mtp_strict: true,
            ..Default::default()
        };
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert_eq!(e.vision_path, None, "Gemma opens no vision encoder");
        assert_eq!(e.mtp_path, None, "Gemma opens no draft checkpoint");
        assert!(
            !e.mtp && !e.mtp_strict,
            "Gemma has no MTP to speculate from"
        );
        assert!(!e.ssd_streaming, "no DeepSeek-sized streaming heuristic");
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn a_flint_model_skips_the_ds4_side_artifacts() {
        let model = stub_model("flint", "flint");
        // Sparse, as in the Gemma case: big enough for the DeepSeek SSD
        // heuristic to fire if Flint were mistaken for DeepSeek.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&model)
            .unwrap()
            .set_len(1 << 42)
            .unwrap();
        let sel = stub_selection(crate::manifest::EngineId::DS4VISION, &model);
        let mut e = crate::config::EngineTuning {
            mtp: true,
            mtp_strict: true,
            ..Default::default()
        };
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert_eq!(e.vision_path, None, "Flint opens no vision encoder");
        assert_eq!(e.mtp_path, None, "Flint opens no draft checkpoint");
        assert!(
            !e.mtp && !e.mtp_strict,
            "Flint has no MTP to speculate from"
        );
        assert!(!e.ssd_streaming, "no DeepSeek-sized streaming heuristic");
        let _ = std::fs::remove_file(model);
    }

    #[test]
    fn a_qwen_model_skips_the_ds4_side_artifacts() {
        let model = stub_model("qwen", "qwen4exp");
        let sel = stub_selection(crate::manifest::EngineId::QWEN, &model);
        let mut e = crate::config::EngineTuning {
            mtp: true,
            mtp_strict: true,
            ..Default::default()
        };
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert_eq!(e.vision_path, None, "Qwen opens no side artifact");
        // Speculation stays on: under the unified `--mtp` a Qwen run
        // speculates from the block embedded in its own main GGUF, which needs
        // neither a download nor a companion file.
        assert!(e.mtp, "speculation is still meaningful for Qwen");
        assert!(
            e.mtp_path.is_none(),
            "no DeepSeek support model resolved for a Qwen run"
        );
        // And SSD streaming is never auto-enabled: the engine refuses to open
        // a Qwen checkpoint with it on, so leaving the heuristic to run here
        // made `--qwen` fail to load at all on any machine whose RAM the file
        // size exceeds — which, at 165 GiB on disk, is every machine.
        assert!(
            !e.ssd_streaming,
            "the engine rejects a Qwen open with SSD streaming on"
        );
        let _ = std::fs::remove_file(model);
    }

    /// A Ds4-family run whose selection has no `mtp` companion at all (a bare
    /// `--model PATH`, or a local-layer engine with no `mtp` role) must not
    /// leave `engine.mtp` on with a `None` path: `Ds4Model::open` would then
    /// pass `dspark: true` with a null path and the C engine refuses to open
    /// ("ds4: --dspark requires --mtp-model FILE"). Speculation must be turned
    /// off instead. No companion is stubbed here on purpose — if the gate
    /// regressed, `ensure_role` would try to prompt on a non-terminal stdin
    /// and fail.
    #[test]
    fn a_ds4_model_with_no_mtp_companion_disables_speculation() {
        // An unreadable/non-GGUF path reads as `Ds4` (`gguf::family_of`'s
        // fallthrough), so no real checkpoint is needed for this family.
        let model =
            std::env::temp_dir().join(format!("plank-side-no-mtp-{}.absent", std::process::id()));
        let sel = crate::engines::Selection {
            id: Some(crate::manifest::EngineId::DS4VISION),
            main: model.clone(),
            mtp: None,
            vision: None,
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        let mut e = crate::config::EngineTuning::default();
        assert!(e.mtp, "speculation defaults to on");
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert!(
            !e.mtp,
            "speculation disabled: no mtp companion for this model"
        );
        assert_eq!(e.mtp_path, None);
    }

    /// Invariant guarded by the fix above: `Ds4Model::open` must never be
    /// asked to pass `dspark: true` with no path, so `mtp` and `mtp_path`
    /// must never disagree in that direction after `ensure_side_artifacts`.
    #[test]
    fn ensure_side_artifacts_never_leaves_mtp_on_with_no_path() {
        let model = std::env::temp_dir().join(format!(
            "plank-side-no-mtp-inv-{}.absent",
            std::process::id()
        ));
        let sel = crate::engines::Selection {
            id: Some(crate::manifest::EngineId::DS4VISION),
            main: model,
            mtp: None,
            vision: None,
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        let mut e = crate::config::EngineTuning::default();
        assert!(ensure_side_artifacts(&sel, 32768, crate::ffi::Ds4Backend::Metal, &mut e).is_ok());
        assert!(!e.mtp || e.mtp_path.is_some());
    }

    /// An existing V4 install sees no change at all from the fresh-install
    /// default: startup still fetches and decides against the V4 set, and the
    /// V4.1 set is never consulted.
    #[test]
    fn an_existing_v4_install_still_runs_the_v4_manifest_flow() {
        use std::cell::Cell;
        let root = crate::downloader::tests::tempdir();
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            manifest_text(4, 100),
        )
        .expect("write");
        let fetched = Cell::new(false);
        let text = catalog_text(4, 100);
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| {
                fetched.set(true);
                Some(text.clone())
            },
            &|_, _| panic!("an up-to-date V4 install downloads nothing"),
            &|_, _| panic!("and is never asked anything"),
        );
        assert!(fetched.get(), "the catalog is fetched for the V4 engine");
        assert!(
            !crate::manifest::installed_path_in(&root, crate::manifest::EngineId::DS41).exists(),
            "nothing is recorded for the V4.1 set"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A fresh install must not be *offered* the managed set's download at
    /// launch: with no installed manifest and no model on disk, the first-run
    /// gate returns before any confirmation, leaving acquisition to
    /// `ensure_model`.
    #[test]
    fn a_fresh_install_is_not_offered_the_download_at_launch() {
        use std::cell::Cell;
        let root = crate::downloader::tests::tempdir();
        let fetched = Cell::new(false);
        let text = catalog_text(7, 100);
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| {
                fetched.set(true);
                Some(text.clone())
            },
            &|_, _| panic!("a fresh install starts no background download"),
            &|_, _| panic!("and is never offered one"),
        );
        assert!(fetched.get(), "the check still runs on a fresh root");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_fetched_catalog_updates_the_cache_and_offers_only_the_selected_engine() {
        let root = std::env::temp_dir().join(format!("plank-cat-offer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // qwen installed at v1 on disk.
        std::fs::write(root.join("qwen.gguf"), vec![0u8; 3]).unwrap();
        let files = format!(
            r#"{{"main":{{"name":"q","url":"https://h/q","bytes":3,"sha256":"{}"}}}}"#,
            "c".repeat(64)
        );
        std::fs::create_dir_all(root.join("engines")).unwrap();
        std::fs::write(
            crate::manifest::installed_path_in(&root, EngineId::QWEN),
            format!(r#"{{"version":1,"files":{files}}}"#),
        )
        .unwrap();
        let fetched = catalog_with("qwen", 2, &files, 10_000);
        let offered = std::cell::RefCell::new(None);
        check_manifest_at_startup_in(
            &root,
            EngineId::QWEN,
            &|| Some(fetched.clone()),
            &|_, _| Ok(()),
            &|m, from| {
                *offered.borrow_mut() = Some((m.version, from));
                Some(false)
            },
        );
        assert_eq!(*offered.borrow(), Some((2, 1)));
        assert!(root.join("engines.remote.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_engine_missing_from_the_fetched_catalog_is_left_alone() {
        let root = std::env::temp_dir().join(format!("plank-cat-miss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let files = format!(
            r#"{{"main":{{"name":"a","url":"https://h/a","bytes":3,"sha256":"{}"}}}}"#,
            "c".repeat(64)
        );
        let fetched = catalog_with("other", 1, &files, 10_000);
        check_manifest_at_startup_in(
            &root,
            EngineId::QWEN,
            &|| Some(fetched.clone()),
            &|_, _| panic!("no spawn"),
            &|_, _| panic!("no prompt"),
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A missing model that is not a managed engine's `main` must never
    /// trigger a download offer: a mistyped `--model` path is the user's own
    /// file, and offering to fill it risked fetching hundreds of GB into the
    /// wrong slot.
    #[test]
    fn a_missing_non_default_model_is_an_error_not_a_download_offer() {
        let missing =
            std::env::temp_dir().join(format!("plank-absent-{}-qwen.gguf", std::process::id()));
        assert!(!missing.exists());
        let sel = crate::engines::Selection {
            id: None,
            main: missing,
            mtp: None,
            vision: None,
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        let catalog = crate::engines::parse(
            crate::engines::COMPILED_IN,
            crate::engines::Layer::Published,
            &mut Vec::new(),
        )
        .expect("compiled-in catalog");
        let err = ensure_model_in(&catalog, &sel, false).expect_err("a missing model is an error");
        assert!(err.contains("no model at"), "{err}");
        assert!(
            err.contains("--model"),
            "must point at --model rather than offer a download: {err}"
        );
    }

    /// A managed engine's `main` missing on a non-TTY run (the normal case
    /// under test) must error with the path named and must never start a
    /// download: no `.part` file appears under the selection's own root.
    /// Exercises the managed first-run branch of `ensure_model` that
    /// `ensure_model` itself cannot: it always loads the real `~/.plank`
    /// catalog.
    #[test]
    fn ensure_model_in_a_missing_managed_main_errors_without_downloading() {
        let root = crate::downloader::tests::tempdir();
        let sel = sel_for(&root, "qwen");
        assert!(sel.managed_main, "qwen's main is catalog-managed");
        assert!(!sel.main.exists());
        let err = ensure_model_in(&catalog(), &sel, false)
            .expect_err("no terminal to prompt on, so this must be an error");
        assert!(
            err.contains(&sel.main.display().to_string()),
            "the error must name the missing path: {err}"
        );
        assert!(
            !sel.main.with_extension("part").exists(),
            "a non-TTY run must never start a download"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An existing `main` is `Ok` immediately, without ever consulting the
    /// catalog: an empty [`crate::engines::Catalog`] proves it.
    #[test]
    fn ensure_model_in_an_existing_main_never_touches_the_catalog() {
        let root = crate::downloader::tests::tempdir();
        std::fs::create_dir_all(&root).expect("mkdir");
        let main = root.join("present.gguf");
        std::fs::write(&main, b"x").expect("write");
        let sel = crate::engines::Selection {
            id: Some(EngineId::QWEN),
            main,
            mtp: None,
            vision: None,
            managed_main: true,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        assert!(ensure_model_in(&crate::engines::Catalog::default(), &sel, false).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    // The interactive TTY branch of `ensure_model_in` (the actual download
    // prompt and transfer) reads real stdin and is not covered here.

    /// The first-run offer is the selected engine's own `main`, with the size
    /// its catalog entry publishes: the V4 engine offers the V4 file, the
    /// V4.1 engine the V4.1 one.
    #[test]
    fn the_first_run_offer_is_the_selected_engines_main() {
        let root = crate::downloader::tests::tempdir();
        let v4 = sel_for(&root, "ds4vision");
        assert!(v4.managed_main, "the engine's own main path is managed");
        let (url, bytes) = main_offer_with(&v4, || role_offer_in(&catalog(), &v4, "main"))
            .expect("v4 main is offered");
        assert!(url.contains("DeepSeek-V4-Flash-Vision-Exp"), "{url}");
        assert_eq!(bytes, Some(86_720_111_776));
        let v41 = sel_for(&root, "ds41");
        let (url, bytes) = main_offer_with(&v41, || role_offer_in(&catalog(), &v41, "main"))
            .expect("v41 main is offered");
        assert!(url.contains("DeepSeek-V4.1-Flash-Q2"), "{url}");
        assert_eq!(bytes, Some(365_713_686_528));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An explicit `--model /some/path` that does not exist must never
    /// trigger a download offer: it is the user's own file, not a managed
    /// engine's `main`, so the catalog is not even consulted.
    #[test]
    fn an_explicit_nonexistent_path_is_never_offered_acquisition() {
        let root = crate::downloader::tests::tempdir();
        let explicit = root.join("some/other/path.gguf");
        let sel = sel_for(&root, explicit.to_str().expect("utf-8 path"));
        assert_eq!(
            main_offer_with(&sel, || panic!("a bare path never looks up an offer")),
            None,
            "an arbitrary explicit path is never the offer target"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A local engine whose roles are `path`s with a `url`, layered on the
    /// compiled-in catalog, resolved under `root`. The paths sit under `root`
    /// so nothing touches the real `~/.plank`.
    fn local_url_selection(root: &Path) -> (crate::engines::Catalog, crate::engines::Selection) {
        let text = format!(
            r#"{{"engines":{{"mine":{{"main":{{"path":"{m}","url":"https://huggingface.co/o/r/blob/main/mine.gguf"}},"vision":{{"path":"{v}","url":"https://example.com/v.gguf"}}}}}}}}"#,
            m = root.join("models/mine.gguf").display(),
            v = root.join("models/mine-vision.gguf").display(),
        );
        let over = crate::engines::parse(&text, crate::engines::Layer::Local, &mut Vec::new())
            .expect("local layer parses");
        let cat = crate::engines::layer(catalog(), over);
        let sel = crate::engines::resolve_in(root, &cat, crate::engines::Choice::Spec("mine"))
            .expect("mine resolves");
        (cat, sel)
    }

    /// A missing local `main` with a url, on a non-TTY run, names both the
    /// path and the url in its error and never starts a download.
    #[test]
    fn ensure_model_in_a_missing_local_main_with_a_url_names_path_and_url() {
        let root = crate::downloader::tests::tempdir();
        let (cat, sel) = local_url_selection(&root);
        assert!(!sel.managed_main);
        let err = ensure_model_in(&cat, &sel, false).expect_err("no terminal, so an error");
        assert!(err.contains(&sel.main.display().to_string()), "{err}");
        assert!(
            err.contains("https://huggingface.co/o/r/resolve/main/mine.gguf"),
            "{err}"
        );
        assert!(!sel.main.exists());
        assert!(!sel.main.with_extension("part").exists());
        assert!(
            !root.join("models").exists(),
            "a non-TTY run creates nothing"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// With no catalog download entry for a role, the local url is offered,
    /// size unknown; a role with neither is not offered.
    #[test]
    fn role_offer_in_falls_back_to_the_local_url() {
        let root = crate::downloader::tests::tempdir();
        let (cat, sel) = local_url_selection(&root);
        assert_eq!(
            role_offer_in(&cat, &sel, "vision"),
            Some(("https://example.com/v.gguf".to_string(), None))
        );
        assert_eq!(role_offer_in(&cat, &sel, "mtp"), None);
        assert_eq!(
            main_offer_with(&sel, || panic!("a local main never reads the catalog")),
            Some((
                "https://huggingface.co/o/r/resolve/main/mine.gguf".to_string(),
                None
            ))
        );
        assert_eq!(size_text(None, 1), "size unknown");
        assert_eq!(size_text(Some(1_500_000_000), 1), "~1.5 GB");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Finding 1: a local-engine url with no catalog size and a server that
    /// also refuses to report one (a probe returning `None`) must error
    /// before any download starts, instead of streaming the whole file and
    /// failing at the end with "server reported no content length".
    #[test]
    fn ensure_model_in_with_an_unknown_size_url_errors_before_downloading() {
        let root = crate::downloader::tests::tempdir();
        let (cat, sel) = local_url_selection(&root);
        let err =
            ensure_model_in_with(&cat, &sel, true, |_| None).expect_err("no size, so no download");
        assert!(err.contains("cannot download"), "{err}");
        assert!(
            err.contains("https://huggingface.co/o/r/resolve/main/mine.gguf"),
            "{err}"
        );
        assert!(err.contains(&sel.main.display().to_string()), "{err}");
        assert!(!sel.main.with_extension("part").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Same as above for `ensure_role`: a companion role with no known size
    /// and a probe that also comes back empty must refuse before the prompt.
    #[test]
    fn ensure_role_with_an_unknown_size_url_errors_before_downloading() {
        let root = crate::downloader::tests::tempdir();
        let (_, sel) = local_url_selection(&root);
        let path = sel.vision.clone().expect("vision role has a path");
        let err = ensure_role_with(&sel, "vision", &path, true, |_| None)
            .expect_err("no size, so no download");
        assert!(err.contains("cannot download"), "{err}");
        assert!(err.contains("https://example.com/v.gguf"), "{err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
        assert!(!path.with_extension("part").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A url on a local path role never makes it managed: the startup
    /// upgrade check skips it before fetching anything.
    #[test]
    fn check_manifest_at_startup_with_skips_a_local_engine_with_a_url() {
        let root = crate::downloader::tests::tempdir();
        let (_, sel) = local_url_selection(&root);
        assert_eq!(managed_id(&sel), None);
        check_manifest_at_startup_with(
            &sel,
            &root,
            &|| panic!("a local engine must never fetch the catalog"),
            &|_, _| panic!("a local engine must never spawn a download"),
            &|_, _| panic!("a local engine must never be asked anything"),
        );
        assert!(!root.join("staging").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gb_conversion() {
        assert!((gb(1_500_000_000) - 1.5).abs() < 1e-9);
    }

    /// The installed record's path for `id` under `root`, with its directory
    /// created so a test can write it.
    fn installed_at(root: &Path, id: crate::manifest::EngineId) -> PathBuf {
        let path = crate::manifest::installed_path_in(root, id);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        path
    }

    /// A well-formed manifest naming only `main`, at `version` and `bytes`.
    fn manifest_text(version: u32, bytes: u64) -> String {
        format!(
            r#"{{"version":{version},"released":"t","notes":"","files":{}}}"#,
            main_files(bytes)
        )
    }

    /// The role-keyed files object naming only `main`, at `bytes`.
    fn main_files(bytes: u64) -> String {
        format!(
            r#"{{"main": {{ "name": "m.gguf", "url": "https://example.invalid/m", "bytes": {bytes}, "sha256": "{}" }}}}"#,
            "a".repeat(64)
        )
    }

    /// A published catalog holding `files_json`'s files as engine `id`.
    fn catalog_with(id: &str, version: u32, files_json: &str, cat_version: u32) -> String {
        let files: serde_json::Value = serde_json::from_str(files_json).unwrap();
        let mut e = files.as_object().unwrap().clone();
        e.insert("version".into(), version.into());
        format!(
            r#"{{"version":{cat_version},"default":"{id}","engines":{{"{id}":{}}}}}"#,
            serde_json::Value::Object(e)
        )
    }

    /// The published catalog carrying [`manifest_text`]'s files as the
    /// `ds4vision` engine at `version`.
    fn catalog_text(version: u32, bytes: u64) -> String {
        catalog_with("ds4vision", version, &main_files(bytes), 10_000)
    }

    /// A `spawn` stub recording whether it was called, for asserting a path
    /// never reaches the background download.
    fn spy_spawn() -> (
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        impl Fn(crate::manifest::EngineId, &crate::manifest::Manifest) -> Result<(), String>,
    ) {
        let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = called.clone();
        let spawn = move |_: crate::manifest::EngineId, _: &crate::manifest::Manifest| {
            flag.store(true, Ordering::Relaxed);
            Ok(())
        };
        (called, spawn)
    }

    #[test]
    fn an_offer_with_no_model_installed_does_not_spawn() {
        // Finding 1b: first-run acquisition belongs to `ensure_model`, not the
        // manifest flow. With no installed manifest and no `main` artifact on
        // disk, `decide` returns `Offer { from: 0 }` — starting a background
        // download here would race `ensure_model`'s own foreground download
        // of the very same file.
        let root = crate::downloader::tests::tempdir();
        let (called, spawn) = spy_spawn();
        let text = catalog_text(5, 100);
        // `from == 0` must return before ever consulting `confirm`, so a
        // confirm stub that panics if called doubles as proof of that.
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(text.clone()),
            &spawn,
            &|_, _| panic!("must not even ask on a bare first run"),
        );
        assert!(
            !called.load(Ordering::Relaxed),
            "must not spawn a background download on a bare first run"
        );
        assert!(
            crate::downloader::read_job_in(&root, crate::manifest::EngineId::DS4VISION).is_none(),
            "finding 4: a bare first run must not plant a job either — \
             `/model download` right after would trigger a redundant full \
             background re-fetch of the file `ensure_model` is about to get \
             in the foreground"
        );
    }

    /// A bare `--model /custom/path` names the user's own file, which never
    /// lives at a managed engine's `~/.plank` location, so the startup check
    /// must skip it before fetching anything. The same holds for an engine
    /// whose `main` the user pointed elsewhere: plank neither upgrades nor
    /// replaces a file it does not manage.
    #[test]
    fn an_explicit_model_path_skips_the_flow_entirely() {
        let root = crate::downloader::tests::tempdir();
        let bare = sel_for(&root, "/some/custom/model.gguf");
        assert_eq!(managed_id(&bare), None, "a bare path is never checked");
        let mut unmanaged = sel_for(&root, "ds4vision");
        unmanaged.managed_main = false;
        assert_eq!(
            managed_id(&unmanaged),
            None,
            "a path-only engine is not checked"
        );
        let managed = sel_for(&root, "ds4vision");
        assert_eq!(managed_id(&managed), Some(EngineId::DS4VISION));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// End-to-end through `check_manifest_at_startup_with`: a bare-path
    /// selection (`id: None`) must short-circuit on `managed_id` before ever
    /// fetching, spawning or confirming, and before touching staging.
    /// Panicking closures for `fetch`/`spawn`/`confirm` double as proof the
    /// short-circuit runs first.
    #[test]
    fn check_manifest_at_startup_with_skips_a_bare_path_entirely() {
        let root = crate::downloader::tests::tempdir();
        let sel = crate::engines::Selection {
            id: None,
            main: root.join("some/custom/model.gguf"),
            mtp: None,
            vision: None,
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        check_manifest_at_startup_with(
            &sel,
            &root,
            &|| panic!("a bare path must never fetch the catalog"),
            &|_, _| panic!("a bare path must never spawn a download"),
            &|_, _| panic!("a bare path must never be asked anything"),
        );
        assert!(
            !root.join("staging").exists(),
            "a bare path must never touch staging"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A selection a `.ggd` delta inherited from its managed base: the
    /// engine's `id` and companions, but an unmanaged patched clone as main.
    fn inheriting_selection(root: &Path) -> crate::engines::Selection {
        let base = root.join("ds4vision.gguf");
        std::fs::create_dir_all(root).expect("root");
        std::fs::write(&base, b"m").expect("base");
        let clone = crate::engines::Selection {
            id: None,
            main: root.join("models/patched/missing-clone.gguf"),
            mtp: None,
            vision: None,
            managed_main: false,
            urls: std::collections::BTreeMap::new(),
            family: None,
            syntax: None,
        };
        let sel = crate::engines::inherit_companions_in(root, &catalog(), &base, clone);
        assert_eq!(
            sel.id,
            Some(EngineId::DS4VISION),
            "inherits the base engine"
        );
        assert!(!sel.managed_main);
        sel
    }

    /// An inheriting selection names the base engine but must never run its
    /// upgrade check: the patched clone is not the engine's file.
    #[test]
    fn check_manifest_at_startup_with_skips_an_inheriting_selection() {
        let root = crate::downloader::tests::tempdir();
        let sel = inheriting_selection(&root);
        assert_eq!(managed_id(&sel), None);
        check_manifest_at_startup_with(
            &sel,
            &root,
            &|| panic!("an inheriting clone must never fetch the catalog"),
            &|_, _| panic!("an inheriting clone must never spawn a download"),
            &|_, _| panic!("an inheriting clone must never be asked anything"),
        );
        assert!(!root.join("staging").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A missing patched clone is an error, never an offer of the base
    /// engine's main; its companions are still offered, as for the engine.
    #[test]
    fn an_inheriting_selection_offers_its_companions_but_never_its_main() {
        let root = crate::downloader::tests::tempdir();
        let sel = inheriting_selection(&root);
        assert!(!sel.main.exists());
        assert_eq!(
            main_offer_with(&sel, || panic!("the clone's main is never looked up")),
            None
        );
        let err = ensure_model_in(&catalog(), &sel, true)
            .expect_err("even on a terminal the clone is never downloaded");
        assert!(err.contains("no model at"), "{err}");
        assert!(role_offer_in(&catalog(), &sel, "mtp").is_some());
        assert!(role_offer_in(&catalog(), &sel, "vision").is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_declined_version_is_not_re_offered() {
        // Findings 1 and 5 (and the re-review's Fix D): once the user has
        // said no (or a prior attempt was cancelled or failed a hash check),
        // the same version must not come back on its own; only
        // `/model download` restarts it. `confirm` is stubbed to panic if
        // reached, so this test would fail if the declined check were
        // removed or the version comparison were wrong — unlike a stub that
        // merely relies on the test process having no controlling terminal,
        // which would mask that exact regression.
        let root = crate::downloader::tests::tempdir();
        let installed = manifest_text(3, 100);
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            &installed,
        )
        .expect("installed");
        let remote_text = catalog_text(4, 200);
        std::fs::create_dir_all(crate::manifest::downloads_dir_in(&root)).expect("downloads dir");
        std::fs::write(declined_path_in(&root), "4\n").expect("declined marker");

        let (called, spawn) = spy_spawn();
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(remote_text.clone()),
            &spawn,
            &|_, _| panic!("a declined version must not even reach the confirm prompt"),
        );
        assert!(
            !called.load(Ordering::Relaxed),
            "a declined version must not be re-offered"
        );
    }

    #[test]
    fn a_stale_cancelled_state_does_not_un_decline_a_newer_version() {
        // Finding 3: `note_last_run_outcome_in` runs on every startup and
        // unconditionally used to overwrite the single-slot `declined`
        // marker with whatever version the persisted state file names — and
        // that file persists indefinitely after a Delete cancel. Scenario:
        // Delete-cancel v4 (declined records 4), then later decline v5
        // (declined records 5) through the normal offer flow. The next
        // startup's `note_last_run_outcome_in` must not see v4's leftover
        // Cancelled/Delete state and rewrite `declined` back down to 4 —
        // that would make the v5 prompt return every 24 hours despite the
        // user already having said no to it.
        let root = crate::downloader::tests::tempdir();
        std::fs::create_dir_all(crate::manifest::downloads_dir_in(&root)).expect("downloads dir");

        let mut state = crate::downloader::tests::a_state();
        state.version = 4;
        state.phase = crate::downloader::Phase::Cancelled;
        state.error = Some("delete".to_string());
        crate::downloader::write_state_in(&root, &state).expect("publish v4's leftover state");

        record_declined_in(&root, 5);

        note_last_run_outcome_in(&root);

        assert_eq!(
            read_declined_in(&root),
            Some(5),
            "a stale v4 state must not un-decline the already-declined v5"
        );
    }

    #[test]
    fn note_last_run_outcome_still_records_a_forward_decline() {
        // The guard added for finding 3 must only block moving the marker
        // backwards, not recording a genuinely newer decline.
        let root = crate::downloader::tests::tempdir();
        std::fs::create_dir_all(crate::manifest::downloads_dir_in(&root)).expect("downloads dir");
        record_declined_in(&root, 3);

        let mut state = crate::downloader::tests::a_state();
        state.version = 5;
        state.phase = crate::downloader::Phase::Failed;
        crate::downloader::write_state_in(&root, &state).expect("publish v5's failed state");

        note_last_run_outcome_in(&root);

        assert_eq!(read_declined_in(&root), Some(5));
    }

    #[test]
    fn a_declined_offer_can_still_be_started_by_hand() {
        // Fix A: the stated requirement is that a declined version stays
        // reachable through `/model download`. Before the fix, the job file
        // that command reads was written only inside `spawn_detached`, so a
        // decline (or a non-TTY run, exercised below) left nothing for
        // `start_from_manifest_in` to find and it answered "No model
        // download is pending" forever.
        let root = crate::downloader::tests::tempdir();
        let installed = manifest_text(3, 100);
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            &installed,
        )
        .expect("installed");
        let remote_text = catalog_text(4, 200);
        let (called, spawn) = spy_spawn();
        // `confirm` returns `Some(false)`: the user is asked and says no.
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(remote_text.clone()),
            &spawn,
            &|_, _| Some(false),
        );
        assert!(
            !called.load(Ordering::Relaxed),
            "a decline must not itself start the download"
        );

        let (started, spawn) = spy_spawn();
        let message = crate::downloader::start_from_manifest_in(&root, &spawn);
        assert!(
            started.load(Ordering::Relaxed),
            "the pending job must be handed to the spawner"
        );
        assert_eq!(
            message, "Downloading model manifest version 4 in the background.",
            "a declined version must still be startable by hand: {message}"
        );
    }

    #[test]
    fn a_headless_offer_can_still_be_started_by_hand() {
        // Fix A, the non-TTY half: `confirm` returning `None` (no controlling
        // terminal) must not, by itself, leave the job unrecorded either.
        let root = crate::downloader::tests::tempdir();
        let installed = manifest_text(3, 100);
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            &installed,
        )
        .expect("installed");
        let remote_text = catalog_text(4, 200);
        let (called, spawn) = spy_spawn();
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(remote_text.clone()),
            &spawn,
            &|_, _| None,
        );
        assert!(
            !called.load(Ordering::Relaxed),
            "a headless run must not itself start the download"
        );

        let (started, spawn) = spy_spawn();
        let message = crate::downloader::start_from_manifest_in(&root, &spawn);
        assert!(
            started.load(Ordering::Relaxed),
            "the pending job must be handed to the spawner"
        );
        assert_eq!(
            message, "Downloading model manifest version 4 in the background.",
            "a headless offer must still be startable by hand: {message}"
        );
    }

    /// A `State` for a finished job at `version`, in the given `phase`, with
    /// `error` set the way [`crate::downloader::finish_cancel`] (private to
    /// `downloader.rs`) would for a cancel of that kind.
    fn finished_state(
        version: u32,
        phase: crate::downloader::Phase,
        error: Option<&str>,
    ) -> crate::downloader::State {
        crate::downloader::State {
            set: crate::manifest::EngineId::DS4VISION.as_str().to_string(),
            pid: std::process::id(),
            version,
            current: String::new(),
            index: 0,
            of: 1,
            done_bytes: 0,
            total_bytes: 0,
            rate_bps: 0,
            phase,
            error: error.map(str::to_string),
            updated: crate::downloader::now_epoch(),
        }
    }

    #[test]
    fn a_keep_cancelled_version_is_still_offered_next_run() {
        // Fix C: `Cancel::Keep` means "stop now, resume later" — that is the
        // entire point of offering it separately from `Delete`. So it must
        // not be recorded as a decline, unlike a Delete cancel (next test).
        let root = crate::downloader::tests::tempdir();
        let installed = manifest_text(3, 100);
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            &installed,
        )
        .expect("installed");
        let remote_text = catalog_text(4, 200);
        std::fs::create_dir_all(crate::manifest::downloads_dir_in(&root)).expect("downloads dir");
        crate::downloader::write_state_in(
            &root,
            &finished_state(4, crate::downloader::Phase::Cancelled, Some("keep")),
        )
        .expect("seed a Keep-cancelled state");

        let (called, spawn) = spy_spawn();
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(remote_text.clone()),
            &spawn,
            &|_, _| Some(true),
        );
        assert!(
            called.load(Ordering::Relaxed),
            "a Keep-cancelled version must still be offered on the next run"
        );
    }

    #[test]
    fn a_delete_cancelled_version_is_not_re_offered() {
        let root = crate::downloader::tests::tempdir();
        let installed = manifest_text(3, 100);
        std::fs::write(
            installed_at(&root, crate::manifest::EngineId::DS4VISION),
            &installed,
        )
        .expect("installed");
        let remote_text = catalog_text(4, 200);
        std::fs::create_dir_all(crate::manifest::downloads_dir_in(&root)).expect("downloads dir");
        crate::downloader::write_state_in(
            &root,
            &finished_state(4, crate::downloader::Phase::Cancelled, Some("delete")),
        )
        .expect("seed a Delete-cancelled state");

        let (called, spawn) = spy_spawn();
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(remote_text.clone()),
            &spawn,
            &|_, _| panic!("a Delete-cancelled version must not even reach the confirm prompt"),
        );
        assert!(
            !called.load(Ordering::Relaxed),
            "a Delete-cancelled version must not be re-offered"
        );
    }

    #[test]
    fn an_adopt_writes_the_installed_manifest_and_spawns_nothing() {
        // Adopt-on-first-sight: the artifact on disk already matches the
        // remote manifest's size, so it is recorded as installed silently —
        // no prompt, no spawn.
        let root = crate::downloader::tests::tempdir();
        std::fs::create_dir_all(&root).expect("root");
        std::fs::write(
            crate::manifest::local_path_for_in(&root, crate::manifest::EngineId::DS4VISION, "main")
                .expect("main path"),
            vec![0u8; 100],
        )
        .expect("pre-existing model file");
        let text = catalog_text(3, 100);

        let (called, spawn) = spy_spawn();
        check_manifest_at_startup_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
            &|| Some(text.clone()),
            &spawn,
            &|_, _| panic!("an adopt must not reach the confirm prompt"),
        );
        assert!(!called.load(Ordering::Relaxed), "an adopt must not spawn");
        let recorded = crate::manifest::read_at(&crate::manifest::installed_path_in(
            &root,
            crate::manifest::EngineId::DS4VISION,
        ))
        .expect("installed manifest recorded");
        assert_eq!(recorded.version, 3);
    }

    /// The startup hints for a missing companion file name options a user can
    /// actually pass; `--vision`, `--mtp <path>` and `--dspark` were once
    /// suggested here and none of them is an option.
    #[test]
    fn the_missing_file_hints_name_real_options() {
        let parse = |args: &[&str]| {
            crate::config::parse_options(&args.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>())
        };
        assert!(parse(&["--mtp-off"]).is_ok());
        assert!(parse(&["--mtp-model", "/x/dspark.gguf"]).is_ok());
        assert!(
            parse(&["--vision", "/x"]).is_err(),
            "the hint must not suggest it"
        );
        assert!(
            parse(&["--dspark"]).is_err(),
            "the hint must not suggest it"
        );
    }
}
