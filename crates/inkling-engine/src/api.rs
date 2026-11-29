//! The library API B3 wraps: open a model file once, then run sessions on
//! Metal. Every function returns `Result`; bad tokens, a context beyond the
//! cache and short or corrupt files are errors, never panics.
//!
//! # Memory
//!
//! One live session per model is assumed. Each [`InklingModel::session`]
//! builds its own [`MetalBackend`]: the decode graph binds the mapped file
//! without copying, but the candle prefill uploads the dense weights per
//! session (about 0.7 GB for the mainline `Q8_0` file, 1.3 GB for the
//! unsloth file), and the K/V cache of every slot is allocated up front for
//! the whole context asked for: [`kv_bytes`] per position, 393,216 bytes
//! (f32, 48 slots, 8 KV heads of 128) on Inkling-2-Mini, so 50 MB for 128
//! positions, 3.2 GB for 8192 and 412 GB for the trained 1,048,576. Size
//! `ctx` deliberately: a context the device cannot hold is refused before
//! anything is allocated, and the cache never grows (a sequence that
//! reaches `ctx` gets an error). Conv checkpoints add 3.8 MB per 64
//! positions on the host.
//!
//! The cache's element type follows the environment: with
//! `INKLING_KV_F16=1` (read once per process, when the first session is
//! built) every session keeps K and V in f16, and [`kv_bytes`] and the
//! device-fit check count half the bytes (196,608 per position). The f16
//! cache is optional and not the default: it keeps the greedy tokens on the
//! real files but fails the decode router-pick gates (LAYOUTS.md "Optional
//! f16 K/V cache").
//!
//! # Verification
//!
//! `Session::verify` runs up to `VERIFY_MAX` tokens in one batched pass (the
//! block graph) and commits them; the scratch for a block of 8 is allocated
//! with the session (about `8 x` the one-token scratch plus the grouped-MoE
//! lists). No measured figure of that scratch is recorded; the K/V figures
//! above are exact (`kv_bytes`).

use std::path::Path;
use std::sync::Arc;

use flint_engine::file::GgufFile;

pub use crate::metalbackend::{KvBytes, kv_bytes};
pub use crate::session::VERIFY_MAX;

use crate::config::InklingConfig;
use crate::metalbackend::MetalBackend;
use crate::quant::tensor_len;
use crate::session::Backend as _;
use crate::session::Session;
use crate::weights::Weights;
use crate::{Result, err};

/// An opened, validated Inkling-2-Mini GGUF (either layout).
#[derive(Debug)]
pub struct InklingModel {
    file: GgufFile,
    weights: Weights,
    /// SHA-256 over the header (metadata and tensor directory, no weights)
    /// for snapshot signatures, computed at the first snapshot or restore.
    header_digest: std::sync::OnceLock<[u8; 32]>,
}

/// Refuses a file whose tensors do not all lie inside it.
///
/// # Errors
/// The first tensor that ends past the file, or whose size does not compute.
pub fn check_bounds(file: &GgufFile) -> Result<()> {
    let len = file.mapped_file().bytes().len() as u64;
    for t in file.header.tensors.values() {
        let n = t
            .elements()
            .ok_or_else(|| err(format!("tensor {} is too large", t.name)))?;
        let bytes =
            tensor_len(t.ggml_type, n).map_err(|e| err(format!("tensor {}: {e}", t.name)))?;
        let end = t
            .offset
            .checked_add(bytes)
            .ok_or_else(|| err(format!("tensor {} overflows", t.name)))?;
        if end > len {
            return Err(err(format!(
                "tensor {} ends at byte {end}, outside the file of {len} bytes",
                t.name
            )));
        }
    }
    Ok(())
}

impl InklingModel {
    /// Maps and validates `path`.
    ///
    /// # Errors
    /// An unreadable file, another architecture, a missing or misshapen
    /// tensor, or a tensor past the end of the file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = GgufFile::open(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let weights = Weights::new(file.header.clone())?;
        check_bounds(&file)?;
        Ok(Self {
            file,
            weights,
            header_digest: std::sync::OnceLock::new(),
        })
    }

    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        &self.weights.cfg
    }

    /// The header digest snapshots are signed with, computed once.
    fn header_digest(&self) -> &[u8; 32] {
        self.header_digest
            .get_or_init(|| crate::snapshot::header_digest(&self.file.header))
    }

    /// The K/V cache a session of `ctx` positions would allocate, of this
    /// process's cache type (f32, or f16 with `INKLING_KV_F16=1`).
    ///
    /// # Errors
    /// A size that overflows.
    pub fn kv_bytes(&self, ctx: usize) -> Result<KvBytes> {
        kv_bytes(&self.weights.cfg, ctx)
    }

    /// A new sequence of at most `ctx` positions on the first Metal device,
    /// its K/V cache f32, or f16 with `INKLING_KV_F16=1` (read once per
    /// process). See the module docs for what it costs.
    ///
    /// # Errors
    /// No Metal device, `ctx` zero or above the trained context, a K/V
    /// cache larger than the device holds, or a device failure.
    pub fn session(&self, ctx: usize) -> Result<Session<MetalBackend<'_>>> {
        Session::new(MetalBackend::new(&self.file, &self.weights.cfg, ctx)?)
    }

    /// [`Self::session`] for a caller that cannot hold a borrow (plank's
    /// engine, which must be `'static`): the session keeps this model alive
    /// through its own `Arc`, so dropping every other handle is fine.
    ///
    /// # Errors
    /// As [`Self::session`].
    pub fn owned_session(self: &Arc<Self>, ctx: usize) -> Result<OwnedSession> {
        let model = Arc::clone(self);
        // SAFETY: the `'static` is a lie told to the type system only; what
        // actually bounds the reference is `model`, and these invariants
        // keep it true:
        //
        // 1. The referent does not move or die early. `file` lives inside
        //    the `Arc`'s heap allocation, which stays put when the `Arc`
        //    value itself is moved (into `OwnedSession` below, or with it
        //    across threads) and is freed only when the last strong count
        //    goes. `OwnedSession` holds one count for its whole life.
        // 2. The session goes first. `OwnedSession` declares `session`
        //    before `model` and has no `Drop` impl, so the session (and the
        //    backend inside it, which holds the reference) drops before the
        //    count is released (`the_session_field_is_declared_before_the_
        //    model` pins the order). On the error path below the backend is
        //    a temporary dropped inside this function, before `model`.
        // 3. No unique access while the reference lives. `Arc::get_mut` and
        //    `Arc::try_unwrap` need the only count and `OwnedSession` keeps
        //    one; nothing hands out its `Arc` or a `&mut InklingModel`, and
        //    `GgufFile` is only read through `&` (its mapping's lazy Metal
        //    buffer sits behind a `Mutex`).
        // 4. The lifetime does not escape. The `'static` session type is a
        //    private field: every accessor returns borrows of `&self` /
        //    `&mut self` (elided), never `MetalBackend<'static>`, the
        //    `Session`, or anything typed with `'static` (the doc test on
        //    `OwnedSession` checks a borrow cannot outlive it).
        //    `MetalBackend::new` takes `&'a GgufFile` for any `'a`, so the
        //    backend itself cannot stash the reference anywhere longer-lived
        //    (a global, a spawned thread) without failing to compile.
        // 5. In-flight GPU work cannot read freed memory. Every decode
        //    command buffer is committed and waited on (`Queue::run`), and
        //    the prefill's logits come back through candle's `to_vec1`,
        //    whose readback waits for the device's command buffers
        //    (`MetalStorage::to_cpu` -> `wait_until_completed`), so no
        //    method leaves work running. Even if one did, the GPU never sees
        //    this Rust reference: the no-copy Metal buffer over the mapping
        //    owns its own clone of the `Mmap` (see
        //    `flint_engine::file::MappedFile`), and Metal retains every
        //    buffer a command buffer uses until it completes.
        //
        // `Send` (asserted below) is derived by the compiler; this crate has
        // no `unsafe impl Send`. It comes from upstream: `objc2-metal` 0.3
        // declares `MTLDevice` and `MTLCommandQueue` (our `Queue`) as
        // `Send + Sync` protocols, and `candle-metal-kernels` 0.9 has
        // `unsafe impl Send + Sync` for its `Device`, `Buffer`,
        // `ComputePipeline`, `Library`, `CommandBuffer` and `Commands`.
        // Each session owns its candle device and command stream (every
        // backend opens its own `Device::new_metal(0)`, with its own queue
        // and command-buffer pool), so a move between calls changes nothing
        // it submits to (`an_owned_session_gives_the_same_bits_across_threads`). Moving
        // the pair moves the `Arc` and the reference together, which also
        // needs `GgufFile: Sync`, again checked by the compiler.
        let file: &'static GgufFile = unsafe { &*std::ptr::from_ref(&model.file) };
        let session = Session::new(MetalBackend::new(file, &model.weights.cfg, ctx)?)?;
        Ok(OwnedSession { session, model })
    }
}

/// A session that owns its model, for a caller that must store both in one
/// `'static` value (plank's engine). Everything goes through its methods:
/// the session inside is typed for a lifetime the model's `Arc` backs, and
/// that type never leaves this struct. One owner moves it between threads;
/// it is not shared.
///
/// It is `Send`, and sharing it (`Sync`) is not a supported use: the
/// methods taking `&self` must stay read-only with respect to the session
/// state (`pos`, `tokens`, `snapshot`, which reads the device back), but
/// they still submit work on the session's one command stream, and nothing
/// here is designed for two threads doing that at once. Whatever the
/// compiler derives for `Sync`, hold it through one owner (a `Mutex` if it
/// must be reached from several threads).
///
/// A borrow from it ends with it:
///
/// ```compile_fail,E0515
/// # use std::sync::Arc;
/// # use inkling_engine::api::{InklingModel, OwnedSession};
/// fn leak(m: &Arc<InklingModel>) -> &'static [i32] {
///     let s = m.owned_session(8).unwrap();
///     s.tokens()
/// }
/// ```
#[derive(Debug)]
pub struct OwnedSession {
    // Declared before `model`: fields drop in declaration order, so the
    // session, which borrows the model's mapped file, is gone first. Do not
    // reorder (see the SAFETY comment in `InklingModel::owned_session`).
    session: Session<MetalBackend<'static>>,
    model: Arc<InklingModel>,
}

// One owner moves it between threads (plank's engine is `Send`). If this
// stops compiling, find the field that is not `Send`; never add an
// `unsafe impl Send`.
const _: fn() = || {
    fn is_send<T: Send>() {}
    is_send::<OwnedSession>();
};

impl OwnedSession {
    #[must_use]
    pub fn pos(&self) -> usize {
        self.session.pos()
    }

    /// The most positions the session holds (the `ctx` it was opened with).
    #[must_use]
    pub fn cap(&self) -> usize {
        self.session.backend().cap()
    }

    #[must_use]
    pub fn tokens(&self) -> &[i32] {
        self.session.tokens()
    }

    /// See [`Session::broken`].
    #[must_use]
    pub fn broken(&self) -> Option<&str> {
        self.session.broken()
    }

    /// # Errors
    /// As [`Session::prefill`].
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<&[f32]> {
        self.session.prefill(tokens)
    }

    /// # Errors
    /// As [`Session::decode_step`].
    pub fn decode_step(&mut self, token: i32) -> Result<&[f32]> {
        self.session.decode_step(token)
    }

    /// # Errors
    /// As [`Session::truncate`].
    pub fn truncate(&mut self, p: usize) -> Result<()> {
        self.session.truncate(p)
    }

    /// The whole session as bytes for [`Self::restore`] (the `PLIK`
    /// layout, `snapshot.rs`): on Inkling-2-Mini
    /// [`crate::SNAPSHOT_BYTES_PER_POSITION`] bytes per position (393,216 of
    /// f32 K/V, 59,904 of conv checkpoints, the token; an f16 cache's K/V
    /// travels as f32 too) plus [`crate::SNAPSHOT_FIXED_BYTES`] fixed (the
    /// position-0 checkpoint, the conv history at the position, the last
    /// logits), measured by `tests/snapshot_real.rs` on both files.
    ///
    /// # Errors
    /// A broken session, or a device read failure.
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        crate::snapshot::write(&self.session, self.model.header_digest())
    }

    /// Replaces the session with a [`Self::snapshot`] of a session on the
    /// same model file header (metadata and tensor directory), config and
    /// K/V cache type, and of at most this session's context. The restored session is the original bit for bit.
    ///
    /// # Errors
    /// A blob that does not match (the message starts with `snapshot:` and
    /// the session is exactly as before), a broken session, or a device
    /// failure while writing, after which the session is broken (see
    /// [`Self::broken`]) and keeps the tokens it had.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<()> {
        crate::snapshot::read(&mut self.session, self.model.header_digest(), bytes)
    }

    /// The model the session runs.
    #[must_use]
    pub fn model(&self) -> &InklingModel {
        &self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmodel::{gguf_bytes, synth_model, tiny_model_cfg};

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("inkling-api-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("model.gguf");
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn open_reads_a_valid_file_and_names_what_is_wrong_with_others() {
        let c = tiny_model_cfg();
        let bytes = gguf_bytes(&c, &synth_model(&c));
        let m = InklingModel::open(&write_tmp("ok", &bytes)).unwrap();
        assert_eq!(m.config(), &c);
        let e = InklingModel::open(Path::new("/nonexistent/inkling.gguf")).unwrap_err();
        assert!(e.0.contains("inkling.gguf"), "{e}");
        let short = &bytes[..bytes.len() - 64];
        let e = InklingModel::open(&write_tmp("short", short)).unwrap_err();
        // check_bounds names the first tensor past the end (GgufFile::open
        // and Weights::new both accept the short file)
        assert!(
            e.0.contains("ends at byte") && e.0.contains("outside the file of"),
            "{e}"
        );
        let e = InklingModel::open(&write_tmp("garbage", b"GGUF not really")).unwrap_err();
        assert!(!e.0.is_empty());
    }

    /// Prints the Metal device the test runs on, or `SKIPPED` and `false`.
    fn metal() -> bool {
        use objc2_metal::MTLDevice;
        if let Ok(candle_core::Device::Metal(d)) = candle_core::Device::new_metal(0) {
            let raw: &objc2::runtime::ProtocolObject<dyn MTLDevice> = d.device().as_ref();
            println!("running on Metal device {}", raw.name());
            true
        } else {
            eprintln!("SKIPPED: no Metal device");
            false
        }
    }

    #[test]
    fn sessions_refuse_impossible_contexts_and_bad_tokens() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = InklingModel::open(&write_tmp("sess", &gguf_bytes(&c, &synth_model(&c)))).unwrap();
        assert!(m.session(0).is_err());
        assert!(m.session(c.context_length + 1).is_err());
        let mut s = m.session(8).unwrap();
        assert!(
            s.prefill(&[i32::try_from(c.vocab_padded).unwrap()])
                .is_err()
        );
        assert!(s.prefill(&[-1]).is_err());
        assert!(s.prefill(&[0; 9]).is_err());
        s.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(s.pos(), 3);
        assert!(s.truncate(4).is_err());
        s.truncate(1).unwrap();
        assert_eq!(s.logits().map(<[f32]>::len), Some(c.vocab));
    }

    #[test]
    fn an_owned_session_outlives_the_handle_it_was_made_from() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = Arc::new(
            InklingModel::open(&write_tmp("owned", &gguf_bytes(&c, &synth_model(&c)))).unwrap(),
        );
        let mut borrowed = m.session(16).unwrap();
        let want = borrowed.prefill(&[1, 2, 3]).unwrap().to_vec();
        let want_step = borrowed.decode_step(4).unwrap().to_vec();
        drop(borrowed);
        let mut owned = m.owned_session(16).unwrap();
        drop(m); // the session keeps the model alive
        assert_eq!(owned.cap(), 16);
        let got = owned.prefill(&[1, 2, 3]).unwrap().to_vec();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "same weights, same kernels");
        assert_eq!(bits(owned.decode_step(4).unwrap()), bits(&want_step));
        assert_eq!((owned.pos(), owned.tokens()), (4, &[1, 2, 3, 4][..]));
        owned.truncate(1).unwrap();
        assert_eq!(owned.pos(), 1);
        assert!(owned.broken().is_none());
        assert!(owned.truncate(5).is_err());
    }

    #[test]
    fn an_owned_session_refuses_what_a_borrowed_one_refuses() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = Arc::new(
            InklingModel::open(&write_tmp("owned2", &gguf_bytes(&c, &synth_model(&c)))).unwrap(),
        );
        assert!(m.owned_session(0).is_err());
        assert!(m.owned_session(c.context_length + 1).is_err());
        // a refused session leaves no count behind
        assert_eq!(Arc::strong_count(&m), 1);
    }

    /// The session holds exactly one count on the model for as long as it
    /// lives and releases it on drop, also on another thread (`Send`), with
    /// the model's other handles gone first.
    #[test]
    fn an_owned_session_holds_one_count_and_runs_on_another_thread() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = Arc::new(
            InklingModel::open(&write_tmp("owned3", &gguf_bytes(&c, &synth_model(&c)))).unwrap(),
        );
        let mut owned = m.owned_session(8).unwrap();
        assert_eq!(Arc::strong_count(&m), 2);
        assert!(std::ptr::eq(owned.model(), Arc::as_ptr(&m)));
        let weak = Arc::downgrade(&m);
        drop(m);
        assert_eq!(weak.strong_count(), 1, "the session's count is the last");
        owned.prefill(&[1, 2]).unwrap();
        let weak2 = weak.clone();
        let pos = std::thread::spawn(move || {
            assert_eq!(weak2.strong_count(), 1);
            owned.decode_step(3).unwrap();
            owned.pos()
            // `owned` drops here, on this thread
        })
        .join()
        .unwrap();
        assert_eq!(pos, 3);
        assert_eq!(
            weak.strong_count(),
            0,
            "dropping the session frees the model"
        );
    }

    /// The way plank uses it: prefill on one thread, decode on another,
    /// bit for bit what one thread computes with a borrowed session (the
    /// prefill's device state must be complete and visible after the move).
    #[test]
    fn an_owned_session_gives_the_same_bits_across_threads() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = Arc::new(
            InklingModel::open(&write_tmp("owned4", &gguf_bytes(&c, &synth_model(&c)))).unwrap(),
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut borrowed = m.session(16).unwrap();
        let want_pre = bits(borrowed.prefill(&[1, 2, 3]).unwrap());
        let want = [5, 6, 7].map(|t| bits(borrowed.decode_step(t).unwrap()));
        drop(borrowed);
        let mut owned = m.owned_session(16).unwrap();
        drop(m);
        let (got_pre, mut owned) = std::thread::spawn(move || {
            let pre = bits(owned.prefill(&[1, 2, 3]).unwrap());
            (pre, owned)
        })
        .join()
        .unwrap();
        assert_eq!(got_pre, want_pre);
        for (i, t) in [5, 6, 7].into_iter().enumerate() {
            let (step, o) = std::thread::spawn(move || {
                let step = bits(owned.decode_step(t).unwrap());
                (step, owned)
            })
            .join()
            .unwrap();
            assert_eq!(step, want[i], "decode step {i} on its own thread");
            owned = o;
        }
        assert_eq!(owned.tokens(), &[1, 2, 3, 5, 6, 7]);
    }

    /// Drop order is the soundness argument of `OwnedSession` and no test
    /// can observe a use-after-free that happens to read still-mapped
    /// memory, so pin the declaration order in the source itself: `session`
    /// (which borrows the model) must come before `model`.
    #[test]
    fn the_session_field_is_declared_before_the_model() {
        let src = include_str!("api.rs");
        let start = src
            .find("pub struct OwnedSession {")
            .expect("OwnedSession is declared");
        let body = &src[start..start + src[start..].find("\n}").expect("its body closes")];
        let fields: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(": "))
            .collect();
        assert_eq!(
            fields,
            [
                "session: Session<MetalBackend<'static>>,",
                "model: Arc<InklingModel>,"
            ],
            "OwnedSession must hold exactly these fields in this order"
        );
        // and no Drop impl that could touch the model before the session
        assert!(!src.contains(concat!("Drop ", "for OwnedSession")));
    }
}
