//! A session as bytes (`PLIK`): tokens, last logits, conv checkpoints, the
//! conv history at the position, and every slot's K and V rows. Restoring
//! copies state back, so a restored session is the original bit for bit.
//!
//! The layout, all integers little endian:
//!
//! | field | bytes |
//! |---|---|
//! | magic `PLIK` | 4 |
//! | format `2u32` | 4 |
//! | signature: `u32` length, then the text of [`signature`] | 4 + n |
//! | `n_tokens: u32`, then the tokens as `i32` | 4 + 4n |
//! | `has_logits: u8`, then `vocab` f32 when 1 | 1 + 4v |
//! | `n_checkpoints: u32`, then per checkpoint `pos: u64` and its conv floats | |
//! | the conv floats at `pos` | |
//! | per slot: K rows `0..pos`, then V rows `0..pos`, f32 | |
//!
//! The conv floats of one snapshot are, for each slot, each of the four
//! streams' `hist`, f32. Their lengths follow from the config, so none is
//! stored. K/V is f32 whatever the cache type (an f16 cache widens and
//! narrows exactly), and rows past `pos` are dead and not stored.
//!
//! The signature is the config's `Debug` text, the K/V cache type and a
//! SHA-256 of the GGUF header ([`header_digest`]: every metadata key and
//! value, tokenizer included, and every tensor's name, dims and type; no
//! weights, so a `.ggd` delta of the same file keeps its blobs). A blob
//! from another shape, layout, quantisation, tokenizer or cache type is
//! refused. Format 1 (without the digest) is refused as another format.
//!
//! [`read`] checks every field and length before it writes anything, so a
//! refused blob leaves the session exactly as it was; once it writes, a
//! failure (including one the device reports at the final synchronize)
//! poisons the session ([`Session::broken`]).
//!
//! Not restored: the decode graph's router rows and `last_tn`, so
//! `DecodeGraph::last_routes` still describes the session's previous
//! occupant after a restore. Nothing (plank included) may read routes after
//! a restore before the next forward call.

#![expect(
    clippy::many_single_char_names,
    reason = "s, b, c, n, p, r: session, backend, config, positions, parsed blob, reader"
)]

use std::collections::BTreeMap;

use flint_engine::gguf::Header;
use sha2::{Digest, Sha256};

use crate::metalbackend::MetalBackend;
use crate::session::{Backend, CHECKPOINT_EVERY, Session};
use crate::state::{ConvSnapshot, ConvState};
use crate::{Result, err};

const MAGIC: &[u8; 4] = b"PLIK";
const FORMAT: u32 = 2;

/// Feeds `Debug` output straight into the hasher: the token list alone is
/// megabytes of text on the real files, never worth materializing.
struct HashWriter<'a>(&'a mut Sha256);

impl std::fmt::Write for HashWriter<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

/// SHA-256 over a GGUF header: every metadata key with its value's `Debug`
/// form (tokenizer keys included) and every tensor's name, dims and type,
/// in key order. Never the weights or the tensor offsets. Callers cache it
/// (`InklingModel` computes it once).
pub(crate) fn header_digest(h: &Header) -> [u8; 32] {
    use std::fmt::Write as _;
    let mut hasher = Sha256::new();
    let mut w = HashWriter(&mut hasher);
    // writing into a hasher cannot fail
    let _ = w.write_str("inkling-engine header v1\0");
    for (k, v) in &h.metadata {
        let _ = write!(w, "{k}\0{v:?}\0");
    }
    for (name, t) in &h.tensors {
        let _ = write!(w, "{name}\0{:?}\0{}\0", t.dims, t.ggml_type);
    }
    hasher.finalize().into()
}

/// What a blob must have been written for: the config, the cache type and
/// the file header's digest.
pub(crate) fn signature(b: &MetalBackend<'_>, digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut s = format!("{:?} kv={:?} gguf=", b.config(), b.state().kv);
    for x in digest {
        let _ = write!(s, "{x:02x}");
    }
    s
}

fn too_large() -> crate::Error {
    err("snapshot: the session is too large to describe")
}

fn put_f32(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn put_u32(out: &mut Vec<u8>, n: usize) -> Result<()> {
    out.extend_from_slice(&u32::try_from(n).map_err(|_| too_large())?.to_le_bytes());
    Ok(())
}

/// The conv lengths every snapshot of this config has, `[slot][stream]`
/// flattened to one list (slot-major).
fn conv_lengths(template: &ConvState, slots: usize) -> Vec<usize> {
    let one: Vec<usize> = template.hist.iter().map(Vec::len).collect();
    one.iter()
        .copied()
        .cycle()
        .take(one.len() * slots)
        .collect()
}

fn put_conv(out: &mut Vec<u8>, s: &ConvSnapshot, lengths: &[usize]) -> Result<()> {
    let got: Vec<usize> = s
        .slots
        .iter()
        .flat_map(|slot| slot.hist.iter().map(Vec::len))
        .collect();
    if got != lengths {
        return Err(err(format!(
            "snapshot: the conv history at {} has another shape",
            s.pos
        )));
    }
    for slot in &s.slots {
        for h in &slot.hist {
            put_f32(out, h);
        }
    }
    Ok(())
}

/// The session as bytes.
///
/// # Errors
/// A broken session, bookkeeping that the reader would refuse (never
/// expected), a size past `u32`, or a device read failure.
pub(crate) fn write(s: &Session<MetalBackend<'_>>, digest: &[u8; 32]) -> Result<Vec<u8>> {
    if let Some(why) = s.broken() {
        return Err(err(format!("snapshot: the session is broken ({why})")));
    }
    let b = s.backend();
    let c = b.config();
    let n = s.pos();
    if b.pos() != n {
        return Err(err(format!(
            "snapshot: the backend is at {} but the session at {n}",
            b.pos()
        )));
    }
    let want: Vec<usize> = (0..=n / CHECKPOINT_EVERY)
        .map(|i| i * CHECKPOINT_EVERY)
        .collect();
    if s.checkpoints().keys().copied().ne(want.iter().copied()) {
        return Err(err(format!(
            "snapshot: the checkpoints {:?} are not every {CHECKPOINT_EVERY} up to {n}",
            s.checkpoint_positions()
        )));
    }
    if let Some(l) = s.logits()
        && l.len() != c.vocab
    {
        return Err(err(format!(
            "snapshot: {} logits, not the vocabulary's {}",
            l.len(),
            c.vocab
        )));
    }
    let sig = signature(b, digest);
    let lengths = conv_lengths(&ConvState::new(c), c.slots);
    let conv_bytes = lengths.iter().sum::<usize>() * 4;
    let kv_w = c.kv_heads * c.head_dim;
    // the exact size, so a blob of gigabytes is allocated once
    let size = (|| {
        let kv = c
            .slots
            .checked_mul(2)?
            .checked_mul(n)?
            .checked_mul(kv_w)?
            .checked_mul(4)?;
        let ck = want.len().checked_mul(8 + conv_bytes)?;
        let logits = s.logits().map_or(0, |l| l.len() * 4);
        (12 + sig.len() + 4 + 1 + 4)
            .checked_add(n.checked_mul(4)?)?
            .checked_add(logits)?
            .checked_add(ck)?
            .checked_add(conv_bytes)?
            .checked_add(kv)
    })()
    .ok_or_else(too_large)?;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT.to_le_bytes());
    put_u32(&mut out, sig.len())?;
    out.extend_from_slice(sig.as_bytes());
    put_u32(&mut out, n)?;
    for t in s.tokens() {
        out.extend_from_slice(&t.to_le_bytes());
    }
    match s.logits() {
        Some(l) => {
            out.push(1);
            put_f32(&mut out, l);
        }
        None => out.push(0),
    }
    put_u32(&mut out, want.len())?;
    for (pos, snap) in s.checkpoints() {
        out.extend_from_slice(&(*pos as u64).to_le_bytes());
        put_conv(&mut out, snap, &lengths)?;
    }
    put_conv(&mut out, &b.snapshot()?, &lengths)?;
    for slot in 0..c.slots {
        let (k, v) = b.state().kv_host(slot)?;
        put_f32(&mut out, &k);
        put_f32(&mut out, &v);
    }
    debug_assert_eq!(out.len(), size, "the size computed up front");
    Ok(out)
}

/// A bounds-checked reader over the blob: every length is checked against
/// what is left before anything is sliced or allocated from it.
struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let short = || {
            err(format!(
                "snapshot: {n} more bytes needed at offset {}",
                self.at
            ))
        };
        let end = self.at.checked_add(n).ok_or_else(short)?;
        let s = self.b.get(self.at..end).ok_or_else(short)?;
        self.at = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn len32(&mut self) -> Result<usize> {
        usize::try_from(self.u32()?).map_err(|_| too_large())
    }

    fn u64(&mut self) -> Result<u64> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }

    /// `n` f32, `n` taken from the config (never from the blob).
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let bytes = n.checked_mul(4).ok_or_else(too_large)?;
        Ok(decode_f32(self.take(bytes)?))
    }

    fn conv(&mut self, pos: usize, template: &ConvState, slots: usize) -> Result<ConvSnapshot> {
        let slots = (0..slots)
            .map(|_| {
                Ok(ConvState {
                    hist: [
                        self.f32s(template.hist[0].len())?,
                        self.f32s(template.hist[1].len())?,
                        self.f32s(template.hist[2].len())?,
                        self.f32s(template.hist[3].len())?,
                    ],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ConvSnapshot { pos, slots })
    }

    fn rest(&self) -> usize {
        self.b.len() - self.at
    }
}

fn decode_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}

/// A blob that passed every check, ready to be written.
struct Parsed<'a> {
    tokens: Vec<i32>,
    logits: Option<Vec<f32>>,
    checkpoints: BTreeMap<usize, ConvSnapshot>,
    conv: ConvSnapshot,
    /// Per slot, K rows then V rows, f32 LE, exactly the right length.
    kv: &'a [u8],
}

/// Phase 1: every check, nothing written.
fn parse<'a>(
    s: &Session<MetalBackend<'_>>,
    digest: &[u8; 32],
    bytes: &'a [u8],
) -> Result<Parsed<'a>> {
    if let Some(why) = s.broken() {
        return Err(err(format!("snapshot: the session is broken ({why})")));
    }
    let b = s.backend();
    let c = b.config();
    let mut r = Cursor { b: bytes, at: 0 };
    if r.take(4)? != MAGIC {
        return Err(err("snapshot: not a PLIK blob"));
    }
    let format = r.u32()?;
    if format != FORMAT {
        return Err(err(format!(
            "snapshot: format {format}, this build reads {FORMAT}"
        )));
    }
    let sig = signature(b, digest);
    let len = r.len32()?;
    if len != sig.len() || r.take(len)? != sig.as_bytes() {
        return Err(err(
            "snapshot: written for another model file, shape or K/V cache type",
        ));
    }
    let n = r.len32()?;
    if n > b.cap() {
        return Err(err(format!(
            "snapshot: {n} positions do not fit the context of {}",
            b.cap()
        )));
    }
    let raw = r.take(n.checked_mul(4).ok_or_else(too_large)?)?;
    let tokens: Vec<i32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| i32::from_le_bytes(*x))
        .collect();
    if let Some(t) = tokens
        .iter()
        .find(|t| usize::try_from(**t).map_or(true, |t| t >= c.vocab_padded))
    {
        return Err(err(format!(
            "snapshot: token {t} is outside the vocabulary"
        )));
    }
    let logits = match r.u8()? {
        0 => None,
        1 if n > 0 => Some(r.f32s(c.vocab)?),
        1 => return Err(err("snapshot: logits without a token")),
        x => return Err(err(format!("snapshot: has_logits is {x}"))),
    };
    let n_ck = r.len32()?;
    let want_ck = n / CHECKPOINT_EVERY + 1;
    if n_ck != want_ck {
        return Err(err(format!(
            "snapshot: {n_ck} checkpoints, {n} positions have {want_ck}"
        )));
    }
    let template = ConvState::new(c);
    let mut checkpoints = BTreeMap::new();
    for i in 0..n_ck {
        let want = i * CHECKPOINT_EVERY;
        let pos = r.u64()?;
        if pos != want as u64 {
            return Err(err(format!(
                "snapshot: checkpoint {i} is at {pos}, not {want}"
            )));
        }
        checkpoints.insert(want, r.conv(want, &template, c.slots)?);
    }
    let conv = r.conv(n, &template, c.slots)?;
    let kv_len = c
        .slots
        .checked_mul(2)
        .and_then(|x| x.checked_mul(n))
        .and_then(|x| x.checked_mul(c.kv_heads))
        .and_then(|x| x.checked_mul(c.head_dim))
        .and_then(|x| x.checked_mul(4))
        .ok_or_else(too_large)?;
    if r.rest() > kv_len {
        return Err(err(format!(
            "snapshot: {} bytes past the end of the K/V rows",
            r.rest() - kv_len
        )));
    }
    let kv = r.take(kv_len)?;
    Ok(Parsed {
        tokens,
        logits,
        checkpoints,
        conv,
        kv,
    })
}

#[cfg(test)]
thread_local! {
    /// Fails the restore right after this slot's K/V was written.
    static FAIL_AFTER_SLOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Phase 2: the writes. Decoding the checked K/V bytes cannot fail, and it
/// is done one slot at a time: the host peak is the blob, the parsed conv
/// snapshots in [`Parsed`] (`n / 64 + 2` of them, about 3.8 MB each on
/// Inkling-2-Mini) and one slot's K and V as f32, plus the device
/// temporaries `load_kv` makes for that slot (`from_slice`, and `to_dtype`
/// for an f16 cache). The device is synchronized before the bookkeeping is
/// replaced, so a GPU-side failure of the copies poisons the session here
/// instead of surfacing at the next forward call.
fn apply(s: &mut Session<MetalBackend<'_>>, p: Parsed<'_>) -> Result<()> {
    let n = p.tokens.len();
    let (slots, kv_w) = {
        let c = s.backend().config();
        (c.slots, c.kv_heads * c.head_dim)
    };
    let rows = n * kv_w * 4; // checked in `parse` as part of the K/V length
    let written = (|| -> Result<()> {
        let st = s.backend_mut().state_mut();
        for slot in 0..slots {
            let at = slot * 2 * rows;
            let k = decode_f32(&p.kv[at..at + rows]);
            let v = decode_f32(&p.kv[at + rows..at + 2 * rows]);
            st.load_kv(slot, n, &k, &v)?;
            #[cfg(test)]
            if FAIL_AFTER_SLOT.with(std::cell::Cell::get) == Some(slot) {
                return Err(err("injected failure"));
            }
        }
        st.pos = n;
        st.restore(&p.conv)?;
        if let Some(t) = st.k.first() {
            t.device().synchronize()?;
        }
        Ok(())
    })();
    if let Err(e) = written {
        return Err(s.mark_broken(format!("snapshot: restore failed part way: {e}")));
    }
    s.replace(p.tokens, p.checkpoints, p.logits);
    Ok(())
}

/// Replaces the session's state with a [`write`] blob.
///
/// # Errors
/// A blob that does not match (the session is unchanged), or a device
/// failure while writing (the session is then broken).
pub(crate) fn read(
    s: &mut Session<MetalBackend<'_>>,
    digest: &[u8; 32],
    bytes: &[u8],
) -> Result<()> {
    let p = parse(s, digest, bytes)?;
    apply(s, p)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use flint_engine::file::GgufFile;

    use super::*;
    use crate::api::InklingModel;
    use crate::prefill::KvType;
    use crate::testmodel::{gguf_bytes, gguf_bytes_q8, synth_model, tiny_model_cfg};

    fn metal() -> bool {
        if candle_core::Device::new_metal(0).is_err() {
            eprintln!("SKIPPED: no Metal device");
            return false;
        }
        true
    }

    /// Writes `bytes` to a fresh temp dir, hands the path to `open`, then
    /// removes the dir: the opened file stays mapped, so nothing is left
    /// behind on disk.
    fn with_file<T>(name: &str, bytes: &[u8], open: impl FnOnce(&Path) -> T) -> T {
        let dir = std::env::temp_dir().join(format!("inkling-snap-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("model.gguf");
        std::fs::write(&p, bytes).unwrap();
        let out = open(&p);
        std::fs::remove_dir_all(&dir).unwrap();
        out
    }

    fn tiny_bytes() -> Vec<u8> {
        let c = tiny_model_cfg();
        gguf_bytes(&c, &synth_model(&c))
    }

    fn open_model(name: &str, bytes: &[u8]) -> Arc<InklingModel> {
        Arc::new(with_file(name, bytes, |p| InklingModel::open(p).unwrap()))
    }

    fn model(name: &str) -> Option<Arc<InklingModel>> {
        if !metal() {
            return None;
        }
        Some(open_model(name, &tiny_bytes()))
    }

    fn u32_at(b: &[u8], at: usize) -> usize {
        usize::try_from(u32::from_le_bytes(b[at..at + 4].try_into().unwrap())).unwrap()
    }

    /// The section boundaries of a blob of the tiny model with logits and
    /// no checkpoint past 0 (fewer than 64 tokens): the end of the magic,
    /// format, signature length, signature, `n_tokens`, tokens,
    /// `has_logits`, logits, `n_checkpoints`, checkpoint 0's position, its
    /// conv, the conv at pos, and the K/V rows (the whole blob).
    fn boundaries(blob: &[u8]) -> Vec<usize> {
        let c = tiny_model_cfg();
        let conv =
            crate::state::stream_widths(&c).iter().sum::<usize>() * (c.conv_len - 1) * c.slots * 4;
        let sig_end = 12 + u32_at(blob, 8);
        let n = u32_at(blob, sig_end);
        assert!(n < CHECKPOINT_EVERY);
        let toks = sig_end + 4 + 4 * n;
        let logits = toks + 1 + 4 * c.vocab;
        let ck_pos = logits + 4 + 8;
        let mut b = vec![4, 8, 12, sig_end, sig_end + 4, toks, toks + 1, logits];
        b.extend([
            logits + 4,
            ck_pos,
            ck_pos + conv,
            ck_pos + 2 * conv,
            blob.len(),
        ]);
        b
    }

    fn seq(n: usize) -> Vec<i32> {
        (0..n)
            .map(|i| i32::try_from((i * 7 + 3) % 10).unwrap())
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Offsets into a blob: (`n_tokens`, `has_logits`, `n_checkpoints`).
    fn offsets(blob: &[u8], logits: bool) -> (usize, usize, usize) {
        let nt = 12 + u32_at(blob, 8);
        let hl = nt + 4 + 4 * u32_at(blob, nt);
        let nc = hl
            + 1
            + if logits {
                4 * tiny_model_cfg().vocab
            } else {
                0
            };
        (nt, hl, nc)
    }

    fn put32(b: &mut [u8], at: usize, x: u32) {
        b[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }

    #[test]
    fn a_restored_session_continues_bit_for_bit() {
        let Some(m) = model("cont") else { return };
        let mut a = m.owned_session(256).unwrap();
        a.prefill(&seq(70)).unwrap();
        for t in [1, 2, 3, 4, 5] {
            a.decode_step(t).unwrap();
        }
        let blob = a.snapshot().unwrap();
        let mut b = m.owned_session(256).unwrap();
        b.prefill(&seq(9)).unwrap(); // a session that already holds something else
        b.restore(&blob).unwrap();
        assert_eq!(b.tokens(), a.tokens());
        assert_eq!(b.snapshot().unwrap(), blob, "the same state, byte for byte");
        for t in [6, 7, 8, 9, 0, 1, 2, 3, 4, 5] {
            let x = bits(a.decode_step(t).unwrap());
            assert_eq!(bits(b.decode_step(t).unwrap()), x, "step {t}");
        }
        // the checkpoints came along: a truncation behaves the same on both
        a.truncate(66).unwrap();
        b.truncate(66).unwrap();
        assert_eq!(
            bits(a.decode_step(2).unwrap()),
            bits(b.decode_step(2).unwrap())
        );
        // and a multi-token prefill across 128 (the candle prefill path)
        let more = seq(80);
        assert_eq!(
            bits(a.prefill(&more).unwrap()),
            bits(b.prefill(&more).unwrap())
        );
        assert_eq!(a.snapshot().unwrap(), b.snapshot().unwrap());
    }

    /// Restoring into a session that is further along (its dead rows past
    /// the blob's position are never read), at the checkpoint edges, and a
    /// snapshot taken after a truncation.
    #[test]
    fn edges_and_longer_targets_restore_exactly() {
        let Some(m) = model("edges") else { return };
        for n in [1, 63, 64, 65, 128] {
            let mut a = m.owned_session(256).unwrap();
            a.prefill(&seq(n)).unwrap();
            let blob = a.snapshot().unwrap();
            let mut b = m.owned_session(256).unwrap();
            b.prefill(&seq(200)).unwrap();
            b.restore(&blob).unwrap();
            assert_eq!(b.snapshot().unwrap(), blob, "{n}");
            for t in [4, 9, 1] {
                let x = bits(a.decode_step(t).unwrap());
                assert_eq!(bits(b.decode_step(t).unwrap()), x, "{n}: token {t}");
            }
        }
        // after a truncation (logits from the replay, checkpoints dropped)
        let mut a = m.owned_session(256).unwrap();
        a.prefill(&seq(150)).unwrap();
        a.truncate(100).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = m.owned_session(256).unwrap();
        b.restore(&blob).unwrap();
        assert_eq!(b.snapshot().unwrap(), blob);
        assert_eq!(
            bits(a.decode_step(3).unwrap()),
            bits(b.decode_step(3).unwrap())
        );
        // after truncate(0): no logits
        a.truncate(0).unwrap();
        let blob = a.snapshot().unwrap();
        b.restore(&blob).unwrap();
        assert_eq!(b.pos(), 0);
        assert_eq!(
            bits(a.prefill(&seq(3)).unwrap()),
            bits(b.prefill(&seq(3)).unwrap())
        );
    }

    #[test]
    fn an_empty_session_round_trips() {
        let Some(m) = model("empty") else { return };
        let a = m.owned_session(64).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = m.owned_session(64).unwrap();
        b.prefill(&seq(5)).unwrap();
        b.restore(&blob).unwrap();
        assert_eq!(b.pos(), 0);
        assert_eq!(b.snapshot().unwrap(), blob);
        b.prefill(&seq(5)).unwrap();
    }

    #[test]
    fn a_refused_blob_leaves_the_session_as_it_was() {
        let Some(m) = model("refuse") else { return };
        let mut a = m.owned_session(128).unwrap();
        a.prefill(&seq(70)).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = m.owned_session(64).unwrap(); // too small for 70 tokens
        b.prefill(&seq(5)).unwrap();
        let before = bits(b.decode_step(1).unwrap());
        let held = b.snapshot().unwrap();
        // a blob that fits b, to corrupt past the context check
        let mut small = m.owned_session(64).unwrap();
        small.prefill(&seq(10)).unwrap();
        let fits = small.snapshot().unwrap();
        let (snt, shl, snc) = offsets(&fits, true);
        let edit = |base: &[u8], f: &dyn Fn(&mut Vec<u8>)| {
            let mut v = base.to_vec();
            f(&mut v);
            v
        };
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("context", blob.clone()),
            ("magic", edit(&fits, &|v| v[0] = b'X')),
            ("format 1", edit(&fits, &|v| put32(v, 4, 1))),
            ("format 3", edit(&fits, &|v| put32(v, 4, 3))),
            ("config", edit(&fits, &|v| v[12] ^= 1)),
            ("sig len", edit(&fits, &|v| put32(v, 8, u32::MAX))),
            ("n_tokens", edit(&fits, &|v| put32(v, snt, u32::MAX))),
            ("token", edit(&fits, &|v| put32(v, snt + 4, 12))),
            (
                "negative token",
                edit(&fits, &|v| put32(v, snt + 4, u32::MAX)),
            ),
            ("has_logits", edit(&fits, &|v| v[shl] = 2)),
            ("n_checkpoints", edit(&fits, &|v| put32(v, snc, u32::MAX))),
            ("n_checkpoints - 1", edit(&fits, &|v| put32(v, snc, 0))),
            ("n_checkpoints + 1", edit(&fits, &|v| put32(v, snc, 2))),
            ("logits, no token", {
                let e = m.owned_session(64).unwrap().snapshot().unwrap();
                let (_, hl, _) = offsets(&e, false);
                edit(&e, &|v| v[hl] = 1)
            }),
            ("checkpoint pos", edit(&fits, &|v| v[snc + 4] = 1)),
            ("short", fits[..fits.len() - 5].to_vec()),
            ("trailing", edit(&fits, &|v| v.push(0))),
            ("header", fits[..6].to_vec()),
            ("empty", Vec::new()),
        ];
        let mut cases = cases;
        for at in boundaries(&fits) {
            cases.push(("cut 1 byte before a section end", fits[..at - 1].to_vec()));
            if at < fits.len() {
                cases.push(("cut at a section end", fits[..at].to_vec()));
            }
        }
        for (what, bytes) in &cases {
            let Err(e) = b.restore(bytes) else {
                panic!("{what}: accepted")
            };
            assert!(e.0.starts_with("snapshot:"), "{what}: {e}");
            assert!(b.broken().is_none(), "{what}");
            assert_eq!(b.pos(), 6, "{what}");
            assert_eq!(b.snapshot().unwrap(), held, "{what}: nothing written");
        }
        b.truncate(5).unwrap();
        assert_eq!(
            bits(b.decode_step(1).unwrap()),
            before,
            "still the same session"
        );
        // and the unedited small blob is accepted
        b.restore(&fits).unwrap();
        assert_eq!(b.pos(), 10);
    }

    /// A session of another config (the q8 tiny model: wider hidden and
    /// heads) refuses the blob and stays as it was.
    #[test]
    fn another_model_refuses_the_blob() {
        let Some(m) = model("other-a") else { return };
        let mut a = m.owned_session(64).unwrap();
        a.prefill(&seq(10)).unwrap();
        let blob = a.snapshot().unwrap();
        let c = crate::testmodel::tiny_q8_cfg();
        let other = open_model("other-b", &gguf_bytes_q8(&c, &synth_model(&c)));
        let mut b = other.owned_session(64).unwrap();
        b.prefill(&seq(4)).unwrap();
        let held = b.snapshot().unwrap();
        let e = b.restore(&blob).unwrap_err();
        assert!(
            e.0.starts_with("snapshot:") && e.0.contains("another model file"),
            "{e}"
        );
        assert!(b.broken().is_none());
        assert_eq!(b.snapshot().unwrap(), held);
        let e = a.restore(&held).unwrap_err();
        assert!(e.0.starts_with("snapshot:"), "{e}");
    }

    /// An f32 blob is refused by an f16 session (and back); an f16 session
    /// round trips bit for bit through f32 on the wire.
    #[test]
    fn the_cache_type_is_part_of_the_signature() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let file = with_file("kv", &tiny_bytes(), |p| GgufFile::open(p).unwrap());
        let digest = header_digest(&file.header);
        let session =
            |kv| Session::new(MetalBackend::new_with_kv(&file, &c, 128, kv).unwrap()).unwrap();
        let mut f32s = session(KvType::F32);
        f32s.prefill(&seq(70)).unwrap();
        let f32_blob = write(&f32s, &digest).unwrap();
        let mut a = session(KvType::F16);
        a.prefill(&seq(70)).unwrap();
        let f16_blob = write(&a, &digest).unwrap();
        let mut b = session(KvType::F16);
        let e = read(&mut b, &digest, &f32_blob).unwrap_err();
        assert!(e.0.contains("K/V cache type"), "{e}");
        let e = read(&mut f32s, &digest, &f16_blob).unwrap_err();
        assert!(e.0.contains("K/V cache type"), "{e}");
        read(&mut b, &digest, &f16_blob).unwrap();
        assert_eq!(write(&b, &digest).unwrap(), f16_blob);
        for t in [2, 5, 8] {
            let x = bits(a.decode_step(t).unwrap());
            assert_eq!(bits(b.decode_step(t).unwrap()), x, "f16 step {t}");
        }
    }

    /// A failure after the first write poisons the session: it then refuses
    /// every call, restore included, and keeps the tokens it had.
    #[test]
    fn a_restore_that_fails_part_way_breaks_the_session() {
        let Some(m) = model("poison") else { return };
        let mut a = m.owned_session(128).unwrap();
        a.prefill(&seq(70)).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = m.owned_session(128).unwrap();
        b.prefill(&seq(5)).unwrap();
        FAIL_AFTER_SLOT.with(|f| f.set(Some(3)));
        let e = b.restore(&blob).unwrap_err();
        FAIL_AFTER_SLOT.with(|f| f.set(None));
        assert!(
            e.0.starts_with("snapshot: restore failed part way: injected failure"),
            "{e}"
        );
        assert!(b.broken().is_some());
        assert_eq!(b.tokens(), &seq(5)[..], "the tokens before the restore");
        assert!(b.restore(&blob).unwrap_err().0.contains("broken"));
        assert!(b.snapshot().unwrap_err().0.contains("broken"));
        assert!(b.decode_step(1).is_err());
        assert!(b.prefill(&[1, 2]).is_err());
        assert!(b.truncate(1).is_err());
    }

    #[test]
    fn the_size_is_the_documented_one() {
        let Some(m) = model("size") else { return };
        let c = tiny_model_cfg();
        let mut a = m.owned_session(256).unwrap();
        a.prefill(&seq(130)).unwrap();
        let blob = a.snapshot().unwrap();
        let conv: usize =
            crate::state::stream_widths(&c).iter().sum::<usize>() * (c.conv_len - 1) * c.slots * 4;
        let kv = c.slots * 2 * c.kv_heads * c.head_dim * 4 * 130;
        let sig = format!("{c:?} kv={:?} gguf=", KvType::from_env()).len() + 64;
        // header, signature, tokens, logits, 3 checkpoints (0, 64, 128), conv at pos, K/V
        let want = 8 + 4 + sig + 4 + 4 * 130 + 1 + 4 * c.vocab + 4 + 3 * (8 + conv) + conv + kv;
        assert_eq!(blob.len(), want);
    }

    /// Two files of the same config differing only in a tensor's type (the
    /// q8 tiny model with every dense weight F32 against `Q8_0`), or only
    /// in one tokenizer metadata value, refuse each other's blobs.
    #[test]
    fn the_file_header_is_part_of_the_signature() {
        if !metal() {
            return;
        }
        let c = crate::testmodel::tiny_q8_cfg();
        let s = synth_model(&c);
        let f32_file = open_model("hdr-f32", &gguf_bytes(&c, &s));
        let q8_file = open_model("hdr-q8", &gguf_bytes_q8(&c, &s));
        assert_eq!(f32_file.config(), q8_file.config());
        let chat = crate::testgguf::tiny_chat_model();
        let pat = b"he ll";
        let at: Vec<usize> = (0..chat.len() - pat.len())
            .filter(|&i| &chat[i..i + pat.len()] == pat)
            .collect();
        assert_eq!(at.len(), 1, "one merge spelled so");
        let mut other = chat.clone();
        other[at[0] + 4] = b'm'; // "he lm": one tokenizer value differs
        let chat_a = open_model("hdr-tok-a", &chat);
        let chat_b = open_model("hdr-tok-b", &other);
        assert_eq!(chat_a.config(), chat_b.config());
        for (what, x, y) in [
            ("dtype", &f32_file, &q8_file),
            ("tokenizer", &chat_a, &chat_b),
        ] {
            let mut a = x.owned_session(64).unwrap();
            a.prefill(&seq(10)).unwrap();
            let mut b = y.owned_session(64).unwrap();
            b.prefill(&seq(4)).unwrap();
            let (ab, bb) = (a.snapshot().unwrap(), b.snapshot().unwrap());
            for (s, blob, held, pos) in [(&mut a, &bb, &ab, 10), (&mut b, &ab, &bb, 4)] {
                let e = s.restore(blob).unwrap_err();
                assert!(e.0.contains("another model file"), "{what}: {e}");
                assert!(s.broken().is_none(), "{what}");
                assert_eq!(s.pos(), pos, "{what}");
                assert_eq!(&s.snapshot().unwrap(), held, "{what}");
            }
            // and each still takes its own
            a.restore(&ab).unwrap();
        }
    }

    /// The header digest of a real file, timed: metadata and the tensor
    /// directory only, so it is cheap. Set `INKLING_UNSLOTH_GGUF` and run
    /// with `--ignored --nocapture`.
    #[test]
    #[ignore = "needs INKLING_UNSLOTH_GGUF"]
    fn the_header_digest_of_a_real_file_is_cheap() {
        let Ok(p) = std::env::var("INKLING_UNSLOTH_GGUF") else {
            eprintln!("SKIPPED: set INKLING_UNSLOTH_GGUF to run this test");
            return;
        };
        let file = GgufFile::open(Path::new(&p)).unwrap();
        let mut best = std::time::Duration::MAX;
        let mut first = None;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let d = header_digest(&file.header);
            best = best.min(t.elapsed());
            assert_eq!(*first.get_or_insert(d), d, "deterministic");
        }
        println!(
            "header digest of {} metadata keys and {} tensors: best of 5 {:?}",
            file.header.metadata.len(),
            file.header.tensors.len(),
            best
        );
    }
}
