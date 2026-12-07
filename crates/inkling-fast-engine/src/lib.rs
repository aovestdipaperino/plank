#![allow(dead_code, clippy::all)]

pub mod dspark;
pub mod engine;
pub mod gguf;
pub mod metal;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspark::DSparkDrafter;
use engine::{EngineConfig, Inkling2Engine, VOCAB_UNPADDED};
use gguf::GgufFile;

/// Handle to a validated Inkling-2-Mini Q8_0 GGUF path (plus optional DSpark drafter path).
#[derive(Debug)]
pub struct FastInklingModel {
    pub model_path: PathBuf,
    pub draft_path: Option<PathBuf>,
    pub draft_vocab: usize,
}

impl FastInklingModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!(
                "inkling-fast: model file not found: {}",
                path.display()
            ));
        }
        // Auto-discover DSpark drafter unless disabled via PLANK_INKLING_DRAFT=0/none
        let draft_path = discover_draft_path(path);
        let draft_vocab = std::env::var("PLANK_INKLING_DRAFT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(65_536);
        Ok(Self {
            model_path: path.to_path_buf(),
            draft_path,
            draft_vocab,
        })
    }

    pub fn open_session(self: &Arc<Self>, max_ctx: usize) -> Result<FastInklingSession, String> {
        let gguf = GgufFile::open(&self.model_path)?;
        let prefill_batch = std::env::var("PLANK_INKLING_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(64, engine::MAX_PREFILL_BATCH))
            .unwrap_or(engine::MAX_PREFILL_BATCH);
        let cfg = EngineConfig {
            max_ctx: max_ctx.max(2048),
            prefill_batch,
            mma_prefill: true,
            ..Default::default()
        };
        let eng = Inkling2Engine::load(gguf, cfg)?;
        let drafter = if let Some(ref dp) = self.draft_path {
            let vocab_ids = (self.draft_vocab > 0 && self.draft_vocab < VOCAB_UNPADDED)
                .then(|| build_banded_vocab_ids(self.draft_vocab, VOCAB_UNPADDED));
            match DSparkDrafter::load(
                &dp.to_string_lossy(),
                eng.device.clone(),
                &eng.weights_buf,
                eng.output_weight_off,
                eng.config.max_ctx,
                vocab_ids.as_deref(),
            ) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!(
                        "[inkling-fast] DSpark drafter disabled ({}): {}",
                        dp.display(),
                        e
                    );
                    None
                }
            }
        } else {
            None
        };
        Ok(FastInklingSession {
            eng,
            drafter: drafter.map(|drafter| DrafterState {
                drafter,
                acc_ema: 0.55,
                mode: DrafterMode::Probing { dyn_k: 3 },
            }),
            tokens: Vec::new(),
            phase: SessionPhase::Idle,
            checkpoint: None,
        })
    }
}

fn build_banded_vocab_ids(max_vocab: usize, unpadded_vocab: usize) -> Vec<u32> {
    let target = max_vocab.min(unpadded_vocab);
    let mut seen = vec![false; unpadded_vocab];
    let mut ids = Vec::with_capacity(target);
    macro_rules! add_id {
        ($id:expr) => {{
            let idx: usize = $id;
            if idx < unpadded_vocab && !seen[idx] && ids.len() < target {
                seen[idx] = true;
                ids.push(idx as u32);
            }
        }};
    }
    // 1. All 256 base byte tokens
    for id in 0..256usize.min(unpadded_vocab) {
        add_id!(id);
    }
    // 2. All special tokens (200000..unpadded_vocab)
    for id in 200_000..unpadded_vocab {
        add_id!(id);
    }
    // 3. Band 2 code operators/symbols (196950..200000)
    if unpadded_vocab >= 200_000 {
        for id in 196_950..200_000 {
            add_id!(id);
        }
    }
    // 4. Highest-frequency BPE merge tokens (256..)
    for id in 256..unpadded_vocab {
        if ids.len() >= target {
            break;
        }
        add_id!(id);
    }
    ids.sort_unstable();
    ids
}

fn discover_draft_path(model_path: &Path) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("PLANK_INKLING_DRAFT") {
        let trimmed = v.trim();
        if trimmed.is_empty()
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return None;
        }
        let p = PathBuf::from(trimmed);
        if p.exists() {
            return Some(p);
        }
    }
    // 1. Plank managed MTP companion (<stem>.mtp.gguf, e.g. ~/.plank/inkling2.mtp.gguf)
    let managed_mtp = model_path.with_extension("mtp.gguf");
    if managed_mtp.exists() {
        return Some(managed_mtp);
    }
    // 2. Sibling file next to the main GGUF
    if let Some(dir) = model_path.parent() {
        let sib = dir.join("dspark-Inkling-2-Mini-Q8_0.gguf");
        if sib.exists() {
            return Some(sib);
        }
    }
    // 2. Local HuggingFace cache (unsloth/Inkling-2-Mini-GGUF)
    if let Ok(home) = std::env::var("HOME") {
        let snap_root = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots");
        if let Ok(entries) = std::fs::read_dir(&snap_root) {
            for ent in entries.flatten() {
                let cand = ent.path().join("dspark-Inkling-2-Mini-Q8_0.gguf");
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

struct PendingSpec {
    old_pos: usize,
    anchor: u32,
    drafted: Vec<u32>,
}

enum SessionPhase {
    Idle,
    Prefilling,
    SpecPending(PendingSpec),
    #[allow(dead_code)]
    Broken,
}

enum DrafterMode {
    Probing { dyn_k: usize },
    Cooldown { remaining: usize },
}

struct DrafterState {
    drafter: DSparkDrafter,
    acc_ema: f64,
    mode: DrafterMode,
}

pub struct FastInklingSession {
    eng: Inkling2Engine,
    drafter: Option<DrafterState>,
    tokens: Vec<i32>,
    phase: SessionPhase,
    checkpoint: Option<engine::SlidingCheckpoint>,
}

impl fmt::Debug for FastInklingSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FastInklingSession")
            .field("pos", &self.eng.pos)
            .field("max_ctx", &self.eng.config.max_ctx)
            .field("has_drafter", &self.drafter.is_some())
            .field("broken", &self.broken())
            .finish()
    }
}

impl FastInklingSession {
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    pub fn broken(&self) -> bool {
        matches!(self.phase, SessionPhase::Broken)
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    fn ensure_not_broken_or_pending(&self) -> Result<(), String> {
        match self.phase {
            SessionPhase::Broken => Err("inkling-fast: session is broken".into()),
            SessionPhase::SpecPending(_) => {
                Err("inkling-fast: uncommitted speculative verify pending".into())
            }
            SessionPhase::Idle | SessionPhase::Prefilling => Ok(()),
        }
    }

    pub fn feed(&mut self, toks: &[i32]) -> Result<Vec<f32>, String> {
        self.ensure_not_broken_or_pending()?;
        if toks.is_empty() {
            return Err("inkling-fast: empty feed".into());
        }
        if self.tokens.len() + toks.len() > self.eng.config.max_ctx {
            return Err(format!(
                "inkling-fast: context overflow ({} + {} > {})",
                self.tokens.len(),
                toks.len(),
                self.eng.config.max_ctx
            ));
        }
        let mut u32_toks = Vec::with_capacity(toks.len());
        for &t in toks {
            if t < 0 || (t as usize) >= VOCAB_UNPADDED {
                return Err(format!("inkling-fast: token id {t} out of range"));
            }
            u32_toks.push(t as u32);
        }

        if u32_toks.len() == 1 {
            self.phase = SessionPhase::Idle;
            let _ = self.eng.forward_token(u32_toks[0], true);
        } else {
            if !matches!(self.phase, SessionPhase::Prefilling) && !self.tokens.is_empty() {
                // Save lightweight sliding+conv checkpoint (~204 MiB, <1 ms) at the
                // start of each new prefill/turn/memory-pass so rewinding to this
                // boundary is instant instead of replaying from token 0.
                self.checkpoint = Some(self.eng.save_sliding_checkpoint());
            }
            self.phase = SessionPhase::Prefilling;
            let _ = self.eng.prefill_with_taps(&u32_toks, true);
        }
        self.tokens.extend_from_slice(toks);
        Ok(self.eng.last_logits())
    }

    /// Zero-copy greedy AR step: feeds 1 token and returns GPU-computed argmax token directly.
    pub fn step_greedy(&mut self, tok: u32) -> Result<u32, String> {
        self.ensure_not_broken_or_pending()?;
        if self.tokens.len() + 1 > self.eng.config.max_ctx {
            return Err(format!(
                "inkling-fast: context overflow ({} + 1 > {})",
                self.tokens.len(),
                self.eng.config.max_ctx
            ));
        }
        if (tok as usize) >= VOCAB_UNPADDED {
            return Err(format!("inkling-fast: token id {tok} out of range"));
        }
        self.phase = SessionPhase::Idle;
        let (next_tok, _) = self.eng.forward_token(tok, true);
        self.tokens.push(tok as i32);
        next_tok.ok_or_else(|| "inkling-fast: forward_token returned no argmax".into())
    }

    pub fn truncate(&mut self, p: usize) -> Result<(), String> {
        self.truncate_with_interrupt(p, &|| false)
    }

    pub fn truncate_with_interrupt(
        &mut self,
        p: usize,
        interrupt: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        if p >= self.tokens.len() {
            return Ok(());
        }
        self.phase = SessionPhase::Idle;
        if p == 0 {
            self.checkpoint = None;
            self.eng.reset_cache();
            if let Some(ref mut ds) = self.drafter {
                ds.drafter.reset();
            }
            self.tokens.clear();
            return Ok(());
        }
        // Instant (<1 ms) rollback when `p` matches our pre-prefill sliding+conv
        // checkpoint (e.g. rewinding after a background memory pass). All 8 global
        // attention KV caches and DSpark taps [0..cp.pos) are append-only and intact.
        // If `cp.pos < p`, restore `cp` in <1 ms and replay ONLY `[cp.pos..p]` while
        // keeping `self.checkpoint` intact so a subsequent rewind to `cp.pos` (e.g.
        // `end_subagent_fork`) is still an instant <1 ms restore instead of a full
        // from-zero replay!
        if let Some(ref cp) = self.checkpoint {
            if cp.pos <= p {
                let cp_pos = cp.pos;
                if cp_pos == p {
                    self.eng.restore_sliding_checkpoint(cp);
                    if let Some(ref mut ds) = self.drafter {
                        ds.drafter.rollback_to(p);
                    }
                    self.tokens.truncate(p);
                    return Ok(());
                }
                if interrupt() {
                    return Err("inkling-fast: truncate interrupted".into());
                }
                let suffix: Vec<u32> = self.tokens[cp_pos..p].iter().map(|&t| t as u32).collect();
                self.eng.restore_sliding_checkpoint(cp);
                if let Some(ref mut ds) = self.drafter {
                    ds.drafter.rollback_to(cp_pos);
                }
                let chunk = self
                    .eng
                    .config
                    .prefill_batch
                    .clamp(1, engine::MAX_PREFILL_BATCH);
                let mut idx = 0;
                while idx < suffix.len() {
                    if interrupt() {
                        self.tokens.truncate(cp_pos + idx);
                        return Err("inkling-fast: truncate interrupted".into());
                    }
                    let end = (idx + chunk).min(suffix.len());
                    let _ = self.eng.forward_batch_ex(
                        &suffix[idx..end],
                        engine::BatchMode::Prefill {
                            compute_last_logits: false,
                            record_taps: true,
                        },
                    );
                    idx = end;
                }
                self.tokens.truncate(p);
                return Ok(());
            }
        }
        if interrupt() {
            return Err("inkling-fast: truncate interrupted".into());
        }
        self.checkpoint = None;
        // Replay prefix [..p] using fast MMA batched prefill, checking `interrupt` every chunk
        // so Ctrl-D or a new prompt during a background memory pass aborts within ~0.3s.
        let prefix: Vec<u32> = self.tokens[..p].iter().map(|&t| t as u32).collect();
        self.eng.reset_cache();
        if let Some(ref mut ds) = self.drafter {
            ds.drafter.reset();
        }
        let chunk = self
            .eng
            .config
            .prefill_batch
            .clamp(1, engine::MAX_PREFILL_BATCH);
        let mut idx = 0;
        while idx < prefix.len() {
            if interrupt() {
                self.tokens.truncate(idx);
                return Err("inkling-fast: truncate interrupted".into());
            }
            let end = (idx + chunk).min(prefix.len());
            let _ = self.eng.forward_batch_ex(
                &prefix[idx..end],
                engine::BatchMode::Prefill {
                    compute_last_logits: false,
                    record_taps: true,
                },
            );
            idx = end;
        }
        self.tokens.truncate(p);
        Ok(())
    }

    /// Run one DSpark speculative draft + target verify round starting from `anchor` (not yet fed).
    /// Returns `Some((drafted_tokens, verify_logits_per_slot))` where `verify_logits_per_slot`
    /// has length `drafted.len() + 1`.
    pub fn spec_verify(
        &mut self,
        anchor: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, String> {
        self.ensure_not_broken_or_pending()?;
        let Some(ref mut ds) = self.drafter else {
            return Ok(None);
        };
        let dyn_k = match &mut ds.mode {
            DrafterMode::Cooldown { remaining } => {
                *remaining -= 1;
                if *remaining == 0 {
                    ds.mode = DrafterMode::Probing { dyn_k: 2 };
                }
                return Ok(None);
            }
            DrafterMode::Probing { dyn_k } => *dyn_k,
        };
        let room = self.eng.config.max_ctx.saturating_sub(self.eng.pos + 1);
        let cur_k = dyn_k.min(max_k).min(room).min(3);
        if cur_k == 0 || self.eng.pos == 0 {
            return Ok(None);
        }

        let (drafted, _d_ms) = ds.drafter.draft(
            anchor,
            self.eng.pos,
            cur_k,
            &self.eng.taps_buf,
            &self.eng.weights_buf,
            self.eng.token_embd_off,
            self.eng.token_embd_norm_off,
            self.eng.output_weight_off,
        );

        let mut verify_in = Vec::with_capacity(cur_k + 1);
        verify_in.push(anchor);
        verify_in.extend_from_slice(&drafted);

        let old_pos = self.eng.pos;
        let _ = self
            .eng
            .forward_batch_ex(&verify_in, engine::BatchMode::Verify);
        let logits_rows = self.eng.verify_logits_rows(verify_in.len());

        self.phase = SessionPhase::SpecPending(PendingSpec {
            old_pos,
            anchor,
            drafted: drafted.clone(),
        });
        Ok(Some((drafted, logits_rows)))
    }

    /// Zero-copy greedy speculative verify: returns `(drafted_tokens, gpu_argmax_target_tokens)`
    /// without copying `B * 200,058` logits to CPU.
    pub fn spec_verify_greedy(
        &mut self,
        anchor: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>, String> {
        self.ensure_not_broken_or_pending()?;
        let Some(ref mut ds) = self.drafter else {
            return Ok(None);
        };
        let dyn_k = match &mut ds.mode {
            DrafterMode::Cooldown { remaining } => {
                *remaining -= 1;
                if *remaining == 0 {
                    ds.mode = DrafterMode::Probing { dyn_k: 2 };
                }
                return Ok(None);
            }
            DrafterMode::Probing { dyn_k } => *dyn_k,
        };
        let room = self.eng.config.max_ctx.saturating_sub(self.eng.pos + 1);
        let cur_k = dyn_k.min(max_k).min(room).min(3);
        if cur_k == 0 || self.eng.pos == 0 {
            return Ok(None);
        }

        let (drafted, d_ms) = ds.drafter.draft(
            anchor,
            self.eng.pos,
            cur_k,
            &self.eng.taps_buf,
            &self.eng.weights_buf,
            self.eng.token_embd_off,
            self.eng.token_embd_norm_off,
            self.eng.output_weight_off,
        );

        let mut verify_in = Vec::with_capacity(cur_k + 1);
        verify_in.push(anchor);
        verify_in.extend_from_slice(&drafted);

        let old_pos = self.eng.pos;
        let (target_toks, v_ms) = self
            .eng
            .forward_batch_ex(&verify_in, engine::BatchMode::Verify);

        if std::env::var_os("PLANK_INKLING_PROFILE").is_some() {
            let mut n_m = 0usize;
            for i in 0..cur_k {
                if target_toks[i] == drafted[i] {
                    n_m += 1;
                } else {
                    break;
                }
            }
            eprintln!("[spec-prof] pos={old_pos} k={cur_k} acc={}/{} draft={d_ms:.2}ms verify={v_ms:.2}ms total={:.2}ms ({:.1} tok/s)",
                n_m + 1, cur_k + 1, d_ms + v_ms, (n_m + 1) as f64 / ((d_ms + v_ms) / 1000.0));
        }

        self.phase = SessionPhase::SpecPending(PendingSpec {
            old_pos,
            anchor,
            drafted: drafted.clone(),
        });
        Ok(Some((drafted, target_toks)))
    }

    /// Read back a single slot's logits (`0..=drafted.len()`) from the last `spec_verify_greedy`
    /// call (before `spec_commit`) so non-greedy turns can sample the mismatch or bonus token
    /// without copying all `(k + 1)` logit rows to the CPU.
    pub fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        let SessionPhase::SpecPending(ref ps) = self.phase else {
            return None;
        };
        (slot <= ps.drafted.len()).then(|| self.eng.verify_logits_slot(slot))
    }

    /// Commit `accepted` tokens (1..=cur_k+1: anchor + `accepted - 1` matched drafts) from the last `spec_verify`.
    pub fn spec_commit(&mut self, accepted: usize) -> Result<(), String> {
        let SessionPhase::SpecPending(ps) = std::mem::replace(&mut self.phase, SessionPhase::Idle)
        else {
            return Ok(());
        };
        let cur_k = ps.drafted.len();
        let accepted = accepted.clamp(1, cur_k + 1);
        let n_match = accepted - 1;
        self.eng.rollback_spec(ps.old_pos, accepted, cur_k + 1);

        self.tokens.push(ps.anchor as i32);
        for &d in &ps.drafted[..n_match] {
            self.tokens.push(d as i32);
        }

        // Update adaptive k (capped at 3 so verify batch <= 4 reads every dense weight matrix ONCE!)
        // When acceptance drops below AR breakeven, cool down in fast AR for 4 tokens before re-probing.
        if cur_k > 0 {
            if let Some(ref mut ds) = self.drafter {
                let rate = n_match as f64 / cur_k as f64;
                ds.acc_ema = 0.65 * ds.acc_ema + 0.35 * rate;
                if n_match == 0 && ds.acc_ema < 0.28 {
                    ds.mode = DrafterMode::Cooldown { remaining: 4 };
                } else if ds.acc_ema >= 0.48 {
                    ds.mode = DrafterMode::Probing { dyn_k: 3 };
                } else {
                    ds.mode = DrafterMode::Probing { dyn_k: 2 };
                }
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        self.eng.snapshot_bytes(&self.tokens)
    }

    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        self.phase = SessionPhase::Idle;
        self.checkpoint = None;
        let toks = self.eng.restore_bytes(bytes)?;
        if let Some(ref mut ds) = self.drafter {
            ds.drafter.reset();
        }
        self.tokens = toks;
        Ok(())
    }

    /// Fork `n_slots` sub-agent slots sharing the current KV prefix `[0..pos)`.
    pub fn fork_slots(&mut self, n_slots: usize, suffix_cap: usize) -> Result<f64, String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        if n_slots == 0 || n_slots > engine::MAX_PREFILL_BATCH {
            return Err(format!("inkling-fast: invalid fanout slot count {n_slots}"));
        }
        Ok(self.eng.fork_slots(n_slots, suffix_cap.max(64)))
    }

    /// Prefill `toks` into fanout slot `slot_id` and return the greedy next token.
    pub fn prefill_slot(&mut self, slot_id: usize, toks: &[u32]) -> Result<u32, String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        if toks.is_empty() {
            return Err("inkling-fast: empty prefill_slot".into());
        }
        for &t in toks {
            if (t as usize) >= VOCAB_UNPADDED {
                return Err(format!("inkling-fast: token id {t} out of range"));
            }
        }
        let (next, _) = self.eng.prefill_slot(slot_id, toks);
        Ok(next)
    }

    /// Advance all active fanout slots by 1 token in a single batched GPU pass.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<Vec<u32>, String> {
        if self.broken() {
            return Err("inkling-fast: session is broken".into());
        }
        if active.is_empty() {
            return Ok(Vec::new());
        }
        for &(_, t) in active {
            if (t as usize) >= VOCAB_UNPADDED {
                return Err(format!("inkling-fast: token id {t} out of range"));
            }
        }
        let (preds, _) = self.eng.step_batch(active);
        Ok(preds)
    }

    /// Release all temporary fanout slot buffers and return to single-session mode.
    pub fn drop_slots(&mut self) {
        self.eng.drop_slots();
    }
}
