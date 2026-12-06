// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The routed experts' GPU cache: the experts (~156 GB) do not fit in
//! memory, so each layer's selected experts are read from the GGUF into
//! slots of one shared buffer, least recently used first out. A slot holds
//! one expert's gate, up and down rows back to back, so the routed kernels
//! bind the buffer once per role (at the role's offset) and address an
//! expert by its slot index with the slot size as the expert stride.

use super::{Buffer, Context, View};
use crate::model::{LayerWeights, Model, Tensor};
use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

/// Where one expert's three tensors sit in the file, and their sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    gate: u64,
    up: u64,
    down: u64,
}

fn per_expert(t: &Tensor) -> Result<u64> {
    let n = *t
        .dims
        .get(2)
        .ok_or_else(|| Error::Format(format!("{} is not 3-D", t.name)))?;
    Ok(t.bytes / n)
}

/// An LRU cache of routed experts in GPU slots.
#[derive(Debug)]
pub struct ExpertCache {
    slab: Buffer,
    file: File,
    gate_bytes: usize,
    down_bytes: usize,
    slot_bytes: usize,
    slots: usize,
    /// `(layer, expert)` to slot.
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    tick: u64,
    /// Lookups served from a slot, and experts read from the file.
    pub hits: u64,
    pub misses: u64,
}

impl ExpertCache {
    /// A cache of `slots` experts (at least the 6 one layer selects) over
    /// `m`'s file, capped by the device's largest buffer.
    ///
    /// # Errors
    /// Mixed expert sizes across layers, fewer than 6 slots, or a failed
    /// open or allocation.
    pub fn new(ctx: &Context, m: &Model, slots: usize) -> Result<Self> {
        let l0 = m
            .layers
            .first()
            .ok_or_else(|| Error::Format("no layers".into()))?;
        let sizes = |l: &LayerWeights| -> Result<(u64, u64, u64)> {
            Ok((
                per_expert(&l.ffn_gate_exps)?,
                per_expert(&l.ffn_up_exps)?,
                per_expert(&l.ffn_down_exps)?,
            ))
        };
        let (gate, up, down) = sizes(l0)?;
        for l in &m.layers {
            if sizes(l)? != (gate, up, down) || gate != up {
                return Err(Error::Format("routed experts differ in size".into()));
            }
        }
        let to = |v: u64| usize::try_from(v).map_err(|_| Error::Format("expert size".into()));
        let (gate_bytes, down_bytes) = (to(gate)?, to(down)?);
        let slot_bytes = 2 * gate_bytes + down_bytes;
        let slots = slots.min(ctx.max_buffer_len() / slot_bytes);
        if slots < 6 {
            return Err(Error::Unsupported(format!(
                "expert cache of {slots} slots: at least 6 are needed"
            )));
        }
        Ok(Self {
            slab: ctx.buffer_lazy(slots * slot_bytes)?,
            file: File::open(m.path())?,
            gate_bytes,
            down_bytes,
            slot_bytes,
            slots,
            map: HashMap::new(),
            owner: vec![None; slots],
            used: vec![0; slots],
            tick: 0,
            hits: 0,
            misses: 0,
        })
    }

    /// The number of slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Bytes per slot (the expert stride of the routed kernels).
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// The gate, up and down views: every slot at its role's offset.
    #[must_use]
    pub fn views(&self) -> (View<'_>, View<'_>, View<'_>) {
        let len = self.slab.len();
        let (g, u) = (self.gate_bytes, 2 * self.gate_bytes);
        (
            self.slab.view(0, len),
            self.slab.view(g, len - g),
            self.slab.view(u, len - u),
        )
    }

    /// The slots of layer `il`'s `experts`, reading the missing ones from
    /// the file. Slots chosen for this call are never evicted by it. Call
    /// between batches only: a read overwrites a slot's bytes.
    ///
    /// # Errors
    /// A duplicate expert, more experts than slots, or a failed read.
    ///
    /// # Panics
    /// Never: every expert is given a slot or the call returns an error.
    pub fn ensure(&mut self, m: &Model, il: usize, experts: &[usize]) -> Result<Vec<usize>> {
        let l = m
            .layers
            .get(il)
            .ok_or_else(|| Error::Format(format!("no layer {il}")))?;
        if experts.len() > self.slots {
            return Err(Error::Format("more experts than cache slots".into()));
        }
        self.tick += 1;
        // Hits first, so no expert of this call is evicted by another.
        let mut out: Vec<Option<usize>> = Vec::with_capacity(experts.len());
        for &e in experts {
            let hit = self.map.get(&(il, e)).copied();
            if let Some(s) = hit {
                if out.contains(&Some(s)) {
                    return Err(Error::Format(format!("expert {e} selected twice")));
                }
                self.hits += 1;
                self.used[s] = self.tick;
            }
            out.push(hit);
        }
        let mut loads = Vec::new();
        for (&e, slot) in experts.iter().zip(out.iter_mut()) {
            if slot.is_some() {
                continue;
            }
            if loads.iter().any(|&(_, x, _)| x == e) {
                return Err(Error::Format(format!("expert {e} selected twice")));
            }
            // Least recently used, never one taken by this call (those
            // carry the current tick).
            let s = (0..self.slots)
                .filter(|&s| self.used[s] != self.tick)
                .min_by_key(|&s| self.used[s])
                .ok_or_else(|| Error::Format("no free expert slot".into()))?;
            if let Some(old) = self.owner[s].take() {
                self.map.remove(&old);
            }
            self.owner[s] = Some((il, e));
            self.map.insert((il, e), s);
            self.used[s] = self.tick;
            self.misses += 1;
            let at = |t: &Tensor, bytes: usize| t.offset + (bytes * e) as u64;
            loads.push((
                s,
                e,
                Layout {
                    gate: at(&l.ffn_gate_exps, self.gate_bytes),
                    up: at(&l.ffn_up_exps, self.gate_bytes),
                    down: at(&l.ffn_down_exps, self.down_bytes),
                },
            ));
            *slot = Some(s);
        }
        let loads: Vec<(usize, Layout)> = loads.into_iter().map(|(s, _, lay)| (s, lay)).collect();
        if let Err(e) = self.load(&loads) {
            for &(s, _) in &loads {
                if let Some(k) = self.owner[s].take() {
                    self.map.remove(&k);
                }
                self.used[s] = 0;
            }
            return Err(e);
        }
        Ok(out
            .into_iter()
            .map(|s| s.expect("every expert has a slot"))
            .collect())
    }

    /// Reads the experts of `loads` into their slots, one thread each.
    fn load(&mut self, loads: &[(usize, Layout)]) -> Result<()> {
        if loads.is_empty() {
            return Ok(());
        }
        let t = super::profile::start();
        let (stride, g) = (self.slot_bytes, self.gate_bytes);
        let file = &self.file;
        let len = self.slab.len();
        let mut chunks: Vec<Option<&mut [u8]>> = self
            .slab
            .slice_mut(0, len)
            .chunks_exact_mut(stride)
            .map(Some)
            .collect();
        let jobs: Vec<(&mut [u8], Layout)> = loads
            .iter()
            .map(|&(s, lay)| (chunks[s].take().expect("distinct slots"), lay))
            .collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .into_iter()
                .map(|(slot, lay)| {
                    scope.spawn(move || -> std::io::Result<()> {
                        let (gate, rest) = slot.split_at_mut(g);
                        let (up, down) = rest.split_at_mut(g);
                        file.read_exact_at(gate, lay.gate)?;
                        file.read_exact_at(up, lay.up)?;
                        file.read_exact_at(down, lay.down)
                    })
                })
                .collect();
            handles
                .into_iter()
                .try_for_each(|h| h.join().expect("expert read thread"))
        })?;
        super::profile::end(super::profile::Phase::ExpertRead, t);
        Ok(())
    }
}
