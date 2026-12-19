// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A persistent std-only worker pool for the Qwen4 CPU forward pass.
//!
//! Workers are `std::thread`s fed by `std::sync::mpsc`; jobs are `'static`
//! closures (weights are `Arc`, inputs are copied into an `Arc` once per
//! call), so there is no `unsafe` and no thread spawn per call. Only
//! independent outputs are split: the rows of a matvec, or the items of
//! [`Pool::map`]. Each row's value comes from [`WeightRows::dot`] alone, so
//! the result is bit-identical whatever the thread count or split. A worker
//! panic surfaces as a panic on the caller, never as missing rows.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::qwen4::model::WeightRows;

type Job = Box<dyn FnOnce() + Send>;

/// Matvecs smaller than this many weights (`rows * cols`) run inline on the
/// caller: dispatch would cost more than the work.
const INLINE_WEIGHTS: usize = 65_536;

/// At most this many row ranges per worker in one matvec. Ranges are taken
/// from one shared queue, so faster cores take more of them (performance
/// and efficiency cores differ about twofold).
const RANGES_PER_WORKER: usize = 4;

/// One range per this many weights, at least one range: a range costs a
/// dispatch, so a small matvec gets fewer ranges than there are workers
/// (measured on the Qwen4 decode: a fixed 4 ranges per worker on every
/// matvec was about 25% slower than this rule).
const RANGE_WEIGHTS: usize = 1 << 16;

/// Persistent workers fed by one shared queue.
#[derive(Debug)]
pub struct Pool {
    queue: Option<Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
}

/// One matvec of a [`Pool::matvecs`] dispatch: `out[r] = w.dot(r, x)`.
#[derive(Debug)]
pub struct MatvecJob<'a> {
    pub w: WeightRows,
    pub x: &'a [f32],
    pub out: &'a mut [f32],
}

/// A row range of job `job`, computed on a worker.
type RowsDone = (usize, usize, Vec<f32>);

fn dot_rows(w: &WeightRows, x: &[f32], start: usize, end: usize) -> Vec<f32> {
    (start..end).map(|r| w.dot(r, x)).collect()
}

impl Pool {
    /// `threads == 0`: `std::thread::available_parallelism()`.
    /// `PLANK_QWEN4_THREADS` is read by callers, not here.
    ///
    /// # Panics
    /// If a worker thread cannot be spawned.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        let n = if threads == 0 {
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
        } else {
            threads
        };
        let (tx, rx): (Sender<Job>, Receiver<Job>) = mpsc::channel();
        let rx = Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            let rx = Arc::clone(&rx);
            let h = std::thread::Builder::new()
                .name(format!("qwen4-pool-{i}"))
                .spawn(move || {
                    loop {
                        // The lock is held only to take a job, never while
                        // running it.
                        let job = match rx.lock() {
                            Ok(q) => q.recv(),
                            Err(_) => return,
                        };
                        match job {
                            Ok(job) => job(),
                            Err(_) => return,
                        }
                    }
                })
                .expect("spawn a qwen4 pool worker");
            handles.push(h);
        }
        Self {
            queue: Some(tx),
            handles,
        }
    }

    /// Worker count.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.handles.len()
    }

    fn send(&self, job: Job, what: &str) {
        self.queue
            .as_ref()
            .expect("the queue lives as long as the pool")
            .send(job)
            .unwrap_or_else(|_| panic!("qwen4 pool: every worker died before a {what} job"));
    }

    /// `out[r] = w.dot(r, x)` for every row, in contiguous row ranges
    /// taken by the workers from the shared queue.
    ///
    /// # Panics
    /// If `out` is shorter than `w.rows`, or a worker panics.
    pub fn matvec(&self, w: &WeightRows, x: &[f32], out: &mut [f32]) {
        let mut jobs = [MatvecJob {
            w: w.clone(),
            x,
            out,
        }];
        self.matvecs(&mut jobs);
    }

    /// Several independent matvecs in one dispatch (e.g. GDN's qkv, z, beta,
    /// alpha). Small ones run inline on the caller while the workers run the
    /// rest.
    ///
    /// # Panics
    /// If an `out` is shorter than its `w.rows`, or a worker panics.
    pub fn matvecs(&self, jobs: &mut [MatvecJob<'_>]) {
        let threads = self.threads();
        let (tx, rx) = mpsc::channel::<RowsDone>();
        let mut pending = 0usize;
        for (j, job) in jobs.iter().enumerate() {
            let rows = job.w.rows;
            assert!(
                job.out.len() >= rows,
                "matvec out: {} < {rows}",
                job.out.len()
            );
            if threads == 1 || rows * job.w.cols < INLINE_WEIGHTS || rows == 0 {
                continue;
            }
            let x: Arc<[f32]> = job.x.into();
            let ranges = (rows * job.w.cols / RANGE_WEIGHTS).clamp(1, threads * RANGES_PER_WORKER);
            let chunk = rows.div_ceil(ranges);
            for start in (0..rows).step_by(chunk) {
                let end = (start + chunk).min(rows);
                let (w, x, tx) = (job.w.clone(), Arc::clone(&x), tx.clone());
                self.send(
                    Box::new(move || {
                        let _ = tx.send((j, start, dot_rows(&w, &x, start, end)));
                    }),
                    "matvec",
                );
                pending += 1;
            }
        }
        drop(tx);
        for job in jobs.iter_mut() {
            let rows = job.w.rows;
            if threads == 1 || rows * job.w.cols < INLINE_WEIGHTS || rows == 0 {
                for (r, o) in job.out[..rows].iter_mut().enumerate() {
                    *o = job.w.dot(r, job.x);
                }
            }
        }
        for _ in 0..pending {
            let (j, start, vals) = rx.recv().expect("qwen4 pool: a matvec worker panicked");
            jobs[j].out[start..start + vals.len()].copy_from_slice(&vals);
        }
    }

    /// Runs `f(i)` for `i` in `0..n` on the workers and returns the results
    /// in index order (independent heads). Every clone of `f` is dropped
    /// before `map` returns, so state moved into `f` behind an `Arc` can be
    /// taken back with `Arc::try_unwrap`.
    ///
    /// # Panics
    /// If a worker panics.
    pub fn map<T: Send + 'static>(
        &self,
        n: usize,
        f: Arc<dyn Fn(usize) -> T + Send + Sync>,
    ) -> Vec<T> {
        if self.threads() == 1 || n <= 1 {
            return (0..n).map(move |i| f(i)).collect();
        }
        let (tx, rx) = mpsc::channel::<(usize, T)>();
        for i in 0..n {
            let (f, tx) = (Arc::clone(&f), tx.clone());
            self.send(
                Box::new(move || {
                    let v = f(i);
                    // Released before answering, so a caller that gets every
                    // answer knows no worker still holds `f` (or what it
                    // captured) and can take its state back by
                    // `Arc::try_unwrap`.
                    drop(f);
                    let _ = tx.send((i, v));
                }),
                "map",
            );
        }
        drop(tx);
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for _ in 0..n {
            let (i, v) = rx.recv().expect("qwen4 pool: a map worker panicked");
            out[i] = Some(v);
        }
        out.into_iter()
            .map(|v| v.expect("every index answered"))
            .collect()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Closing the queue ends every worker's loop.
        self.queue = None;
        for h in self.handles.drain(..) {
            // A worker that panicked already reported it to its caller.
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::qwen4::model::WType;

    /// Deterministic bytes (xorshift).
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s.to_le_bytes()[0]
            })
            .collect()
    }

    /// Finite random rows: f16/bf16 high bytes kept away from inf/NaN.
    fn rows(ty: WType, cols: usize, rows: usize, seed: u64) -> WeightRows {
        let mut data = bytes(ty.row_bytes(cols) * rows, seed);
        match ty {
            WType::F16 | WType::Bf16 => {
                for h in data.as_chunks_mut::<2>().0 {
                    h[1] &= 0x3F;
                }
            }
            WType::Q8_0 => {
                for b in data.as_chunks_mut::<34>().0 {
                    b[1] &= 0x3F;
                }
            }
            WType::Q4K => {
                for b in data.as_chunks_mut::<144>().0 {
                    b[1] &= 0x3F;
                    b[3] &= 0x3F;
                }
            }
            WType::Q6K => {
                for b in data.as_chunks_mut::<210>().0 {
                    b[209] &= 0x3F;
                }
            }
            WType::Q5_0 => {
                for b in data.as_chunks_mut::<22>().0 {
                    b[1] &= 0x3F;
                }
            }
            WType::Iq4Nl => {
                for b in data.as_chunks_mut::<18>().0 {
                    b[1] &= 0x3F;
                }
            }
            WType::F32 | WType::Mxfp4 => {}
        }
        WeightRows {
            data: data.into(),
            start: 0,
            ty,
            cols,
            rows,
        }
    }

    fn input(n: usize) -> Vec<f32> {
        bytes(n, 7)
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 64.0)
            .collect()
    }

    fn serial(w: &WeightRows, x: &[f32]) -> Vec<u32> {
        (0..w.rows).map(|r| w.dot(r, x).to_bits()).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[test]
    fn thread_counts_give_identical_rows() {
        let pools = [Pool::new(1), Pool::new(3), Pool::new(0)];
        for (ty, cols, n) in [
            (WType::Q4K, 512, 301),
            (WType::Q8_0, 256, 299),
            (WType::F16, 256, 257),
            (WType::Bf16, 512, 130),
        ] {
            let w = rows(ty, cols, n, 11);
            let x = input(cols);
            let want = serial(&w, &x);
            for p in &pools {
                let mut out = vec![0.0f32; n];
                p.matvec(&w, &x, &mut out);
                assert_eq!(bits(&out), want, "{ty:?} on {} threads", p.threads());
            }
        }
    }

    #[test]
    fn matvecs_equal_separate_matvecs() {
        let p = Pool::new(3);
        let a = rows(WType::Q8_0, 512, 300, 1);
        let b = rows(WType::Q4K, 256, 513, 2);
        let c = rows(WType::Bf16, 64, 5, 3);
        let (xa, xb, xc) = (input(512), input(256), input(64));
        let (mut oa, mut ob, mut oc) = (vec![0.0; 300], vec![0.0; 513], vec![0.0; 5]);
        p.matvecs(&mut [
            MatvecJob {
                w: a.clone(),
                x: &xa,
                out: &mut oa,
            },
            MatvecJob {
                w: b.clone(),
                x: &xb,
                out: &mut ob,
            },
            MatvecJob {
                w: c.clone(),
                x: &xc,
                out: &mut oc,
            },
        ]);
        assert_eq!(bits(&oa), serial(&a, &xa));
        assert_eq!(bits(&ob), serial(&b, &xb));
        assert_eq!(bits(&oc), serial(&c, &xc));
    }

    #[test]
    fn odd_shapes() {
        let p = Pool::new(4);
        // Rows not divisible by the thread count, above the inline size.
        let w = rows(WType::Q8_0, 1024, 67, 5);
        let x = input(1024);
        let mut out = vec![0.0; 67];
        p.matvec(&w, &x, &mut out);
        assert_eq!(bits(&out), serial(&w, &x));
        // Fewer rows than threads.
        let w = rows(WType::Q8_0, 65_536, 2, 6);
        let x = input(65_536);
        let mut out = vec![0.0; 2];
        p.matvec(&w, &x, &mut out);
        assert_eq!(bits(&out), serial(&w, &x));
        // One row.
        let w = rows(WType::F16, 128, 1, 7);
        let mut out = vec![0.0; 1];
        p.matvec(&w, &x[..128], &mut out);
        assert_eq!(bits(&out), serial(&w, &x[..128]));
        // Zero rows: a no-op.
        let w = rows(WType::F16, 128, 0, 8);
        let mut out: Vec<f32> = Vec::new();
        p.matvec(&w, &x[..128], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn map_keeps_index_order() {
        for p in [Pool::new(1), Pool::new(5)] {
            let v = p.map(37, Arc::new(|i: usize| i * i));
            assert_eq!(v, (0..37).map(|i| i * i).collect::<Vec<_>>());
            assert!(p.map(0, Arc::new(|i: usize| i)).is_empty());
        }
    }

    #[test]
    fn map_releases_every_clone_of_f_before_returning() {
        // Callers move shared state into `f` and take it back with
        // `Arc::try_unwrap` once `map` returns, so no worker may still hold
        // a clone of `f` (and of what it captured) at that point.
        let p = Pool::new(6);
        for round in 0..300 {
            let data = Arc::new(vec![round; 64]);
            let f = {
                let data = Arc::clone(&data);
                Arc::new(move |i: usize| data[i % 64] + i)
            };
            let v = p.map(12, f);
            assert_eq!(v.len(), 12);
            assert_eq!(
                Arc::strong_count(&data),
                1,
                "round {round}: a worker still holds f"
            );
        }
    }

    #[test]
    #[should_panic(expected = "map worker panicked")]
    fn a_worker_panic_reaches_the_caller() {
        let p = Pool::new(2);
        let _ = p.map(
            4,
            Arc::new(|i: usize| {
                assert!(i != 2, "head 2");
                i
            }),
        );
    }

    struct Counted(Arc<AtomicUsize>);

    impl Drop for Counted {
        fn drop(&mut self) {
            std::thread::sleep(std::time::Duration::from_millis(20));
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn drop_joins_every_worker() {
        let count = Arc::new(AtomicUsize::new(0));
        let p = Pool::new(3);
        for _ in 0..6 {
            let c = Counted(Arc::clone(&count));
            p.send(Box::new(move || drop(c)), "test");
        }
        drop(p);
        assert_eq!(count.load(Ordering::SeqCst), 6);
    }
}
