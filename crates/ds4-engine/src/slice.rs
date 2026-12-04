// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Cooperative multiplexing of several sessions on the caller's own thread.
//!
//! plank's `host::EngineHost` already interleaves sessions
//! round-robin, but it owns a dedicated GPU worker thread and an admission
//! layer, and only `plank serve --shared-engine` runs one. The interactive
//! agent drives a single [`Ds4Session`](crate::ds4engine::Ds4Session) directly
//! and has no host to borrow — the same gap that made
//! [`Ds4Session::fork`](crate::ds4engine::Ds4Session::fork) necessary
//! (`docs/SESSION-CLONE-DESIGN.md`).
//!
//! [`SliceRunner`] is the missing half: given several sessions — typically a
//! live one plus its forks — it advances each in turn by
//! `slice_tokens`, on whatever thread calls [`run`](SliceRunner::run). No
//! thread is spawned, nothing is admitted, and the caller keeps ownership.
//!
//! **This is time-slicing, not parallelism.** One Metal command queue means
//! total wall time is roughly the sum of the jobs, not the max. What it buys is
//! that every stream *advances*: an aside answers while the main task keeps
//! inching forward, and N subagents make visible progress together instead of
//! the first finishing before the second starts. Nothing finishes sooner. For
//! a fan-out it is the difference between a live dashboard and a queue; for a
//! single `/btw` it is the difference between a frozen main task and a moving
//! one.
//!
//! Prefill is non-preemptible, matching the host (design §5, §11.8): a job's
//! first slice runs its whole prefill before yielding. Jobs therefore begin
//! interleaving only once each has been prefilled.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use engine_api::engine::{EngineError, EngineEvent, GenerationOptions, GenerationStats};
use engine_api::host::HostSession;

/// Share of the thread a `/btw` aside gets relative to the main task it runs
/// beside ([`SliceRunner::add_weighted`]).
///
/// An aside is a short question with someone waiting on the answer; the main
/// task is long-running work whose next few seconds nobody is watching. At an
/// even split the answer takes twice as long as it would alone — long enough,
/// on a slow local model, to look like it is not coming. Favouring the aside
/// puts the answer up promptly and costs the main task only the seconds it was
/// going to lose to the aside regardless.
///
/// Raising this mostly helps a *long* aside: a one-line answer finishes inside
/// a single slice either way, and what follows is the main task running alone
/// because there is nothing left to share with.
#[cfg_attr(
    not(ds4_engine),
    allow(
        dead_code,
        reason = "read by the ds4 engine's aside scheduler, absent without it"
    )
)]
pub const ASIDE_SLICE_WEIGHT: usize = 2;

/// Identifies one job within a [`SliceRunner`], and tags the events it emits.
/// Assigned in insertion order, so it doubles as the dispatch index callers
/// need when rejoining results deterministically (completion order is not
/// stable under interleaving).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JobId(pub usize);

/// What one job produced: its terminal stats, or the error that ended it.
#[derive(Debug)]
pub struct JobOutcome {
    /// The job's dispatch index.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "only the tests read it; the engine's aside scheduler calls `run_with`"
        )
    )]
    pub id: JobId,
    /// Terminal stats, or the backend error that stopped this job. One job
    /// failing never stops the others.
    pub result: Result<GenerationStats, EngineError>,
}

struct Job<'a> {
    session: &'a mut dyn HostSession,
    interrupt: Arc<AtomicBool>,
    /// Tokens this job generates per turn in the rotation — the base slice
    /// scaled by its weight.
    slice: usize,
    result: Option<Result<GenerationStats, EngineError>>,
}

/// Round-robin driver for several concurrent generations on one thread.
///
/// Jobs are *borrowed*, not owned: a caller can lend its live session for the
/// duration of a run and keep it afterwards, which is what letting a main task
/// and an aside share the thread requires.
///
/// See the [module docs](self) for what this does and does not buy.
pub struct SliceRunner<'a> {
    slice_tokens: usize,
    jobs: Vec<Job<'a>>,
    /// Indices still runnable, in service order.
    rotation: VecDeque<usize>,
}

impl<'a> SliceRunner<'a> {
    /// Creates an empty runner that yields between jobs every `slice_tokens`
    /// generated tokens. Smaller slices interleave more smoothly and cost more
    /// switching; the host's [`DEFAULT_SLICE_TOKENS`](engine_api::host::DEFAULT_SLICE_TOKENS)
    /// is a reasonable default. Zero is treated as one.
    #[must_use]
    pub fn new(slice_tokens: usize) -> Self {
        Self {
            slice_tokens: slice_tokens.max(1),
            jobs: Vec::new(),
            rotation: VecDeque::new(),
        }
    }

    /// Adds a session and the transcript it should generate over. The job runs
    /// on the next [`run`](Self::run); nothing happens until then.
    ///
    /// `interrupt` is polled between slices, so setting it stops just this job
    /// and leaves its siblings running.
    pub fn add(
        &mut self,
        session: &'a mut dyn HostSession,
        transcript: String,
        opts: GenerationOptions,
        interrupt: Arc<AtomicBool>,
    ) -> JobId {
        self.add_weighted(session, transcript, opts, interrupt, 1)
    }

    /// As [`add`](Self::add), but with a share of the thread proportional to
    /// `weight`: a job at weight 3 generates three times as many tokens per
    /// rotation as one at weight 1.
    ///
    /// Weighting matters because the jobs are rarely equally urgent. A `/btw`
    /// aside is a short question someone is waiting on, next to a main task
    /// that is long-running background progress; splitting the thread evenly
    /// makes the answer take twice as long as it would alone, for no benefit
    /// the user can see. Favouring the aside costs the main task only the
    /// seconds the answer takes, which it was going to lose anyway.
    ///
    /// Nothing here creates throughput: one queue means the total is fixed, and
    /// a weight only decides who waits. Weight 0 is treated as 1.
    pub fn add_weighted(
        &mut self,
        session: &'a mut dyn HostSession,
        transcript: String,
        opts: GenerationOptions,
        interrupt: Arc<AtomicBool>,
        weight: usize,
    ) -> JobId {
        session.begin(transcript, opts);
        let id = JobId(self.jobs.len());
        self.jobs.push(Job {
            session,
            interrupt,
            slice: self.slice_tokens * weight.max(1),
            result: None,
        });
        self.rotation.push_back(id.0);
        id
    }

    /// Number of jobs added so far, finished or not.
    #[must_use]
    #[allow(
        dead_code,
        reason = "kept as `is_empty`'s pair; nothing in the crate counts jobs"
    )]
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// True when no jobs have been added.
    #[must_use]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "only the tests read it; the engine's aside scheduler calls `run_with`"
        )
    )]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Drives every job to completion, interleaving them a slice at a time, and
    /// returns their outcomes **sorted by [`JobId`]** — dispatch order, not the
    /// nondeterministic completion order.
    ///
    /// `on_event` receives each job's stream tagged with its id, so a caller can
    /// route one job's tokens to a side panel and another's to the main log.
    ///
    /// A job that returns an error is recorded and dropped from the rotation;
    /// the rest keep running. Interrupting a job likewise ends only that job —
    /// its stats carry `interrupted`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "only the tests read it; the engine's aside scheduler calls `run_with`"
        )
    )]
    pub fn run(&mut self, on_event: &mut dyn FnMut(JobId, EngineEvent)) -> Vec<JobOutcome> {
        self.run_with(on_event, &mut |_| {})
    }

    /// As [`run`](Self::run), plus `on_done`, called the moment a job leaves the
    /// rotation — not when the whole run ends.
    ///
    /// The difference is the point. Jobs finish at wildly different times: a
    /// one-line aside is done in a single slice while the main task still has
    /// hundreds of tokens to go. A caller that only learns of completion from
    /// the returned outcomes cannot close out that stream until every sibling
    /// has finished too, which for an aside means its answer sits unterminated
    /// on screen long after it was written.
    pub fn run_with(
        &mut self,
        on_event: &mut dyn FnMut(JobId, EngineEvent),
        on_done: &mut dyn FnMut(JobId),
    ) -> Vec<JobOutcome> {
        while let Some(idx) = self.rotation.pop_front() {
            let job = &mut self.jobs[idx];
            let id = JobId(idx);
            let mut sink = |ev: EngineEvent| on_event(id, ev);
            match job.session.advance(job.slice, &job.interrupt, &mut sink) {
                // More to do: back of the queue, so every sibling gets a slice
                // before this one runs again.
                Ok(None) => self.rotation.push_back(idx),
                Ok(Some(stats)) => {
                    job.result = Some(Ok(stats));
                    on_done(id);
                }
                Err(e) => {
                    job.result = Some(Err(e));
                    on_done(id);
                }
            }
        }
        self.take_outcomes()
    }

    /// Collects the finished jobs' results in dispatch order. A job that never
    /// produced a result (impossible after [`run`](Self::run) returns, since it
    /// drains the rotation) is reported as an error rather than silently
    /// dropped.
    fn take_outcomes(&mut self) -> Vec<JobOutcome> {
        self.jobs
            .iter_mut()
            .enumerate()
            .map(|(idx, job)| JobOutcome {
                id: JobId(idx),
                result: job
                    .result
                    .take()
                    .unwrap_or_else(|| Err(EngineError::new("job never ran"))),
            })
            .collect()
    }
}

impl std::fmt::Debug for SliceRunner<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SliceRunner")
            .field("slice_tokens", &self.slice_tokens)
            .field("jobs", &self.jobs.len())
            .field("runnable", &self.rotation.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// A session that emits one token per `advance` and finishes after `total`,
    /// so a test can observe the interleaving directly.
    ///
    /// The `EchoEngine` stub cannot serve here: it runs a whole generation
    /// inside a single `advance`, so every job would complete on its first
    /// slice and the rotation would look serial no matter what the runner did.
    struct StepSession {
        tag: &'static str,
        total: usize,
        emitted: usize,
        fail_at: Option<usize>,
    }

    impl StepSession {
        fn steps(tag: &'static str, total: usize) -> Self {
            Self {
                tag,
                total,
                emitted: 0,
                fail_at: None,
            }
        }

        fn failing(tag: &'static str, total: usize, fail_at: usize) -> Self {
            Self {
                tag,
                total,
                emitted: 0,
                fail_at: Some(fail_at),
            }
        }
    }

    impl HostSession for StepSession {
        fn begin(&mut self, _transcript: String, _opts: GenerationOptions) {
            self.emitted = 0;
        }

        fn advance(
            &mut self,
            k: usize,
            interrupt: &AtomicBool,
            sink: &mut dyn FnMut(EngineEvent),
        ) -> Result<Option<GenerationStats>, EngineError> {
            if interrupt.load(Ordering::Relaxed) {
                return Ok(Some(GenerationStats {
                    generated: i32::try_from(self.emitted).unwrap_or(i32::MAX),
                    interrupted: true,
                    ..GenerationStats::default()
                }));
            }
            // Honour `k` the way a real session does — up to k tokens per
            // slice, not one. Ignoring it would make every weight look
            // identical, and a weighting test pass against a runner that
            // does not weight.
            for _ in 0..k.max(1) {
                if self.fail_at == Some(self.emitted) {
                    return Err(EngineError::new(format!("{} failed", self.tag)));
                }
                self.emitted += 1;
                sink(EngineEvent::Text(format!("{}{}", self.tag, self.emitted)));
                if self.emitted >= self.total {
                    return Ok(Some(GenerationStats {
                        generated: i32::try_from(self.emitted).unwrap_or(i32::MAX),
                        ..GenerationStats::default()
                    }));
                }
            }
            Ok(None)
        }

        fn ctx_tokens(&self) -> i32 {
            i32::try_from(self.emitted).unwrap_or(i32::MAX)
        }
    }

    fn opts() -> GenerationOptions {
        GenerationOptions::default()
    }

    fn flag() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    fn drive(runner: &mut SliceRunner) -> (Vec<JobOutcome>, Vec<(JobId, String)>) {
        let mut log = Vec::new();
        let outcomes = runner.run(&mut |id, ev| {
            if let EngineEvent::Text(t) = ev {
                log.push((id, t));
            }
        });
        (outcomes, log)
    }

    /// The point of the whole module: two jobs advance together rather than one
    /// finishing before the other starts.
    #[test]
    fn jobs_interleave_rather_than_serialize() {
        let (mut sa, mut sb) = (StepSession::steps("a", 3), StepSession::steps("b", 3));
        let mut runner = SliceRunner::new(1);
        let a = runner.add(&mut sa, "x".into(), opts(), flag());
        let b = runner.add(&mut sb, "y".into(), opts(), flag());

        let (outcomes, log) = drive(&mut runner);
        let text: Vec<&str> = log.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(
            text,
            ["a1", "b1", "a2", "b2", "a3", "b3"],
            "the two streams alternate a slice at a time"
        );
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].id, a);
        assert_eq!(outcomes[1].id, b);
        for o in &outcomes {
            assert_eq!(o.result.as_ref().unwrap().generated, 3);
        }
    }

    /// A weighted job takes proportionally more of the thread, so the stream
    /// someone is waiting on finishes first even though it started second.
    #[test]
    fn a_weighted_job_gets_a_larger_share() {
        // Both jobs want the same number of tokens; only the weight differs.
        let (mut main, mut aside) = (StepSession::steps("m", 8), StepSession::steps("a", 8));
        let mut runner = SliceRunner::new(1);
        runner.add(&mut main, "x".into(), opts(), flag());
        runner.add_weighted(&mut aside, "y".into(), opts(), flag(), 4);

        let (_, log) = drive(&mut runner);
        let text: Vec<&str> = log.iter().map(|(_, t)| t.as_str()).collect();

        // The weighted job runs four tokens for every one of the other's.
        assert_eq!(
            &text[..5],
            ["m1", "a1", "a2", "a3", "a4"],
            "the weighted job takes four slices to the main task's one"
        );

        // And it finishes first, despite being dispatched second.
        let last_aside = log.iter().rposition(|(id, _)| *id == JobId(1)).unwrap();
        let last_main = log.iter().rposition(|(id, _)| *id == JobId(0)).unwrap();
        assert!(
            last_aside < last_main,
            "the weighted job should finish first (aside ended at {last_aside}, \
             main at {last_main})"
        );
    }

    /// A job's completion is reported the moment it happens, not when the run
    /// ends — so a short stream can be closed out while its long sibling is
    /// still going.
    #[test]
    fn completion_is_reported_as_it_happens() {
        let (mut quick, mut slow) = (StepSession::steps("q", 2), StepSession::steps("s", 8));
        let mut runner = SliceRunner::new(1);
        runner.add(&mut quick, "x".into(), opts(), flag());
        runner.add(&mut slow, "y".into(), opts(), flag());

        // Record completions inline with the token stream, so their position
        // in the sequence is visible.
        let timeline = std::cell::RefCell::new(Vec::<String>::new());
        let outcomes = runner.run_with(
            &mut |id, ev| {
                if let EngineEvent::Text(t) = ev {
                    timeline.borrow_mut().push(format!("{}:{t}", id.0));
                }
            },
            &mut |id| timeline.borrow_mut().push(format!("done{}", id.0)),
        );
        let timeline = timeline.into_inner();

        let done_quick = timeline.iter().position(|e| e == "done0").unwrap();
        let last_slow = timeline.iter().rposition(|e| e.starts_with("1:")).unwrap();
        assert!(
            done_quick < last_slow,
            "the short job's completion must land before its sibling's last \
             token, not after the whole run: {timeline:?}"
        );
        assert_eq!(outcomes.len(), 2);
    }

    /// Weighting decides who waits, not how much work happens: the same tokens
    /// come out either way.
    #[test]
    fn weighting_does_not_change_total_output() {
        let mut totals = Vec::new();
        for weight in [1, 4] {
            let (mut a, mut b) = (StepSession::steps("a", 5), StepSession::steps("b", 5));
            let mut runner = SliceRunner::new(1);
            runner.add(&mut a, "x".into(), opts(), flag());
            runner.add_weighted(&mut b, "y".into(), opts(), flag(), weight);
            let (outcomes, log) = drive(&mut runner);
            assert!(outcomes.iter().all(|o| o.result.is_ok()));
            totals.push(log.len());
        }
        assert_eq!(
            totals[0], totals[1],
            "one queue: a weight reorders the tokens, it does not add any"
        );
    }

    /// Outcomes come back in dispatch order even though the jobs finish in a
    /// different one — what a fan-out needs to rejoin reports deterministically.
    #[test]
    fn outcomes_are_ordered_by_dispatch_not_completion() {
        let (mut sa, mut sb) = (StepSession::steps("a", 4), StepSession::steps("b", 1));
        let mut runner = SliceRunner::new(1);
        // The longer job is dispatched first, so completion order is b then a.
        runner.add(&mut sa, "x".into(), opts(), flag());
        runner.add(&mut sb, "y".into(), opts(), flag());

        let (outcomes, log) = drive(&mut runner);
        let last = log.last().expect("both jobs emitted");
        assert_eq!(last.0, JobId(0), "the longer first job finishes last");
        assert_eq!(
            outcomes.iter().map(|o| o.id).collect::<Vec<_>>(),
            [JobId(0), JobId(1)],
            "outcomes stay in dispatch order regardless"
        );
    }

    /// A short job retiring must not stall or starve the survivors.
    #[test]
    fn a_finished_job_leaves_the_rotation() {
        let (mut sa, mut sb) = (StepSession::steps("a", 1), StepSession::steps("b", 3));
        let mut runner = SliceRunner::new(1);
        runner.add(&mut sa, "x".into(), opts(), flag());
        runner.add(&mut sb, "y".into(), opts(), flag());

        let (_, log) = drive(&mut runner);
        let text: Vec<&str> = log.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(
            text,
            ["a1", "b1", "b2", "b3"],
            "b keeps running alone after a retires"
        );
    }

    /// One job's interrupt is its own: siblings run to completion.
    #[test]
    fn interrupt_stops_only_its_own_job() {
        let (mut sa, mut sb) = (StepSession::steps("a", 3), StepSession::steps("b", 2));
        let mut runner = SliceRunner::new(1);
        let stop = flag();
        stop.store(true, Ordering::Relaxed);
        runner.add(&mut sa, "x".into(), opts(), stop);
        runner.add(&mut sb, "y".into(), opts(), flag());

        let (outcomes, log) = drive(&mut runner);
        let text: Vec<&str> = log.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(text, ["b1", "b2"], "the interrupted job emits nothing");
        assert!(
            outcomes[0].result.as_ref().unwrap().interrupted,
            "the interrupted job reports it"
        );
        assert!(
            !outcomes[1].result.as_ref().unwrap().interrupted,
            "its sibling ran normally"
        );
    }

    /// A backend failure is contained: it is reported for that job only, and
    /// the others still finish.
    #[test]
    fn a_failing_job_does_not_take_down_its_siblings() {
        let (mut sa, mut sb) = (StepSession::failing("a", 5, 2), StepSession::steps("b", 3));
        let mut runner = SliceRunner::new(1);
        runner.add(&mut sa, "x".into(), opts(), flag());
        runner.add(&mut sb, "y".into(), opts(), flag());

        let (outcomes, log) = drive(&mut runner);
        assert!(
            outcomes[0].result.is_err(),
            "the failing job reports its error"
        );
        assert_eq!(
            outcomes[1].result.as_ref().unwrap().generated,
            3,
            "its sibling completed"
        );
        let b_tokens = log.iter().filter(|(id, _)| *id == JobId(1)).count();
        assert_eq!(b_tokens, 3, "the sibling's whole stream came through");
    }

    /// Every event is tagged, so a caller can route jobs to different sinks.
    #[test]
    fn events_carry_their_job_id() {
        let (mut sa, mut sb) = (StepSession::steps("a", 2), StepSession::steps("b", 2));
        let mut runner = SliceRunner::new(1);
        runner.add(&mut sa, "x".into(), opts(), flag());
        runner.add(&mut sb, "y".into(), opts(), flag());

        let (_, log) = drive(&mut runner);
        for (id, text) in &log {
            let expected = if *id == JobId(0) { "a" } else { "b" };
            assert!(
                text.starts_with(expected),
                "job {id:?} emitted {text:?}, which belongs to the other job"
            );
        }
    }

    /// The caller keeps its sessions: the runner only borrows them, so a live
    /// session lent for one run is usable again afterwards. This is what lets
    /// the main task join a rotation and then carry on.
    #[test]
    fn borrowed_sessions_return_to_the_caller() {
        let (mut sa, mut sb) = (StepSession::steps("a", 2), StepSession::steps("b", 4));
        {
            let mut runner = SliceRunner::new(1);
            runner.add(&mut sa, "x".into(), opts(), flag());
            runner.add(&mut sb, "y".into(), opts(), flag());
            drive(&mut runner);
        }
        assert_eq!(sa.ctx_tokens(), 2, "the caller still owns its session");
        assert_eq!(sb.ctx_tokens(), 4);
    }

    /// Running with nothing queued is a no-op, not a hang.
    #[test]
    fn an_empty_runner_completes_immediately() {
        let mut runner = SliceRunner::new(8);
        assert!(runner.is_empty());
        let (outcomes, log) = drive(&mut runner);
        assert!(outcomes.is_empty() && log.is_empty());
    }
}
