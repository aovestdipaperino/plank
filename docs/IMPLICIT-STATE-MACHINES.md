# Implicit State Machines in `plank`

An audit of `plank` (`src/` and `crates/`) for **implicit state machines**: state spread across coupled `bool` flags, `Option<T>` fields, sentinel values, counters, timestamps, or atomics that together encode mutually exclusive or phase-coupled lifecycles instead of an explicit Rust `enum`.

Plain configuration structs and genuinely orthogonal flags are excluded.

## Summary

| Subsystem | High | Medium | Low | Total |
| :--- | :---: | :---: | :---: | :---: |
| Agent & Turn Loop (`ui.rs`, `worker.rs`, `memextract.rs`, `mempressure.rs`, `guard.rs`) | 5 | 7 | 3 | 15 |
| TUI, Panes, Status & Editor (`tui.rs`, `status.rs`, `resumepane.rs`, `buddy.rs`, `arcade.rs`, `editor.rs`, `miniedit/`, `kvpane.rs`, `configform.rs`) | 5 | 7 | 6 | 18 |
| Engines, KV & Session (`ds4engine.rs`, `inklingengine.rs`, `nativeengine.rs`, `gemmaengine.rs`, `session.rs`, `inkling-fast-engine`) | 4 | 3 | 5 | 12 |
| Tools, WASM & Remote (`remote/control.rs`, `tools/mcp.rs`, `tools/bash.rs`, `tools/ask.rs`, `framebridge.rs`, `wasmreg.rs`, `remote/provider.rs`, `debugmirror.rs`, `tools/frames.rs`, `remote/ds4_client.rs`, `tools/mod.rs`) | 2 | 7 | 4 | 13 |
| Downloads & Background Services (`stderrline.rs`, `host.rs`, `downloader.rs`, `warmscreen.rs`, `interrupt.rs`, `download.rs`, `trace.rs`) | 3 | 2 | 2 | 7 |
| **Total** | **19** | **26** | **20** | **65** |

> [!WARNING]
> **Six concrete latent bugs / leaks surfaced directly by these implicit state machines:**
> 1. **`Ds4Session::release_session()`** ([ds4engine.rs](../src/ds4engine.rs#L2989)) frees `self.session` without resetting `steer_held = false`; the next `ensure_session()` → `hold_steering(true)` early-returns and leaves the new C session's FFN scale unheld.
> 2. **`busy_ui_loop` `BtwEnd` drain** ([ui.rs](../src/ui.rs#L21995-L21996)) sets `btw_active = false` without checking `close_panel_on_end`, leaving a cancelled `/btw` panel open after turn end.
> 3. **`ControlPolicy::grant()` / `release()`** ([control.rs](../src/remote/control.rs#L722-L754)) never clear `self.grace`, so a session re-granted control before its prior disconnect grace expires gets revoked by `expire_grace()`.
> 4. **`LocalPass` / `ROUTED_TOKEN`** ([status.rs](../src/status.rs#L1509-L1627)) clears `LOCAL_PASS` on drop without resetting `ROUTED_TOKEN`, and `routing_seed()` reads `ROUTED_TOKEN` without checking `LOCAL_PASS` (returning a stale token after the pass ends).
> 5. **`SessionSlot::ctx_tokens`** ([host.rs](../src/host.rs#L707)) stays populated while reclaimed and is published as resident context, contradicting `SessionAccount.ctx_tokens` (`0 while reclaimed to disk`).
> 6. **`BashJobs` staging flags** ([bash.rs](../src/tools/bash.rs#L994-L1037)) are consumed at 3 separate lines in `tool_bash`; early returns leak unconsumed `wait_to_exit` / `replay_sandbox` / `git_guard_vetted` into the next unrelated `bash` call.

---

## High Severity (19)

### Agent & Turn Loop

1. **Full-Screen Modal & Overlay Stack (`Agent::tui_loop`)** — [ui.rs](../src/ui.rs#L14246-L14265)
   - **State:** `arcade` + `arcade_last`, `wasm_frame: Option<OpenFrame>` + `wasm_frame_last`, `config_form: Option<ConfigForm>`, `kv_pane: Option<KvPane>`, `resume_pane: Option<ResumePane>`.
   - **Problem:** Multiple full-screen modals can be open simultaneously; `arcade_hover_reporting(true/false)` is synced manually across 10+ sites; every background gate (`14520`, `14697`, `14732`) repeats a 5-way `&&` chain.
   - **Suggested enum:** `enum ModalOverlay { None, Arcade { last_tick: Instant }, WasmFrame { frame: OpenFrame, last_tick: Instant, screensaver: bool }, Config(ConfigForm), KvCache(KvPane), Resume(ResumePane) }`.

2. **Memory-Pressure Hysteresis & "Phantom Yield" (`Hysteresis` + `YieldPolicy`)** — [mempressure.rs](../src/mempressure.rs#L60-L71), [ui.rs](../src/ui.rs#L10307-L10502)
   - **State:** `yielded: bool`, `shed: bool`, `normal_since: Option<u64>`, `critical_since: Option<u64>`, `last_yield: Option<u64>` coupled with `Agent::yield_policy` (`plan: Option<RestorePlan>`).
   - **Problem:** `observe()` optimistically sets `yielded = true` before the caller actually yields, creating the illegal "phantom yield" state (`yielded && plan.is_none()`) that `yield_is_phantom()` + 5 `note_yield_declined()` rollback sites exist solely to repair.
   - **Suggested enum:** `enum PressurePhase { Active { shed: bool, critical_since: Option<u64> }, Yielded { plan: RestorePlan, normal_since: Option<u64> } }` with explicit `commit_yield(plan, now)`.

3. **Worker Mode & Stop/Quit Signaling (`TurnShared` + `QUIT_REQUESTED`)** — [worker.rs](../src/worker.rs#L397-L466), [ui.rs](../src/ui.rs#L21343-L21348)
   - **State:** `memory_pass: AtomicBool`, `background_pass: AtomicBool`, `idle_status: Mutex<String>`, `interrupt: AtomicBool`, `preempt: AtomicBool`, `shared.quit_requested: AtomicBool`, global `QUIT_REQUESTED: AtomicBool`, plus coupled `repro: Mutex<Option<ReproBase>>` & `live_pass: Mutex<String>`.
   - **Problem:** `memory_pass` and `background_pass` are toggled in lockstep; two disjoint `quit_requested` flags share the same name; mutually exclusive stop reasons are 4 separate booleans.
   - **Suggested enum:** `enum WorkerMode { MainTurn, QuietPass { idle_status: String } }`, `enum StopReason { None, Interrupt, PreemptBtw, Quit }`, and `Option<ActiveRepro { base, live_pass }>`.

4. **`/btw` Side-Panel Lifecycle (`busy_ui_loop`)** — [ui.rs](../src/ui.rs#L21447-L21461), [ui.rs](../src/ui.rs#L21995-L21996)
   - **State:** `btw: Option<(OutputLog, OutputView)>`, `btw_active: bool`, `close_panel_on_end: bool`.
   - **Problem:** Encodes `Closed | Streaming | Cancelling | Frozen`; `BtwEnd` in the turn-end drain forgets `close_panel_on_end`.
   - **Suggested enum:** `enum BtwPanel { Closed, Streaming { log: OutputLog, view: OutputView, close_on_end: bool }, Frozen { log: OutputLog, view: OutputView } }`.

5. **String-Title-Dispatched `ReportPanel` & Modal Exit Confirmation** — [ui.rs](../src/ui.rs#L21352-L21357), [ui.rs](../src/ui.rs#L22094-L22120)
   - **State:** `report: Option<ReportPanel>`, `bang_panel: Option<String>`, dispatched by matching `panel.title()` against 6 string constants (`EXIT_CONFIRM_TITLE`, `TOKS_REPORT_TITLE`, etc.).
   - **Problem:** Multiplexes static panels, live-refreshing panels, carry-over `!!` output, and a modal `[y/N]` exit confirmation dialog via string equality.
   - **Suggested enum:** `enum ActiveReport { None, Static(ReportPanel), LiveToks(ReportPanel), LiveContext(ReportPanel), LiveTasks(ReportPanel), LiveJobs(ReportPanel), BangOutput(ReportPanel), ExitConfirm }`.

### TUI, Panes, Status & Buddy

6. **`SubPane` Focus, Cursor & Expansion** — [tui.rs](../src/tui.rs#L507-L527), [tui.rs](../src/tui.rs#L682-L791)
   - **State:** `cursor: usize` (`0` = `main`, `n` = `runs[n-1]`), `selecting: bool`, `active: bool`, `current: usize`.
   - **Problem:** `active == true && cursor == 0` is illegal and defensively handled; 7 methods mutate `selecting`/`cursor`/`active` in lockstep.
   - **Suggested enum:** `enum RosterFocus { Idle, Selecting(RosterTarget), Expanded { run: usize, selecting: bool } }` + `current: Option<usize>`.

7. **`Status` Flat Tag + Phase-Specific Payloads** — [status.rs](../src/status.rs#L222-L304)
   - **State:** `state: WorkerState` alongside flat `prefill_done`/`prefill_total`/`prefill_tps`, `generated`/`gen_tps`/`thinking`/`greedy_sampling`/`looping`, `error: String`, plus `memory_pass: bool` + `memory_queue: usize`.
   - **Problem:** Allows `Idle` with `looping == true` or non-empty `error`, `memory_pass == false` with `memory_queue > 0`, etc.
   - **Suggested enum:** `enum WorkerPhase { Idle, Prefill { .. }, Generating { .. }, Compacting { .. }, Saving, Error(String), Stopped }` + `memory_pass: Option<NonZeroUsize>`.

8. **Local-Pass Process Globals (`LOCAL_PASS` / `LOCAL_PASS_SINCE` / `ROUTED_TOKEN`)** — [status.rs](../src/status.rs#L1509-L1627)
   - **State:** 3 independent `Relaxed` atomics (`LOCAL_PASS`, `LOCAL_PASS_SINCE`, `ROUTED_TOKEN` with `u64::MAX` sentinel).
   - **Problem:** Torn reads across threads; `Drop for LocalPass` leaves `ROUTED_TOKEN` stale and `routing_seed()` reads it without checking `LOCAL_PASS`.
   - **Suggested enum:** `Mutex<LocalPassState>` where `enum LocalPassState { Inactive, Active { started_ms: u64, routed_token: Option<u64> } }`.

9. **`ResumePane` Interaction Modes** — [resumepane.rs](../src/resumepane.rs#L60-L83), [resumepane.rs](../src/resumepane.rs#L286-L380)
   - **State:** `preview_open: bool`, `pending_delete: bool`, `pending_wipe: bool`, `rename: Option<String>`.
   - **Problem:** Encodes 4–5 mutually exclusive modes; relies on implicit precedence in `footer()` and manual `disarm()` + `preview_open = false` in every key arm.
   - **Suggested enum:** `enum Mode { Browse { preview_open: bool }, Rename(String), ConfirmDelete, ConfirmWipeAll }`.

10. **`buddy.rs` Display Lifecycle & String-Prefix Install Machine** — [buddy.rs](../src/buddy.rs#L159-L176), [buddy.rs](../src/buddy.rs#L422)
    - **State:** `SHOWN`, `DIRECT`, `RELOAD`, `PLAYER`, `DIRECT_STATE`, plus `INSTALL_NOTE: Mutex<Option<String>>` branched on `starts_with("installing")`.
    - **Problem:** Install state is stringly typed; display mode is split across 5 separate globals.
    - **Suggested enum:** `enum InstallState { Idle, Installing { name: String }, Failed(String) }` and `enum BuddyState { Off, On { display: ActiveDisplay, player: Option<Player>, reload_pending: bool } }`.

### Engines & KV Cache

11. **`InklingTranslator` Reply-Block Stream Parser** — [inklingengine.rs](../src/inklingengine.rs#L951-L1048)
    - **State:** `reader: Option<ReplyReader>`, `header: Vec<u8>`, `tool: Option<Vec<u8>>`, `body: Body` (`Json | Called | Opaque`), `thinking: bool`, `resumed_think: bool`.
    - **Problem:** `thinking && tool.is_some()` and `tool.is_none() && body != Json` are representable; `end_block()` can leak `tool` if both flags are set.
    - **Suggested enum:** `enum BlockState { Text, Thinking, Tool { header: Vec<u8>, body: ToolBody } }` with `enum ToolBody { Json(Vec<u8>), Called, Opaque(Vec<u8>) }`.

12. **`FastInklingSession` Execution Phase & Speculative Drafter** — [lib.rs](../crates/inkling-fast-engine/src/lib.rs#L179-L196)
    - **State:** `broken: bool`, `pending_spec: Option<PendingSpec>`, `in_prefill: bool`, `checkpoint: Option<SlidingCheckpoint>`, plus `drafter: Option<DSparkDrafter>` with `dyn_k`, `acc_ema`, `ar_cooldown`.
    - **Problem:** Calling `feed()`/`step_greedy()` while `pending_spec.is_some()` silently desyncs `eng.pos` from `self.tokens`; `in_prefill && pending_spec.is_some()` and `broken` with live `pending_spec` are representable.
    - **Suggested enum:** `enum SessionPhase { Idle, Prefilling, SpecPending(PendingSpec), Broken }` + `Option<DrafterState { drafter, mode: Probing | Cooldown }>`.

13. **`Ds4HostSession` Generation Lifecycle** — [ds4engine.rs](../src/ds4engine.rs#L3208-L3214), [ds4engine.rs](../src/ds4engine.rs#L3323-L3461)
    - **State:** `pending: Option<(String, GenerationOptions)>`, `active: Option<GenState>`.
    - **Problem:** `pending.is_some() && active.is_some()` is representable; `finalize()` panics via `.expect()` outside `Active`.
    - **Suggested enum:** `enum HostGenState { Idle, Pending { transcript: String, opts: GenerationOptions }, Active(GenState) }`.

14. **`Ds4Session` Steering Lifecycle** — [ds4engine.rs](../src/ds4engine.rs#L1211-L1222), [ds4engine.rs](../src/ds4engine.rs#L2989)
    - **State:** `session: *mut ffi::Ds4Session`, `steering: Option<SteeringKey>`, `steering_ffn: f32`, `steer_held: bool`.
    - **Problem:** `release_session()` nulls `session` without clearing `steer_held`, breaking `hold_steering(true)` after reopen.
    - **Suggested enum:** `enum SteeringState { Off, Loaded { key: SteeringKey, mode: Deferred { target_ffn } | Held { target_ffn } | Armed { live_ffn } } }`.

### Tools & Remote Control

15. **`ControlPolicy` Remote-Control Holder & Grace Window** — [control.rs](../src/remote/control.rs#L594-L755)
    - **State:** `holder: Holder`, `local_present: bool`, `allow_control: bool`, `grace: Option<(u64, Instant)>`, `pending: Vec<u64>`.
    - **Problem:** `grace` is a sub-state of `Holder::Remote(session)` stored separately; `grant()` and `release()` forget to clear `grace`, causing premature revocation.
    - **Suggested enum:** `enum ControlHolder { Local { pending: Vec<u64> }, Free, Remote(u64), RemoteGrace { session: u64, deadline: Instant } }`.

16. **`McpServer` Transport & Liveness** — [mcp.rs](../src/tools/mcp.rs#L436-L488), [mcp.rs](../src/tools/mcp.rs#L1727-L1738)
    - **State:** `transport: Transport`, `alive: bool`, `config: Option<McpServerConfig>`, `last_error: Option<String>`.
    - **Problem:** `alive: false` is overloaded between revivable dead stdio and unrevivable `Offline` shadow; illegal combinations like `Offline` with `alive: true` or `Http` with `config: Some` are representable.
    - **Suggested enum:** `enum ServerLink { Stdio { config: McpServerConfig, conn: Alive(StdioTransport) | Dead { error: String } }, Http(HttpTransport), Offline }`.

### Downloads & Background Services

17. **`stderrline.rs` `atexit` Redirect Statics** — [stderrline.rs](../src/stderrline.rs#L229-L244), [stderrline.rs](../src/stderrline.rs#L306-L333)
    - **State:** `EXIT_SAVED_FD: AtomicI32` (`-1` sentinel), `EXIT_LOG: Mutex<Option<PathBuf>>`, `EXIT_PHASE: AtomicU8` (`0`/`1`).
    - **Problem:** Non-atomic multi-static arming; stale `EXIT_LOG`/`EXIT_PHASE` left behind on disarm; arbitrary `u8` values accepted in `EXIT_PHASE`.
    - **Suggested enum:** Single `Mutex<ExitHook>` where `enum ExitHook { Disarmed, Armed { saved_fd: RawFd, phase: Phase, log: Option<PathBuf> } }`.

18. **`SessionSlot` Resident vs Reclaimed** — [host.rs](../src/host.rs#L496-L524), [host.rs](../src/host.rs#L702-L717)
    - **State:** `session: Option<Box<dyn HostSession>>`, `snapshot_path: Option<PathBuf>`, `last_active: Instant`, `ctx_tokens: i32`.
    - **Problem:** Allows both-`Some` and both-`None`, requires `.expect()` after manual checks, and publishes stale `ctx_tokens` while reclaimed.
    - **Suggested enum:** `enum SessionResidency { Resident { session: Box<dyn HostSession>, last_active: Instant, ctx_tokens: i32 }, Reclaimed { snapshot_path: PathBuf } }`.

19. **`downloader::State` Flat Struct + Overloaded `error: Option<String>`** — [downloader.rs](../src/downloader.rs#L64-L81), [downloader.rs](../src/downloader.rs#L1476-L1548)
    - **State:** `phase: Phase`, `error: Option<String>`, plus progress counters (`current`, `index`, `done_bytes`, `total_bytes`, `rate_bps`).
    - **Problem:** `error` is repurposed as `"keep"`/`"delete"` in `Phase::Cancelled` and parsed via string equality; dummy zeros fill inactive phases.
    - **Suggested enum:** Keep a flat `WireState` only for serde JSON compatibility and convert to a typed `enum PhaseState { Rehashing { .. }, Downloading { .. }, Verifying { .. }, Staged { of }, Failed { .., error }, Cancelled { of, disposition: Cancel }, Unknown }`.

---

## Medium Severity (26)

| # | Location | Symbol & Coupled Fields | Implicit States / Issue | Suggested Enum / Shape |
| :---: | :--- | :--- | :--- | :--- |
| 20 | [ui.rs](../src/ui.rs#L13469-L13496) | `TurnOutput`: `interrupted`, `preempted`, `ended_in_think`, `cut_by_window`, `calls`, `error` | Priority-cascaded pass outcome; illegal overlaps require ordering guards | `enum PassOutcome { Preempted, CutToolCall, Interrupted, Failed, ToolCalls, FinalReply }` |
| 21 | [memextract.rs](../src/memextract.rs#L118-L155) | `ExtractState`: `running`, `processing`, `eligible`, `wrote_this_turn` | `Idle \| SpanOpen \| Generating`; `reset_to()` forgets `processing`/`wrote_this_turn` | `enum ExtractPhase { Idle { eligible, wrote_this_turn }, SpanOpen, Generating }` |
| 22 | [ui.rs](../src/ui.rs#L3060-L3122) | `GpuYield`: `reopen`, `pending`, `log`, `cycles_this_turn` + `UnloadedEngine` placeholder | `Disabled \| Loaded \| PendingReopen` split across `GpuYield` and engine slots | `enum GpuYield { Disabled, Armed { .., state: Loaded \| PendingReopen { snapshot } } }` |
| 23 | [ui.rs](../src/ui.rs#L2675-L2919) | `Agent`: `sidechain_depth` + `fork_kv` + `fork_points`; `alt_engine_depth` + `parked_engines` | Parallel stacks + duplicated depth counters guarded only by `debug_assert_eq!` | `fork_stack: Vec<ForkFrame>` and derive alt depth from `parked_engines.len()` |
| 24 | [ui.rs](../src/ui.rs#L16440-L16750) | `tui_turn_inner`: `run_main`, `carry_btw`; `Agent::goal` + `Session::goal` | `Main \| DrainBtw` (`false` + empty illegal); dual goal state can drift | `enum TurnIteration { Main, DrainBtw(Vec<String>) }`; unified `GoalSession` |
| 25 | [ui.rs](../src/ui.rs#L14343-L14347), [ui.rs](../src/ui.rs#L21563-L21603) | `interrupt_at: Option<Instant>` + `shared.interrupt`; `input_drag: bool` + `selection: DragSelect` | Escalation clock synced at 4 sites; mutually exclusive mouse drag targets | `enum InterruptEscalation { Idle, Pending { since } }`; `enum ActiveDrag { None, Input, Output(DragSelect) }` |
| 26 | [ui.rs](../src/ui.rs#L2833-L2839) | `Agent`: `remote: Option<Arc<RemoteState>>`, `remote_server: Option<RemoteServer>` | Always both `Some` or both `None` | `remote: Option<ActiveRemote { state, server }>` |
| 27 | [tui.rs](../src/tui.rs#L400-L484) | `AgentRun` (`running`, `ended_ms`, `live`) & `LiveTokens` (`prefilling`, `prefill_*`, `generated`) | `Running \| Finished`; `Prefill \| Generating` | `enum RunStatus { Running { .. }, Finished { .. } }`; `enum LiveTokens { Prefill { .. }, Generating { .. } }` |
| 28 | [tui.rs](../src/tui.rs#L1098-L1147) | `OutputLog`: `md_buf`, `md_start`, `last_md_render`, `md_dirty` | `Idle \| Streaming` reset across 4 fields in `md_close()` | `enum MdStream { Idle, Streaming { start, buf, last_render, dirty } }` |
| 29 | [arcade.rs](../src/arcade.rs#L915-L939) | `Arcade`: `open: Option<Game>`, `open_slot`, `screensaver`, `translucent` | `Closed \| Game { game, slot, translucent } \| Screensaver(Rain)` | `enum ActiveScreen { Closed, Game { .. }, Screensaver(Rain) }` |
| 30 | [buddy.rs](../src/buddy.rs#L992-L1115) | `Player`: `decoded`, `playing`, `sounded`, `on_screen` | `sounded` duplicates `(clip, started)` identity of `playing` | `enum Playback { Idle, Playing { clip, started, sounded: bool, on_screen } }` |
| 31 | [status.rs](../src/status.rs#L1430-L1492) | `TOOL_ACTIVITY: Mutex<Option<(String, Option<Instant>)>>` | Nested `Option`s encode `Idle \| Running \| Lingering` | `enum ToolActivityState { Idle, Running { label }, Lingering { label, ended_at } }` |
| 32 | [editor.rs](../src/editor.rs#L683-L730) | `CompletionState`: `candidates`, `index`, `original`, `active: bool` | `Inactive \| Active`; `active && candidates.is_empty()` representable | `Option<ActiveCompletion { candidates, original, index }>` |
| 33 | [editor.rs](../src/editor.rs#L819-L834) | `Editor`: `history_index: Option<usize>`, `stash: String` | `Editing \| Browsing { index, stash }` | `enum HistoryNav { Editing, Browsing { index, stash } }` |
| 34 | [nativeengine.rs](../src/nativeengine.rs#L336-L359) | `NativeEngine`: `warm_pending: bool`, `prefill_logits: Option<(usize, Vec<f32>)>` | `warm_reset()`/`warm_append()` don't clear `prefill_logits` | `enum EnginePhase { Ready, WarmResetPending, PrefilledLogits { pos, logits } }` |
| 35 | [inklingengine.rs](../src/inklingengine.rs#L187-L300) | `InklingSession<S>`: `seq: Option<S>`, `mirror: Vec<u32>`, `seq.broken()` | `seq.is_none()` with non-empty `mirror` requires defensive clears | `enum SeqState<S> { Open { seq: S, mirror: Vec<u32> }, NeedsReopen }` |
| 36 | [ds4engine.rs](../src/ds4engine.rs#L1207-L1210), [ds4engine.rs](../src/ds4engine.rs#L2185) | `Ds4Session::reopened: bool` | Cross-call scratch flag overwritten by `kv_reuse_probe()` | Return `enum PromptMode { FreshTurn, ContinuedReply }` from `build_prompt` |
| 37 | [bash.rs](../src/tools/bash.rs#L51-L67) | `BashJob`: `running: bool`, `timed_out: bool`, `exit_status: i64` (`-1` sentinel) | Reconstructs already-existing `JobState` enum in `rows()` | Store `state: JobState` directly on `BashJob` |
| 38 | [bash.rs](../src/tools/bash.rs#L71-L91), [bash.rs](../src/tools/bash.rs#L994-L1037) | `BashJobs`: `replay_sandbox`, `wait_to_exit`, `git_guard_vetted` | Consumed at 3 different lines; early returns leak flags into next call | `enum NextBashMode { Normal, SuspendModel { git_guard_vetted }, GpuYieldReplay { sandbox } }` taken once at entry |
| 39 | [ask.rs](../src/tools/ask.rs#L437-L499) | `AskInner`: `request: Mutex<Option<_>>`, `response: Mutex<Option<_>>`, `pending: AtomicBool` | 4-phase rendezvous split across 3 sync primitives | Single `Mutex<AskSlot>` (`Idle \| Pending(Req) \| Prompting \| Answered(Outcome)`) |
| 40 | [framebridge.rs](../src/framebridge.rs#L43-L102) | `FrameBridge::Inner`: `request`, `response`, `pending` | Same 4-phase rendezvous split across 2 mutexes + atomic | Single `Mutex<FrameSlot>` (`Idle \| Lent { .. } \| InUi \| Returned { .. }`) |
| 41 | [wasmreg.rs](../src/wasmreg.rs#L1621-L1645) | `Session`: `frame_open: bool`, `pending_open`; `Registry::pending_frame` | `frame_open` manually cleared in 5 places; dropping `OpenFrame` wedges it | `enum FrameState { Closed, Open(OpenFrame) }` owned inside `Session` |
| 42 | [provider.rs](../src/remote/provider.rs#L165-L844) | `OpenAiTranslator` / `ResponsesTranslator` / `AnthropicTranslator`: `thinking_open`, `done` (unread), `flushed`, `stream_error`, `saw_usage` | `Streaming \| Ended \| Flushed`; `feed()` after `finish()` silently corrupts | `enum StreamPhase { Streaming { thinking_open }, Ended { error }, Flushed }` + `Option<ProviderUsage>` |
| 43 | [debugmirror.rs](../src/debugmirror.rs#L162-L264) | `MIRRORS`, `LIVE`, `CURRENT_SESSION_NAME`, `NEXT_ORDINAL` | Split across 3 mutexes + atomic; lock interleaving can orphan a `TcpStream` | Single `Mutex<MirrorRegistry>` with `ConnState { Disconnected, Connected(TcpStream) }` |
| 44 | [warmscreen.rs](../src/warmscreen.rs#L17-L49) | `WarmScreen`: `rows` (`RowState::Active`) + `active: Option<usize>` | Duplicate source of truth; double `Start` leaves two active rows | `enum WarmActivity { Idle, Active { row, done, total, tps } }` |
| 45 | [interrupt.rs](../src/interrupt.rs#L29-L103) | `HINT_UNTIL_MS: AtomicU64` (`0` sentinel) + `first: Option<Instant>` | Launch double-Ctrl-C deadline duplicated across two clocks; unjoined thread can race | `enum LaunchPressState { Idle, AwaitingSecond { deadline: Instant } }` |

---

## Low Severity (20)

| # | Location | Symbol & Coupled Fields | Suggested Enum / Shape |
| :---: | :--- | :--- | :--- |
| 46 | [ui.rs](../src/ui.rs#L13504-L13518) | `TuiInput`: `hist_idx`/`hist_bang`/`stash` & mutually exclusive `popup`/`slash` | `HistoryWalk` + `enum InputMenu { None, Mention(Popup), Slash(SlashMenu) }` |
| 47 | [ui.rs](../src/ui.rs#L2705-L2708) | `Agent`: `suggestion_pending: bool` + `suggestion: Option<Suggestion>` + `TuiInput::ghost` | `enum SuggestionState { None, Pending, Ready(Suggestion) }` |
| 48 | [guard.rs](../src/guard.rs#L110-L226) | `FailedPassStreak` (`last`, `count`) & `LoopGuard` (`blocked_stanzas`, `relapse_stanzas`, `clean_stanzas`) | `Option<Streak { .., count: NonZeroU32 }>` + `enum StanzaHealth { Clean, Relapsing { .. } }` |
| 49 | [tui.rs](../src/tui.rs#L2292-L2312) | `OutputView`: `top`, `follow`, `jump_hint_rect` | `enum OutputView { Following { last_top }, Scrolled { top, jump_hint_rect } }` |
| 50 | [buddy.rs](../src/buddy.rs#L1249-L1285) | Thread-locals `OFFERED: Cell<bool>` + `CLAIMED: Cell<Option<Rect>>` | `enum FrameOffer { Idle, Offered, Claimed(Rect) }` |
| 51 | [status.rs](../src/status.rs#L622-L690) | `DSPARK: AtomicBool` + `TEMPERATURE: AtomicU32` | `enum SamplingDisplay { Speculative { saved_temp }, Sampled { temp } }` |
| 52 | [state.rs](../src/miniedit/state.rs#L68-L113) | `miniedit::State`: `mode: Mode` + `title: Option<String>` | `enum Mode { Prompt, File { title: String } }` |
| 53 | [kvpane.rs](../src/kvpane.rs#L20-L99) | `Flat` (`ORPHAN_KEY`, `meta`, `src`) & `Row` (`expanded`, `has_children`, `idx`, `fingerprint`) | `enum FlatKind { OrphanHeader, Blob { meta, src } }` + `enum FoldState { Leaf, Collapsed, Expanded }` |
| 54 | [configform.rs](../src/configform.rs#L798-L809) | `Row`: `header`, `label`, `value`, `selected`, `editing` | `enum Row { Header(String), Field { label, value, state: Normal \| Selected \| Editing } }` |
| 55 | [gemmaengine.rs](../src/gemmaengine.rs#L150-L197) | `ThinkTranslator`: `naming: bool`, `held: String` | `enum ChannelState { Normal, Naming(String) }` |
| 56 | [ds4engine.rs](../src/ds4engine.rs#L1237-L1251) | `Ds4Session`: `decide_letters_tried`, `decide_letters`, `decide_session` | `enum DecideState { Unprobed, Unsupported, Supported { letters, session } }` |
| 57 | [nativeengine.rs](../src/nativeengine.rs#L780-L998) | `NativeEngine::generate`: `logits: Vec<f32>`, `forced_tok: Option<u32>` | `enum NextInput { Sample(Vec<f32>), Forced(u32) }` |
| 58 | [engine.rs](../crates/inkling-fast-engine/src/engine.rs#L3112-L3136) | `forward_batch_ex`: `compute_last_logits`, `record_taps`, `is_verify` | `enum BatchMode { Prefill { compute_last_logits, record_taps }, Verify }` |
| 59 | [session.rs](../src/session.rs#L370-L421) | `Session`: `id: String`, `created_at: u64` (`0` sentinel), `dirty: bool` | `enum Persistence { Unsaved { minted_id }, Saved { id, created_at, dirty } }` |
| 60 | [bash.rs](../src/tools/bash.rs#L949-L981) | `backgrounds_itself`: `in_single`, `in_double`, `escaped` | `enum QuoteState { Unquoted, Single, Double, Escaped { in_double } }` |
| 61 | [frames.rs](../src/tools/frames.rs#L72-L94) | `run_edit_directive`: `(changed: bool, written: bool, error: Option<String>)` | `enum EditOutcome { Unchanged, Saved, WriteFailed(String) }` |
| 62 | [ds4_client.rs](../src/remote/ds4_client.rs#L96-L217) | `RemoteDs4Engine` (`warm`, `warm_dirty`) & `stream_turn` (`stats`, `stream_err`) | `enum WarmBuffer { Empty, Dirty { .. }, Synced { .. } }`; `enum TurnStreamOutcome` |
| 63 | [mod.rs](../src/tools/mod.rs#L155-L159) | `ToolContext`: `subagent_depth: usize`, `subagent_label: Option<String>` | `enum ExecutionScope { Main, Subagent { depth: NonZeroUsize, label: String } }` |
| 64 | [download.rs](../src/download.rs#L1365-L1413) | `Screen`: `rule_top`, `rule_bottom`, `game` (3 coupled `Option<Rect>`s) | `playfield: Option<PlayfieldArea { rule_top, game, rule_bottom }>` |
| 65 | [trace.rs](../src/trace.rs#L25-L29) | `Trace`: `out: Option<BufWriter<File>>`, `token_index: i32` | `enum TraceState { Disabled, Enabled { out, token_index } }` |

---

## Clean Modules (Explicit Enums Already Used)
`src/kvtier.rs`, `src/kvladder.rs`, `src/tasks.rs`, `src/goal.rs`, `src/upgrade.rs`, `src/compact.rs`, `src/suggest.rs`, `src/arcade/breakout.rs`, `src/slashmenu.rs`, `src/complete.rs`, `src/flintengine.rs`, `src/wasmhost.rs`, `src/remote/client.rs`, `src/uiremote.rs`, `src/serve.rs`, `src/spill.rs`, `src/yieldpolicy.rs`.
