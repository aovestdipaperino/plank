# File Snapshot / Restore (Checkpointing)

Design notes for the mechanism behind **ESC ESC** (and `/rewind`): the per-message file
checkpoint system that lets you roll the working tree back to the state it was in just before
an earlier user message.

Core module: `src/utils/fileHistory.ts` (~1,115 lines). UI: `src/components/MessageSelector.tsx`.
Orchestration: `src/screens/REPL.tsx`.

**It is not git.** There is no index, no diff storage, no repo requirement. It is a map of
full-file copies keyed by message id, plus a restore that copies them back.

## High-Level Flow

```mermaid
graph TD
    A[Edit/Write/NotebookEdit/Bash tool] -->|before writing| B[fileHistoryTrackEdit]
    C[User submits a prompt] --> D[fileHistoryMakeSnapshot]
    B --> E[~/.claude/file-history/sessionId/hash@vN]
    D --> E
    B --> F[AppState.fileHistory]
    D --> F
    F --> G[recordFileHistorySnapshot -> session log]
    H[ESC ESC / rewind] --> I[MessageSelector]
    I -->|Restore code| J[fileHistoryRewind]
    J --> K[applySnapshot]
    K --> E
    K --> L[working tree]
    I -->|Restore conversation| M[rewindConversationTo]
    G --> N[copyFileHistoryForResume on --resume]
```

## The Trigger

`src/components/PromptInput/PromptInput.tsx:1254`

```ts
const doublePressEscFromEmpty = useDoublePress(() => {}, () => onShowMessageSelector())
```

Invoked from the escape handler at `PromptInput.tsx:1955`, and only reachable when the input is
empty / the cursor is at position 0 — otherwise escape exits special modes or interrupts the
running query.

`src/hooks/useDoublePress.ts` is a generic double-tap detector: first press marks pending, a
second press within `DOUBLE_PRESS_TIMEOUT_MS` (800 ms) fires the callback, a timer clears the
pending state otherwise.

From there:

| Step | Location |
|------|----------|
| `onShowMessageSelector` | `REPL.tsx:3652` `handleShowMessageSelector` |
| Renders the dialog | `REPL.tsx:4911` (`focusedInputDialog === 'message-selector'`) |
| Slash-command entry point | `commands/rewind/rewind.ts:8` via `ToolUseContext.openMessageSelector` |

## Data Model

`src/utils/fileHistory.ts:31-54`

```ts
type BackupFileName = string | null   // null == file did not exist in this version

type FileHistoryBackup = {
  backupFileName: BackupFileName
  version: number
  backupTime: Date
}

type FileHistorySnapshot = {
  messageId: UUID                     // the user message this snapshot belongs to
  trackedFileBackups: Record<string, FileHistoryBackup>
  timestamp: Date
}

type FileHistoryState = {
  snapshots: FileHistorySnapshot[]
  trackedFiles: Set<string>
  snapshotSequence: number            // monotonic, survives eviction (activity signal for useGitDiffStats)
}
```

Design points:

- **A snapshot is metadata, not content.** It records *which version* of each tracked file was
  live at that message. The bytes live once per version on disk.
- **`backupFileName === null` is a first-class value**: "this file did not exist at that
  version". That is how rewind knows to *delete* a file Claude created, rather than leave it
  behind.
- **Paths are shortened** relative to the project root where possible
  (`maybeShortenFilePath` / `maybeExpandFilePath`, lines 867-883) so tracked keys stay compact
  and portable across resume.
- **Cap:** `MAX_SNAPSHOTS = 100`, oldest evicted (line 309). `snapshotSequence` keeps counting
  past the cap so consumers can still detect activity.
- State lives in `AppState.fileHistory` and is updated through an injected
  `updateFileHistoryState(updater)` callback, so the same module serves the REPL, headless
  print mode, and the SDK — each supplies its own store.

## On-Disk Layout

`getBackupFileName` / `resolveBackupPath` (lines 725-741):

```
~/.claude/file-history/<sessionId>/<sha256(absolutePath)[0:16]>@v<N>
```

- The key is a hash of the absolute path, so the original filename never leaks into the store
  and long/odd paths cannot break the layout.
- `createBackup` (748-798) uses `fs.copyFile` rather than read+write — a `readFileSync` +
  `writeFileSync` pipeline loaded whole files into the JS heap and OOMed on large tracked files.
  `chmod` copies the source mode so an executable bit survives a round trip.
- **Lazy mkdir:** `copyFile` is attempted first; the directory is created only on `ENOENT`.
  99% of calls hit the fast path.
- A missing source is recorded as a `null` backup rather than an error.

## Two Write Paths

### 1. `fileHistoryTrackEdit` — pre-edit capture (lines 86-193)

Called **before** a tool mutates a file, so the pre-edit bytes are saved:

| Caller | Line |
|--------|------|
| `FileEditTool` | `tools/FileEditTool/FileEditTool.ts:435` |
| `FileWriteTool` | `tools/FileWriteTool/FileWriteTool.ts:259` |
| `NotebookEditTool` | `tools/NotebookEditTool/NotebookEditTool.ts:312` |
| `BashTool` | `tools/BashTool/BashTool.tsx:393` |

It attaches a `@v1` backup to the **most recent** snapshot. Three explicit phases:

1. **Check** — capture state with a no-op updater; bail if the file already has a backup in the
   latest snapshot.
2. **IO** — `await createBackup(filePath, 1)` outside the updater.
3. **Commit** — re-check inside the updater (a concurrent `trackEdit` may have raced), then
   append the entry and persist the updated snapshot.

The early bail in phase 1 is load-bearing: speculative writes would overwrite the
deterministic `<hash>@v1` on every repeat call, so a second `trackEdit` after the edit would
corrupt `v1` with post-edit content and silently poison the restore.

The commit uses a shallow spread (line 152) — backup values are never mutated after insertion,
so a deep clone would copy every existing `Date`/string just to add one entry.

### 2. `fileHistoryMakeSnapshot` — per-message snapshot (lines 198-342)

Called once per user message:

| Caller | Line |
|--------|------|
| `handlePromptSubmit` | `utils/handlePromptSubmit.ts:528` |
| `QueryEngine` | `QueryEngine.ts:645` (only when `persistSession`) |
| REPL initial prompt | `screens/REPL.tsx:3094` |

Only messages passing `selectableUserMessagesFilter` get a snapshot. For each tracked file:

1. `stat` it. `ENOENT` → record a `null` backup (file was deleted).
2. Unchanged vs. the latest backup → **reuse the existing entry**, no new copy.
3. Changed → `createBackup(path, latestVersion + 1)`.

Phase 3 (line 284) re-reads `state.trackedFiles` *fresh* and inherits any backup that
`fileHistoryTrackEdit` inserted during phase 2's async window, so the new snapshot never drops
a file that was tracked mid-flight.

### Change detection

`checkOriginFileChanged` / `compareStatsAndContent` (lines 600-672), used by both snapshot and
restore:

```
one exists, one missing      -> changed
both missing                 -> unchanged
mode or size differs         -> changed
original.mtime < backup.mtime -> unchanged   (fast path, trusts mtime)
otherwise                    -> read both and compare contents
```

This is why versions are only minted when content actually differs — a snapshot over 40
untouched tracked files costs 40 stats and zero copies.

## Restore

`MessageSelector` (lines 46-200) lists selectable user messages plus a virtual "current prompt"
entry (`createUserMessage({ content: '' })` appended at the end), preselects the newest, and
shows `fileHistoryGetDiffStats` for the selection. Options:

```ts
type RestoreOption = 'both' | 'conversation' | 'code' | 'summarize' | 'summarize_up_to' | 'nevermind'
```

`both` / `code` are only offered when `fileHistoryCanRestore` finds a snapshot for the message.

### Code path

`fileHistoryRewind` (347-397) → `applySnapshot` (537-591). For every file in
`state.trackedFiles`:

1. Resolve the target backup. If the file was not tracked in that snapshot, fall back to its
   **earliest** version (`getBackupFileNameFirstVersion`, 847-862) — the best available answer
   for "as close to before it existed as we have".
2. Unresolvable → log, leave the file alone.
3. `null` → `unlink` the file (already-absent is fine).
4. Otherwise restore only if `checkOriginFileChanged` says it differs → `restoreBackup`
   (804-837): `copyFile` back + `chmod` to the backup's mode, lazy mkdir on `ENOENT`.

Per-file failures are caught and logged individually — one unreadable file does not abort the
rewind. Rewind is a **pure filesystem side effect**: it does not mutate `FileHistoryState`, so
the snapshot list stays intact and you can rewind again or forward-rewind to a later message.

### Conversation path

Independent of the file system (`REPL.tsx`, `rewindConversationTo` ~line 3660):

- `setMessages(prev.slice(0, messageIndex))`
- new `conversationId` (`randomUUID()`) so the API prompt cache is not reused against truncated
  history
- `resetMicrocompactState()` and, under `feature('CONTEXT_COLLAPSE')`, `resetContextCollapse()`
  — both hold references to `tool_use_id`s from the discarded messages
- restore `permissionMode` from the rewound-to message, clear the stale prompt suggestion

`restoreMessageSync` layers the input on top: `textForResubmit` refills the prompt box and
`imagePasteIds` restore pasted images. The `MessageSelector` route wraps it in `setImmediate`
(`handleRestoreMessage`) so the "Interrupted" message renders to static output before the
rewind, avoiding a flicker.

## Persistence and Resume

- Snapshots are appended to the session log by `recordFileHistorySnapshot`
  (`utils/sessionStorage.ts:1476`) → `Project.insertFileHistorySnapshot(messageId, snapshot,
  isSnapshotUpdate)`. Written fire-and-forget; failures are logged, never fatal.
- On `--resume`, `copyFileHistoryForResume` (922-1046) migrates the old session's backups into
  the current session's directory. Resume allocates a **new session id**, and backups are keyed
  by session, so without this the restored conversation would point at a directory that is
  never read. Migration uses `fs.link` (hard link — no second copy of the bytes), falling back
  to a copy, and treats `EEXIST` as already-migrated.
- `fileHistoryRestoreStateFromLog` (888-917) rebuilds `FileHistoryState` from the log; called
  from `utils/sessionRestore.ts:105` and `hooks/useFileHistorySnapshotInit.ts`.

## Headless / SDK

Same engine, different front door. The `rewind_files` control request lands in
`handleRewindFiles` (`cli/print.ts:4520`):

- `dryRun: true` → `fileHistoryGetDiffStats`, returning `filesChanged`, `insertions`,
  `deletions` without touching disk.
- `dryRun: false` → `fileHistoryRewind`.
- Schemas: `entrypoints/sdk/controlSchemas.ts:308-328`,
  `entrypoints/sdk/coreSchemas.ts:1217-1227` (`RewindFilesResultSchema`).

## Feature Flags and Kill Switches

`fileHistoryEnabled()` (lines 63-71):

| Condition | Effect |
|-----------|--------|
| `fileCheckpointingEnabled === false` in global config | disabled |
| `CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING` truthy | disabled (both modes) |
| Non-interactive without `CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING` | disabled |
| default | enabled |

Interactive sessions are on by default; SDK/headless is opt-in. Every public entry point
re-checks the flag and returns early, so disabling it degrades to a no-op rather than an error.

## Telemetry

`logEvent` names, useful when reading analytics or debugging:
`tengu_file_history_track_edit_{success,failed}`,
`tengu_file_history_snapshot_{success,failed}`,
`tengu_file_history_backup_file_{created,failed}`,
`tengu_file_history_backup_deleted_file`,
`tengu_file_history_rewind_{success,failed}`,
`tengu_file_history_rewind_restore_file_failed` (tagged `dryRun`),
`tengu_message_selector_opened`, `tengu_conversation_rewind`.

Debug dump of the whole state: `maybeDumpStateForDebug` behind `ENABLE_DUMP_STATE`
(lines 1109-1115).

## Known Limits

- **No conflict prompt.** Rewind overwrites files you edited by hand after the checkpoint. That
  is the design, not a bug — `checkOriginFileChanged` only skips files that are *identical*.
- **Only tool-mediated edits are tracked.** A file rewritten by a shell command the tool did not
  classify as an edit has no backup, so it is invisible to rewind.
- **100-snapshot cap**, oldest evicted; a rewind target older than the window is simply not
  found (`fileHistoryCanRestore` returns false and the UI hides the code options).
- **Backups are never pruned within a session.** Disk usage grows with versions × tracked files;
  nothing reclaims it until the `file-history/<sessionId>/` directory is cleaned externally.
- **Full-file copies, not diffs.** Cheap for text, expensive for large binaries — the reason
  `createBackup` streams via `copyFile` and preserves the mode.
- **IDE sync is best-effort.** `notifyVscodeSnapshotFilesUpdated` (1054-1098) is fire-and-forget
  and errors are only logged.
