# Platforms

plank started on macOS and now builds and runs on Linux and Windows too
([#89](https://github.com/aovestdipaperino/plank/issues/89)). This page says
what works where, what each OS needs to build, and what has not been run yet.

"Untested" below means the code is written and compiles but has not run on the
hardware it needs; it is not a promise that it works.

## Support matrix

| | macOS | Linux | Windows |
|---|---|---|---|
| TUI, plain REPL, headless (`--ui console`, `-p`) | yes | yes | yes |
| `--provider openai\|anthropic`, `--remote`, `/rc` | yes | yes | yes |
| DeepSeek V4.1 (pure-Rust ds4 engine) | Metal | CPU stepper (slow: about a second a token) | CPU stepper (builds; untested) |
| DeepSeek V4 Flash/Pro, Qwen, GLM | no | no | no |
| Gemma 4 | Metal or CPU | CPU; CUDA in a `--features cuda` build (untested) | CPU; CUDA as on Linux (untested) |
| Flint | Metal or CPU | CPU (no CUDA kernels yet) | CPU (no CUDA kernels yet) |
| GPU yield (`PLANK_GPU_YIELD`) | Metal (native engines) | Gemma on CUDA (untested) | Gemma on CUDA (untested) |
| `bash` tool | `/bin/sh` | `/bin/sh` | a POSIX shell: `PLANK_SHELL`, else `sh.exe`/`bash.exe` on `PATH`, else Git for Windows |
| `bash` write sandbox | Seatbelt | Landlock (kernel 5.13+) | Low integrity token, write roots labelled Low (`sh`/`bash`; see FINDINGS.md) |
| `write`/`edit` workspace containment | yes | yes | yes |
| `read` on a PDF (`docparse`) | yes | yes | yes |
| Web tools (`use_obscura`) | yes | builds; not yet exercised | builds; not yet exercised |
| Desktop notifications | `notify-rust`, terminal's icon | `notify-send`, terminal's `.desktop` entry | PowerShell toast, under Windows Terminal's app id when inside it |
| Clipboard text and images, open, sound | yes | `wl-*`/`xclip`/`xsel`, `xdg-open`, `paplay`/`aplay`/`ffplay` | PowerShell, `explorer` |
| `--debug` console mirror | yes | yes | yes (same protocol over `std`) |
| WASM plugins | yes | yes | yes; building the guests needs a POSIX shell (Git Bash) |
| Prebuilt releases | Homebrew bottle, `.tar.gz` | `.tar.gz` (x86_64, aarch64) | `.zip` (x86_64) |

The release archives for Linux and Windows are added by
[#95](https://github.com/aovestdipaperino/plank/pull/95) and carry every
engine; off macOS they run on the CPU.

The ds4 C engine, which ran DeepSeek V4 Flash/Pro and V4.1, Qwen and GLM on
Metal, the CPU, CUDA and ROCm, was removed after commit 323ea7d7 (FINDINGS.md,
"The C engine is gone"). With it went multi-GPU placement (`--gpu-vram`,
`--gpu-devices`), the DeepSeek vision encoder, DeepSeek MTP/DSpark speculation, SSD
streaming, directional steering, distributed runs, `--shared-engine` hosting,
the pre-built `ds4core` packages and every `PLANK_DS4_*` build variable. Their
flags are now refused as unknown options. DeepSeek V4.1 runs on the pure-Rust engine instead; the other
families have no engine.

## Building

Every OS needs the Rust toolchain pinned in `rust-toolchain.toml`, a C and C++
compiler, and `cmake` on `PATH` (the `docparse` feature compiles libtesseract).
Clone with `--recurse-submodules` (the obscura, edit and csvedit submodules).
No engine needs `make`, `nvcc` or `hipcc`.

- **macOS:** the Xcode command line tools. The ds4 engine's Metal kernels are
  vendored in `crates/ds4-engine/metal/` and embedded at build time.
- **Linux:** `build-essential` (or your distribution's equivalent) and
  `cmake`. Gemma on an NVIDIA GPU is a separate switch:
  `cargo build --features cuda`.
- **Windows:** the MSVC Rust toolchain and the Visual Studio Build Tools with
  the C++ workload, whose bundled `cmake` works. Git for Windows supplies the
  POSIX shell the `bash` tool runs.

### `cargo install`

plank is not on crates.io, but `cargo install` builds it from the repository:

```sh
cargo install --locked --git https://github.com/aovestdipaperino/plank plank
# Gemma on an NVIDIA GPU (Linux, Windows):
cargo install --locked --git https://github.com/aovestdipaperino/plank plank --features cuda
```

## Memory

DeepSeek V4.1 on the pure-Rust engine has no RAM floor: it maps the GGUF and
streams the routed experts through a cache of a third of RAM, clamped to
256..4096 experts (`PLANK_DS4_RUST_EXPERT_SLOTS` overrides it). A run on a
128 GiB Mac peaked at about 59 GB. The native engines (Gemma, Flint, Inkling)
keep their own rules, which the engine menu applies.

## Not done yet

- **Flint on CUDA.** Its NVFP4 matmul and MoE kernels exist for Metal and the
  CPU only; `--cuda` refuses Flint until they are ported.
- **Confining the PowerShell dialect on Windows.** The `bash` write sandbox
  runs `sh`/`bash` at Low integrity, but Windows PowerShell 5.1 crashes at that
  level (a .NET fail-fast), so `tools.shell: powershell` cannot be confined the
  same way. FINDINGS.md has the details.
- **Terminal testing.** Windows Terminal, conhost, and the common Linux
  terminals (GNOME Terminal, Konsole, kitty, Alacritty, WezTerm, tmux) still
  need checking for key events, focus events, the OSC title, true colour and
  block-glyph width.
- **Package managers.** Homebrew on Linux, Scoop and winget manifests.
