# local-screen-reader

A local, **bring-your-own-model** screen reader for blind and low-vision users.
Native Rust, single binary, **no Electron / Tauri / webview** — built for the
smallest possible RAM footprint and low-end hardware.

It captures the screen, asks a local OpenAI-compatible vision model (llama.cpp,
Ollama, LM Studio, MLX) to describe it, and speaks the description through a
local TTS engine.

## Usage

```sh
local-screen-reader --once            # capture primary screen -> describe -> speak
local-screen-reader --once --image x.png   # describe an image file (headless)
local-screen-reader --once --mock     # stub description (tests the TTS path)
local-screen-reader --models          # print the curated BYO-model catalog
local-screen-reader --list-config     # print effective config
local-screen-reader --daemon          # global hotkey (default Ctrl/Cmd+Alt+D) mode
local-screen-reader --config path.toml
local-screen-reader --verbose
```

## Desktop GUI

The default build ships a native desktop window (egui via eframe — pure Rust,
GL/software drawn, **no webview / Electron / Tauri**):

```sh
local-screen-reader            # no arguments: opens the GUI
local-screen-reader --gui      # same thing, explicit
```

The window is titled **Local Screen Reader** and lets you drive the whole
pipeline by hand:

- **Base URL**, **Model** and **Timeout (s)** — editable, prefilled from the
  loaded config (file + env overrides). Your edits apply to the next action.
- **Read Screen** — capture the primary screen → `vlm::describe_png` → `tts::speak`.
- **Describe Image** — path field + button: load the image file → describe → speak.
- **Mock** — speak a stub description (exercises the TTS path only).
- **Stop Speaking** — best-effort kill of the running speech process.
- A **status line** ("ready", "describing…", "spoke via say", or the error)
  and a large scrollable, selectable text area with the last description.

All capture/model/speech work runs on a background thread and reports back
over a channel, so the window never freezes; the buttons are disabled while a
job is running. Any CLI action flag (`--once`, `--image`, `--mock`, `--models`,
`--list-config`, `--daemon`) still runs the headless CLI path — no window is
opened. The GUI is optional: build with `--no-default-features` (plus the
features you want, e.g. `--features capture-x11,hotkey`) to drop it.

## Configuration

`~/.config/local-screen-reader/config.toml` (or `--config <path>`):

```toml
base_url = "http://127.0.0.1:8080/v1"
model = "gemma-3n"
api_key = ""          # optional: local servers need none
prompt = "Describe the screen for a blind user. Read visible text and explain the layout."
max_tokens = 512
timeout_secs = 60
hotkey = "CommandOrControl+Alt+D"
```

Environment overrides: `LSR_BASE_URL`, `LSR_MODEL`, `LSR_API_KEY`, `LSR_PROMPT`.

The model endpoint must speak the OpenAI `/chat/completions` format with
`image_url` data-URL content parts. Point it at a local server — nothing here
hardcodes a cloud vendor.

## Modules

| file | purpose |
|------|---------|
| `src/config.rs` | TOML loader, env overrides, defaults |
| `src/capture.rs` | screen capture → PNG bytes (`xcap`, or direct X11/xcb on Linux) |
| `src/vlm.rs` | blocking `reqwest` POST to `{base_url}/chat/completions` |
| `src/tts.rs` | cross-platform TTS (macOS `say`, Linux `espeak-ng`/`espeak`/`piper`/`spd-say`, Windows SAPI) |
| `src/models.rs` | curated lightweight multimodal model catalog + runtime setup |
| `src/daemon.rs` | global-hotkey listen loop (`global-hotkey`) |
| `src/gui.rs` | native desktop GUI (egui/eframe; feature `gui`) |
| `src/main.rs` | CLI + pipeline orchestration |

## TTS engines (auto-detected, first available)

- macOS: `say`
- Linux: `espeak-ng`, `espeak`, `piper`, `spd-say` (speech-dispatcher)
- Windows: PowerShell SAPI (`System.Speech`)

If no engine is found the description is still printed and a warning is
emitted — never a silent failure.

## Build notes

- Release profile: `opt-level = "z"`, `lto = true`, `codegen-units = 1`,
  `strip = true`, `panic = "abort"`.
- `xcap` (feature `capture`) is used on macOS/Windows. On Linux `xcap` requires
  `libpipewire-0.3-dev`, so the default Linux build uses a small direct X11
  backend via `xcb` (feature `capture-x11`). Enable `--features capture` on
  Linux only if the pipewire dev packages are installed.
- `global-hotkey` is feature-gated as `hotkey` (in the default set).
- `eframe`/`egui` are feature-gated as `gui` (in the default set). Linux builds
  link against X11/Wayland dev headers; macOS/Windows need no extra system libs.

## Testing without a display

```sh
cargo build --release
./target/release/local-screen-reader --once --mock --verbose
./target/release/local-screen-reader --once --image /tmp/test.png --verbose
```

## Testing under a hard memory cap (macOS)

macOS has no shell-settable kernel memory cap (`ulimit -v`/`-d` are rejected,
and launchd `ResidentSetSize` is advisory), so `scripts/memcap.py` supervises
the child's RSS and SIGKILLs the moment it exceeds the cap:

```sh
# cap at 128 MB; exits 137 if the cap fired
python3 scripts/memcap.py 128 ./target/release/local-screen-reader \
    --once --image /path/to/screenshot.png
```

It prints `PEAK_RSS_MB=... CAP_MB=... RESULT=ok|KILLED EXIT=...`. Verified on
macOS: a 300 MB allocation probe under a 128 MB cap is killed (result
`KILLED`), while the app completes a full describe-and-speak run at a peak RSS
of ~11 MB (result `ok`).
