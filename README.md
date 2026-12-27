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
local-screen-reader --live [SECS]     # realtime reading: re-read only when the screen changes
local-screen-reader --config path.toml
local-screen-reader --verbose
```

### Build

```sh
# Linux (default features: xcb X11 capture + hotkey + GUI)
cargo build --release

# macOS / Windows (xcap capture backend)
cargo build --release --features capture
```

`capture` (the `xcap` backend) is not in the default feature set because on
Linux it needs the pipewire dev packages; macOS and Windows need it to have any
capture backend at all, hence `--features capture` there.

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


## Keyboard shortcuts (JAWS/NVDA-style)

The GUI window implements the screen-reader **leader key** convention: press
**Insert** or **Caps Lock** first, then a command key within 2 seconds. (If your
keyboard has no Insert key, map Caps Lock to Insert with your desktop's keyboard
settings, or press Caps Lock itself — egui reports it as a leader too.)

| Leader + key | Action |
|--------------|--------|
| **Insert / Caps Lock**, then **↓** | Say all — capture the primary screen, describe it, speak it |
| **Insert / Caps Lock**, then **T** | Window title — just the title / title bar text |
| **Insert / Caps Lock**, then **F7** | Elements list — links and buttons on screen |
| **Insert / Caps Lock**, then **B** | Read window — describe the active window |
| **Insert / Caps Lock**, then **S** | Toggle speech on/off |
| **Insert / Caps Lock**, then **F4** | Quit the app |
| **Insert / Caps Lock**, then **Space** | Toggle quick-key mode |

While **quick-key mode** is on (a small `⌨ QUICK KEYS ON` indicator shows in the
GUI header), single letters act on the current screen:

| Quick key | Action |
|-----------|--------|
| **H** | Headings |
| **K** | Links |
| **B** | Buttons |
| **F** | Form fields |
| **T** | Tables |
| **Escape** | Leave quick-key mode |

Each command re-captures the primary screen and asks the model a targeted
prompt (the instruction is appended to your configured `prompt`), shows the
result in the description pane and in the status line's *last action* entry, and
speaks it when speech is on. Shortcuts are **ignored while a text field has
focus** (Base URL / Model / Timeout / Image), so typing is never hijacked. The
same table is available in the GUI under the collapsible **Keyboard shortcuts**
panel.

The leader/quick-key state machine lives in `src/lens.rs` and is unit-tested
(`cargo test`).

## Realtime reading

Toggle **Live reading** in the GUI (plus the interval field, seconds, default
3), or run it headlessly:

```sh
local-screen-reader --live        # 3 s interval
local-screen-reader --live 5      # 5 s interval
```

Every interval the worker thread captures the primary screen and computes a
**cheap 64-bit difference hash** of it (`lens::screen_hash`): the PNG is decoded
to an 8×8 grayscale thumbnail, and each pixel becomes one bit of "brighter than
the average brightness". The model is called — and the description updated and
spoken — **only when the hash differs from the previous capture by at least 4
of 64 bits** (`lens::screen_changed`, tolerance `CHANGE_TOLERANCE`). An unchanged
screen, or a 1–2 bit flicker (cursor blink, antialiasing), never reaches the
model, so a static screen costs one cheap screenshot per interval and zero
model calls.

The loop runs off the UI thread (same `std::sync::mpsc` worker pattern as the
buttons) and stops cleanly: toggling **Live reading** off sets an `AtomicBool`
stop flag that the loop checks every 20 ms and between captures, so the UI
never blocks. In the headless `--live` mode, Ctrl+C stops it.

## macOS Screen Recording permission

macOS requires every process to be granted **Screen Recording** before it may
read the screen; without it a capture comes back blank or fails.

Before each capture, `src/screenshare.rs` asks `core-graphics`'s
`ScreenCaptureAccess::preflight()` (macOS only — on Linux/Windows this module
compiles to no-ops and `core-graphics` is not even built, it is under
`[target.'cfg(target_os = "macos")'.dependencies]`). If the permission is
missing it calls `.request()` to raise the system prompt, and:

- the GUI shows a banner — **"Screen Recording permission needed — System
  Settings → Privacy & Security → Screen Recording"** — with an **Open System
  Settings…** button that runs
  `open x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture`
  and a **Re-check permission** button;
- any capture that fails because of the permission is reported with that
  guidance instead of a generic "capture failed" error (the CLI `--once` path
  includes it too, and `--list-config` prints the current permission state).

After granting the permission, restart `local-screen-reader` (macOS only
re-evaluates the grant when the process restarts).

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
| `src/gui.rs` | native desktop GUI (egui/eframe; feature `gui`): leader keys, live reading, permission banner |
| `src/lens.rs` | targeted prompts, leader-key/quick-key state machine, screen-change hash |
| `src/screenshare.rs` | macOS Screen Recording permission check (no-ops elsewhere) |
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
- `core-graphics = "0.25"` is a **macOS-only** dependency
  (`[target.'cfg(target_os = "macos")'.dependencies]`) used for
  `ScreenCaptureAccess::preflight()/request()`; the Linux build does not
  compile it.
- `eframe`/`egui` are feature-gated as `gui` (in the default set). Linux builds
  link against X11/Wayland dev headers; macOS/Windows need no extra system libs.

## Testing without a display

```sh
cargo build --release                        # Linux
cargo build --release --features capture     # macOS / Windows
./target/release/local-screen-reader --once --mock --verbose
./target/release/local-screen-reader --once --image /tmp/test.png --verbose
./target/release/local-screen-reader --live 5 --verbose   # headless live reading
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
