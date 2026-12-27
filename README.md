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
local-screen-reader --keybinds        # print the effective action -> chord table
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


## Keyboard shortcuts (JAWS-style)

The GUI window (and, with the `global-keys` feature, the whole desktop) uses the
screen-reader **leader key** convention: press **Insert** or **Caps Lock** first,
then a command key within 2 seconds. Every binding below is the **default**; all
of them are configurable (see [Configurable keybinds](#configurable-keybinds)).

### Basic navigation

| Chord | Action |
|-------|--------|
| **Leader + ↓** | Say all — describe the primary screen |
| **Leader + →** | Read the next word (cached text review) |
| **Leader + ←** | Read the previous word |
| **Leader + ↑** | Read the current line |
| **Leader + PageUp** | Read the top of the page |
| **Leader + PageDown** | Read the bottom of the page |
| **Ctrl** (bare, no leader) | Stop speaking |
| **Leader + Escape** | Refresh the screen (drop the cache, fresh capture + describe) |
| **Leader + T** | Read the window title |
| **Leader + Tab** | Read the active item |
| **Leader + F** | List the form fields |
| **Leader + B** | Read the active window |
| **Leader + F7** | Elements list — links and buttons |
| **Leader + F6** | List the headings |
| **Leader + Q** | Toggle quick-key mode |
| **Leader + F4** | Quit the app |

### Layered commands (`Leader + Space`, then the key)

`Insert + Space` now **enters a layer** (JAWS semantics), it does not toggle
quick-key mode. A key that is not bound inside the layer does nothing and leaves
the layer.

| Chord | Action |
|-------|--------|
| **Leader+Space, E** | Toggle speech on/off |
| **Leader+Space, T** | Speech toggle |
| **Leader+Space, S** | Change the speech rate (cycle) |
| **Leader+Space, R** | Adjust the speech rate (cycle) |
| **Leader+Space, A** | Adjust the speech rate |
| **Leader+Space, 1…5** | Set the speech rate to option 1…5 |
| **Leader+Space, P** | Settings center (raise the app window) |
| **Leader+Space, O** | Options menu (raise the app window) |
| **Leader+Space, H** | Help with the layered commands |

### Help & learning

| Chord | Action |
|-------|--------|
| **Leader + J** | Open / raise the app window (JAWS window equivalent) |
| **Leader + H** | List the hotkeys (speaks the effective shortcut list) |
| **Leader + F1** | Help for the current window |
| **Leader + W** | Keystrokes for the current application |

### Table navigation (best effort)

| Chord | Action |
|-------|--------|
| **Leader + Ctrl + T** | Read the current table cell |
| **Ctrl + Alt + ↑ ↓ ← →** | Move through the table (maps to the tables list) |

### Document / file navigation over the cached text

| Chord | Action |
|-------|--------|
| **Ctrl + Home** | Top of the document |
| **Ctrl + End** | Bottom of the document |
| **Ctrl + →** / **Ctrl + ←** | Next / previous word |
| **Ctrl + ↑** / **Ctrl + ↓** | Previous / next paragraph |
| **Ctrl + Alt + N** / **P** | Next / previous sentence |
| **→** / **←** (bare) | Next / previous character |

### Quick keys (only while quick-key mode is on)

Toggle quick-key mode with **Leader + Q** (a `⌨ QUICK KEYS ON` indicator shows in
the header). Plain letters otherwise type normally — quick keys are only active
in this mode, and **Escape** leaves it.

| Key | Action |
|-----|--------|
| **H** | Headings |
| **Shift + H** | Previous heading |
| **1 … 6** | Heading level 1–6 |
| **K** | Links (the elements list) |
| **B** | Buttons |
| **E** | Edit fields |
| **Shift + E** | Previous form field |
| **F** | Form fields |
| **T** | Tables |
| **G** | Graphics |
| **L** | Lists |
| **↓ / Space** | Say all |
| **↑** | Read the current line |
| **F4 / F7** | Elements list |
| **Escape** | Leave quick-key mode |

### How the commands behave

* **Text review**: the `Leader + arrows` and `Ctrl` document commands walk a
  review cursor over the cached screen record (title + summary + element lists),
  which is set by the always-on observer. When no screen has been described yet
  the command falls back to a fresh Say-all job.
* **Speech**: a new command kills the current speech **before** it starts the
  new one, and a new job supersedes a running describe job, so two voices never
  overlap and the new result is never overwritten by a stale one. Bare **Ctrl**
  stops speech without reading anything.
* **Speech rate**: `speech_rate` in the config (wpm, default 175) drives macOS
  `say -r <wpm>`; the rate commands cycle 100 / 150 / 175 / 220 / 300 and speak
  the new value ("rate 200"). Linux engines keep their own fixed speed.
* Shortcuts are **ignored while a text field has focus** (Base URL / Model /
  Timeout / Image / chord editor), so typing is never hijacked. Chords carrying
  Cmd/Super are ignored too.

The panel is live: the collapsible **Keyboard shortcuts** panel in the GUI shows
the *effective* bindings (generated from the binding map, not a hard-coded
table), one editable chord text field per action, plus **Apply** and **Save
config.toml**.

## Configurable keybinds

Add a `[keybinds]` table to `config.toml`: **action name -> chord**.

```toml
[keybinds]
say_all = "Leader+Down"
speech_rate = "Leader+Space,R"
stop_speech = "Ctrl"
window_title = "Leader+F2"
```

Chord grammar (case-insensitive, whitespace around `+` and `,` is ignored):

* optional **leader** prefix `Leader` (matches Insert **or** Caps Lock),
* optional modifiers `Ctrl+`, `Shift+`, `Alt+` (any order, any combination),
* a key name: `Down`, `Up`, `Left`, `Right`, `PageUp`, `PageDown`, `Home`,
  `End`, `Tab`, `Space`, `Escape`, `Enter`, `Delete`, `F1`..`F12`, a single
  letter `A`–`Z`, a digit `0`–`9`,
* a **bare modifier** (`Ctrl`, `Shift`, `Alt`, `Leader`) for commands that *are*
  a modifier,
* a **layered** command: `Leader+Space,<key>`, e.g. `"Leader+Space,R"`.

The list of action names is printed by `local-screen-reader --keybinds` (and the
same names are the labels in the GUI's shortcuts panel). A chord that fails to
parse **never crashes**: the action keeps its default and the problem is
reported (`--keybinds` prints the invalid ones, the GUI shows them under the
chord grid). Unknown action names are reported the same way. Env override:
`LSR_KEYBINDS="say_all=Leader+Down,window_title=Leader+T"`; `LSR_SPEECH_RATE`
sets the rate.

## Audible cues (earcons)

Toggling a state plays a short synthesised tone — there is no asset file and
no speech pipeline involved, just a WAV built in memory and handed to the
system's audio player (`afplay` on macOS; `paplay`, `aplay`, or
`ffplay -nodisp -autoexit` on Linux, whichever exists). Each cue is a distinct
pitch/shape so the state can be told apart by ear alone:

| cue | shape | steps |
|-----|-------|-------|
| `speech_on` | rising two-tone | 660 → 880 Hz, 90 ms each |
| `speech_off` | falling two-tone | 880 → 660 Hz, 90 ms each |
| `quick_keys_on` | rising, lower base | 520 → 700 Hz, 90 ms each |
| `quick_keys_off` | falling, lower base | 700 → 520 Hz, 90 ms each |
| `auto_read_on` | rising triple-tick | 440 → 550 → 660 Hz, 55 ms each |
| `auto_read_off` | falling triple-tick | 660 → 550 → 440 Hz, 55 ms each |
| `auto_read_tick` | soft new-screen tick | 990 Hz, 35 ms |
| `layer_on` | soft blip | 880 Hz, 45 ms |

Rising always means ON, falling always means OFF. `local-screen-reader --cues`
prints the table. Playback is **not** gated by `speech_on` (the "speech off"
cue is heard after switching speech off) and a new cue kills the previous one;
a cue slot is separate from the speech slot so a speech pre-empt cannot cancel
a cue. `cues = false`, `--mock`, or no audio player: silent no-op.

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
speech_rate = 175     # words per minute (macOS `say -r`)
cues = true           # audible tones for state toggles (earcons)
cue_volume = 0.35     # 0.0..=1.0, scales the tone peak (already 0.25 of full scale)
cue_auto_read = true  # soft tick when the observer auto-reads a new screen

[keybinds]
# action name = chord — see "Configurable keybinds" above.
say_all = "Leader+Down"
speech_rate = "Leader+Space,R"
stop_speech = "Ctrl"
```

Environment overrides: `LSR_BASE_URL`, `LSR_MODEL`, `LSR_API_KEY`, `LSR_PROMPT`,
`LSR_SPEECH_RATE`, `LSR_KEYBINDS` (comma-separated `action=chord` pairs),
`LSR_CUES`, `LSR_CUE_VOLUME`, `LSR_CUE_AUTO_READ`.

The model endpoint must speak the OpenAI `/chat/completions` format with
`image_url` data-URL content parts. Point it at a local server — nothing here
hardcodes a cloud vendor.

## Modules

| file | purpose |
|------|---------|
| `src/config.rs` | TOML loader, env overrides, defaults |
| `src/cues.rs` | earcon synthesis + non-blocking cue player (`afplay` / `paplay` / `aplay` / `ffplay`) |
| `src/capture.rs` | screen capture → PNG bytes (`xcap`, or direct X11/xcb on Linux) |
| `src/vlm.rs` | blocking `reqwest` POST to `{base_url}/chat/completions` |
| `src/tts.rs` | cross-platform TTS (macOS `say`, Linux `espeak-ng`/`espeak`/`piper`/`spd-say`, Windows SAPI) |
| `src/models.rs` | curated lightweight multimodal model catalog + runtime setup |
| `src/daemon.rs` | global-hotkey listen loop (`global-hotkey`) |
| `src/gui.rs` | native desktop GUI (egui/eframe; feature `gui`): leader keys, live reading, permission banner |
| `src/lens.rs` | targeted prompts, binding-driven leader/layered/quick-key state machine, screen-change hash |
| `src/keybinds.rs` | chord parser, action table, default bindings, chord -> event string rendering |
| `src/review.rs` | text-review cursor over the cached screen record (word/line/paragraph/sentence/char) |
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
