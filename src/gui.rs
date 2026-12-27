//! Native desktop GUI (egui via eframe). Pure Rust, GPU/software drawn —
//! no webview, no Electron/Tauri.
//!
//! The UI thread never blocks: every capture -> describe -> speak job runs on
//! a background thread and reports back over an `std::sync::mpsc` channel that
//! the update loop polls. Results arriving from the worker trigger
//! `ctx.request_repaint()` so the window refreshes without polling.
//!
//! Features on top of the basic pipeline:
//!   * JAWS/NVDA-style **leader key** (Insert or Caps Lock) + command key,
//!     plus a **quick-key mode** where single letters act on the screen
//!     (`crate::lens::LeaderKey` holds the state machine).
//!   * **Live reading**: a background loop that re-captures the screen every
//!     N seconds and only calls the model when the screen actually changed
//!     (cheap 64-bit difference hash).
//!   * **macOS Screen Recording permission** banner with a button that opens
//!     the right System Settings pane.
//!   * **Global keybinds** (feature `global-keys`): the same leader/quick-key
//!     state machine also runs off a system-wide `rdev` keyboard listener, so
//!     the shortcuts work while another app is frontmost. On macOS that needs
//!     the **Accessibility** permission — its own banner.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::accessibility;
use crate::capture;
use crate::config::Config;
use crate::globalkeys;
use crate::lens::{self, KeyAction, KeyEvent, LeaderKey, Lens};
use crate::screenshare;
use crate::tts;
use crate::vlm;

/// Everything the egui widgets need, pulled in from the optional `egui` crate.
use egui::{
    CentralPanel, CollapsingHeader, Context, FontId, Grid, Id, Key, Panel, RichText, ScrollArea,
    TextEdit, ViewportBuilder,
};

/// Stub description used by the Mock button (mirrors `--mock`).
const MOCK_DESCRIPTION: &str = "This is a mock description. \
A page is open on the screen with a heading, a short paragraph, and a blue \
button labeled Continue. (mock mode: no screen capture or model call was made.)";

/// Default live-reading interval, in seconds.
const DEFAULT_LIVE_SECS: u64 = 3;

/// Minimum number of differing bits (of 64) in the screen hash that counts as
/// "the screen changed". Ignores cursor flicker / antialiasing noise so the
/// model is not spammed on a static screen.
const CHANGE_TOLERANCE: u32 = 4;

/// How often the background loops tick (stop-flag polling granularity).
const TICK: Duration = Duration::from_millis(20);

/// What the worker thread should do.
enum Job {
    /// Ask the model to look at the screen through a specific lens.
    Lens(Lens),
    /// Load an image file, describe it with the model, speak it.
    DescribeImage(PathBuf),
    /// Speak a stub description (exercises the TTS path only).
    Mock,
}

impl Job {
    fn status_text(&self) -> String {
        match self {
            Job::Lens(l) => format!("{}: capturing screen…", l.name()),
            Job::DescribeImage(_) => "loading image…".to_string(),
            Job::Mock => "speaking mock description…".to_string(),
        }
    }

    fn label(&self) -> String {
        match self {
            Job::Lens(l) => l.name().to_string(),
            Job::DescribeImage(_) => "Describe image".to_string(),
            Job::Mock => "Mock".to_string(),
        }
    }
}

/// Message sent from the worker threads back to the UI.
enum WorkerMsg {
    Status(String),
    /// A description arrived (shown immediately, speaking still in progress).
    Description(String),
    /// The job finished: final status line + optional warning.
    Done { status: String, warning: Option<String> },
    /// The screen could not be read because macOS Screen Recording is missing.
    PermissionNeeded(String),
    /// A key press from the system-wide listener (feature `global-keys`).
    GlobalKey(KeyEvent),
    /// The global listener stopped/failed (no X display, macOS Accessibility
    /// missing, ...). The app keeps running on in-window keys.
    #[cfg_attr(not(feature = "global-keys"), allow(dead_code))]
    GlobalListener(globalkeys::ListenFailure),
}

/// A toggleable background loop (live reading) with a stop flag.
struct Live {
    stop: Arc<AtomicBool>,
    running: bool,
    secs_text: String,
}

/// State of the desktop app.
struct App {
    cfg: Config,
    verbose: bool,
    /// Editable copies of the fields shown in the UI.
    base_url: String,
    model: String,
    timeout_text: String,
    image_path: String,

    status: String,
    description: String,
    busy: bool,

    /// Leader-key / quick-key state machine.
    keys: LeaderKey,
    /// Speech output on/off (Leader+S, like NVDA's Insert+S).
    speech_on: bool,
    /// Live-reading loop.
    live: Live,
    /// Set when macOS Screen Recording is missing; drives the banner.
    permission_needed: bool,
    permission_msg: String,
    /// Set when macOS Accessibility is missing (global keybinds); second banner.
    accessibility_needed: bool,
    /// Label of the last keyboard action that ran (shown in the status area).
    last_action: String,
    request_quit: bool,

    /// System-wide key listener (feature `global-keys`). `None` when the
    /// feature is compiled out or the listener failed to start.
    global_keys: Option<globalkeys::Listener>,

    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
    /// Handle to the currently speaking child process, so "Stop Speaking" can
    /// kill it (best effort).
    speak_child: Arc<Mutex<Option<std::process::Child>>>,
}

impl App {
    fn new(cfg: Config, verbose: bool) -> Self {
        let (tx, rx) = channel();
        let needs_permission = screenshare::needs_permission();
        #[cfg(feature = "global-keys")]
        let needs_accessibility = accessibility::needs_permission();
        #[cfg(not(feature = "global-keys"))]
        let needs_accessibility = false;
        let status = if needs_permission {
            screenshare::PERMISSION_MESSAGE.to_string()
        } else if needs_accessibility {
            accessibility::PERMISSION_MESSAGE.to_string()
        } else {
            "ready".to_string()
        };
        App {
            base_url: cfg.base_url.clone(),
            model: cfg.model.clone(),
            timeout_text: cfg.timeout_secs.to_string(),
            image_path: String::new(),
            cfg,
            verbose,
            status,
            description: String::new(),
            busy: false,
            keys: LeaderKey::new(),
            speech_on: true,
            live: Live {
                stop: Arc::new(AtomicBool::new(false)),
                running: false,
                secs_text: DEFAULT_LIVE_SECS.to_string(),
            },
            permission_needed: needs_permission,
            permission_msg: screenshare::PERMISSION_MESSAGE.to_string(),
            accessibility_needed: needs_accessibility,
            last_action: String::new(),
            request_quit: false,
            global_keys: None,
            tx,
            rx,
            speak_child: Arc::new(Mutex::new(None)),
        }
    }

    /// Start the system-wide keyboard listener (feature `global-keys`).
    ///
    /// Every key press it sees is sent to the UI thread as
    /// `WorkerMsg::GlobalKey` and fed through the same `LeaderKey` state
    /// machine as the in-window egui keys. Failures (no X display, macOS
    /// Accessibility missing) are logged and reported once — the app keeps
    /// working with in-window keys only.
    #[cfg_attr(not(feature = "global-keys"), allow(unused_variables))]
    fn start_global_keys(&mut self) {
        let tx = self.tx.clone();
        let verbose = self.verbose;
        let err_tx = self.tx.clone();
        let listener = globalkeys::spawn(
            move |key| {
                let _ = tx.send(WorkerMsg::GlobalKey(key));
            },
            move |failure| {
                eprintln!("warning: {}", failure.describe());
                if verbose {
                    eprintln!("[verbose] global keys: {failure:?}");
                }
                // Let the UI thread decide how to surface it (Accessibility
                // banner vs. a status line).
                #[cfg(feature = "global-keys")]
                let _ = err_tx.send(WorkerMsg::GlobalListener(failure));
                #[cfg(not(feature = "global-keys"))]
                let _ = &err_tx;
            },
        );
        match listener {
            Some(l) => {
                if verbose {
                    eprintln!("[verbose] global keys: listener thread started");
                }
                self.global_keys = Some(l);
            }
            None => {
                // Only reachable when the feature is on and the thread could
                // not spawn; the error was already reported through on_error.
                if self.verbose {
                    eprintln!("[verbose] global keys: listener unavailable");
                }
            }
        }
    }

    /// Stop the global listener (called when the app quits).
    fn stop_global_keys(&mut self) {
        if let Some(listener) = self.global_keys.take() {
            listener.stop();
        }
    }

    /// Effective config for a job: the loaded config, with the three fields
    /// the user can edit in the GUI applied on top.
    fn effective_config(&self) -> Config {
        let mut cfg = self.cfg.clone();
        let url = self.base_url.trim().trim_end_matches('/').to_string();
        if !url.is_empty() {
            cfg.base_url = url;
        }
        let model = self.model.trim().to_string();
        if !model.is_empty() {
            cfg.model = model;
        }
        if let Ok(secs) = self.timeout_text.trim().parse::<u64>() {
            if secs > 0 {
                cfg.timeout_secs = secs;
            }
        }
        cfg
    }

    fn live_interval(&self) -> Duration {
        let secs = self
            .live
            .secs_text
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|s| *s > 0)
            .unwrap_or(DEFAULT_LIVE_SECS);
        Duration::from_secs(secs)
    }

    fn start(&mut self, job: Job, ctx: &Context) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.status = job.status_text();

        let cfg = self.effective_config();
        let verbose = self.verbose;
        let speak = self.speech_on;
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let status_send = |s: String| {
                let _ = tx.send(WorkerMsg::Status(s));
            };
            let result = run_job(&job, &cfg, verbose, speak, &tx, &child_slot, &status_send);
            let done = match result {
                Ok((status, warning)) => WorkerMsg::Done { status, warning },
                Err(e) => {
                    // A capture failure caused by a missing macOS permission
                    // becomes its own message, so the banner can show.
                    if let Some(hint) = screenshare::permission_hint(&e) {
                        let _ = tx.send(WorkerMsg::PermissionNeeded(hint.to_string()));
                    }
                    WorkerMsg::Done {
                        status: format!("error: {e:#}"),
                        warning: None,
                    }
                }
            };
            let _ = tx.send(done);
            ctx.request_repaint();
        });
    }

    /// Start or stop the live-reading loop.
    fn set_live(&mut self, on: bool, ctx: &Context) {
        if on == self.live.running {
            return;
        }
        if on {
            self.live.stop.store(false, Ordering::SeqCst);
            self.live.stop = Arc::new(AtomicBool::new(false));
            self.live.running = true;
            self.description.clear();
            self.status = format!(
                "live reading: every {}s (speaking when the screen changes)",
                self.live_interval().as_secs()
            );
            self.spawn_live_loop(ctx.clone());
        } else {
            self.live.stop.store(true, Ordering::SeqCst);
            self.live.running = false;
            self.status = "live reading stopped".to_string();
        }
        ctx.request_repaint();
    }

    /// The live-reading worker: capture -> hash -> (only on change) describe +
    /// speak. Runs entirely off the UI thread and exits within one tick of the
    /// stop flag being set.
    fn spawn_live_loop(&self, ctx: Context) {
        let cfg = self.effective_config();
        let verbose = self.verbose;
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let stop = Arc::clone(&self.live.stop);
        let interval = self.live_interval();
        let speak = self.speech_on;

        std::thread::spawn(move || {
            let mut last_hash: Option<u64> = None;
            let mut first = true;
            loop {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                if !first {
                    // Sleep in short slices so stopping is responsive.
                    let mut slept = Duration::ZERO;
                    while slept < interval {
                        if stop.load(Ordering::SeqCst) {
                            return;
                        }
                        std::thread::sleep(TICK);
                        slept += TICK;
                    }
                }
                first = false;

                let png = match capture::capture_primary_screen_png() {
                    Ok(png) => png,
                    Err(e) => {
                        if let Some(hint) = screenshare::permission_hint(&e) {
                            let _ = tx.send(WorkerMsg::PermissionNeeded(hint.to_string()));
                            let _ = tx.send(WorkerMsg::Done {
                                status: "live reading: screen recording permission needed"
                                    .to_string(),
                                warning: None,
                            });
                            ctx.request_repaint();
                            stop.store(true, Ordering::SeqCst);
                            return;
                        }
                        let _ = tx.send(WorkerMsg::Status(format!(
                            "live reading: capture failed: {e:#}"
                        )));
                        ctx.request_repaint();
                        continue;
                    }
                };

                let Some(hash) = lens::screen_hash(&png) else {
                    let _ = tx.send(WorkerMsg::Status(
                        "live reading: could not decode the screenshot".to_string(),
                    ));
                    ctx.request_repaint();
                    continue;
                };

                if let Some(prev) = last_hash {
                    if !lens::screen_changed(prev, hash, CHANGE_TOLERANCE) {
                        if verbose {
                            eprintln!(
                                "[verbose] live: screen unchanged (distance {}) → skipping model",
                                lens::hash_distance(prev, hash)
                            );
                        }
                        continue;
                    }
                }
                last_hash = Some(hash);

                if verbose {
                    eprintln!(
                        "[verbose] live: screen changed → describing ({})",
                        capture::describe_png(&png)
                    );
                }
                let _ = tx.send(WorkerMsg::Status("live: screen changed, describing…".into()));
                match vlm::describe_png(&cfg, &png, verbose) {
                    Ok(d) => {
                        let _ = tx.send(WorkerMsg::Description(d.clone()));
                        if speak {
                            let _ = tx.send(WorkerMsg::Status("live: speaking…".into()));
                            let outcome = speak_with_slot(&d, verbose, &child_slot);
                            let _ = tx.send(WorkerMsg::Done {
                                status: format!(
                                    "live: new screen — {}",
                                    outcome
                                        .warning
                                        .unwrap_or_else(|| "spoke".to_string())
                                ),
                                warning: None,
                            });
                        } else {
                            let _ = tx.send(WorkerMsg::Done {
                                status: "live: new screen (speech off)".to_string(),
                                warning: None,
                            });
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Status(format!(
                            "live: describing failed: {e:#}"
                        )));
                    }
                }
                ctx.request_repaint();
            }
        });
    }

    /// Best-effort stop of the speech child process.
    fn stop_speaking(&mut self) {
        let mut guard = match self.speak_child.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        match guard.as_mut() {
            Some(child) => {
                let _ = child.kill();
                let _ = child.wait();
                *guard = None;
                self.status = "speech stopped".to_string();
            }
            None => {
                self.status = "not speaking".to_string();
            }
        }
    }

    /// Poll the worker channel and fold messages into UI state.
    fn drain_messages(&mut self, ctx: &Context) -> bool {
        let mut any = false;
        while let Ok(msg) = self.rx.try_recv() {
            any = true;
            match msg {
                WorkerMsg::Status(s) => self.status = s,
                WorkerMsg::Description(d) => self.description = d,
                WorkerMsg::PermissionNeeded(m) => {
                    self.permission_needed = true;
                    self.permission_msg = m;
                }
                WorkerMsg::GlobalKey(ev) => {
                    // System-wide key: feed the SAME leader state machine as
                    // the in-window egui keys.
                    self.feed_key_event(ev, ctx);
                }
                // Only ever sent when `global-keys` is compiled in; the arm is
                // always present so the match stays exhaustive.
                WorkerMsg::GlobalListener(failure) => {
                    eprintln!("warning: {}", failure.describe());
                    if failure.looks_like_permission() {
                        self.accessibility_needed = true;
                        self.status = accessibility::PERMISSION_MESSAGE.to_string();
                    } else {
                        self.status = format!(
                            "{} (global shortcuts off; in-window keys still work)",
                            failure.describe()
                        );
                    }
                }
                WorkerMsg::Done { status, warning } => {
                    self.status = match warning {
                        Some(w) => format!("{status} ({w})"),
                        None => status,
                    };
                    self.busy = false;
                }
            }
        }
        any
    }

    /// Feed one key through the leader-key state machine and act on the result.
    ///
    /// This is the single dispatch point for BOTH key paths: the global
    /// listener (`WorkerMsg::GlobalKey`) and the in-window egui keys
    /// (`handle_keys`). Behaviour is therefore identical whether the app window
    /// has focus or another app is frontmost.
    fn feed_key_event(&mut self, ev: KeyEvent, ctx: &Context) {
        // One tick order for the whole batch of keys pressed this frame.
        let action = self.keys.feed(ev, Instant::now());
        match action {
            KeyAction::LeaderArmed => {
                self.status = "leader armed (Insert/Caps Lock) — press a command key".into();
                self.last_action = "leader".to_string();
            }
            KeyAction::Read(lens) => {
                let chord = match lens {
                    Lens::SayAll => "Insert/Caps + Down",
                    Lens::WindowTitle => "Insert/Caps + T",
                    Lens::Elements => "Insert/Caps + F7",
                    Lens::ReadWindow => "Insert/Caps + B",
                    Lens::Headings => "quick key H",
                    Lens::Links => "quick key K",
                    Lens::Buttons => "quick key B",
                    Lens::Fields => "quick key F",
                    Lens::Tables => "quick key T",
                };
                self.last_action = format!("{} — {chord}", lens.name());
                self.start(Job::Lens(lens), ctx);
            }
            KeyAction::ToggleSpeech => {
                self.speech_on = !self.speech_on;
                self.last_action = "toggle speech".to_string();
                self.status = if self.speech_on {
                    "speech on".to_string()
                } else {
                    "speech off (descriptions still update)".to_string()
                };
            }
            KeyAction::Quit => {
                self.request_quit = true;
            }
            KeyAction::ToggleQuickKeys => {
                let on = !self.keys.quick_keys();
                self.keys.set_quick_keys(on);
                self.last_action = "toggle quick-key mode".to_string();
                self.status = if on {
                    "quick keys on: H headings · K links · B buttons · F form fields · \
                     T tables · Escape to exit"
                        .to_string()
                } else {
                    "quick keys off".to_string()
                };
            }
            KeyAction::QuickKeysOff => {
                self.last_action = "leave quick-key mode".to_string();
                self.status = "quick keys off".to_string();
            }
            KeyAction::None => {}
        }
    }

    /// Feed this frame's in-window egui key events through the leader-key
    /// state machine. Skipped entirely while a text field has focus, so typing
    /// in the Base URL / Model / Image fields is never hijacked.
    ///
    /// These are the keys the app window itself received (focus case); global
    /// keys arrive as `WorkerMsg::GlobalKey` from the listener thread and go
    /// through the same `feed_key_event`.
    fn handle_keys(&mut self, ctx: &Context) {
        if ctx.text_edit_focused() {
            self.keys.reset();
            return;
        }
        // Only a plain key press (no Ctrl/Alt/Cmd, not a key repeat) counts.
        let pressed: Vec<Key> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        repeat: false,
                        modifiers,
                        ..
                    } if !modifiers.ctrl && !modifiers.alt && !modifiers.command => Some(*key),
                    _ => None,
                })
                .collect()
        });

        if pressed.is_empty() {
            return;
        }

        let ctx = ctx.clone();
        for key in pressed {
            // Keys the shortcuts don't use still disarm a pending leader.
            let ev = key_to_event(key).unwrap_or(KeyEvent::Other);
            self.feed_key_event(ev, &ctx);
        }
    }
}

/// Map an egui key to the key events the leader state machine understands.
///
/// Keys the shortcuts don't use return `None`; the caller treats them as
/// `KeyEvent::Other`, which still disarms a pending leader (like NVDA/JAWS: an
/// unbound key after Insert cancels it).
fn key_to_event(key: Key) -> Option<KeyEvent> {
    Some(match key {
        Key::Insert | Key::CapsLock => KeyEvent::Leader,
        Key::ArrowDown => KeyEvent::ArrowDown,
        Key::F4 => KeyEvent::F4,
        Key::F7 => KeyEvent::F7,
        Key::Escape => KeyEvent::Escape,
        Key::Space => KeyEvent::Space,
        // The letters used by the leader commands and quick keys. They are
        // named variants on `Key`, so they must be listed before the generic
        // fallback below.
        Key::T => KeyEvent::Letter('t'),
        Key::B => KeyEvent::Letter('b'),
        Key::S => KeyEvent::Letter('s'),
        Key::H => KeyEvent::Letter('h'),
        Key::K => KeyEvent::Letter('k'),
        Key::F => KeyEvent::Letter('f'),
        _ => return None,
    })
}

/// Run one job on the worker thread. Returns the final status line (and an
/// optional warning), or an error.
fn run_job(
    job: &Job,
    cfg: &Config,
    verbose: bool,
    speak: bool,
    tx: &Sender<WorkerMsg>,
    child_slot: &Arc<Mutex<Option<std::process::Child>>>,
    status: &dyn Fn(String),
) -> anyhow::Result<(String, Option<String>)> {
    let description = match job {
        Job::Mock => {
            if verbose {
                eprintln!("[verbose] gui: mock mode");
            }
            MOCK_DESCRIPTION.to_string()
        }
        Job::Lens(lens) => {
            let cfg = &lens.config_for(cfg);
            status(format!("{}: capturing screen…", lens.name()));
            if verbose {
                eprintln!("[verbose] gui: capturing primary screen for lens {:?}", lens);
            }
            let png = capture::capture_primary_screen_png()?;
            if verbose {
                eprintln!("[verbose] gui: image payload: {}", capture::describe_png(&png));
            }
            status(format!("{}: describing…", lens.name()));
            let d = vlm::describe_png(cfg, &png, verbose)?;
            if verbose {
                eprintln!("[verbose] gui: description: {} chars", d.len());
            }
            d
        }
        Job::DescribeImage(path) => {
            status(format!("loading image {}…", path.display()));
            if verbose {
                eprintln!("[verbose] gui: loading image file {}", path.display());
            }
            let png = capture::png_bytes_from_file(path)?;
            if verbose {
                eprintln!("[verbose] gui: image payload: {}", capture::describe_png(&png));
            }
            status("describing…".to_string());
            let d = vlm::describe_png(cfg, &png, verbose)?;
            if verbose {
                eprintln!("[verbose] gui: description: {} chars", d.len());
            }
            d
        }
    };

    let _ = tx.send(WorkerMsg::Description(description.clone()));

    if !speak {
        return Ok((
            format!("{}: finished (speech off)", job.label()),
            None,
        ));
    }

    status(format!("{}: speaking…", job.label()));
    let outcome = speak_with_slot(&description, verbose, child_slot);
    let (status_line, warning) = if outcome.spoke {
        (
            format!(
                "{}: spoke via {}",
                job.label(),
                outcome.engine.unwrap_or_else(|| "tts".to_string())
            ),
            outcome.warning,
        )
    } else {
        let base = match &outcome.engine {
            Some(e) => format!("{}: tts engine {e} did not speak", job.label()),
            None => format!("{}: no tts engine", job.label()),
        };
        (base, outcome.warning)
    };
    Ok((status_line, warning))
}

/// Speak `text` while publishing the child process into `slot`, so the GUI's
/// "Stop Speaking" button can kill it (best effort).
///
/// `tts::speak` is the CLI path and does not expose its child; for the GUI we
/// spawn the engine ourselves when we can, and fall back to `tts::speak`.
fn speak_with_slot(
    text: &str,
    verbose: bool,
    slot: &Arc<Mutex<Option<std::process::Child>>>,
) -> tts::SpeakOutcome {
    let text = text.trim();
    if text.is_empty() {
        return tts::SpeakOutcome {
            engine: None,
            spoke: false,
            warning: Some("nothing to speak (empty description)".into()),
        };
    }

    let Some(engine) = tts::detect() else {
        return tts::SpeakOutcome {
            engine: None,
            spoke: false,
            warning: Some(
                "no TTS engine found; skipping speech (install espeak-ng, espeak, piper or \
                 speech-dispatcher on Linux, or use macOS `say`)"
                    .into(),
            ),
        };
    };

    if verbose {
        eprintln!("[verbose] gui tts engine: {} ({})", engine.name, engine.program);
    }

    // Build the command the same way tts::run_engine does, but keep the
    // child handle so "Stop Speaking" can interrupt it.
    let mut cmd = std::process::Command::new(&engine.program);
    let writes_stdin = matches!(engine.name.as_str(), "espeak-ng" | "espeak" | "piper");
    match engine.name.as_str() {
        "espeak-ng" | "espeak" | "piper" => {
            cmd.args(&engine.args);
            cmd.stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        "say" | "spd-say" => {
            cmd.args(&engine.args).arg(text);
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        "powershell-sapi" => {
            let escaped = text.replace('\'', "''");
            let script = format!(
                "Add-Type -AssemblyName System.Speech; \
                 $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
                 $s.Speak('{escaped}')"
            );
            cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        other => {
            // Unknown engine: let tts::speak handle it (it will warn).
            if verbose {
                eprintln!("[verbose] gui tts: falling back to tts::speak for {other}");
            }
            return tts::speak(text, verbose);
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return tts::SpeakOutcome {
                engine: Some(engine.name),
                spoke: false,
                warning: Some(format!("TTS engine failed ({e})")),
            }
        }
    };

    if writes_stdin {
        use std::io::Write;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
    }

    // Wait for the child. Whoever holds the slot lock owns the child, so the
    // UI thread can never read a stale pid.
    let status = match slot.lock() {
        Ok(mut guard) => {
            *guard = Some(child);
            let st = guard.as_mut().map(|c| c.wait());
            *guard = None;
            match st {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return tts::SpeakOutcome {
                        engine: Some(engine.name),
                        spoke: false,
                        warning: Some(format!("waiting for tts engine failed ({e})")),
                    }
                }
                None => return tts::speak(text, verbose),
            }
        }
        Err(_) => {
            // Slot poisoned: wait without the stop-button handle.
            match child.wait() {
                Ok(st) => st,
                Err(e) => {
                    return tts::SpeakOutcome {
                        engine: Some(engine.name),
                        spoke: false,
                        warning: Some(format!("waiting for tts engine failed ({e})")),
                    }
                }
            }
        }
    };

    if status.success() {
        tts::SpeakOutcome {
            engine: Some(engine.name),
            spoke: true,
            warning: None,
        }
    } else {
        tts::SpeakOutcome {
            engine: Some(engine.name),
            spoke: false,
            warning: Some(format!("TTS engine exited with {status}")),
        }
    }
}

/// Text table of the leader-key bindings shown in the GUI panel.
const SHORTCUT_ROWS: &[(&str, &str)] = &[
    ("Insert / Caps Lock + ↓", "Say all — describe the primary screen"),
    ("Insert / Caps Lock + T", "Window title — just the title / title bar"),
    ("Insert / Caps Lock + F7", "Elements list — links and buttons"),
    ("Insert / Caps Lock + B", "Read window — describe the active window"),
    ("Insert / Caps Lock + S", "Toggle speech on/off"),
    ("Insert / Caps Lock + F4", "Quit the app"),
    ("Insert / Caps Lock + Space", "Toggle quick-key mode"),
    ("Quick-key H", "Headings"),
    ("Quick-key K", "Links"),
    ("Quick-key B", "Buttons"),
    ("Quick-key F", "Form fields"),
    ("Quick-key T", "Tables"),
    ("Quick-key Escape", "Leave quick-key mode"),
];

impl eframe::App for App {
    /// Called before each `ui` pass (also while the window is hidden).
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        // Fold in any worker results (and global key presses); repaint again if
        // something changed.
        if self.drain_messages(ctx) {
            ctx.request_repaint();
        }
        if self.busy || self.live.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        // If the global listener thread exited (its backend died), report it
        // once and keep going with in-window keys.
        if let Some(listener) = &self.global_keys {
            if listener.is_stopped() {
                self.global_keys = None;
                if self.verbose {
                    eprintln!("[verbose] global keys: listener thread exited");
                }
            }
        }
        if self.request_quit {
            // Leader+F4: close the window (egui has no process-exit API).
            self.stop_global_keys();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            self.request_quit = false;
        }
    }

    /// Called when the window is closed / the app exits: stop the background
    /// threads (throwing the `Context` away also makes `request_repaint` from
    /// the worker threads a no-op, so the listener thread cannot keep the
    /// event loop alive).
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_global_keys();
        self.live.stop.store(true, Ordering::SeqCst);
        self.live.running = false;
    }

    /// Called each time the UI needs repainting.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        Panel::top("lsr_config").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("Local Screen Reader");
                if self.keys.quick_keys() {
                    ui.label(
                        RichText::new("⌨ QUICK KEYS ON")
                            .strong()
                            .color(egui::Color32::from_rgb(255, 185, 60)),
                    );
                }
                if self.keys.is_armed() {
                    ui.label(
                    RichText::new("● leader armed")
                        .strong()
                        .color(egui::Color32::from_rgb(255, 185, 60)),
                );
                }
                if !self.speech_on {
                    ui.label(RichText::new("🔇 speech off").strong());
                }
            });
            ui.add_space(4.0);

            Grid::new("cfg_grid")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Base URL");
                    ui.add(
                        TextEdit::singleline(&mut self.base_url)
                            .hint_text("http://127.0.0.1:8080/v1")
                            .desired_width(420.0),
                    );
                    ui.end_row();

                    ui.label("Model");
                    ui.add(
                        TextEdit::singleline(&mut self.model)
                            .hint_text("gemma-3n")
                            .desired_width(420.0),
                    );
                    ui.end_row();

                    ui.label("Timeout (s)");
                    ui.add(
                        TextEdit::singleline(&mut self.timeout_text)
                            .hint_text("60")
                            .desired_width(80.0),
                    );
                    ui.end_row();
                });
            ui.add_space(6.0);
        });

        Panel::top("lsr_controls").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled_ui(!self.busy, |ui| {
                    if ui.button("Read Screen").clicked() {
                        self.start(Job::Lens(Lens::SayAll), &ctx);
                    }
                });
                ui.add_enabled_ui(!self.busy, |ui| {
                    ui.label("Image:");
                    ui.add(
                        TextEdit::singleline(&mut self.image_path)
                            .hint_text("/path/to/screenshot.png")
                            .desired_width(260.0),
                    );
                    if ui.button("Describe Image").clicked() {
                        let path = PathBuf::from(self.image_path.trim().to_string());
                        if path.as_os_str().is_empty() {
                            self.status = "enter an image path first".to_string();
                        } else {
                            self.start(Job::DescribeImage(path), &ctx);
                        }
                    }
                });
                ui.add_enabled_ui(!self.busy, |ui| {
                    if ui.button("Mock").clicked() {
                        self.start(Job::Mock, &ctx);
                    }
                });
                if ui.button("Stop Speaking").clicked() {
                    self.stop_speaking();
                }
            });
            ui.add_space(4.0);

            // Live reading: toggle + interval (seconds).
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(if self.live.running {
                        "⏹ Stop live reading"
                    } else {
                        "▶ Live reading"
                    })
                    .clicked()
                {
                    self.set_live(!self.live.running, &ctx);
                }
                ui.label("every");
                ui.add_enabled(
                    !self.live.running,
                    TextEdit::singleline(&mut self.live.secs_text)
                        .hint_text("3")
                        .desired_width(56.0),
                );
                ui.label("s");
                if self.live.running {
                    ui.label(
                        RichText::new("(re-captures; only calls the model when the screen changes)")
                            .weak(),
                    );
                }
            });
            ui.add_space(4.0);

            // Status line.
            ui.label(RichText::new(&self.status).strong());
            if !self.last_action.is_empty() {
                ui.label(
                    RichText::new(format!("last action: {}", self.last_action))
                        .small()
                        .weak(),
                );
            }
            ui.add_space(4.0);
        });

        // macOS Screen Recording permission banner.
        if self.permission_needed {
            Panel::top("lsr_permission").show(ui, |ui| {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("⚠ {}", self.permission_msg))
                        .strong()
                        .color(egui::Color32::from_rgb(255, 140, 60)),
                );
                ui.horizontal(|ui| {
                    if ui.button("Open System Settings…").clicked() {
                        if let Err(e) = screenshare::open_settings_pane() {
                            self.status = format!("could not open System Settings: {e:#}");
                        }
                    }
                    if ui.button("Re-check permission").clicked() {
                        if screenshare::is_granted() {
                            self.permission_needed = false;
                            self.status = "screen recording permission granted".to_string();
                        } else {
                            self.status = screenshare::PERMISSION_MESSAGE.to_string();
                        }
                    }
                    ui.label(
                        RichText::new(
                            "Then restart local-screen-reader after granting access.",
                        )
                        .weak(),
                    );
                });
                ui.add_space(4.0);
            });
        }

        // macOS Accessibility permission banner (global keybinds).
        if self.accessibility_needed {
            Panel::top("lsr_accessibility").show(ui, |ui| {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("⚠ {}", accessibility::PERMISSION_MESSAGE))
                        .strong()
                        .color(egui::Color32::from_rgb(255, 140, 60)),
                );
                ui.label(
                    RichText::new(
                        "Global shortcuts (leader key) need Accessibility. In-window shortcuts \
                         still work without it.",
                    )
                    .small()
                    .weak(),
                );
                ui.horizontal(|ui| {
                    if ui.button("Open Accessibility Settings…").clicked() {
                        if let Err(e) = accessibility::open_settings_pane() {
                            self.status = format!("could not open System Settings: {e:#}");
                        }
                    }
                    if ui.button("Request permission").clicked() {
                        accessibility::request();
                        if accessibility::is_granted() {
                            self.accessibility_needed = false;
                            self.status = "accessibility permission granted".to_string();
                        } else {
                            self.status = accessibility::PERMISSION_MESSAGE.to_string();
                        }
                    }
                    if ui.button("Re-check permission").clicked() {
                        if accessibility::is_granted() {
                            self.accessibility_needed = false;
                            self.status = "accessibility permission granted".to_string();
                        } else {
                            self.status = accessibility::PERMISSION_MESSAGE.to_string();
                        }
                    }
                    ui.label(
                        RichText::new(
                            "Then restart local-screen-reader after granting access.",
                        )
                        .weak(),
                    );
                });
                ui.add_space(4.0);
            });
        }

        // Collapsible keyboard-shortcut reference.
        Panel::top("lsr_shortcuts").show(ui, |ui| {
            CollapsingHeader::new("Keyboard shortcuts")
                .default_open(false)
                .show(ui, |ui| {
                    Grid::new("shortcut_grid")
                        .num_columns(2)
                        .spacing([12.0, 4.0])
                        .striped(true)
                        .show(ui, |ui| {
                            for (key, what) in SHORTCUT_ROWS {
                                ui.monospace(*key);
                                ui.label(*what);
                                ui.end_row();
                            }
                        });
                    ui.label(
                        RichText::new(
                            "The leader key expires after 2 seconds. Shortcuts are ignored \
                             while a text field has focus.",
                        )
                        .small()
                        .weak(),
                    );
                    if globalkeys::compiled_in() {
                        ui.label(
                            RichText::new(
                                "Shortcuts are GLOBAL: they work while any other app is \
                                 frontmost. On macOS the Insert key is the Help/Insert keycode \
                                 (external keyboards only) — Caps Lock works everywhere, and \
                                 needs the Accessibility permission.",
                            )
                            .small()
                            .weak(),
                        );
                    }
                });
            ui.add_space(2.0);
        });

        // Last description: large, scrollable, selectable, monospace.
        CentralPanel::default().show(ui, |ui| {
            let font = FontId::monospace(15.0);
            ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
                ui.add(
                    TextEdit::multiline(&mut self.description)
                        .id(Id::unique("lsr_description"))
                        .font(font)
                        .desired_width(f32::INFINITY)
                        .desired_rows(20),
                );
            });
        });

        // Leader-key handling last: by now egui has focused this frame's text
        // field, so `handle_keys` can tell not to hijack typing.
        self.handle_keys(&ctx);
    }
}

/// Launch the desktop GUI window titled "Local Screen Reader".
pub fn run_gui(cfg: Config, verbose: bool) -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([860.0, 640.0])
            .with_min_inner_size([520.0, 380.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Local Screen Reader",
        options,
        // eframe 0.38's `AppCreator` returns `Result<Box<dyn App>, Box<dyn Error + Send + Sync>>`.
        Box::new(move |_cc| {
            // Start the system-wide keyboard listener before the first frame,
            // so the leader key works from the moment the window appears.
            let mut app = App::new(cfg, verbose);
            app.start_global_keys();
            Ok(Box::new(app) as Box<dyn eframe::App>)
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_mapping_covers_shortcuts() {
        assert_eq!(key_to_event(Key::Insert), Some(KeyEvent::Leader));
        assert_eq!(key_to_event(Key::CapsLock), Some(KeyEvent::Leader));
        assert_eq!(key_to_event(Key::ArrowDown), Some(KeyEvent::ArrowDown));
        assert_eq!(key_to_event(Key::F7), Some(KeyEvent::F7));
        assert_eq!(key_to_event(Key::F4), Some(KeyEvent::F4));
        assert_eq!(key_to_event(Key::Space), Some(KeyEvent::Space));
        assert_eq!(key_to_event(Key::Escape), Some(KeyEvent::Escape));
        for (k, c) in [
            (Key::T, 't'),
            (Key::B, 'b'),
            (Key::S, 's'),
            (Key::H, 'h'),
            (Key::K, 'k'),
            (Key::F, 'f'),
        ] {
            assert_eq!(key_to_event(k), Some(KeyEvent::Letter(c)));
        }
        assert_eq!(key_to_event(Key::Z), None);
    }
}
