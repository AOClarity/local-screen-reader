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
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::accessibility;
use crate::ax_tree;
use crate::capture;
use crate::config::Config;
use crate::globalkeys;
use crate::lens::{self, KeyAction, KeyEvent, LeaderKey, Lens, CHANGE_TOLERANCE};
use crate::screen_cache::{ScreenCache, ScreenRecord};
use crate::screenshare;
use crate::systemone;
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

/// How often the always-on observer thread looks at the screen. Small enough
/// to feel immediate, large enough that a `capture + hash` tick is cheap
/// (~1-2 ms): the VLM is only called when the hash says the screen changed.
const OBSERVER_POLL: Duration = Duration::from_millis(300);

/// How often a thread waiting for a speech child polls `try_wait`
/// (and therefore how fast "Stop Speaking" is noticed).
const SPEECH_POLL: Duration = Duration::from_millis(20);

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
    /// The always-on observer finished describing a screen and updated the
    /// cache; carries the new summary for the description pane.
    CacheUpdated(String),
}

/// The always-on screen observer: capture → hash → (on change) System One +
/// structured VLM → cache. Runs for the whole life of the app, independent of
/// any toggle; the stop flag + join handle are kept so it is joined on exit.
struct Observer {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    /// Whether the observer is still running (cleared when it stops itself
    /// after a capture-permission failure, or after `stop_observer`).
    running: bool,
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
    /// Speech output on/off (Leader+S, like NVDA's Insert+S). Shared with the
    /// observer thread so toggling it there works live.
    speech_on: Arc<AtomicBool>,
    /// "▶ Auto-read changes": speak each newly described screen. The cache
    /// always updates; only speech is gated by this flag. Shared with the
    /// observer thread.
    auto_read: Arc<AtomicBool>,
    /// Always-on screen observer (started in [`App::new`]).
    observer: Observer,
    /// Described screens, newest last. Written by the observer and by
    /// cache-miss lens jobs; read by cache-first key commands.
    cache: Arc<Mutex<ScreenCache>>,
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
            speech_on: Arc::new(AtomicBool::new(true)),
            auto_read: Arc::new(AtomicBool::new(true)),
            observer: Observer {
                stop: Arc::new(AtomicBool::new(false)),
                handle: None,
                running: false,
            },
            cache: Arc::new(Mutex::new(ScreenCache::new())),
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

    /// Start the always-on screen observer (once, from `run_gui`).
    fn start_observer(&mut self, ctx: &Context) {
        if self.observer.running {
            return;
        }
        self.observer.stop.store(false, Ordering::SeqCst);
        let stop = Arc::clone(&self.observer.stop);
        let cfg = self.effective_config();
        let verbose = self.verbose;
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let cache = Arc::clone(&self.cache);
        let auto_read = Arc::clone(&self.auto_read);
        let speech_on = Arc::clone(&self.speech_on);
        let ctx = ctx.clone();

        let handle = std::thread::spawn(move || {
            observer_loop(
                cfg, verbose, &tx, &child_slot, &cache, auto_read, speech_on, &stop, &ctx,
            );
        });
        self.observer.handle = Some(handle);
        self.observer.running = true;
        if self.verbose {
            eprintln!(
                "[verbose] observer: started (poll {} ms)",
                OBSERVER_POLL.as_millis()
            );
        }
    }

    /// Stop the observer (called when the app quits) and join it.
    fn stop_observer(&mut self) {
        self.observer.stop.store(true, Ordering::SeqCst);
        self.observer.running = false;
        if let Some(handle) = self.observer.handle.take() {
            let _ = handle.join();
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

    fn start(&mut self, job: Job, ctx: &Context) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.status = job.status_text();

        let cfg = self.effective_config();
        let verbose = self.verbose;
        let speak = self.speech_on.load(Ordering::SeqCst);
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

    /// Answer one lens "cache-first": capture the screen, hash it, and serve
    /// from the always-on observer's cache if it has a record for (or near)
    /// that hash — instant, no model call. On a cache miss, fall back to the
    /// full capture → describe → speak job.
    fn start_cached_lens(&mut self, lens: Lens, ctx: &Context) {
        let cfg = self.effective_config();
        let verbose = self.verbose;
        let speak = self.speech_on.load(Ordering::SeqCst);
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let cache = Arc::clone(&self.cache);
        let ctx = ctx.clone();

        self.busy = true;
        self.status = format!("{}: reading screen…", lens.name());

        std::thread::spawn(move || {
            // 1) Fast path: the observer already described this screen.
            if let Ok(png) = capture::capture_primary_screen_png() {
                if let Some(hash) = lens::screen_hash(&png) {
                    if let Ok(c) = cache.lock() {
                        if let Some(rec) = c.best_for(hash).cloned() {
                            let text = lens_text(&lens, &rec);
                            let _ = tx.send(WorkerMsg::Description(text.clone()));
                            let _ = tx.send(WorkerMsg::Status(format!(
                                "{}: from cache (kind: {}, source: {})",
                                lens.name(),
                                if rec.kind.is_empty() { "—" } else { &rec.kind },
                                rec.source.label()
                            )));
                            if speak && !text.is_empty() {
                                let outcome = speak_with_slot(&text, verbose, &child_slot);
                                let _ = tx.send(WorkerMsg::Done {
                                    status: format!(
                                        "{}: {}",
                                        lens.name(),
                                        outcome.warning.unwrap_or_else(|| "spoke (cached)".into())
                                    ),
                                    warning: None,
                                });
                            } else {
                                let _ = tx.send(WorkerMsg::Done {
                                    status: format!("{}: from cache (speech off)", lens.name()),
                                    warning: None,
                                });
                            }
                            ctx.request_repaint();
                            return;
                        }
                    }
                }
            }

            // 2) Cache miss → full job.
            let status_send = |s: String| {
                let _ = tx.send(WorkerMsg::Status(s));
            };
            let result = run_job(&Job::Lens(lens), &cfg, verbose, speak, &tx, &child_slot, &status_send);
            let done = match result {
                Ok((status, warning)) => WorkerMsg::Done { status, warning },
                Err(e) => WorkerMsg::Done {
                    status: format!("error: {e:#}"),
                    warning: None,
                },
            };
            let _ = tx.send(done);
            ctx.request_repaint();
        });
    }

    /// Poll the worker channel and fold messages into UI state.
    fn drain_messages(&mut self, ctx: &Context) -> bool {
        let mut any = false;
        while let Ok(msg) = self.rx.try_recv() {
            any = true;
            match msg {
                WorkerMsg::Status(s) => self.status = s,
                WorkerMsg::Description(d) => self.description = d,
                WorkerMsg::CacheUpdated(d) => self.description = d,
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
                self.start_cached_lens(lens, ctx);
            }
            KeyAction::ToggleSpeech => {
                let on = !self.speech_on.load(Ordering::SeqCst);
                self.speech_on.store(on, Ordering::SeqCst);
                self.last_action = "toggle speech".to_string();
                self.status = if on {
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

/// The always-on observer loop: capture → hash → (on change) System One
/// classify + structured VLM describe → cache → (if auto-read) speak.
///
/// Runs off the UI thread for the whole life of the app; polls [`OBSERVER_POLL`]
/// so a screen change is picked up within ~300 ms and described immediately —
/// there is no fixed interval gate. `speech_on` / `auto_read` are read fresh
/// each pass so the user's toggles apply live.
fn observer_loop(
    cfg: Config,
    verbose: bool,
    tx: &Sender<WorkerMsg>,
    child_slot: &Arc<Mutex<Option<std::process::Child>>>,
    cache: &Arc<Mutex<ScreenCache>>,
    auto_read: Arc<AtomicBool>,
    speech_on: Arc<AtomicBool>,
    stop: &Arc<AtomicBool>,
    ctx: &Context,
) {
    let mut last_hash: Option<u64> = None;
    loop {
        if stop.load(Ordering::SeqCst) {
            return;
        }

        let png = match capture::capture_primary_screen_png() {
            Ok(png) => png,
            Err(e) => {
                if let Some(hint) = screenshare::permission_hint(&e) {
                    let _ = tx.send(WorkerMsg::PermissionNeeded(hint.to_string()));
                    let _ = tx.send(WorkerMsg::Done {
                        status: "screen recording permission needed".to_string(),
                        warning: None,
                    });
                    ctx.request_repaint();
                    return;
                }
                let _ = tx.send(WorkerMsg::Status(format!("capture failed: {e:#}")));
                ctx.request_repaint();
                std::thread::sleep(OBSERVER_POLL);
                continue;
            }
        };

        let Some(hash) = lens::screen_hash(&png) else {
            let _ = tx.send(WorkerMsg::Status("could not decode the screenshot".to_string()));
            ctx.request_repaint();
            std::thread::sleep(OBSERVER_POLL);
            continue;
        };

        if let Some(prev) = last_hash {
            if !lens::screen_changed(prev, hash, CHANGE_TOLERANCE) {
                std::thread::sleep(OBSERVER_POLL);
                continue;
            }
        }
        last_hash = Some(hash);

        let _ = tx.send(WorkerMsg::Status("reading screen…".to_string()));

        // --- Native accessibility tree first ---------------------------
        // The AX walk is milliseconds and exact, so it answers before the
        // model is ever asked. Only when it has nothing usable (no permission,
        // no focused window, nothing labelled) do we spend a VLM call, and
        // when it is only partial the VLM just fills the gaps.
        let ax = ax_tree::read_frontmost();
        let plan = ax_tree::plan_from_ax(ax.as_ref(), ax_tree::screen_has_content);

        let (screen, source) = match &plan {
            Some(p) if !p.needs_vlm => {
                // The tree answered on its own: no model call at all.
                if verbose {
                    eprintln!(
                        "[verbose] observer: native AX screen, {} nodes, source={}",
                        ax.as_ref().map(|a| a.node_count).unwrap_or(0),
                        p.source.label()
                    );
                }
                (p.screen.clone(), p.source)
            }
            // No usable AX screen: the VLM-only path, exactly as before.
            None => {
                let s = match vlm::describe_screen_structured(&cfg, &png, verbose) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Status(format!("describing failed: {e:#}")));
                        ctx.request_repaint();
                        std::thread::sleep(OBSERVER_POLL);
                        continue;
                    }
                };
                (s, ax_tree::ScreenSource::Vlm)
            }
            // Partial AX: ask the VLM but merge — AX wins where it answered,
            // the model only supplies the fields AX left empty.
            Some(p) => {
                let vlm_screen = match vlm::describe_screen_structured(&cfg, &png, verbose) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Status(format!("describing failed: {e:#}")));
                        ctx.request_repaint();
                        std::thread::sleep(OBSERVER_POLL);
                        continue;
                    }
                };
                let m = ax_tree::merge_screens(Some(&p.screen), &vlm_screen);
                if verbose {
                    eprintln!(
                        "[verbose] observer: merged AX + VLM screen, source={}",
                        m.source.label()
                    );
                }
                (m.screen, m.source)
            }
        };

        // System One: classify the screen (best-effort, off the critical path).
        let (kind, kind_conf) = if cfg.decision_enabled {
            match systemone::classify_screen(&cfg.decision_url, &png, cfg.decision_timeout_secs) {
                Ok((k, c)) => (k, c),
                Err(_) => (String::new(), 0.0),
            }
        } else {
            (String::new(), 0.0)
        };

        // System One: verify the description (best-effort).
        let (accurate, accurate_prob) =
            if cfg.decision_enabled && !screen.summary.trim().is_empty() {
                match systemone::verify_description(
                    &cfg.decision_url,
                    &png,
                    &screen.summary,
                    cfg.decision_timeout_secs,
                ) {
                    Ok(p) => (Some(p >= 0.5), p),
                    Err(_) => (None, 0.0),
                }
            } else {
                (None, 0.0)
            };

        let at_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        if let Ok(mut c) = cache.lock() {
            c.insert(ScreenRecord {
                hash,
                at_secs,
                title: screen.title.clone(),
                summary: screen.summary.clone(),
                headings: screen.headings.clone(),
                links: screen.links.clone(),
                buttons: screen.buttons.clone(),
                fields: screen.fields.clone(),
                tables: screen.tables.clone(),
                kind: kind.clone(),
                kind_conf,
                accurate,
                accurate_prob,
                source,
            });
        }

        let _ = tx.send(WorkerMsg::CacheUpdated(screen.summary.clone()));

        if auto_read.load(Ordering::SeqCst) && speech_on.load(Ordering::SeqCst) {
            if !screen.summary.trim().is_empty() {
                let _ = tx.send(WorkerMsg::Status("speaking…".to_string()));
                let outcome = speak_with_slot(&screen.summary, verbose, child_slot);
                let _ = tx.send(WorkerMsg::Done {
                    status: format!(
                        "read: {}",
                        outcome.warning.unwrap_or_else(|| "spoke".to_string())
                    ),
                    warning: None,
                });
            }
        } else {
            let _ = tx.send(WorkerMsg::Done {
                status: format!(
                    "screen read (kind: {}, source: {})",
                    if kind.is_empty() { "—".to_string() } else { kind.clone() },
                    source.label()
                ),
                warning: None,
            });
        }
        ctx.request_repaint();
    }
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

/// Waits for the speech child that was published into `slot`, **without ever
/// holding the slot mutex across the wait** — otherwise the UI thread's
/// "Stop Speaking" button (`App::stop_speaking`) would block on the mutex
/// instead of killing the child.
///
/// Publishes `child` into `slot`, then polls `try_wait` in a loop: each
/// iteration locks the slot, checks whether a child is still there and whether
/// it has exited, then drops the guard before sleeping. Returning `None` means
/// the stopper took the child (the slot is empty) — the caller reports
/// "speech stopped" instead of an engine exit status.
fn wait_or_stop(
    slot: &Arc<Mutex<Option<std::process::Child>>>,
    child: std::process::Child,
) -> std::io::Result<Option<std::process::ExitStatus>> {
    {
        let mut guard = slot.lock().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::Other, "speech slot poisoned")
        })?;
        *guard = Some(child);
    }
    loop {
        {
            let mut guard = slot.lock().map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::Other, "speech slot poisoned")
            })?;
            let Some(slot_child) = guard.as_mut() else {
                // `stop_speaking` took the child out and killed it.
                return Ok(None);
            };
            match slot_child.try_wait() {
                Ok(Some(status)) => {
                    *guard = None;
                    return Ok(Some(status));
                }
                Ok(None) => {}
                Err(e) => {
                    *guard = None;
                    return Err(e);
                }
            }
        }
        std::thread::sleep(SPEECH_POLL);
    }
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

    // Wait for the child through the shared slot: `wait_or_stop` publishes the
    // child, polls `try_wait` in slices, and drops the mutex between slices so
    // the UI thread's "Stop Speaking" can take and kill it at any moment.
    let status = match wait_or_stop(slot, child) {
        Ok(Some(st)) => st,
        Ok(None) => {
            // The stopper took the child and killed it.
            return tts::SpeakOutcome {
                engine: Some(engine.name),
                spoke: false,
                warning: Some("speech stopped".to_string()),
            };
        }
        Err(e) => {
            return tts::SpeakOutcome {
                engine: Some(engine.name),
                spoke: false,
                warning: Some(format!("waiting for tts engine failed ({e})")),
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

/// Answer one lens from the cached screen record — the "instant" path. No
/// model call: the always-on observer already read the screen.
///
/// `SayAll`/`ReadWindow` → the full summary, `WindowTitle` → the title,
/// `Elements` → the links and buttons, the quick keys → their own list.
/// An empty *list* answers "(none on this screen)" — see [`list_text`].
pub fn lens_text(lens: &Lens, r: &ScreenRecord) -> String {
    match lens {
        Lens::SayAll | Lens::ReadWindow => r.summary.clone(),
        Lens::WindowTitle => r.title.clone(),
        Lens::Elements => {
            let mut parts = Vec::new();
            parts.extend(r.links.iter().cloned());
            parts.extend(r.buttons.iter().cloned());
            join_list(parts)
        }
        Lens::Headings => join_list(r.headings.clone()),
        Lens::Links => join_list(r.links.clone()),
        Lens::Buttons => join_list(r.buttons.clone()),
        Lens::Fields => join_list(r.fields.clone()),
        Lens::Tables => join_list(r.tables.clone()),
    }
}

/// Join a list of items for speech; an empty list is announced as such.
fn join_list(items: Vec<String>) -> String {
    if items.is_empty() {
        "(none on this screen)".to_string()
    } else {
        items.join("; ")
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
        // Keep a light timer alive unconditionally: request_repaint() from the
        // observer thread does not reliably wake the macOS event loop while the
        // window is in the background (App Nap), so cache/status updates would
        // sit unseen until the user clicks the window. A 200 ms repaint timer
        // avoids that without busy-waiting.
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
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
        self.stop_observer();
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
                if !self.speech_on.load(Ordering::SeqCst) {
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

            // Auto-read: whether newly-described screens are spoken. The
            // always-on observer keeps the cache current either way.
            ui.horizontal_wrapped(|ui| {
                let auto = self.auto_read.load(Ordering::SeqCst);
                if ui
                    .button(if auto {
                        "⏹ Auto-read changes"
                    } else {
                        "▶ Auto-read changes"
                    })
                    .clicked()
                {
                    self.auto_read.store(!auto, Ordering::SeqCst);
                    self.status = if auto {
                        "auto-read off: new screens are cached silently".to_string()
                    } else {
                        "auto-read on: new screens are spoken".to_string()
                    };
                }
                let cache_line = match self.cache.lock() {
                    Ok(c) => c.cache_line(),
                    Err(_) => "cache: locked".to_string(),
                };
                ui.label(RichText::new(cache_line).weak());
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
        Box::new(move |cc| {
            // Start the system-wide keyboard listener and the always-on screen
            // observer before the first frame, so both are live from the
            // moment the window appears.
            let mut app = App::new(cfg, verbose);
            app.start_global_keys();
            app.start_observer(&cc.egui_ctx);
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
