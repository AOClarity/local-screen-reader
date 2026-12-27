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
use crate::cues;
use crate::globalkeys;
use crate::keybinds::BindingSet;
use crate::lens::{self, Action, KeyAction, KeyEvent, LeaderKey, Lens, Mods, CHANGE_TOLERANCE};
use crate::review::{self, ReviewCursor};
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
    /// Speak a short text directly (review cursor, help, speech-rate feedback).
    SpeakText(String),
}

impl Job {
    fn status_text(&self) -> String {
        match self {
            Job::Lens(l) => format!("{}: capturing screen…", l.name()),
            Job::DescribeImage(_) => "loading image…".to_string(),
            Job::Mock => "speaking mock description…".to_string(),
            Job::SpeakText(t) => format!("speaking: {}", short(t, 48)),
        }
    }

    fn label(&self) -> String {
        match self {
            Job::Lens(l) => l.name().to_string(),
            Job::DescribeImage(_) => "Describe image".to_string(),
            Job::Mock => "Mock".to_string(),
            Job::SpeakText(_) => "Read".to_string(),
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
    /// The review-cursor document changed (a lens answered from the cache):
    /// the flattened text of the screen record the cursor walks over.
    ReviewText(String),
    /// A job message tagged with the job generation it belongs to. The UI
    /// drops messages from superseded jobs so a new command always wins.
    JobMsg { gen: u64, msg: Box<WorkerMsg> },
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

    /// Leader-key / quick-key / layered state machine (built from `bindings`).
    keys: LeaderKey,
    /// The effective binding set (parsed from `cfg.keybinds`, with defaults for
    /// missing/invalid entries).
    bindings: BindingSet,
    /// Editable chord text, one per action (the "Keyboard shortcuts" panel).
    chord_edits: Vec<(Action, String)>,
    /// Chords in `chord_edits` that failed to parse (action name + reason).
    chord_errors: Vec<String>,
    /// Speech rate in words per minute (`say -r <wpm>` on macOS).
    speech_rate: u32,
    /// The review cursor over the last described screen (JAWS text review).
    review: ReviewCursor,
    /// The screen record the review cursor is currently positioned in.
    review_text: String,
    /// Generation of the newest job; a new command bumps it so older job
    /// messages are dropped instead of overwriting the new result.
    job_gen: u64,
    /// Whether the last write to config.toml succeeded (status text).
    save_status: String,
    /// The "Keyboard shortcuts" panel state (opened by Leader+J / the app
    /// window command).
    open_shortcuts: bool,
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
    /// Bumped on every job start and every stop/pre-empt, so a speech thread
    /// that has not spawned its child yet aborts instead of starting stale
    /// speech.
    speak_gen: Arc<Mutex<u64>>,
    /// Audible toggle cues (earcons). Deliberately a *separate* player (own
    /// child slot) from speech: cue playback is not gated by `speech_on`, so
    /// the "speech off" cue is still heard, and a speech pre-empt cannot
    /// cancel a cue.
    cues: cues::CuePlayer,
    /// Volume for the cues, from `cfg.cue_volume` (clamped 0..=1).
    cue_volume: f32,
}

/// One movement of the review cursor (the JAWS text-review commands).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReviewMove {
    NextWord,
    PrevWord,
    CurrentLine,
    Top,
    Bottom,
    NextParagraph,
    PrevParagraph,
    NextSentence,
    PrevSentence,
    NextChar,
    PrevChar,
}

/// One step of the review cursor: returns the text to speak (or `None` at the
/// end of the text) and a short position label ("char 7 of 42").
fn review_step(cursor: &mut ReviewCursor, mv: ReviewMove) -> (Option<String>, String) {
    let text = match mv {
        ReviewMove::NextWord => cursor.next_word(),
        ReviewMove::PrevWord => cursor.prev_word(),
        ReviewMove::CurrentLine => Some(cursor.current_line()),
        ReviewMove::Top => Some(cursor.top_of_text()),
        ReviewMove::Bottom => Some(cursor.bottom_of_text()),
        ReviewMove::NextParagraph => Some(cursor.next_paragraph()),
        ReviewMove::PrevParagraph => Some(cursor.prev_paragraph()),
        ReviewMove::NextSentence => Some(cursor.next_sentence()),
        ReviewMove::PrevSentence => Some(cursor.prev_sentence()),
        ReviewMove::NextChar => cursor.next_char(),
        ReviewMove::PrevChar => cursor.prev_char(),
    };
    let pos = format!(
        "char {} of {}",
        cursor.char_index(),
        cursor.text().chars().count()
    );
    (text, pos)
}

/// The action whose configured chord names a lens (for the "last action" line).
fn action_to_lens_action(lens: Lens) -> Action {
    match lens {
        Lens::SayAll => Action::SayAll,
        Lens::WindowTitle => Action::WindowTitle,
        Lens::Elements => Action::Elements,
        Lens::ReadWindow => Action::ReadWindow,
        Lens::Headings => Action::Headings,
        Lens::Links => Action::Elements,
        Lens::Buttons => Action::Buttons,
        Lens::Fields => Action::FormFields,
        Lens::Tables => Action::Tables,
        Lens::EditFields => Action::EditFields,
        Lens::Graphic => Action::Graphic,
        Lens::Lists => Action::Lists,
        Lens::ActiveItem => Action::ActiveItem,
    }
}

/// A short clipping of `t` for the status line.
fn short(t: &str, max: usize) -> String {
    let t = t.trim().replace('\n', " ");
    if t.chars().count() <= max {
        t
    } else {
        let cut: String = t.chars().take(max).collect();
        format!("{cut}…")
    }
}

/// `Leader+Space,H` — the layered-command help text, generated from the
/// effective bindings.
fn layered_help_text(bindings: &BindingSet) -> String {
    let mut out = String::from("Layered commands. Press Leader plus Space, then: ");
    let mut any = false;
    for (chord, _action, what) in bindings.rows() {
        if let Some((first, second)) = chord.split_once(',') {
            if first.eq_ignore_ascii_case("Leader+Space") {
                out.push_str(&format!("{second}: {what}. "));
                any = true;
            }
        }
    }
    if !any {
        out.push_str("(no layered commands are bound)");
    }
    out
}

/// The path of the config file that Save writes (the same one `Config::load`
/// reads by default).
fn config_path() -> Option<PathBuf> {
    Some(Config::default_path())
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
        let bindings = cfg.bindings();
        let chord_edits = Action::ALL
            .iter()
            .map(|a| (*a, bindings.chord_text(*a)))
            .collect();
        let speech_rate = cfg.speech_rate;
        // Cue setup from the config before `cfg` is moved into the struct.
        let cue_volume = cfg.cue_volume.clamp(0.0, 1.0);
        let cue_player = cues::CuePlayer::new(cfg.cues, verbose);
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
            keys: LeaderKey::with_bindings(&bindings),
            bindings,
            chord_edits,
            chord_errors: Vec::new(),
            speech_rate,
            review: ReviewCursor::new(),
            review_text: String::new(),
            job_gen: 0,
            save_status: String::new(),
            open_shortcuts: false,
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
            speak_gen: Arc::new(Mutex::new(0)),
            cues: cue_player,
            cue_volume,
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
        let speak_gen = Arc::clone(&self.speak_gen);
        let cache = Arc::clone(&self.cache);
        let auto_read = Arc::clone(&self.auto_read);
        let speech_on = Arc::clone(&self.speech_on);
        let cues = self.cues.clone();
        let ctx = ctx.clone();

        let handle = std::thread::spawn(move || {
            observer_loop(
                cfg, verbose, &tx, &child_slot, &speak_gen, &cache, auto_read, speech_on, &cues,
                &stop, &ctx,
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

    /// Start a job. A new job always wins: any job already running is
    /// superseded (its late messages are dropped by generation) and its speech
    /// is killed first, so the new command never waits behind a stale one and
    /// two voices never overlap.
    fn start(&mut self, job: Job, ctx: &Context) {
        self.job_gen = self.job_gen.wrapping_add(1);
        let gen = self.job_gen;
        bump_speech_gen(&self.speak_gen);
        let speech_gen = current_speech_gen(&self.speak_gen);
        self.busy = true;
        self.status = job.status_text();

        let cfg = self.effective_config();
        let verbose = self.verbose;
        let speak = self.speech_on.load(Ordering::SeqCst);
        let rate = tts::effective_rate(self.speech_rate);
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let speak_gen = Arc::clone(&self.speak_gen);
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            // Order: kill whatever was speaking first (the UI already did it
            // for dispatched commands; this closes the race for button paths).
            kill_slot(&child_slot);
            let status_send = |s: String| {
                let _ = tx.send(WorkerMsg::JobMsg {
                    gen,
                    msg: Box::new(WorkerMsg::Status(s)),
                });
            };
            let result = run_job(
                &job, &cfg, verbose, speak, rate, speech_gen, &tx, &child_slot, &speak_gen,
                &status_send,
            );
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
            let _ = tx.send(WorkerMsg::JobMsg {
                gen,
                msg: Box::new(done),
            });
            ctx.request_repaint();
        });
    }

    /// Best-effort stop of the speech child process.
    ///
    /// The mutex is held only to take the child out of the slot; the `kill()`
    /// and `wait()` happen OUTSIDE the lock, so a worker thread polling the
    /// slot (`wait_or_stop`) can never be blocked by us.
    fn stop_speaking(&mut self) {
        let (child, speech_bumped) = self.take_speech();
        // Invalidate any speech thread that has not spawned its child yet.
        if speech_bumped {
            bump_speech_gen(&self.speak_gen);
        }
        match child {
            Some(child) => {
                kill_child(child);
                self.status = "speech stopped".to_string();
            }
            None => {
                self.status = "not speaking".to_string();
            }
        }
    }

    /// Audible feedback for a state toggle: the cue is chosen from the new
    /// state (ON = rising, OFF = falling). This is the ONE call site shared by
    /// the keyboard/leader dispatch and the GUI checkboxes, so every path
    /// plays exactly one cue. Non-blocking: `CuePlayer::play` only enqueues;
    /// cues are off (silent no-op) when `cues = false`, under `--mock`, or
    /// when no audio player exists.
    fn cue(&self, on_cue: usize, off_cue: usize, on: bool) {
        if !self.cfg.cues {
            return;
        }
        self.cues.play(cues::for_toggle(on, on_cue, off_cue), self.cue_volume);
    }

    /// The "speech" toggle cue (rising = on, falling = off).
    fn cue_speech(&self, on: bool) {
        self.cue(cues::SPEECH_ON, cues::SPEECH_OFF, on);
    }

    /// The "quick-key mode" toggle cue.
    fn cue_quick_keys(&self, on: bool) {
        self.cue(cues::QUICK_KEYS_ON, cues::QUICK_KEYS_OFF, on);
    }

    /// The "auto-read changes" toggle cue.
    fn cue_auto_read(&self, on: bool) {
        self.cue(cues::AUTO_READ_ON, cues::AUTO_READ_OFF, on);
    }

    /// The soft "leader / layered mode armed" blip.
    fn cue_layer(&self) {
        if self.cfg.cues {
            self.cues.play(cues::LAYER_ON, self.cue_volume);
        }
    }

    /// Take the speech child out of the slot and bump the speech generation
    /// **while the slot mutex is held**, so an older job thread can never
    /// spawn stale speech behind the UI thread's back. The `kill()`/`wait()`
    /// still happen outside the lock: the mutex is never held across a
    /// potentially slow operation.
    fn take_speech(&mut self) -> (Option<std::process::Child>, bool) {
        match self.speak_child.lock() {
            Ok(mut guard) => {
                let child = guard.take();
                if let Ok(mut g) = self.speak_gen.lock() {
                    *g = g.wrapping_add(1);
                }
                (child, true)
            }
            Err(_) => (None, false),
        }
    }

    /// Stop the current speech *before* starting a new command, so two voices
    /// never overlap. Returns `true` when something was actually killed.
    ///
    /// Called at the top of every dispatched read/command (request: "doesnt
    /// auto stop when i click a different key command").
    fn preempt_speech(&mut self) -> bool {
        let (child, _) = self.take_speech();
        match child {
            Some(child) => {
                kill_child(child);
                true
            }
            None => false,
        }
    }

    /// Re-parse the editable chord texts and apply them to the state machine.
    /// Invalid chords are reported (and keep the previous/default binding).
    fn apply_chord_edits(&mut self) {
        let mut pairs = Vec::new();
        self.chord_errors.clear();
        for (action, text) in &self.chord_edits {
            match lens::validate_chord(text) {
                Ok(()) => pairs.push((action.name().to_string(), text.clone())),
                Err(e) => {
                    self.chord_errors.push(format!("{} = {:?}: {e}", action.name(), text));
                    // Keep the previous binding for this action.
                    if let Some(prev) = self.bindings.get(*action) {
                        pairs.push((action.name().to_string(), prev.render()));
                    }
                }
            }
        }
        self.bindings = BindingSet::from_pairs(&pairs);
        self.keys.load(&self.bindings);
    }

    /// Write the current configuration (fields + keybinds) to the config file.
    fn save_config(&mut self) {
        let path = match config_path() {
            Some(p) => p,
            None => {
                self.save_status = "could not determine a config path".to_string();
                return;
            }
        };
        let mut cfg = self.effective_config();
        cfg.speech_rate = self.speech_rate;
        cfg.keybinds = self
            .bindings
            .rows()
            .into_iter()
            .map(|(chord, a, _)| (a.name().to_string(), chord))
            .collect();
        let mut text = cfg.render();
        text.push('\n');
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                self.cfg = cfg;
                self.save_status = format!("saved {}", path.display());
            }
            Err(e) => {
                self.save_status = format!("could not save {}: {e}", path.display());
            }
        }
    }

    /// Raise the app window (JAWS "Jaws window" equivalent): there is no
    /// separate JAWS window, so this focuses our own and opens the accelerator
    /// section.
    fn raise_window(&mut self, ctx: &Context) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        self.open_shortcuts = true;
        self.last_action = "open the app window".to_string();
        self.status = "Local Screen Reader window — shortcuts panel opened".to_string();
    }

    /// Speak a short text through the normal job path (killing old speech
    /// first), or just show it when speech is off.
    fn say(&mut self, text: &str, ctx: &Context) {
        let text = text.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.description = text.clone();
        if !self.speech_on.load(Ordering::SeqCst) {
            self.status = format!("speech off: {text}");
            return;
        }
        self.preempt_speech();
        self.start(Job::SpeakText(text), ctx);
    }

    /// Answer one lens "cache-first": capture the screen, hash it, and serve
    /// from the always-on observer's cache if it has a record for (or near)
    /// that hash — instant, no model call. On a cache miss, fall back to the
    /// full capture → describe → speak job.
    fn start_cached_lens(&mut self, lens: Lens, ctx: &Context) {
        // A new command always pre-empts whatever is speaking right now.
        self.preempt_speech();
        self.job_gen = self.job_gen.wrapping_add(1);
        let gen = self.job_gen;
        bump_speech_gen(&self.speak_gen);
        let speech_gen = current_speech_gen(&self.speak_gen);

        let cfg = self.effective_config();
        let verbose = self.verbose;
        let speak = self.speech_on.load(Ordering::SeqCst);
        let rate = tts::effective_rate(self.speech_rate);
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let speak_gen = Arc::clone(&self.speak_gen);
        let cache = Arc::clone(&self.cache);
        let ctx = ctx.clone();

        self.busy = true;
        self.status = format!("{}: reading screen…", lens.name());

        std::thread::spawn(move || {
            let send = |msg: WorkerMsg| {
                let _ = tx.send(WorkerMsg::JobMsg {
                    gen,
                    msg: Box::new(msg),
                });
            };
            // 1) Fast path: the observer already described this screen.
            if let Ok(png) = capture::capture_primary_screen_png() {
                if let Some(hash) = lens::screen_hash(&png) {
                    if let Ok(c) = cache.lock() {
                        if let Some(rec) = c.best_for(hash).cloned() {
                            let text = lens_text(&lens, &rec);
                            send(WorkerMsg::Description(text.clone()));
                            // The review cursor follows the newest screen.
                            send(WorkerMsg::ReviewText(review::review_text(&rec)));
                            send(WorkerMsg::Status(format!(
                                "{}: from cache (kind: {}, source: {})",
                                lens.name(),
                                if rec.kind.is_empty() { "—" } else { &rec.kind },
                                rec.source.label()
                            )));
                            if speak && !text.is_empty() {
                                send(WorkerMsg::Status(format!("{}: speaking…", lens.name())));
                                let outcome = speak_with_slot(
                                    &text, verbose, rate, speech_gen, &child_slot, &speak_gen,
                                );
                                send(WorkerMsg::Done {
                                    status: format!(
                                        "{}: {}",
                                        lens.name(),
                                        outcome.warning.unwrap_or_else(|| "spoke (cached)".into())
                                    ),
                                    warning: None,
                                });
                            } else {
                                send(WorkerMsg::Done {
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
                let _ = tx.send(WorkerMsg::JobMsg {
                    gen,
                    msg: Box::new(WorkerMsg::Status(s)),
                });
            };
            let result = run_job(
                &Job::Lens(lens), &cfg, verbose, speak, rate, speech_gen, &tx, &child_slot,
                &speak_gen, &status_send,
            );
            let done = match result {
                Ok((status, warning)) => WorkerMsg::Done { status, warning },
                Err(e) => WorkerMsg::Done {
                    status: format!("error: {e:#}"),
                    warning: None,
                },
            };
            let _ = tx.send(WorkerMsg::JobMsg {
                gen,
                msg: Box::new(done),
            });
            ctx.request_repaint();
        });
    }

    /// Poll the worker channel and fold messages into UI state.
    fn drain_messages(&mut self, ctx: &Context) -> bool {
        let mut any = false;
        while let Ok(msg) = self.rx.try_recv() {
            any = true;
            match msg {
                WorkerMsg::JobMsg { gen, msg } => {
                    // Messages from a superseded job are dropped: a new command
                    // pre-empted that job and must not be overwritten by it.
                    if gen == self.job_gen {
                        self.apply_worker_msg(*msg, ctx);
                    }
                }
                other => self.apply_worker_msg(other, ctx),
            }
        }
        any
    }

    /// Fold one worker message into UI state.
    fn apply_worker_msg(&mut self, msg: WorkerMsg, ctx: &Context) {
        match msg {
            WorkerMsg::Status(s) => self.status = s,
            WorkerMsg::Description(d) => self.description = d,
            WorkerMsg::CacheUpdated(d) => self.description = d,
            WorkerMsg::ReviewText(text) => {
                if text != self.review_text {
                    self.review_text = text.clone();
                    self.review.set_text(&text);
                }
            }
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
            WorkerMsg::JobMsg { gen, msg } => {
                if gen == self.job_gen {
                    self.apply_worker_msg(*msg, ctx);
                }
            }
        }
    }

    /// Feed one key through the leader-key / layered state machine and act on
    /// the result.
    ///
    /// This is the single dispatch point for BOTH key paths: the global
    /// listener (`WorkerMsg::GlobalKey`) and the in-window egui keys
    /// (`handle_keys`). Behaviour is therefore identical whether the app window
    /// has focus or another app is frontmost.
    fn feed_key_event(&mut self, ev: KeyEvent, ctx: &Context) {
        let action = self.keys.feed(ev, Instant::now());
        match action {
            KeyAction::LeaderArmed => {
                self.cue_layer();
                self.last_action = "leader (Insert/Caps Lock)".to_string();
                self.status =
                    "leader armed — press a command key, or Space for the layered commands".into();
            }
            KeyAction::LayerArmed => {
                self.cue_layer();
                self.last_action = "layered prefix (Leader+Space)".to_string();
                self.status = format!("layered mode — press a key ({})", Action::layered_help());
            }
            KeyAction::Read(lens) => {
                let chord = self.bindings.chord_text(action_to_lens_action(lens));
                self.last_action = format!("{} — {chord}", lens.name());
                self.start_cached_lens(lens, ctx);
            }
            KeyAction::Command(a) => self.run_action(a, ctx),
            KeyAction::QuickKeysOff => {
                self.cue_quick_keys(false);
                self.last_action = "leave quick-key mode".to_string();
                self.status = "quick keys off — letters type normally again".to_string();
            }
            KeyAction::None => {}
        }
    }

    /// Run one non-read command.
    fn run_action(&mut self, a: Action, ctx: &Context) {
        self.last_action = format!("{} — {}", a.description(), self.bindings.chord_text(a));
        match a {
            Action::QuickKeys => {
                let on = !self.keys.quick_keys();
                self.keys.set_quick_keys(on);
                self.cue_quick_keys(on);
                self.status = if on {
                    Action::quick_key_help().to_string()
                } else {
                    "quick keys off — letters type normally again".to_string()
                };
            }
            Action::StopSpeech => {
                // Bare Ctrl: stop the voice, no new read.
                self.stop_speaking();
            }
            Action::ToggleSpeech | Action::SpeechToggle => {
                let on = !self.speech_on.load(Ordering::SeqCst);
                self.speech_on.store(on, Ordering::SeqCst);
                if !on {
                    // Pre-empts *speech* only: the cue player is a separate
                    // slot, so the falling "speech off" cue is not cancelled.
                    self.preempt_speech();
                }
                self.cue_speech(on);
                self.status = if on {
                    "speech on".to_string()
                } else {
                    "speech off (descriptions still update)".to_string()
                };
            }
            Action::SpeechRate | Action::ChangeSpeechRate | Action::AdjustSpeechRate => {
                self.cycle_speech_rate(ctx, 1);
            }
            Action::RateOption1 => self.set_rate_option(1, ctx),
            Action::RateOption2 => self.set_rate_option(2, ctx),
            Action::RateOption3 => self.set_rate_option(3, ctx),
            Action::RateOption4 => self.set_rate_option(4, ctx),
            Action::RateOption5 => self.set_rate_option(5, ctx),
            Action::RefreshScreen => {
                // Force a fresh capture + describe even when the cache has a
                // record for the current screen: drop the record first.
                if let Ok(mut c) = self.cache.lock() {
                    *c = ScreenCache::new();
                }
                self.status = "refreshing the screen…".to_string();
                self.start_cached_lens(Lens::SayAll, ctx);
            }
            Action::AppWindow | Action::SettingsCenter | Action::OptionsMenu => {
                // There is no separate settings window: the app window IS the
                // settings center, so raise it and open the shortcuts panel.
                self.raise_window(ctx);
            }
            Action::Hotkeys | Action::Help | Action::AppKeystrokes => {
                let help = self.bindings.help_text();
                self.say(&help, ctx);
            }
            Action::LayeredHelp => {
                let help = layered_help_text(&self.bindings);
                self.say(&help, ctx);
            }
            Action::Quit => {
                self.request_quit = true;
            }
            // --- text review over the cached screen ---------------------
            Action::NextWord => self.review_move(ctx, ReviewMove::NextWord),
            Action::PreviousWord => self.review_move(ctx, ReviewMove::PrevWord),
            Action::CurrentLine => self.review_move(ctx, ReviewMove::CurrentLine),
            Action::TopOfPage | Action::TopOfDocument => self.review_move(ctx, ReviewMove::Top),
            Action::BottomOfPage | Action::BottomOfDocument => {
                self.review_move(ctx, ReviewMove::Bottom)
            }
            Action::NextWordDoc => self.review_move(ctx, ReviewMove::NextWord),
            Action::PreviousWordDoc => self.review_move(ctx, ReviewMove::PrevWord),
            Action::NextParagraph => self.review_move(ctx, ReviewMove::NextParagraph),
            Action::PreviousParagraph => self.review_move(ctx, ReviewMove::PrevParagraph),
            Action::NextCharacter => self.review_move(ctx, ReviewMove::NextChar),
            Action::PreviousCharacter => self.review_move(ctx, ReviewMove::PrevChar),
            Action::NextSentence => self.review_move(ctx, ReviewMove::NextSentence),
            Action::PreviousSentence => self.review_move(ctx, ReviewMove::PrevSentence),
            Action::TableCell => {
                let cell = self
                    .cache
                    .lock()
                    .ok()
                    .and_then(|c| c.latest().and_then(review::current_table_cell));
                match cell {
                    Some(text) => {
                        self.last_action = format!("table cell — {text}");
                        self.say(&text, ctx);
                    }
                    None => {
                        self.status = "(no table on this screen)".to_string();
                    }
                }
            }
            Action::TableMoveUp | Action::TableMoveDown => {
                // Best effort: the tables list is the only table structure a
                // screen-capture reader has.
                self.speak_latest_list("tables", ctx);
            }
            Action::TableMoveLeft | Action::TableMoveRight => {
                self.speak_latest_list("tables", ctx);
            }
            // --- reads ------------------------------------------------
            Action::SayAll => self.start_cached_lens(Lens::SayAll, ctx),
            Action::WindowTitle => self.start_cached_lens(Lens::WindowTitle, ctx),
            Action::ReadWindow => self.start_cached_lens(Lens::ReadWindow, ctx),
            Action::ActiveItem => self.start_cached_lens(Lens::ActiveItem, ctx),
            Action::Elements => self.start_cached_lens(Lens::Elements, ctx),
            Action::Headings | Action::PrevHeadings => self.start_cached_lens(Lens::Headings, ctx),
            Action::Buttons => self.start_cached_lens(Lens::Buttons, ctx),
            Action::FormFields => self.start_cached_lens(Lens::Fields, ctx),
            Action::EditFields | Action::PrevFields => {
                self.start_cached_lens(Lens::EditFields, ctx)
            }
            Action::Tables => self.start_cached_lens(Lens::Tables, ctx),
            Action::Graphic => self.start_cached_lens(Lens::Graphic, ctx),
            Action::Lists => self.start_cached_lens(Lens::Lists, ctx),
            Action::QuickKeysOff => {
                let was_on = self.keys.quick_keys();
                self.keys.set_quick_keys(false);
                if was_on {
                    self.cue_quick_keys(false);
                }
                self.status = "quick keys off".to_string();
            }
        }
    }

    /// Cycle the speech rate by `step` positions through [`config::SPEECH_RATES`]
    /// and announce the new rate ("rate 200").
    fn cycle_speech_rate(&mut self, ctx: &Context, step: i32) {
        let rates = crate::config::SPEECH_RATES;
        let cur = self.speech_rate;
        let pos = rates.iter().position(|r| *r == cur).unwrap_or(2) as i32;
        let n = rates.len() as i32;
        let next = ((pos + step).rem_euclid(n)) as usize;
        self.speech_rate = rates[next];
        self.cfg.speech_rate = self.speech_rate;
        let msg = format!("rate {}", self.speech_rate);
        self.status = format!("{msg} wpm");
        self.last_action = msg.clone();
        self.say(&msg, ctx);
    }

    /// `Leader+Space,1..5`: pick the n-th rate option and announce it.
    fn set_rate_option(&mut self, n: u32, ctx: &Context) {
        let rates = crate::config::SPEECH_RATES;
        let idx = (n as usize).saturating_sub(1).min(rates.len() - 1);
        self.speech_rate = rates[idx];
        self.cfg.speech_rate = self.speech_rate;
        let msg = format!("rate {}", self.speech_rate);
        self.status = format!("{msg} wpm");
        self.last_action = msg.clone();
        self.say(&msg, ctx);
    }

    /// Speak the newest cached list of a kind (best effort for table movement).
    fn speak_latest_list(&mut self, kind: &str, ctx: &Context) {
        let list = self.cache.lock().ok().and_then(|c| {
            c.latest().map(|r| match kind {
                "tables" => r.tables.join("; "),
                "links" => r.links.join("; "),
                _ => String::new(),
            })
        });
        let text = list
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| format!("(no {kind} on this screen)"));
        self.say(&text, ctx);
    }

    /// Move the review cursor over the cached screen text and speak the new
    /// position. When there is no cached text yet, fall back to the lens job.
    fn review_move(&mut self, ctx: &Context, mv: ReviewMove) {
        if self.review_text.trim().is_empty() {
            // No described screen yet: fall back to the existing lens job so
            // the command still produces speech.
            self.status = "no cached screen text — reading the screen instead".to_string();
            self.start_cached_lens(Lens::SayAll, ctx);
            return;
        }
        let (text, pos) = review_step(&mut self.review, mv);
        match text {
            Some(t) if !t.trim().is_empty() => {
                self.last_action = format!("review — {pos}");
                self.say(&t, ctx);
            }
            _ => {
                self.status = "end of the cached screen text".to_string();
            }
        }
    }

    /// The pre-egui version of `review_move`, kept for tests.
    #[cfg(test)]
    fn review_move_text(&mut self, mv: ReviewMove) -> Option<String> {
        review_step(&mut self.review, mv).0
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
        // Key presses with their modifiers. Repeats are ignored (a held key
        // must not re-trigger a command), and so are Cmd/Ctrl chords that the
        // bindings do not use (the state machine only matches bound chords, so
        // Ctrl+C / Cmd+V still reach the app's own text fields).
        let pressed: Vec<KeyEvent> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        repeat: false,
                        modifiers,
                        ..
                    } => key_to_event_with(*key, *modifiers),
                    _ => None,
                })
                .collect()
        });

        if pressed.is_empty() {
            return;
        }

        let ctx = ctx.clone();
        for ev in pressed {
            self.feed_key_event(ev, &ctx);
        }
    }
}

/// Map an egui key to the state machine's [`KeyEvent`].
///
/// Keys the shortcuts don't use return `None`, which does NOT disarm a pending
/// leader any more (the state machine resets on any unbound key), but keeps
/// ordinary typing out of the dispatcher.
fn key_to_event_with(key: Key, modifiers: egui::Modifiers) -> Option<KeyEvent> {
    use crate::lens::Key as Lk;
    // Cmd/Super and the "command" modifier are never shortcut prefixes: an
    // event carrying them is left alone entirely (text editing, OS shortcuts).
    if modifiers.command && !modifiers.ctrl {
        return None;
    }
    let mods = Mods {
        shift: modifiers.shift,
        ctrl: modifiers.ctrl,
        alt: modifiers.alt,
    };
    // The leader key itself.
    if matches!(key, Key::Insert | Key::CapsLock) {
        return Some(KeyEvent {
            key: None,
            mods,
            leader: true,
        });
    }
    let k = match key {
        Key::ArrowUp => Lk::Up,
        Key::ArrowDown => Lk::Down,
        Key::ArrowLeft => Lk::Left,
        Key::ArrowRight => Lk::Right,
        Key::PageUp => Lk::PageUp,
        Key::PageDown => Lk::PageDown,
        Key::Home => Lk::Home,
        Key::End => Lk::End,
        Key::Tab => Lk::Tab,
        Key::Space => Lk::Space,
        Key::Escape => Lk::Escape,
        Key::Enter => Lk::Enter,
        Key::Delete => Lk::Delete,
        Key::F1 => Lk::F(1),
        Key::F2 => Lk::F(2),
        Key::F3 => Lk::F(3),
        Key::F4 => Lk::F(4),
        Key::F5 => Lk::F(5),
        Key::F6 => Lk::F(6),
        Key::F7 => Lk::F(7),
        Key::F8 => Lk::F(8),
        Key::F9 => Lk::F(9),
        Key::F10 => Lk::F(10),
        Key::F11 => Lk::F(11),
        Key::F12 => Lk::F(12),
        // Letters and digits: `Key::A`, `Key::Num0`, ...
        Key::A => Lk::Char('a'),
        Key::B => Lk::Char('b'),
        Key::C => Lk::Char('c'),
        Key::D => Lk::Char('d'),
        Key::E => Lk::Char('e'),
        Key::F => Lk::Char('f'),
        Key::G => Lk::Char('g'),
        Key::H => Lk::Char('h'),
        Key::I => Lk::Char('i'),
        Key::J => Lk::Char('j'),
        Key::K => Lk::Char('k'),
        Key::L => Lk::Char('l'),
        Key::M => Lk::Char('m'),
        Key::N => Lk::Char('n'),
        Key::O => Lk::Char('o'),
        Key::P => Lk::Char('p'),
        Key::Q => Lk::Char('q'),
        Key::R => Lk::Char('r'),
        Key::S => Lk::Char('s'),
        Key::T => Lk::Char('t'),
        Key::U => Lk::Char('u'),
        Key::V => Lk::Char('v'),
        Key::W => Lk::Char('w'),
        Key::X => Lk::Char('x'),
        Key::Y => Lk::Char('y'),
        Key::Z => Lk::Char('z'),
        Key::Num0 => Lk::Char('0'),
        Key::Num1 => Lk::Char('1'),
        Key::Num2 => Lk::Char('2'),
        Key::Num3 => Lk::Char('3'),
        Key::Num4 => Lk::Char('4'),
        Key::Num5 => Lk::Char('5'),
        Key::Num6 => Lk::Char('6'),
        Key::Num7 => Lk::Char('7'),
        Key::Num8 => Lk::Char('8'),
        Key::Num9 => Lk::Char('9'),
        _ => return None,
    };
    Some(KeyEvent::new(mods, Some(k)))
}

/// Convenience for tests: map a bare egui key (no modifiers).
#[cfg(test)]
fn key_to_event(key: Key) -> Option<KeyEvent> {
    key_to_event_with(key, egui::Modifiers::NONE)
}

/// The always-on observer loop: capture → hash → (on change) System One
/// classify + structured VLM describe → cache → (if auto-read) speak.
///
/// Runs off the UI thread for the whole life of the app; polls [`OBSERVER_POLL`]
/// so a screen change is picked up within ~300 ms and described immediately —
/// there is no fixed interval gate. `speech_on` / `auto_read` are read fresh
/// each pass so the user's toggles apply live.
///
/// `cues` is the shared cue player: when a new screen is auto-read the soft
/// "new screen" tick plays (if `cue_auto_read` is on; the player itself
/// throttles it to ~one per second, so a scrolling page cannot machine-gun
/// it).
#[allow(clippy::too_many_arguments)]
fn observer_loop(
    cfg: Config,
    verbose: bool,
    tx: &Sender<WorkerMsg>,
    child_slot: &Arc<Mutex<Option<std::process::Child>>>,
    speak_gen: &Arc<Mutex<u64>>,
    cache: &Arc<Mutex<ScreenCache>>,
    auto_read: Arc<AtomicBool>,
    speech_on: Arc<AtomicBool>,
    cues: &cues::CuePlayer,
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
        // Let the review cursor follow the screen that was just described.
        if let Ok(c) = cache.lock() {
            if let Some(rec) = c.latest() {
                let _ = tx.send(WorkerMsg::ReviewText(review::review_text(rec)));
            }
        }

        if auto_read.load(Ordering::SeqCst) && speech_on.load(Ordering::SeqCst) {
            if !screen.summary.trim().is_empty() {
                // Soft "a new screen was announced" tick (config `cue_auto_read`,
                // throttled inside the player to ~1 per second).
                if cfg.cue_auto_read {
                    cues.play_auto_read_tick(cfg.cue_volume.clamp(0.0, 1.0));
                }
                let _ = tx.send(WorkerMsg::Status("speaking…".to_string()));
                let outcome = speak_with_slot(
                    &screen.summary,
                    verbose,
                    tts::effective_rate(cfg.speech_rate),
                    current_speech_gen(speak_gen),
                    child_slot,
                    speak_gen,
                );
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
#[allow(clippy::too_many_arguments)]
fn run_job(
    job: &Job,
    cfg: &Config,
    verbose: bool,
    speak: bool,
    rate: u32,
    gen: u64,
    tx: &Sender<WorkerMsg>,
    child_slot: &Arc<Mutex<Option<std::process::Child>>>,
    speak_gen: &Arc<Mutex<u64>>,
    status: &dyn Fn(String),
) -> anyhow::Result<(String, Option<String>)> {
    let send = |msg: WorkerMsg| {
        let _ = tx.send(WorkerMsg::JobMsg {
            gen,
            msg: Box::new(msg),
        });
    };
    let description = match job {
        Job::Mock => {
            if verbose {
                eprintln!("[verbose] gui: mock mode");
            }
            MOCK_DESCRIPTION.to_string()
        }
        Job::SpeakText(text) => {
            // Nothing to compute: just speak it. No Description message is sent
            // (the UI already shows the same text).
            if !speak {
                return Ok((format!("{}: finished (speech off)", job.label()), None));
            }
            status("speaking…".to_string());
            let outcome = speak_with_slot(text, verbose, rate, gen, child_slot, speak_gen);
            let line = match outcome.warning {
                Some(w) => format!("{}: {w}", job.label()),
                None => format!(
                    "{}: spoke via {}",
                    job.label(),
                    outcome.engine.unwrap_or_else(|| "tts".to_string())
                ),
            };
            return Ok((line, None));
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

    send(WorkerMsg::Description(description.clone()));

    if !speak {
        return Ok((
            format!("{}: finished (speech off)", job.label()),
            None,
        ));
    }

    status(format!("{}: speaking…", job.label()));
    let outcome = speak_with_slot(&description, verbose, rate, gen, child_slot, speak_gen);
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

/// Kill a speech child process and reap it (best effort). Never called while
/// the speech-slot mutex is held.
fn kill_child(mut child: std::process::Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Bump the speech generation (invalidates speech that has not started yet).
fn bump_speech_gen(gen: &Arc<Mutex<u64>>) {
    if let Ok(mut g) = gen.lock() {
        *g = g.wrapping_add(1);
    }
}

/// Is the speech generation still `want` (no stop/pre-empt since)?
fn speech_gen_ok(gen: &Arc<Mutex<u64>>, want: u64) -> bool {
    match gen.lock() {
        Ok(g) => *g == want,
        Err(_) => false,
    }
}

/// The current speech generation.
fn current_speech_gen(gen: &Arc<Mutex<u64>>) -> u64 {
    match gen.lock() {
        Ok(g) => *g,
        Err(_) => 0,
    }
}

/// Kill whatever child process is currently in the speech slot (used before a
/// new job starts, so two voices never overlap).
fn kill_slot(slot: &Arc<Mutex<Option<std::process::Child>>>) {
    let child = match slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(_) => return,
    };
    if let Some(child) = child {
        kill_child(child);
    }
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
    speak_gen: &Arc<Mutex<u64>>,
    want_gen: u64,
    child: std::process::Child,
) -> std::io::Result<Option<std::process::ExitStatus>> {
    {
        // Publish and re-check the generation under the same lock: if a
        // pre-empt happened before this point, the child is refused here (and
        // killed by the caller) rather than winning a race with the stopper.
        let mut guard = slot.lock().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::Other, "speech slot poisoned")
        })?;
        let gen = speak_gen
            .lock()
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "speech gen poisoned"))?;
        if *gen != want_gen {
            drop(gen);
            drop(guard);
            return Ok(None);
        }
        drop(gen);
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
    rate: u32,
    _gen: u64,
    slot: &Arc<Mutex<Option<std::process::Child>>>,
    speak_gen: &Arc<Mutex<u64>>,
) -> tts::SpeakOutcome {
    let text = text.trim();
    if text.is_empty() {
        return tts::SpeakOutcome {
            engine: None,
            spoke: false,
            warning: Some("nothing to speak (empty description)".into()),
        };
    }

    // A stop/pre-empt happened while the text was being produced: do not
    // start speaking stale text at all.
    if !speech_gen_ok(speak_gen, _gen) {
        return tts::SpeakOutcome {
            engine: None,
            spoke: false,
            warning: Some("speech stopped".into()),
        };
    }

    let Some(engine) = tts::detect_at(rate) else {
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
        "say" => {
            // macOS: `say -r <wpm> <text>` — the rate comes from the config
            // (Leader+Space,R cycles it).
            cmd.args(&tts::say_rate_args(rate)).arg(text);
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        "spd-say" => {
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

    // Re-check right before spawning: a pre-empt may have arrived while the
    // arguments were built.
    if !speech_gen_ok(speak_gen, _gen) {
        return tts::SpeakOutcome {
            engine: Some(engine.name),
            spoke: false,
            warning: Some("speech stopped".into()),
        };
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
    let status = match wait_or_stop(slot, speak_gen, _gen, child) {
        Ok(Some(st)) => st,
        Ok(None) => {
            // Either a pre-empt fired before the publish (the child was never
            // stored) or the stopper took it out and killed it.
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
        Lens::EditFields => {
            // Best effort: the editable fields are the form fields AX/VLM saw.
            let edit: Vec<String> = r
                .fields
                .iter()
                .filter(|f| {
                    let l = f.to_ascii_lowercase();
                    l.contains("text") || l.contains("edit") || l.contains("input")
                        || l.contains("search") || l.contains("combo")
                })
                .cloned()
                .collect();
            if edit.is_empty() {
                join_list(r.fields.clone())
            } else {
                join_list(edit)
            }
        }
        Lens::Graphic => {
            let g: Vec<String> = r
                .tables
                .iter()
                .filter(|t| t.to_ascii_lowercase().contains("image") || t.to_ascii_lowercase().contains("graphic"))
                .cloned()
                .collect();
            join_list(g)
        }
        Lens::Lists => {
            let l: Vec<String> = r
                .headings
                .iter()
                .filter(|h| h.to_ascii_lowercase().contains("list"))
                .cloned()
                .collect();
            join_list(l)
        }
        // The active item: the first focused-looking element the record has.
        Lens::ActiveItem => {
            let mut parts = Vec::new();
            parts.extend(r.fields.iter().take(1).cloned());
            parts.extend(r.buttons.iter().take(1).cloned());
            parts.extend(r.links.iter().take(1).cloned());
            if parts.is_empty() {
                "(none on this screen)".to_string()
            } else {
                parts.join("; ")
            }
        }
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
                    let now = !auto;
                    self.auto_read.store(now, Ordering::SeqCst);
                    self.cue_auto_read(now);
                    self.status = if now {
                        "auto-read on: new screens are spoken".to_string()
                    } else {
                        "auto-read off: new screens are cached silently".to_string()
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

        // Collapsible keyboard-shortcut reference + editor, generated from the
        // effective binding map (never a hard-coded duplicate).
        Panel::top("lsr_shortcuts").show(ui, |ui| {
            CollapsingHeader::new("Keyboard shortcuts")
                .default_open(self.open_shortcuts)
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .max_height(280.0)
                        .show(ui, |ui| {
                            Grid::new("shortcut_grid")
                                .num_columns(3)
                                .spacing([12.0, 4.0])
                                .striped(true)
                                .show(ui, |ui| {
                                    ui.label(RichText::new("Action").strong());
                                    ui.label(RichText::new("Chord").strong());
                                    ui.label(RichText::new("Does").strong());
                                    ui.end_row();
                                    for (action, chord_text) in &mut self.chord_edits {
                                        ui.label(action.name());
                                        ui.add(
                                            TextEdit::singleline(chord_text)
                                                .desired_width(170.0)
                                                .hint_text("e.g. Leader+Down"),
                                        );
                                        ui.label(action.description());
                                        ui.end_row();
                                    }
                                });
                        });

                    // Apply / save.
                    ui.horizontal(|ui| {
                        if ui.button("Apply").clicked() {
                            self.apply_chord_edits();
                            self.status = if self.chord_errors.is_empty() {
                                "keybinds applied".to_string()
                            } else {
                                format!("{} chord(s) did not parse", self.chord_errors.len())
                            };
                        }
                        if ui.button("Save config.toml").clicked() {
                            self.apply_chord_edits();
                            self.save_config();
                            self.status = self.save_status.clone();
                        }
                        ui.label(
                            RichText::new(
                                "Chords are case-insensitive. Leader = Insert or Caps Lock; \
                                 layered commands look like Leader+Space,R.",
                            )
                            .small()
                            .weak(),
                        );
                    });
                    if !self.chord_errors.is_empty() {
                        for e in &self.chord_errors {
                            ui.label(
                                RichText::new(format!("⚠ {e}"))
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 140, 60)),
                            );
                        }
                    }
                    ui.label(
                        RichText::new(
                            "The leader key expires after 2 seconds; Leader+Space opens the \
                             layered commands. Shortcuts are ignored while a text field has \
                             focus. Bare Ctrl stops speech.",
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

    fn ev(key: egui::Key) -> KeyEvent {
        key_to_event(key).expect("key should map")
    }

    #[test]
    fn key_mapping_covers_every_shortcut_key() {
        assert_eq!(
            ev(Key::Insert),
            KeyEvent {
                key: None,
                mods: Mods::NONE,
                leader: true
            }
        );
        assert_eq!(
            ev(Key::CapsLock),
            KeyEvent {
                key: None,
                mods: Mods::NONE,
                leader: true
            }
        );
        for (k, want) in [
            (Key::ArrowDown, crate::lens::Key::Down),
            (Key::ArrowUp, crate::lens::Key::Up),
            (Key::ArrowLeft, crate::lens::Key::Left),
            (Key::ArrowRight, crate::lens::Key::Right),
            (Key::PageUp, crate::lens::Key::PageUp),
            (Key::PageDown, crate::lens::Key::PageDown),
            (Key::Home, crate::lens::Key::Home),
            (Key::End, crate::lens::Key::End),
            (Key::Tab, crate::lens::Key::Tab),
            (Key::Space, crate::lens::Key::Space),
            (Key::Escape, crate::lens::Key::Escape),
            (Key::Enter, crate::lens::Key::Enter),
            (Key::Delete, crate::lens::Key::Delete),
            (Key::F1, crate::lens::Key::F(1)),
            (Key::F2, crate::lens::Key::F(2)),
            (Key::F4, crate::lens::Key::F(4)),
            (Key::F6, crate::lens::Key::F(6)),
            (Key::F7, crate::lens::Key::F(7)),
            (Key::T, crate::lens::Key::Char('t')),
            (Key::Q, crate::lens::Key::Char('q')),
            (Key::Num6, crate::lens::Key::Char('6')),
        ] {
            assert_eq!(ev(k), KeyEvent::new(Mods::NONE, Some(want)), "{k:?}");
        }
        assert_eq!(key_to_event(Key::Z), Some(KeyEvent::letter('z')));
    }

    #[test]
    fn modifiers_are_carried_from_egui() {
        let ctrl_home = key_to_event_with(
            Key::Home,
            egui::Modifiers {
                ctrl: true,
                ..egui::Modifiers::NONE
            },
        )
        .unwrap();
        assert_eq!(ctrl_home, KeyEvent::new(Mods { ctrl: true, ..Mods::NONE }, Some(crate::lens::Key::Home)));

        let shift_h = key_to_event_with(
            Key::H,
            egui::Modifiers {
                shift: true,
                ..egui::Modifiers::NONE
            },
        )
        .unwrap();
        assert_eq!(shift_h, KeyEvent::shift('h'));

        // A Cmd (Super) chord is not a shortcut prefix at all.
        assert_eq!(
            key_to_event_with(
                Key::T,
                egui::Modifiers {
                    command: true,
                    ..egui::Modifiers::NONE
                }
            ),
            None
        );
        // ...but Ctrl+C is reported (the state machine ignores unbound chords).
        assert!(key_to_event_with(
            Key::C,
            egui::Modifiers {
                ctrl: true,
                ..egui::Modifiers::NONE
            }
        )
        .is_some());
    }

    #[test]
    fn layered_help_text_is_generated_from_bindings() {
        let bindings = BindingSet::default();
        let help = layered_help_text(&bindings);
        assert!(help.contains("Leader plus Space, then"));
        assert!(help.contains("R: Change the speech rate"));
        assert!(help.contains("P: Settings center"));
        // A set with every layered action re-bound to plain chords has no layer
        // at all, and the help text says so.
        let pairs: Vec<(String, String)> = Action::ALL
            .iter()
            .map(|a| (a.name().to_string(), "Leader+F12".to_string()))
            .collect();
        let none = BindingSet::from_pairs(&pairs);
        assert!(layered_help_text(&none).contains("no layered commands"));
    }

    #[test]
    fn short_clips_long_text() {
        assert_eq!(short("hi", 10), "hi");
        assert_eq!(short("hello world", 5), "hello…");
        assert!(short("a\nb", 10).contains(' '));
    }

    #[test]
    fn lens_text_covers_the_reader_lenses() {
        let mut r = ScreenRecord::default();
        r.title = "Inbox".into();
        r.summary = "An inbox.".into();
        r.headings = vec!["Messages".into()];
        r.links = vec!["Open".into()];
        r.buttons = vec!["Send".into()];
        r.fields = vec!["Search text box".into()];
        r.tables = vec!["Column A | Column B".into()];
        assert_eq!(lens_text(&Lens::SayAll, &r), "An inbox.");
        assert_eq!(lens_text(&Lens::WindowTitle, &r), "Inbox");
        assert_eq!(lens_text(&Lens::Links, &r), "Open");
        assert_eq!(lens_text(&Lens::EditFields, &r), "Search text box");
        assert_eq!(lens_text(&Lens::ActiveItem, &r), "Search text box; Send; Open");
    }

    #[test]
    fn review_step_walks_the_cached_text() {
        let mut c = ReviewCursor::new();
        c.set_text("First line. Second line.\nThird line here.");
        assert_eq!(
            review_step(&mut c, ReviewMove::NextWord).0.as_deref(),
            Some("First")
        );
        // The cursor is now right after "First": the next character is a space.
        assert_eq!(
            review_step(&mut c, ReviewMove::NextChar).0.as_deref(),
            Some(" ")
        );
        // Boundary-based movement: the sentence ends at the next '.', from a
        // mid-sentence cursor the rest of the sentence is read.
        assert_eq!(
            review_step(&mut c, ReviewMove::NextSentence).0.as_deref(),
            Some("line.")
        );
        assert_eq!(
            review_step(&mut c, ReviewMove::CurrentLine).0.as_deref(),
            Some("First line. Second line.")
        );
        assert_eq!(
            review_step(&mut c, ReviewMove::Bottom).0.as_deref(),
            Some("Third line here.")
        );
        assert_eq!(
            review_step(&mut c, ReviewMove::Top).0.as_deref(),
            Some("First line. Second line.")
        );
        // One "paragraph" (text separated by blank lines) here is the whole
        // document, so the forward step returns everything from the cursor.
        assert_eq!(
            review_step(&mut c, ReviewMove::NextParagraph).0.as_deref(),
            Some("First line. Second line.\nThird line here.")
        );
        // A position label is always produced.
        let (_, pos) = review_step(&mut c, ReviewMove::CurrentLine);
        assert!(pos.starts_with("char ") && pos.contains(" of "));
    }

    #[test]
    fn toggle_cues_follow_the_state_and_can_be_switched_off() {
        // on -> XxxOn, off -> XxxOff for every pair the GUI flips.
        assert_eq!(cues::for_toggle(true, cues::SPEECH_ON, cues::SPEECH_OFF), cues::SPEECH_ON);
        assert_eq!(cues::for_toggle(false, cues::SPEECH_ON, cues::SPEECH_OFF), cues::SPEECH_OFF);
        assert_eq!(
            cues::for_toggle(true, cues::QUICK_KEYS_ON, cues::QUICK_KEYS_OFF),
            cues::QUICK_KEYS_ON
        );
        assert_eq!(
            cues::for_toggle(false, cues::QUICK_KEYS_ON, cues::QUICK_KEYS_OFF),
            cues::QUICK_KEYS_OFF
        );
        assert_eq!(
            cues::for_toggle(true, cues::AUTO_READ_ON, cues::AUTO_READ_OFF),
            cues::AUTO_READ_ON
        );
        assert_eq!(
            cues::for_toggle(false, cues::AUTO_READ_ON, cues::AUTO_READ_OFF),
            cues::AUTO_READ_OFF
        );
        // `cues = false` suppresses playback: the App's cue methods gate on
        // `cfg.cues` before touching the player. A disabled player never
        // spawns anything and reports no tick accepted.
        let silent = cues::CuePlayer::new(false, true);
        assert!(!silent.play_auto_read_tick(0.35));
        silent.play(cues::SPEECH_OFF, 0.35); // no player thread, no panic
    }

    #[test]
    fn speech_generation_markers_detect_a_pre_empt() {
        let g = Arc::new(Mutex::new(0u64));
        assert!(speech_gen_ok(&g, 0));
        bump_speech_gen(&g);
        assert!(!speech_gen_ok(&g, 0));
        assert!(speech_gen_ok(&g, 1));
        assert_eq!(current_speech_gen(&g), 1);
    }
}
