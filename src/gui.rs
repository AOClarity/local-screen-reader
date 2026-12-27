//! Native desktop GUI (egui via eframe). Pure Rust, GPU/software drawn —
//! no webview, no Electron/Tauri.
//!
//! The UI thread never blocks: every capture -> describe -> speak job runs on
//! a background thread and reports back over an `std::sync::mpsc` channel that
//! the update loop polls. Results arriving from the worker trigger
//! `ctx.request_repaint()` so the window refreshes without polling.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use crate::capture;
use crate::config::Config;
use crate::tts;
use crate::vlm;

/// Everything the egui widgets need, pulled in from the optional `egui` crate.
use egui::{
    CentralPanel, Context, FontId, Grid, Id, Panel, RichText, ScrollArea, TextEdit,
    ViewportBuilder,
};

/// Stub description used by the Mock button (mirrors `--mock`).
const MOCK_DESCRIPTION: &str = "This is a mock description. \
A page is open on the screen with a heading, a short paragraph, and a blue \
button labeled Continue. (mock mode: no screen capture or model call was made.)";

/// What the worker thread should do.
enum Job {
    /// Capture the primary screen, describe it with the model, speak it.
    ReadScreen,
    /// Load an image file, describe it with the model, speak it.
    DescribeImage(PathBuf),
    /// Speak a stub description (exercises the TTS path only).
    Mock,
}

/// Message sent from the worker thread back to the UI.
enum WorkerMsg {
    Status(String),
    /// A description arrived (shown immediately, speaking still in progress).
    Description(String),
    /// The job finished: final status line + optional warning.
    Done { status: String, warning: Option<String> },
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

    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
    /// Handle to the currently speaking child process, so "Stop Speaking" can
    /// kill it (best effort).
    speak_child: Arc<Mutex<Option<std::process::Child>>>,
}

impl App {
    fn new(cfg: Config, verbose: bool) -> Self {
        let (tx, rx) = channel();
        App {
            base_url: cfg.base_url.clone(),
            model: cfg.model.clone(),
            timeout_text: cfg.timeout_secs.to_string(),
            image_path: String::new(),
            cfg,
            verbose,
            status: "ready".to_string(),
            description: String::new(),
            busy: false,
            tx,
            rx,
            speak_child: Arc::new(Mutex::new(None)),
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
        self.status = match &job {
            Job::ReadScreen => "capturing screen…".to_string(),
            Job::DescribeImage(_) => "loading image…".to_string(),
            Job::Mock => "speaking mock description…".to_string(),
        };

        let cfg = self.effective_config();
        let verbose = self.verbose;
        let tx = self.tx.clone();
        let child_slot = Arc::clone(&self.speak_child);
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let status_send = |s: String| {
                let _ = tx.send(WorkerMsg::Status(s));
            };
            let result = run_job(&job, &cfg, verbose, &tx, &child_slot, &status_send);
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
    fn drain_messages(&mut self) -> bool {
        let mut any = false;
        while let Ok(msg) = self.rx.try_recv() {
            any = true;
            match msg {
                WorkerMsg::Status(s) => self.status = s,
                WorkerMsg::Description(d) => self.description = d,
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
}

/// Run one job on the worker thread. Returns the final status line (and an
/// optional warning), or an error.
fn run_job(
    job: &Job,
    cfg: &Config,
    verbose: bool,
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
        Job::ReadScreen | Job::DescribeImage(_) => {
            let png = match job {
                Job::DescribeImage(path) => {
                    status(format!("loading image {}…", path.display()));
                    if verbose {
                        eprintln!("[verbose] gui: loading image file {}", path.display());
                    }
                    capture::png_bytes_from_file(path)?
                }
                _ => {
                    status("capturing screen…".to_string());
                    if verbose {
                        eprintln!("[verbose] gui: capturing primary screen");
                    }
                    capture::capture_primary_screen_png()?
                }
            };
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
    status("speaking…".to_string());

    let outcome = speak_with_slot(&description, verbose, child_slot);
    let (status_line, warning) = if outcome.spoke {
        (
            format!(
                "spoke via {}",
                outcome.engine.unwrap_or_else(|| "tts".to_string())
            ),
            outcome.warning,
        )
    } else {
        let base = match &outcome.engine {
            Some(e) => format!("tts engine {e} did not speak"),
            None => "no tts engine".to_string(),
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

impl eframe::App for App {
    /// Called before each `ui` pass (also while the window is hidden).
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        // Fold in any worker results; repaint again if something changed.
        if self.drain_messages() {
            ctx.request_repaint();
        }
        if self.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }

    /// Called each time the UI needs repainting.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        Panel::top("lsr_config").show(ui, |ui| {
            ui.add_space(4.0);
            ui.heading("Local Screen Reader");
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
                        self.start(Job::ReadScreen, &ctx);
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

            // Status line.
            ui.label(RichText::new(&self.status).strong());
            ui.add_space(4.0);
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
        Box::new(move |_cc| Ok(Box::new(App::new(cfg, verbose)))),
    )
}
