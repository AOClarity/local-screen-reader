//! local-screen-reader — a local, BYO-model screen reader for blind and
//! low-vision users. Native Rust, no webview, minimal RAM footprint.

mod accessibility;
mod ax_tree;
mod capture;
mod config;
mod daemon;
mod globalkeys;
#[cfg(target_os = "macos")]
mod macos_keys;
#[cfg(feature = "gui")]
mod gui;
mod lens;
mod models;
mod screen_cache;
mod screenshare;
mod structured;
mod systemone;
mod tts;
mod vlm;

use anyhow::{Context, Result};
use clap::Parser;
use std::path::PathBuf;

use config::Config;

/// Stub description used by `--mock`: exercises the print/tts path without
/// capturing the screen or calling a model.
const MOCK_DESCRIPTION: &str = "This is a mock description. \
A page is open on the screen with a heading, a short paragraph, and a blue \
button labeled Continue. (mock mode: no screen capture or model call was made.)";

#[derive(Parser, Debug)]
#[command(
    name = "local-screen-reader",
    version,
    about = "Local, BYO-model screen reader (capture -> describe -> speak)",
    long_about = None
)]
struct Cli {
    /// Capture the primary screen, describe it with the local VLM, and speak it.
    #[arg(long, conflicts_with = "daemon")]
    once: bool,

    /// Describe this image file instead of capturing the screen (headless testing).
    #[arg(long, value_name = "PATH")]
    image: Option<PathBuf>,

    /// Skip capture + model and use a stub description (tests the TTS path).
    #[arg(long)]
    mock: bool,

    /// Print the curated BYO-model catalog and exit.
    #[arg(long)]
    models: bool,

    /// Print the effective configuration and exit.
    #[arg(long)]
    list_config: bool,

    /// Dump the native accessibility tree (macOS AXUIElement) of the
    /// frontmost window as JSON and exit. This is the screen-reader path that
    /// runs before any model call.
    #[arg(long)]
    ax: bool,

    /// Path to config TOML (default: ~/.config/local-screen-reader/config.toml).
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Listen for a global hotkey and run the pipeline on each press.
    #[arg(long, conflicts_with = "once")]
    daemon: bool,

    /// Open the desktop GUI window (default when no action flag is given).
    #[arg(long)]
    gui: bool,

    /// Realtime reading, headless: re-capture the screen every SECS seconds and
    /// describe + speak it only when it actually changed (default 3).
    #[arg(
        long,
        value_name = "SECS",
        num_args = 0..=1,
        default_missing_value = "3",
        conflicts_with = "once"
    )]
    live: Option<u64>,

    /// Verbose diagnostics on stderr.
    #[arg(long, short)]
    verbose: bool,
}

/// Human-readable name of the compiled-in screen capture backend.
fn capture_backend() -> &'static str {
    #[cfg(feature = "capture")]
    {
        "xcap"
    }
    #[cfg(all(not(feature = "capture"), feature = "capture-x11", target_os = "linux"))]
    {
        "x11-xcb"
    }
    #[cfg(not(any(
        feature = "capture",
        all(feature = "capture-x11", target_os = "linux")
    )))]
    {
        "none (rebuild with capture / capture-x11)"
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<()> {
    let cli = Cli::parse();

    if cli.models {
        models::print_catalog();
        return Ok(());
    }

    let (cfg, used_path) = Config::load(cli.config.as_ref())?;

    if cli.list_config {
        println!("# effective configuration");
        println!(
            "# source: {}",
            used_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(defaults; no config file found)".to_string())
        );
        println!("# env overrides: LSR_BASE_URL, LSR_MODEL, LSR_API_KEY, LSR_PROMPT");
        print!("{}", cfg.render());
        println!("# tts engine: {}", tts::engine_summary());
        println!("# capture backend: {}", capture_backend());
        println!("# screen recording permission: {}", screenshare::status_summary());
        println!("# global keybinds: {}", globalkeys::status_summary());
        println!("# accessibility permission: {}", accessibility::status_summary());
        println!("# native accessibility tree: {}", ax_tree::status_summary());
        return Ok(());
    }

    if cli.ax {
        return print_ax_screen(cli.verbose);
    }

    if let Some(secs) = cli.live {
        if secs == 0 {
            anyhow::bail!("--live needs a positive interval in seconds");
        }
        return run_live(&cfg, secs, cli.verbose);
    }

    if cli.daemon {
        return daemon::run_daemon(&cfg, cli.image.as_ref(), cli.mock, cli.verbose);
    }

    if cli.once || cli.image.is_some() || cli.mock {
        return run_pipeline(&cfg, cli.image.as_deref(), cli.mock, cli.verbose);
    }

    // Explicit --gui, or no action flag at all: open the desktop window.
    #[cfg(feature = "gui")]
    {
        let cli_action = cli.once
            || cli.image.is_some()
            || cli.mock
            || cli.daemon
            || cli.live.is_some()
            || cli.ax;
        if cli.gui || !cli_action {
            return gui::run_gui(cfg, cli.verbose)
                .map_err(|e| anyhow::anyhow!("launching the desktop GUI: {e}"));
        }
    }

    // GUI not compiled in: show help.
    use clap::CommandFactory;
    let mut cmd = Cli::command();
    cmd.print_help().ok();
    println!();
    Ok(())
}

/// `--ax`: print the native accessibility tree of the frontmost window as
/// JSON and exit. Proves the AX path works without the GUI (and off macOS it
/// simply reports that AX is unavailable and exits 0).
fn print_ax_screen(verbose: bool) -> Result<()> {
    #[derive(serde::Serialize)]
    struct AxDump<'a> {
        available: bool,
        source: &'a str,
        node_count: usize,
        at_secs: u64,
        screen: Option<serde_json::Value>,
        note: String,
    }

    let ax = ax_tree::read_frontmost();
    let dump = match &ax {
        Some(a) => AxDump {
            available: true,
            source: ax_tree::ScreenSource::Native.label(),
            node_count: a.node_count,
            at_secs: a.at_secs,
            screen: Some(serde_json::json!({
                "title": a.screen.title,
                "summary": a.screen.summary,
                "headings": a.screen.headings,
                "links": a.screen.links,
                "buttons": a.screen.buttons,
                "fields": a.screen.fields,
                "tables": a.screen.tables,
                "has_content": a.has_content(),
                "labelled": a.labelled_count(),
            })),
            note: String::new(),
        },
        None => AxDump {
            available: false,
            source: "none",
            node_count: 0,
            at_secs: 0,
            screen: None,
            note: ax_tree::status_summary(),
        },
    };

    if verbose {
        eprintln!("[verbose] ax: {}", ax_tree::status_summary());
    }
    println!("{}", serde_json::to_string_pretty(&dump)?);
    Ok(())
}

/// `--live [SECS]`: realtime reading, headless.
///
/// Loop: capture the primary screen → hash it with a cheap 8x8 difference hash
/// (`lens::screen_hash`) → call the model and speak ONLY when the hash differs
/// from the last one by at least `CHANGE_TOLERANCE` bits. An unchanged screen
/// therefore never hits the model. Ctrl+C to stop.
pub fn run_live(cfg: &Config, interval_secs: u64, verbose: bool) -> Result<()> {
    use lens::{screen_changed, screen_hash};

    /// Different bits (out of 64) that count as a change; ignores cursor
    /// flicker / antialiasing noise.
    const CHANGE_TOLERANCE: u32 = 4;

    let interval = std::time::Duration::from_secs(interval_secs.max(1));
    if verbose {
        eprintln!(
            "[verbose] live reading: every {}s, base_url={} model={}",
            interval.as_secs(),
            cfg.base_url,
            cfg.model
        );
    }
    if screenshare::needs_permission() {
        eprintln!("warning: {}", screenshare::PERMISSION_MESSAGE);
        eprintln!(
            "warning: open it with: open '{}'",
            screenshare::PERMISSION_PANE_URL
        );
    }

    let mut last_hash: Option<u64> = None;
    let mut first = true;
    loop {
        if !first {
            std::thread::sleep(interval);
        }
        first = false;

        let png = match capture::capture_primary_screen_png() {
            Ok(png) => png,
            Err(e) => {
                eprintln!("error: could not capture the screen: {e:#}");
                if e.to_string().contains(screenshare::PERMISSION_MESSAGE) {
                    eprintln!("note: {}", screenshare::PERMISSION_MESSAGE);
                }
                continue;
            }
        };

        let Some(hash) = screen_hash(&png) else {
            eprintln!("error: could not decode the screenshot for change detection");
            continue;
        };

        if let Some(prev) = last_hash {
            if !screen_changed(prev, hash, CHANGE_TOLERANCE) {
                if verbose {
                    eprintln!(
                        "[verbose] screen unchanged (hash distance {}) → skipping model",
                        lens::hash_distance(prev, hash)
                    );
                }
                continue;
            }
        }
        last_hash = Some(hash);

        if verbose {
            eprintln!(
                "[verbose] screen changed → describing ({})",
                capture::describe_png(&png)
            );
        }
        match vlm::describe_png(cfg, &png, verbose) {
            Ok(d) => {
                println!("{d}");
                let outcome = tts::speak(&d, verbose);
                if let Some(w) = outcome.warning {
                    eprintln!("warning: {w}");
                }
            }
            Err(e) => eprintln!("error: describing the screen: {e:#}"),
        }
    }
}

/// The capture -> describe -> speak pipeline shared by `--once` and `--daemon`.
pub fn run_pipeline(
    cfg: &Config,
    image: Option<&std::path::Path>,
    mock: bool,
    verbose: bool,
) -> Result<()> {
    let description = if mock {
        if verbose {
            eprintln!("[verbose] mock mode: skipping capture and model call");
            if let Some(p) = image {
                eprintln!("[verbose] (ignoring --image {} in mock mode)", p.display());
            }
        }
        MOCK_DESCRIPTION.to_string()
    } else {
        let png = match image {
            Some(path) => {
                if verbose {
                    eprintln!("[verbose] loading image file {}", path.display());
                }
                capture::png_bytes_from_file(path)?
            }
            None => {
                if verbose {
                    eprintln!("[verbose] capturing primary screen");
                }
                capture::capture_primary_screen_png().context(
                    "screen capture failed; use --image <path> for headless testing",
                )?
            }
        };
        if verbose {
            eprintln!("[verbose] image payload: {}", capture::describe_png(&png));
        }
        let d = vlm::describe_png(cfg, &png, verbose).context("describing image with the model")?;
        if verbose {
            eprintln!("[verbose] description: {} chars", d.len());
        }
        d
    };

    println!("{description}");

    let outcome = tts::speak(&description, verbose);
    if let Some(w) = outcome.warning {
        eprintln!("warning: {w}");
    }
    if verbose {
        match &outcome.engine {
            Some(e) if outcome.spoke => eprintln!("[verbose] spoke via {e}"),
            Some(e) => eprintln!("[verbose] tts engine {e} present but did not speak"),
            None => eprintln!("[verbose] no tts engine"),
        }
    }

    Ok(())
}
