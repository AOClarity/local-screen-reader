//! local-screen-reader — a local, BYO-model screen reader for blind and
//! low-vision users. Native Rust, no webview, minimal RAM footprint.

mod capture;
mod config;
mod daemon;
#[cfg(feature = "gui")]
mod gui;
mod models;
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

    /// Path to config TOML (default: ~/.config/local-screen-reader/config.toml).
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Listen for a global hotkey and run the pipeline on each press.
    #[arg(long, conflicts_with = "once")]
    daemon: bool,

    /// Open the desktop GUI window (default when no action flag is given).
    #[arg(long)]
    gui: bool,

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
        return Ok(());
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
        let cli_action = cli.once || cli.image.is_some() || cli.mock || cli.daemon;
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
