//! `--daemon` listen mode: register a global hotkey and run the
//! capture -> describe -> speak pipeline on each press.

use anyhow::{Context, Result};
use std::time::Duration;

use crate::config::Config;

/// Parse a hotkey string like "CommandOrControl+Alt+D" into the global-hotkey
/// types. Supports a reasonable subset of names.
#[cfg(feature = "hotkey")]
fn parse_hotkey(spec: &str) -> Result<global_hotkey::hotkey::HotKey> {
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};

    let mut mods = Modifiers::empty();
    let mut code: Option<Code> = None;

    for part in spec.split('+') {
        let p = part.trim();
        match p.to_ascii_lowercase().as_str() {
            "commandorcontrol" | "cmdorctrl" | "cmdorcontrol" => {
                if cfg!(target_os = "macos") {
                    mods |= Modifiers::META;
                } else {
                    mods |= Modifiers::CONTROL;
                }
            }
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "alt" | "option" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            "super" | "cmd" | "command" | "meta" => mods |= Modifiers::META,
            other => {
                code = Some(parse_code(other).with_context(|| {
                    format!("parsing hotkey key '{p}' in hotkey spec '{spec}'")
                })?);
            }
        }
    }

    let code = code.with_context(|| format!("hotkey '{spec}' has no key (e.g. D)"))?;
    Ok(HotKey::new(Some(mods), code))
}

#[cfg(feature = "hotkey")]
fn parse_code(name: &str) -> Option<global_hotkey::hotkey::Code> {
    use global_hotkey::hotkey::Code;
    let upper = name.to_ascii_uppercase();
    // Single letters / digits.
    if upper.len() == 1 {
        let c = upper.chars().next()?;
        if let Some(code) = letter_to_code(c) {
            return Some(code);
        }
        if let Some(d) = c.to_digit(10) {
            return digit_to_code(d);
        }
        return None;
    }
    // Named keys.
    match name {
        "space" | "spacebar" => Some(Code::Space),
        "enter" | "return" => Some(Code::Enter),
        "escape" | "esc" => Some(Code::Escape),
        "tab" => Some(Code::Tab),
        "f1" => Some(Code::F1),
        "f2" => Some(Code::F2),
        "f3" => Some(Code::F3),
        "f4" => Some(Code::F4),
        "f5" => Some(Code::F5),
        "f6" => Some(Code::F6),
        "f7" => Some(Code::F7),
        "f8" => Some(Code::F8),
        "f9" => Some(Code::F9),
        "f10" => Some(Code::F10),
        "f11" => Some(Code::F11),
        "f12" => Some(Code::F12),
        _ => None,
    }
}

#[cfg(feature = "hotkey")]
fn letter_to_code(c: char) -> Option<global_hotkey::hotkey::Code> {
    use global_hotkey::hotkey::Code;
    Some(match c {
        'A' => Code::KeyA,
        'B' => Code::KeyB,
        'C' => Code::KeyC,
        'D' => Code::KeyD,
        'E' => Code::KeyE,
        'F' => Code::KeyF,
        'G' => Code::KeyG,
        'H' => Code::KeyH,
        'I' => Code::KeyI,
        'J' => Code::KeyJ,
        'K' => Code::KeyK,
        'L' => Code::KeyL,
        'M' => Code::KeyM,
        'N' => Code::KeyN,
        'O' => Code::KeyO,
        'P' => Code::KeyP,
        'Q' => Code::KeyQ,
        'R' => Code::KeyR,
        'S' => Code::KeyS,
        'T' => Code::KeyT,
        'U' => Code::KeyU,
        'V' => Code::KeyV,
        'W' => Code::KeyW,
        'X' => Code::KeyX,
        'Y' => Code::KeyY,
        'Z' => Code::KeyZ,
        _ => return None,
    })
}

#[cfg(feature = "hotkey")]
fn digit_to_code(d: u32) -> Option<global_hotkey::hotkey::Code> {
    use global_hotkey::hotkey::Code;
    Some(match d {
        0 => Code::Digit0,
        1 => Code::Digit1,
        2 => Code::Digit2,
        3 => Code::Digit3,
        4 => Code::Digit4,
        5 => Code::Digit5,
        6 => Code::Digit6,
        7 => Code::Digit7,
        8 => Code::Digit8,
        9 => Code::Digit9,
        _ => return None,
    })
}

/// Run the daemon loop. Returns an error if a global hotkey can't be
/// registered (e.g. headless box with no display server).
pub fn run_daemon(cfg: &Config, image: Option<&std::path::PathBuf>, mock: bool, verbose: bool) -> Result<()> {
    #[cfg(not(feature = "hotkey"))]
    {
        let _ = (cfg, image, mock, verbose);
        anyhow::bail!(
            "--daemon requires the `hotkey` feature (global-hotkey); rebuild with default features"
        );
    }

    #[cfg(feature = "hotkey")]
    {
        use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

        let manager = GlobalHotKeyManager::new()
            .context("global hotkey manager unavailable (is a display server running?)")?;
        let hotkey = parse_hotkey(&cfg.hotkey)?;
        manager
            .register(hotkey)
            .with_context(|| format!("registering global hotkey '{}'", cfg.hotkey))?;

        println!(
            "local-screen-reader daemon listening for hotkey: {} (Ctrl+C to quit)",
            cfg.hotkey
        );
        if verbose {
            eprintln!(
                "[verbose] base_url={} model={} mock={} image={:?}",
                cfg.base_url,
                cfg.model,
                mock,
                image.map(|p| p.display().to_string())
            );
        }

        let rx = GlobalHotKeyEvent::receiver();
        loop {
            // try_recv + short sleep: avoids depending on the concrete channel
            // error type, which differs between crossbeam and std mpsc.
            match rx.try_recv() {
                Ok(event) if event.state == HotKeyState::Pressed => {
                    if verbose {
                        eprintln!("[verbose] hotkey pressed -> running pipeline");
                    }
                    if let Err(e) = crate::run_pipeline(
                        cfg,
                        image.as_ref().map(|p| p.as_path()),
                        mock,
                        verbose,
                    ) {
                        eprintln!("error: {e:#}");
                    }
                }
                Ok(_) => {}
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    }
}
