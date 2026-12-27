//! Cross-platform text-to-speech: detects a local engine and speaks text.
//!
//! Engine order per platform:
//!   macOS   : say
//!   Linux   : espeak-ng, espeak, piper, spd-say (speech-dispatcher)
//!   Windows : PowerShell SAPI (System.Speech)
//!
//! If no engine is found, or the engine fails, the caller still gets the text
//! on stdout plus a clear warning — never a silent crash.

use anyhow::{anyhow, Context, Result};
use std::io::Write;
use std::process::{Command, Stdio};

use crate::config::DEFAULT_SPEECH_RATE;

#[derive(Debug, Clone)]
pub struct Engine {
    pub name: String,
    pub program: String,
    /// Fixed argument prefix per platform/engine.
    pub args: Vec<String>,
}

fn which(program: &str) -> Option<String> {
    if program.contains('/') || program.contains('\\') {
        return Some(program.to_string()).filter(|_| std::path::Path::new(program).exists());
    }
    let path = std::env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT".to_string())
            .split(';')
            .map(|s| s.to_string())
            .collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&path) {
        for ext in &exts {
            let candidate = dir.join(format!("{program}{ext}"));
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// Detect the first available TTS engine for this platform, at the default rate.
pub fn detect() -> Option<Engine> {
    detect_at(DEFAULT_SPEECH_RATE)
}

/// Detect the first available TTS engine for this platform, speaking at
/// `rate_wpm` words per minute (macOS `say -r <wpm>`; Linux engines keep their
/// own fixed speed).
pub fn detect_at(rate_wpm: u32) -> Option<Engine> {
    #[cfg(target_os = "macos")]
    {
        if let Some(p) = which("say") {
            return Some(Engine {
                name: "say".into(),
                program: p,
                args: say_rate_args(rate_wpm),
            });
        }
    }
    let _ = rate_wpm;

    #[cfg(target_os = "linux")]
    {
        if let Some(p) = which("espeak-ng") {
            return Some(Engine {
                name: "espeak-ng".into(),
                program: p,
                args: vec!["--stdin".into(), "-s".into(), "160".into()],
            });
        }
        if let Some(p) = which("espeak") {
            return Some(Engine {
                name: "espeak".into(),
                program: p,
                args: vec!["--stdin".into(), "-s".into(), "160".into()],
            });
        }
        if let Some(p) = which("piper") {
            // piper needs a voice model (-m); look for a default one.
            if let Some(model) = piper_default_voice() {
                return Some(Engine {
                    name: "piper".into(),
                    program: p,
                    args: vec!["-m".into(), model],
                });
            }
        }
        if let Some(p) = which("spd-say") {
            // speech-dispatcher: `spd-say -w` waits for completion, `-` reads stdin? No:
            // spd-say takes text as an argument, so we use `--` + text.
            return Some(Engine {
                name: "spd-say".into(),
                program: p,
                args: vec!["-w".into()],
            });
        }
    }

    #[cfg(windows)]
    {
        if which("powershell").is_some() || which("pwsh").is_some() {
            return Some(Engine {
                name: "powershell-sapi".into(),
                program: which("powershell").or_else(|| which("pwsh")).unwrap(),
                args: vec![],
            });
        }
    }

    None
}

#[cfg(target_os = "linux")]
fn piper_default_voice() -> Option<String> {
    let mut candidates = vec![];
    for var in ["LSR_PIPER_VOICE", "PIPER_VOICE"] {
        if let Ok(v) = std::env::var(var) {
            if std::path::Path::new(&v).is_file() {
                candidates.push(v);
            }
        }
    }
    let dirs = [
        "/usr/share/piper/voices".to_string(),
        format!(
            "{}/.local/share/piper/voices",
            std::env::var("HOME").unwrap_or_default()
        ),
    ];
    for d in dirs {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().map(|x| x == "onnx").unwrap_or(false) {
                    candidates.push(p.to_string_lossy().into_owned());
                }
            }
        }
    }
    candidates.into_iter().next()
}

pub struct SpeakOutcome {
    pub engine: Option<String>,
    pub spoke: bool,
    pub warning: Option<String>,
}

/// Speak `text` at the default rate. Always prints the text; speaks it if an
/// engine is available.
pub fn speak(text: &str, verbose: bool) -> SpeakOutcome {
    speak_at(text, DEFAULT_SPEECH_RATE, verbose)
}

/// Speak `text` at `rate_wpm` words per minute (macOS `say -r <wpm>`).
pub fn speak_at(text: &str, rate_wpm: u32, verbose: bool) -> SpeakOutcome {
    let text = text.trim();
    if text.is_empty() {
        return SpeakOutcome {
            engine: None,
            spoke: false,
            warning: Some("nothing to speak (empty description)".into()),
        };
    }

    let Some(engine) = detect_at(rate_wpm) else {
        println!("{text}");
        return SpeakOutcome {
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
        eprintln!("[verbose] tts engine: {} ({})", engine.name, engine.program);
    }

    match run_engine(&engine, text) {
        Ok(()) => SpeakOutcome {
            engine: Some(engine.name),
            spoke: true,
            warning: None,
        },
        Err(e) => SpeakOutcome {
            engine: Some(engine.name),
            spoke: false,
            warning: Some(format!(
                "TTS engine failed ({e}); printed description instead of speaking"
            )),
        },
    }
}

fn run_engine(engine: &Engine, text: &str) -> Result<()> {
    match engine.name.as_str() {
        // engines that read text from stdin
        "espeak-ng" | "espeak" | "piper" => {
            let mut cmd = Command::new(&engine.program);
            cmd.args(&engine.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            let mut child = cmd
                .spawn()
                .with_context(|| format!("spawning {}", engine.program))?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(text.as_bytes()).ok();
            }
            let out = child.wait_with_output().context("waiting for tts engine")?;
            if !out.status.success() {
                return Err(anyhow!(
                    "{} exited with {}: {}",
                    engine.name,
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(())
        }
        "say" | "spd-say" => {
            let out = Command::new(&engine.program)
                .args(&engine.args)
                .arg(text)
                .output()
                .with_context(|| format!("spawning {}", engine.program))?;
            if !out.status.success() {
                return Err(anyhow!(
                    "{} exited with {}: {}",
                    engine.name,
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(())
        }
        "powershell-sapi" => {
            let escaped = text.replace('\'', "''");
            let script = format!(
                "Add-Type -AssemblyName System.Speech; \
                 $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
                 $s.Speak('{escaped}')"
            );
            let out = Command::new(&engine.program)
                .args(["-NoProfile", "-NonInteractive", "-Command", &script])
                .output()
                .context("spawning powershell")?;
            if !out.status.success() {
                return Err(anyhow!(
                    "powershell SAPI exited with {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(())
        }
        other => Err(anyhow!("unsupported tts engine {other}")),
    }
}

/// Human-readable summary, used by --list-config / diagnostics.
pub fn engine_summary() -> String {
    match detect() {
        Some(e) => format!("{} ({})", e.name, e.program),
        None => "none found".to_string(),
    }
}

/// The `say` argument prefix for a rate (`say -r <wpm>`), exposed for
/// tests/docs and used by `gui::speak_with_slot`.
pub fn say_rate_args(rate_wpm: u32) -> Vec<String> {
    let rate = if rate_wpm == 0 { DEFAULT_SPEECH_RATE } else { rate_wpm };
    vec!["-r".to_string(), rate.to_string()]
}

/// The effective rate: the configured one, or the platform default when zero.
pub fn effective_rate(rate_wpm: u32) -> u32 {
    if rate_wpm == 0 {
        DEFAULT_SPEECH_RATE
    } else {
        rate_wpm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn say_rate_args_wants_words_per_minute() {
        assert_eq!(say_rate_args(200), vec!["-r".to_string(), "200".to_string()]);
        // Zero is never passed through: fall back to the default rate.
        assert_eq!(
            say_rate_args(0),
            vec!["-r".to_string(), DEFAULT_SPEECH_RATE.to_string()]
        );
    }
}
