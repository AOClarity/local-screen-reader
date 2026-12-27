//! Configuration loading: defaults -> TOML file -> environment overrides.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::keybinds::{default_chord, BindingSet};
use crate::lens::Action;

pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8080/v1";
pub const DEFAULT_MODEL: &str = "gemma-3n";
pub const DEFAULT_PROMPT: &str =
    "Describe the screen for a blind user. Read visible text and explain the layout.";
pub const DEFAULT_MAX_TOKENS: u32 = 1024;
pub const DEFAULT_TIMEOUT_SECS: u64 = 60;
/// Local System One decision model (d1-2B) used to classify the screen and
/// verify the VLM description. Off the critical path: if it is unreachable
/// the reader still caches and speaks.
pub const DEFAULT_DECISION_URL: &str = "http://127.0.0.1:8092";
pub const DEFAULT_DECISION_TIMEOUT_SECS: u64 = 5;
/// macOS `say` rate in words per minute (its own default is ~175).
pub const DEFAULT_SPEECH_RATE: u32 = 175;
/// The rates cycled by the speech-rate commands: clear, stepwise values.
pub const SPEECH_RATES: [u32; 5] = [100, 150, 175, 220, 300];
/// Audible toggle cues (earcons) on/off by default.
pub const DEFAULT_CUES: bool = true;
/// Cue master volume: scales the synthesised PCM peak (which is already only
/// 0.25 of full scale).
pub const DEFAULT_CUE_VOLUME: f32 = 0.35;
/// The soft tick when the observer auto-reads a new screen.
pub const DEFAULT_CUE_AUTO_READ: bool = true;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_prompt")]
    pub prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Optional hotkey string for --daemon mode, e.g. "CommandOrControl+Alt+D".
    #[serde(default = "default_hotkey")]
    pub hotkey: String,
    /// Base URL of the local System One decision model (`POST /v1/systemone`).
    #[serde(default = "default_decision_url")]
    pub decision_url: String,
    /// Whether to ask System One to classify / verify each new screen.
    /// Best effort: a failure is never fatal.
    #[serde(default = "default_decision_enabled")]
    pub decision_enabled: bool,
    /// Per-call timeout for System One (it answers in ~120 ms when up).
    #[serde(default = "default_decision_timeout_secs")]
    pub decision_timeout_secs: u64,
    /// Send `"think": false` so reasoning models (qwen4:35b-a3b, qwen3, ...)
    /// emit their answer directly instead of burning the whole token budget on
    /// a hidden `reasoning` field and returning empty `content`. Ollama honours
    /// this; other local servers ignore it. Set false if a server rejects it.
    #[serde(default = "default_disable_thinking")]
    pub disable_thinking: bool,
    /// Wire protocol: `"openai"` (default, `/v1/chat/completions`, works with
    /// llama.cpp / LM Studio / vLLM / MLX) or `"ollama"` (native `/api/chat`).
    /// Ollama's OpenAI-compat layer *drops* the `think` flag, so a reasoning
    /// model there burns its whole token budget on hidden thinking and returns
    /// empty `content`; its native API honours `think: false`. Use `"ollama"`
    /// when `base_url` points at an Ollama server and you want thinking off.
    #[serde(default = "default_api")]
    pub api: String,
    /// Speaking rate in words per minute (`say -r <wpm>` on macOS).
    #[serde(default = "default_speech_rate")]
    pub speech_rate: u32,
    /// Per-action keybindings (`[keybinds]`): action name -> chord string.
    /// Missing entries keep their default chord; an invalid chord falls back to
    /// the default and is reported by `--keybinds` and the GUI.
    #[serde(default = "default_keybinds")]
    pub keybinds: BTreeMap<String, String>,
    /// Audible cues for state toggles (speech on/off, quick keys, auto-read).
    /// Master switch; `LSR_CUES=0` sets it.
    #[serde(default = "default_cues")]
    pub cues: bool,
    /// Cue volume 0.0..=1.0 (clamped): scales the synthesised PCM peak.
    #[serde(default = "default_cue_volume")]
    pub cue_volume: f32,
    /// Play the soft tick when the observer auto-reads a new screen.
    #[serde(default = "default_cue_auto_read")]
    pub cue_auto_read: bool,
}

fn default_disable_thinking() -> bool {
    true
}

fn default_api() -> String {
    "openai".to_string()
}

fn default_speech_rate() -> u32 {
    DEFAULT_SPEECH_RATE
}

fn default_cues() -> bool {
    DEFAULT_CUES
}

fn default_cue_volume() -> f32 {
    DEFAULT_CUE_VOLUME
}

fn default_cue_auto_read() -> bool {
    DEFAULT_CUE_AUTO_READ
}

/// Parse a 1/0, true/false, on/off, yes/no env value.
fn parse_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// The full default `[keybinds]` table: every action name -> its default chord.
pub fn default_keybinds() -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for a in Action::ALL {
        if let Some(c) = default_chord(*a) {
            m.insert(a.name().to_string(), c.render());
        }
    }
    m
}

fn default_decision_url() -> String {
    DEFAULT_DECISION_URL.to_string()
}

fn default_decision_enabled() -> bool {
    true
}

fn default_decision_timeout_secs() -> u64 {
    DEFAULT_DECISION_TIMEOUT_SECS
}

fn default_hotkey() -> String {
    "CommandOrControl+Alt+D".to_string()
}

fn default_prompt() -> String {
    DEFAULT_PROMPT.to_string()
}

fn default_max_tokens() -> u32 {
    DEFAULT_MAX_TOKENS
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

impl Default for Config {
    fn default() -> Self {
        Config {
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key: String::new(),
            prompt: DEFAULT_PROMPT.to_string(),
            max_tokens: DEFAULT_MAX_TOKENS,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            hotkey: default_hotkey(),
            decision_url: default_decision_url(),
            decision_enabled: default_decision_enabled(),
            decision_timeout_secs: default_decision_timeout_secs(),
            disable_thinking: default_disable_thinking(),
            api: default_api(),
            speech_rate: default_speech_rate(),
            keybinds: default_keybinds(),
            cues: default_cues(),
            cue_volume: default_cue_volume(),
            cue_auto_read: default_cue_auto_read(),
        }
    }
}

impl Config {
    /// Path to the default config file: `~/.config/local-screen-reader/config.toml`
    /// (honours `XDG_CONFIG_HOME` when set).
    pub fn default_path() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg)
                    .join("local-screen-reader")
                    .join("config.toml");
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join(".config")
            .join("local-screen-reader")
            .join("config.toml")
    }

    /// Load config: defaults, then the TOML file if present (explicit path
    /// missing is an error; default path missing is fine), then env overrides.
    pub fn load(explicit_path: Option<&PathBuf>) -> Result<(Self, Option<PathBuf>)> {
        let (path, required) = match explicit_path {
            Some(p) => (p.clone(), true),
            None => (Self::default_path(), false),
        };

        let mut cfg = Config::default();
        let mut used_path = None;

        if path.exists() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading config file {}", path.display()))?;
            let parsed: Config = toml::from_str(&text)
                .with_context(|| format!("parsing config file {}", path.display()))?;
            cfg = parsed;
            used_path = Some(path.clone());
        } else if required {
            anyhow::bail!(
                "config file not found: {} (create it or omit --config)",
                path.display()
            );
        }

        cfg.apply_env();
        cfg.normalize();
        Ok((cfg, used_path))
    }

    fn apply_env(&mut self) {
        if let Ok(v) = std::env::var("LSR_BASE_URL") {
            if !v.trim().is_empty() {
                self.base_url = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("LSR_MODEL") {
            if !v.trim().is_empty() {
                self.model = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("LSR_API_KEY") {
            self.api_key = v.trim().to_string();
        }
        if let Ok(v) = std::env::var("LSR_PROMPT") {
            if !v.trim().is_empty() {
                self.prompt = v;
            }
        }
        if let Ok(v) = std::env::var("LSR_DECISION_URL") {
            if !v.trim().is_empty() {
                self.decision_url = v.trim().to_string();
            }
        }
        if let Ok(v) = std::env::var("LSR_DECISION_ENABLED") {
            // Accepts 1/0, true/false, on/off, yes/no.
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => self.decision_enabled = true,
                "0" | "false" | "off" | "no" => self.decision_enabled = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("LSR_DISABLE_THINKING") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => self.disable_thinking = true,
                "0" | "false" | "off" | "no" => self.disable_thinking = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("LSR_API") {
            let v = v.trim().to_ascii_lowercase();
            if !v.is_empty() {
                self.api = v;
            }
        }
        if let Ok(v) = std::env::var("LSR_SPEECH_RATE") {
            if let Ok(n) = v.trim().parse::<u32>() {
                if n > 0 {
                    self.speech_rate = n;
                }
            }
        }
        if let Ok(v) = std::env::var("LSR_KEYBINDS") {
            // "say_all=Leader+Down,window_title=Leader+T" — comma-separated
            // action=chord pairs, applied on top of the file's table.
            for pair in v.split(',') {
                let Some((name, chord)) = pair.split_once('=') else {
                    continue;
                };
                let (name, chord) = (name.trim(), chord.trim());
                if name.is_empty() || chord.is_empty() {
                    continue;
                }
                self.keybinds
                    .insert(name.to_string(), chord.to_string());
            }
        }
        if let Ok(v) = std::env::var("LSR_CUES") {
            if let Some(b) = parse_bool(&v) {
                self.cues = b;
            }
        }
        if let Ok(v) = std::env::var("LSR_CUE_VOLUME") {
            if let Ok(n) = v.trim().parse::<f32>() {
                if n.is_finite() {
                    self.cue_volume = n;
                }
            }
        }
        if let Ok(v) = std::env::var("LSR_CUE_AUTO_READ") {
            if let Some(b) = parse_bool(&v) {
                self.cue_auto_read = b;
            }
        }
    }

    /// The parsed binding set for this config (invalid chords fall back to
    /// their defaults and are reported through [`BindingSet::errors`]).
    pub fn bindings(&self) -> BindingSet {
        let pairs: Vec<(String, String)> = self
            .keybinds
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        BindingSet::from_pairs(&pairs)
    }

    /// Trailing slashes on base_url would produce `//chat/completions`.
    fn normalize(&mut self) {
        while self.base_url.ends_with('/') {
            self.base_url.pop();
        }
        while self.decision_url.ends_with('/') {
            self.decision_url.pop();
        }
        // A bad/hostile volume must never produce a clipping or negative PCM
        // scale.
        if !self.cue_volume.is_finite() {
            self.cue_volume = DEFAULT_CUE_VOLUME;
        }
        self.cue_volume = self.cue_volume.clamp(0.0, 1.0);
    }

    /// The `[keybinds]` table as TOML text (used by `--list-config`, the
    /// sample config and the GUI's Save button).
    pub fn render_keybinds(&self) -> String {
        let mut out = String::from("[keybinds]\n");
        for a in Action::ALL {
            match self.keybinds.get(a.name()) {
                Some(chord) => out.push_str(&format!("{} = \"{}\"  # {}\n", a.name(), chord, a.description())),
                None => {
                    if let Some(c) = default_chord(*a) {
                        out.push_str(&format!("{} = \"{}\"  # {}\n", a.name(), c.render(), a.description()))
                    }
                }
            }
        }
        out
    }

    /// Render the effective configuration as TOML for `--list-config`.
    pub fn render(&self) -> String {
        let masked = if self.api_key.is_empty() {
            "\"\"".to_string()
        } else {
            format!("\"<set: {} chars>\"", self.api_key.len())
        };
        let keybinds = self.render_keybinds();
        format!(
            "base_url = \"{}\"\nmodel = \"{}\"\napi_key = {}\nprompt = \"{}\"\nmax_tokens = {}\ntimeout_secs = {}\nhotkey = \"{}\"\ndecision_url = \"{}\"\ndecision_enabled = {}\ndecision_timeout_secs = {}\ndisable_thinking = {}\napi = \"{}\"\nspeech_rate = {}\ncues = {}\ncue_volume = {}\ncue_auto_read = {}\n\n{}",
            self.base_url,
            self.model,
            masked,
            self.prompt.replace('"', "\\\""),
            self.max_tokens,
            self.timeout_secs,
            self.hotkey,
            self.decision_url,
            self.decision_enabled,
            self.decision_timeout_secs,
            self.disable_thinking,
            self.api,
            self.speech_rate,
            self.cues,
            self.cue_volume,
            self.cue_auto_read,
            keybinds,
        )
    }
}

/// Write a commented sample config to the default location (used by tests/docs).
#[allow(dead_code)]
pub fn sample_toml() -> String {
    let mut kb = String::new();
    for a in Action::ALL {
        if let Some(c) = default_chord(*a) {
            kb.push_str(&format!("{} = \"{}\"  # {}\n", a.name(), c.render(), a.description()));
        }
    }
    format!(
        r#"# local-screen-reader configuration
base_url = "{DEFAULT_BASE_URL}"
model = "{DEFAULT_MODEL}"
api_key = ""          # optional: local servers need none
prompt = "{DEFAULT_PROMPT}"
max_tokens = {DEFAULT_MAX_TOKENS}
timeout_secs = {DEFAULT_TIMEOUT_SECS}
hotkey = "CommandOrControl+Alt+D"
speech_rate = {DEFAULT_SPEECH_RATE}

# Audible cues: short synthesised tones for state toggles (speech on/off,
# quick keys on/off, auto-read on/off). `cue_volume` 0.0..=1.0 scales the tone
# peak (which is already only a quarter of full scale). `cue_auto_read` plays
# a soft tick when a new screen is auto-read (throttled to ~1/s).
cues = {DEFAULT_CUES}
cue_volume = {DEFAULT_CUE_VOLUME}
cue_auto_read = {DEFAULT_CUE_AUTO_READ}

# Keybinds: action name -> chord. Chords are case-insensitive; the leader key
# is written "Leader" (matches Insert or Caps Lock). Layered commands look like
# "Leader+Space,R". A chord that does not parse falls back to its default (see
# the --keybinds flag).
[keybinds]
{kb}"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_keybinds_cover_every_action() {
        let kb = default_keybinds();
        for a in Action::ALL {
            let has_default = default_chord(*a).is_some();
            assert_eq!(kb.contains_key(a.name()), has_default, "{}", a.name());
        }
        let set = BindingSet::default();
        assert!(set.errors().is_empty());
        assert_eq!(kb.len(), set.len());
    }

    #[test]
    fn config_round_trips_through_toml_with_keybinds() {
        let cfg = Config::default();
        // The rendered config must re-parse (render() is what Save writes).
        let text = cfg.render();
        let back: Config = toml::from_str(&text).expect("rendered config must parse");
        assert_eq!(back.speech_rate, cfg.speech_rate);
        assert_eq!(back.keybinds, cfg.keybinds);
        assert_eq!(back.model, cfg.model);
        // And the sample config too.
        let sample: Config = toml::from_str(&sample_toml()).expect("sample config must parse");
        assert_eq!(sample.speech_rate, DEFAULT_SPEECH_RATE);
        assert!(sample.keybinds.contains_key("say_all"));
    }

    #[test]
    fn speech_rate_env_and_bindings_parse() {
        let mut cfg = Config::default();
        cfg.speech_rate = 220;
        assert_eq!(tts_effective(&cfg), 220);
        cfg.speech_rate = 0;
        assert_eq!(tts_effective(&cfg), DEFAULT_SPEECH_RATE);
    }

    fn tts_effective(cfg: &Config) -> u32 {
        crate::tts::effective_rate(cfg.speech_rate)
    }

    #[test]
    fn overridden_keybind_parses_and_invalid_is_reported() {
        let mut cfg = Config::default();
        cfg.keybinds
            .insert("say_all".to_string(), "Leader+Home".to_string());
        cfg.keybinds
            .insert("window_title".to_string(), "Leader+Bogus".to_string());
        cfg.keybinds
            .insert("no_such_action".to_string(), "Leader+X".to_string());
        let set = cfg.bindings();
        assert_eq!(set.errors().len(), 2);
        assert_eq!(
            set.get(Action::SayAll).unwrap().render(),
            "Leader+Home"
        );
        // Invalid chord fell back to the default.
        assert_eq!(set.get(Action::WindowTitle).unwrap().render(), "Leader+T");
    }

    #[test]
    fn cue_settings_have_defaults_clamp_and_parse() {
        let mut cfg = Config::default();
        assert!(cfg.cues);
        assert_eq!(cfg.cue_volume, DEFAULT_CUE_VOLUME);
        assert!(cfg.cue_auto_read);

        // Out-of-range volumes clamp in normalize() (which load() runs).
        cfg.cue_volume = 9.0;
        cfg.normalize();
        assert_eq!(cfg.cue_volume, 1.0);
        cfg.cue_volume = -2.0;
        cfg.normalize();
        assert_eq!(cfg.cue_volume, 0.0);
        cfg.cue_volume = f32::NAN;
        cfg.normalize();
        assert_eq!(cfg.cue_volume, DEFAULT_CUE_VOLUME);

        // TOML parses the three keys, and the defaults fill in when absent.
        let doc = toml::from_str::<Config>(
            "base_url=\"http://x\"\nmodel=\"m\"\ncues=false\ncue_volume=0.5\ncue_auto_read=false\n",
        )
        .unwrap();
        assert!(!doc.cues);
        assert_eq!(doc.cue_volume, 0.5);
        assert!(!doc.cue_auto_read);
        let bare = toml::from_str::<Config>("base_url=\"http://x\"\nmodel=\"m\"\n").unwrap();
        assert!(bare.cues && bare.cue_auto_read);
        assert_eq!(bare.cue_volume, DEFAULT_CUE_VOLUME);

        // The rendered config and the sample config both carry them.
        let rendered = Config::default().render();
        assert!(rendered.contains("cues = true"), "{rendered}");
        assert!(rendered.contains("cue_volume = 0.35"), "{rendered}");
        assert!(rendered.contains("cue_auto_read = true"), "{rendered}");
        let sample = sample_toml();
        assert!(sample.contains("cues = true"), "{sample}");
        assert!(sample.contains("cue_volume = 0.35"), "{sample}");
        assert!(sample.contains("cue_auto_read = true"), "{sample}");

        // parse_bool accepts the usual spellings.
        assert_eq!(parse_bool("1"), Some(true));
        assert_eq!(parse_bool("off"), Some(false));
        assert_eq!(parse_bool("maybe"), None);
    }

    #[test]
    fn render_contains_a_keybinds_section() {
        let text = Config::default().render();
        assert!(text.contains("[keybinds]"), "{text}");
        assert!(text.contains("say_all = \"Leader+Down\""));
        assert!(text.contains("speech_rate = 175"));
    }
}
