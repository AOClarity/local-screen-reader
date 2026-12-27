//! Configuration loading: defaults -> TOML file -> environment overrides.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;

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
}

fn default_disable_thinking() -> bool {
    true
}

fn default_api() -> String {
    "openai".to_string()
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
    }

    /// Trailing slashes on base_url would produce `//chat/completions`.
    fn normalize(&mut self) {
        while self.base_url.ends_with('/') {
            self.base_url.pop();
        }
        while self.decision_url.ends_with('/') {
            self.decision_url.pop();
        }
    }

    /// Render the effective configuration as TOML for `--list-config`.
    pub fn render(&self) -> String {
        let masked = if self.api_key.is_empty() {
            "\"\"".to_string()
        } else {
            format!("\"<set: {} chars>\"", self.api_key.len())
        };
        format!(
            "base_url = \"{}\"\nmodel = \"{}\"\napi_key = {}\nprompt = \"{}\"\nmax_tokens = {}\ntimeout_secs = {}\nhotkey = \"{}\"\ndecision_url = \"{}\"\ndecision_enabled = {}\ndecision_timeout_secs = {}\ndisable_thinking = {}\napi = \"{}\"\n",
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
        )
    }
}

/// Write a commented sample config to the default location (used by tests/docs).
#[allow(dead_code)]
pub fn sample_toml() -> String {
    format!(
        r#"# local-screen-reader configuration
base_url = "{DEFAULT_BASE_URL}"
model = "{DEFAULT_MODEL}"
api_key = ""          # optional: local servers need none
prompt = "{DEFAULT_PROMPT}"
max_tokens = {DEFAULT_MAX_TOKENS}
timeout_secs = {DEFAULT_TIMEOUT_SECS}
hotkey = "CommandOrControl+Alt+D"
"#
    )
}
