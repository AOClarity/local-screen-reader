//! Minimal OpenAI-compatible vision client (blocking reqwest, rustls).

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use serde_json::{json, Value};
use std::time::Duration;

use crate::config::Config;

/// Describe a PNG image via `{base_url}/chat/completions`.
///
/// The request is an OpenAI-style `messages` array whose user content holds
/// the prompt text plus an `image_url` data URL (`data:image/png;base64,...`).
/// Returns the trimmed text of `choices[0].message.content`.
pub fn describe_png(cfg: &Config, png: &[u8], verbose: bool) -> Result<String> {
    post_chat(cfg, png, &cfg.prompt, verbose)
}

/// The **structured** call: one VLM request that answers every lens at once.
///
/// Sends `crate::structured::STRUCTURED_PROMPT` instead of the lens prompt and
/// parses the reply into a [`StructuredScreen`] (tolerant parser — non-JSON
/// output degrades to the raw text as `summary`).
pub fn describe_screen_structured(
    cfg: &Config,
    png: &[u8],
    verbose: bool,
) -> Result<crate::structured::StructuredScreen> {
    let raw = post_chat(cfg, png, crate::structured::STRUCTURED_PROMPT, verbose)?;
    let screen = crate::structured::parse_structured(&raw);
    if verbose {
        eprintln!(
            "[verbose] vlm: structured screen title={:?} summary={} chars headings={} links={} buttons={} fields={} tables={}",
            screen.title,
            screen.summary.len(),
            screen.headings.len(),
            screen.links.len(),
            screen.buttons.len(),
            screen.fields.len(),
            screen.tables.len(),
        );
    }
    Ok(screen)
}

/// POST one chat/completions request with `prompt` and the PNG, returning the
/// trimmed assistant text.
fn post_chat(cfg: &Config, png: &[u8], prompt: &str, verbose: bool) -> Result<String> {
    let url = format!("{}/chat/completions", cfg.base_url);
    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    );

    let mut body = json!({
        "model": cfg.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": prompt },
                    { "type": "image_url", "image_url": { "url": data_url } }
                ]
            }
        ],
        "max_tokens": cfg.max_tokens,
        "temperature": 0.2,
        "stream": false
    });

    // Reasoning models (qwen4:35b-a3b, qwen3, ...) spend the whole token budget
    // on a hidden `reasoning` field and return empty `content` unless told not
    // to think. Ollama honours `"think": false`; other local servers ignore it.
    if cfg.disable_thinking {
        body["think"] = json!(false);
    }

    if verbose {
        eprintln!(
            "[verbose] POST {url} model={} prompt_len={} image_bytes={}",
            cfg.model,
            prompt.len(),
            png.len()
        );
    }

    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(cfg.timeout_secs))
        .build()
        .context("building HTTP client")?;

    let mut req = client
        .post(&url)
        .header("content-type", "application/json")
        .header("accept", "application/json");

    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }

    let resp = req
        .body(serde_json::to_vec(&body)?)
        .send()
        .with_context(|| {
            format!(
                "could not reach model endpoint {url} (base_url = {}); is your local \
                 OpenAI-compatible server running?",
                cfg.base_url
            )
        })?;

    let status = resp.status();
    let text = resp.text().context("reading model response body")?;

    if !status.is_success() {
        let snippet: String = text.chars().take(600).collect();
        return Err(anyhow!(
            "model endpoint {url} (base_url = {}) returned HTTP {}: {}",
            cfg.base_url,
            status,
            snippet.trim()
        ));
    }

    parse_content(&text).with_context(|| {
        format!(
            "parsing model response from {url} (base_url = {})",
            cfg.base_url
        )
    })
}

/// Extract `choices[0].message.content`, tolerating string or array content.
fn parse_content(body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(body).context("response was not valid JSON")?;

    let choices = v
        .get("choices")
        .and_then(|c| c.as_array())
        .ok_or_else(|| anyhow!("response has no 'choices' array"))?;
    let first = choices
        .first()
        .ok_or_else(|| anyhow!("response 'choices' array is empty"))?;
    let message = first
        .get("message")
        .ok_or_else(|| anyhow!("choices[0] has no 'message'"))?;

    let content = match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        // Some servers return content as an array of parts.
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .or_else(|| p.as_str())
                    .map(|s| s.to_string())
            })
            .collect::<Vec<_>>()
            .join(""),
        Some(Value::Null) | None => {
            // llama-server with a reasoning model may put text in 'reasoning_content'.
            message
                .get("reasoning_content")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string()
        }
        Some(other) => return Err(anyhow!("unexpected message.content type: {other}")),
    };

    let trimmed = content.trim().to_string();
    if trimmed.is_empty() {
        return Err(anyhow!("model returned an empty description"));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_string_content() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"Hello there"}}]}"#;
        assert_eq!(parse_content(body).unwrap(), "Hello there");
    }

    #[test]
    fn parses_array_content() {
        let body =
            r#"{"choices":[{"message":{"content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]}}]}"#;
        assert_eq!(parse_content(body).unwrap(), "AB");
    }

    #[test]
    fn empty_content_is_error() {
        let body = r#"{"choices":[{"message":{"content":"   "}}]}"#;
        assert!(parse_content(body).is_err());
    }
}
