//! Local "System One" decision model (d1-2B), POSTed at
//! `{decision_url}/v1/systemone`.
//!
//! It is a fast (~120 ms) visual discriminator, not a describer:
//!   * **classify** — `choice` question: what kind of screen is this?
//!   * **verify**   — `noul` question: does this description match the screen?
//!
//! Wire contract (verified live against 127.0.0.1:8092):
//!
//! ```json
//! // request
//! {"model":"d1-2b","images":["data:image/png;base64,<b64>"],"state":{...},
//!  "questions":{"answer":{"type":"choice","criteria":{"browser":"browser",...},"instructions":"..."}}}
//! // choice response
//! {"answers":{"answer":{"type":"choice","choice":"browser","confidence":0.98,"probabilities":{...}}}}
//! // noul response
//! {"answers":{"answer":{"type":"noul","noul":0.9895}}}
//! ```
//!
//! The image MUST be the top-level `"images"` array — inside `state` the model
//! never sees it. `criteria` is `{"true": "...", "false": "..."}` for a `noul`
//! question, never a bare string.
//!
//! Both entry points are best-effort: any failure is an `Err` the caller
//! ignores ("no decision") — the reader still caches and speaks.

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use serde_json::{json, Value};
use std::time::Duration;

/// The screen-classification labels, in the order they are offered to the
/// model. The first word is the key in `criteria` and the answer `choice`.
pub const SCREEN_KINDS: [&str; 7] = [
    "browser",
    "app",
    "document",
    "terminal",
    "media",
    "form",
    "other",
];

/// The model name the server expects.
const MODEL: &str = "d1-2b";

/// Endpoint URL: `{base}/v1/systemone` (tolerates a trailing slash and a
/// `base` that already ends in `/v1`).
pub fn endpoint(base: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/systemone")
    } else {
        format!("{base}/v1/systemone")
    }
}

/// Build the classification request body.
pub fn classify_request(png: &[u8]) -> Value {
    let data_url = data_url(png);
    let criteria: serde_json::Map<String, Value> = SCREEN_KINDS
        .iter()
        .map(|k| (k.to_string(), Value::String(k.to_string())))
        .collect();
    json!({
        "model": MODEL,
        "images": [data_url],
        "state": {},
        "questions": {
            "answer": {
                "type": "choice",
                "criteria": criteria,
                "instructions": "What kind of screen is this?"
            }
        }
    })
}

/// Build the verification request body: `state.description` carries the
/// candidate description, the question is `noul` P(yes).
pub fn verify_request(png: &[u8], description: &str) -> Value {
    json!({
        "model": MODEL,
        "images": [data_url(png)],
        "state": { "description": description },
        "questions": {
            "answer": {
                "type": "noul",
                "criteria": {
                    "true": "the description accurately describes what is on the screen",
                    "false": "the description does not match what is on the screen"
                },
                "instructions": "Does the description accurately describe what is on the screen?"
            }
        }
    })
}

fn data_url(png: &[u8]) -> String {
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    )
}

/// Parse a `choice` response: `answers.answer.choice` + `.confidence`.
pub fn parse_choice(body: &str) -> Result<(String, f64)> {
    let v: Value = serde_json::from_str(body).context("response was not valid JSON")?;
    let answer = v
        .get("answers")
        .and_then(|a| a.get("answer"))
        .ok_or_else(|| anyhow!("response has no answers.answer"))?;
    let choice = answer
        .get("choice")
        .and_then(|c| c.as_str())
        .ok_or_else(|| anyhow!("answers.answer has no string 'choice'"))?
        .trim();
    if choice.is_empty() {
        return Err(anyhow!("answers.answer.choice is empty"));
    }
    let confidence = answer
        .get("confidence")
        .and_then(|c| c.as_f64())
        .or_else(|| {
            // Fall back to the probability of the chosen label.
            answer
                .get("probabilities")
                .and_then(|p| p.get(choice))
                .and_then(|p| p.as_f64())
        })
        .unwrap_or(0.0);
    Ok((choice.to_string(), confidence))
}

/// Parse a `noul` response: `answers.answer.noul` = P(yes) in 0..1.
pub fn parse_noul(body: &str) -> Result<f64> {
    let v: Value = serde_json::from_str(body).context("response was not valid JSON")?;
    let answer = v
        .get("answers")
        .and_then(|a| a.get("answer"))
        .ok_or_else(|| anyhow!("response has no answers.answer"))?;
    let p = answer
        .get("noul")
        .and_then(|n| n.as_f64())
        .ok_or_else(|| anyhow!("answers.answer has no numeric 'noul'"))?;
    Ok(p.clamp(0.0, 1.0))
}

/// POST `body` to the decision model and return the response body text.
fn post(base: &str, body: &Value, timeout_secs: u64) -> Result<String> {
    let url = endpoint(base);
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let client = reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
        .context("building HTTP client")?;
    let resp = client
        .post(&url)
        .header("content-type", "application/json")
        .header("accept", "application/json")
        .body(serde_json::to_vec(body)?)
        .send()
        .with_context(|| format!("could not reach System One at {url}"))?;
    let status = resp.status();
    let text = resp.text().context("reading System One response body")?;
    if !status.is_success() {
        let snippet: String = text.chars().take(400).collect();
        return Err(anyhow!(
            "System One at {url} returned HTTP {status}: {}",
            snippet.trim()
        ));
    }
    Ok(text)
}

/// Classify the screen: returns the label (one of [`SCREEN_KINDS`]) and its
/// confidence. `timeout_secs` is the per-call timeout (config
/// `decision_timeout_secs`).
pub fn classify_screen(base: &str, png: &[u8], timeout_secs: u64) -> Result<(String, f64)> {
    let body = classify_request(png);
    let text = post(base, &body, timeout_secs)?;
    parse_choice(&text)
}

/// Ask System One whether `description` accurately describes the screen.
/// Returns P(yes) in 0..1.
pub fn verify_description(
    base: &str,
    png: &[u8],
    description: &str,
    timeout_secs: u64,
) -> Result<f64> {
    let body = verify_request(png, description);
    let text = post(base, &body, timeout_secs)?;
    parse_noul(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Canned responses captured from the live model (tests never touch the network).

    const CHOICE_JSON: &str = r#"{"model":"/home/alex/models/d1/d1-2B-Q4_K_M.gguf","answers":{"answer":{"type":"choice","choice":"browser","probabilities":{"browser":0.98,"app":0.01,"document":0.01},"confidence":0.98}},"usage":{"input_tokens":102,"output_tokens":0}}"#;
    const NOUL_JSON: &str =
        r#"{"model":"/home/alex/models/d1/d1-2B-Q4_K_M.gguf","answers":{"answer":{"type":"noul","noul":0.9895227103751596}},"usage":{"input_tokens":128,"output_tokens":0}}"#;

    #[test]
    fn endpoint_forms() {
        assert_eq!(
            endpoint("http://127.0.0.1:8092"),
            "http://127.0.0.1:8092/v1/systemone"
        );
        assert_eq!(
            endpoint("http://127.0.0.1:8092/"),
            "http://127.0.0.1:8092/v1/systemone"
        );
        assert_eq!(
            endpoint("http://127.0.0.1:8092/v1"),
            "http://127.0.0.1:8092/v1/systemone"
        );
    }

    #[test]
    fn classify_request_shape() {
        let body = classify_request(b"png-bytes");
        // Image MUST be top-level "images", NOT inside state.
        assert!(body.get("images").is_some(), "missing top-level images");
        assert!(body["images"][0]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        assert!(body["state"].get("images").is_none());
        assert_eq!(body["model"], "d1-2b");
        let q = &body["questions"]["answer"];
        assert_eq!(q["type"], "choice");
        assert_eq!(q["instructions"], "What kind of screen is this?");
        let criteria = q["criteria"].as_object().unwrap();
        for kind in SCREEN_KINDS {
            assert_eq!(criteria[kind], kind, "criteria missing {kind}");
        }
        assert_eq!(criteria.len(), SCREEN_KINDS.len());
    }

    #[test]
    fn verify_request_shape() {
        let body = verify_request(b"png-bytes", "The screen is white.");
        assert!(body.get("images").is_some());
        assert_eq!(body["state"]["description"], "The screen is white.");
        let q = &body["questions"]["answer"];
        assert_eq!(q["type"], "noul");
        assert_eq!(
            q["instructions"],
            "Does the description accurately describe what is on the screen?"
        );
        // criteria is the {"true":...,"false":...} object, NOT a string.
        assert!(q["criteria"]["true"].is_string());
        assert!(q["criteria"]["false"].is_string());
    }

    #[test]
    fn parses_choice_response() {
        let (choice, conf) = parse_choice(CHOICE_JSON).unwrap();
        assert_eq!(choice, "browser");
        assert!((conf - 0.98).abs() < 1e-9);
    }

    #[test]
    fn parses_noul_response() {
        let p = parse_noul(NOUL_JSON).unwrap();
        assert!((p - 0.9895_2271).abs() < 1e-6);
    }

    #[test]
    fn noul_clamps_out_of_range() {
        assert_eq!(
            parse_noul(r#"{"answers":{"answer":{"noul":1.7}}}"#).unwrap(),
            1.0
        );
        assert_eq!(
            parse_noul(r#"{"answers":{"answer":{"noul":-0.2}}}"#).unwrap(),
            0.0
        );
    }

    #[test]
    fn confidence_falls_back_to_probabilities() {
        let body = r#"{"answers":{"answer":{"choice":"app","probabilities":{"app":0.7,"other":0.3}}}}"#;
        let (choice, conf) = parse_choice(body).unwrap();
        assert_eq!(choice, "app");
        assert!((conf - 0.7).abs() < 1e-9);
    }

    #[test]
    fn malformed_responses_are_errors() {
        assert!(parse_choice("not json").is_err());
        assert!(parse_choice(r#"{"answers":{}}"#).is_err());
        assert!(parse_choice(r#"{"answers":{"answer":{"choice":""}}}"#).is_err());
        assert!(parse_noul(r#"{"answers":{"answer":{}}}"#).is_err());
        assert!(parse_noul("{}").is_err());
    }
}
