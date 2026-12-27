//! One **structured** VLM call per screen, giving every lens at once.
//!
//! Instead of asking the model a different question per command (and waiting
//! for a fresh model call each time), the always-on observer asks for this one
//! JSON document and caches it. Every leader key / quick key then answers from
//! the cache instantly (`crate::gui::lens_text`).
//!
//! Parsing is deliberately tolerant: models wrap JSON in ``` fences, add
//! prose around it, or forget a field. Anything unrecoverable degrades to the
//! raw text in `summary` — never an error the caller has to handle.

/// The single prompt the always-on observer sends. Everything the reader
/// needs to answer any lens is requested here in one go.
pub const STRUCTURED_PROMPT: &str = r#"Read this screen for a blind user and reply with ONLY JSON, no prose and no code fences.
Use exactly this shape:
{"title":"...","summary":"...","headings":["..."],"links":["..."],"buttons":["..."],"fields":["..."],"tables":["..."]}
- "title": the active window or page title, alone.
- "summary": 2-5 sentences describing the whole screen, including the visible text.
- "headings", "links", "buttons", "fields", "tables": the items visible on this screen,
  in reading order, one string each. Use [] for any list with nothing on the screen.
Do not invent text that is not visible. Reply with the JSON object only."#;

/// The structured description of one screen: everything every lens needs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StructuredScreen {
    pub title: String,
    /// 2-5 sentence description of the whole screen (the Say-all / Read-window answer).
    pub summary: String,
    pub headings: Vec<String>,
    pub links: Vec<String>,
    pub buttons: Vec<String>,
    pub fields: Vec<String>,
    pub tables: Vec<String>,
}

impl StructuredScreen {
    /// Fallback for output that is not JSON at all: keep the text as the
    /// summary, leave the lists empty.
    pub fn from_raw_text(raw: &str) -> Self {
        StructuredScreen {
            summary: raw.trim().to_string(),
            ..Default::default()
        }
    }
}

/// Parse the model's reply into a [`StructuredScreen`].
///
/// Tolerant on purpose:
///   * ```json fences are stripped,
///   * the first `{` .. the matching last `}` is taken (prose before/after
///     the object is ignored),
///   * missing or wrongly-typed fields become empty defaults,
///   * output that is not JSON at all degrades to `summary = raw text`.
pub fn parse_structured(raw: &str) -> StructuredScreen {
    let unfenced = strip_fences(raw);
    let candidate = unfenced
        .find('{')
        .and_then(|start| unfenced.rfind('}').map(|end| (start, end)))
        .filter(|(start, end)| end > start)
        .map(|(start, end)| &unfenced[start..=end]);

    let Some(json_text) = candidate else {
        return StructuredScreen::from_raw_text(raw);
    };

    let Ok(value) = serde_json::from_str::<serde_json::Value>(json_text) else {
        return StructuredScreen::from_raw_text(raw);
    };
    if !value.is_object() {
        return StructuredScreen::from_raw_text(raw);
    }

    let string = |key: &str| {
        value
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let list = |key: &str| -> Vec<String> {
        let Some(items) = value.get(key).and_then(|v| v.as_array()) else {
            // A bare string where a list was expected still yields one item.
            return value
                .get(key)
                .and_then(|v| v.as_str())
                .map(|s| {
                    let s = s.trim();
                    if s.is_empty() {
                        Vec::new()
                    } else {
                        vec![s.to_string()]
                    }
                })
                .unwrap_or_default();
        };
        items
            .iter()
            .filter_map(|item| match item {
                serde_json::Value::String(s) => Some(s.trim().to_string()),
                // Numbers/bools in a list (rare) are stringified, objects dropped.
                serde_json::Value::Number(n) => Some(n.to_string()),
                serde_json::Value::Bool(b) => Some(b.to_string()),
                _ => None,
            })
            .filter(|s| !s.is_empty())
            .collect()
    };

    StructuredScreen {
        title: string("title"),
        summary: string("summary"),
        headings: list("headings"),
        links: list("links"),
        buttons: list("buttons"),
        fields: list("fields"),
        tables: list("tables"),
    }
}

/// Remove ``` / ```json fences (every triple-backtick delimiter).
fn strip_fences(raw: &str) -> String {
    if !raw.contains("```") {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find("```") {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 3..];
        // Skip the fence language tag (e.g. ``json``) up to the end of line.
        let tag_end = rest.find('\n').map(|i| i + 1).unwrap_or(0);
        let tag = rest[..tag_end].trim();
        if !tag.is_empty() && !tag.starts_with('{') && tag.chars().all(|c| c.is_alphanumeric()) {
            rest = &rest[tag_end..];
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_json() {
        let raw = r#"{"title":"Settings","summary":"A settings window.","headings":["General","Sound"],"links":[],"buttons":["OK","Cancel"],"fields":["Volume"],"tables":[]}"#;
        let s = parse_structured(raw);
        assert_eq!(s.title, "Settings");
        assert_eq!(s.summary, "A settings window.");
        assert_eq!(s.headings, vec!["General", "Sound"]);
        assert!(s.links.is_empty());
        assert_eq!(s.buttons, vec!["OK", "Cancel"]);
        assert_eq!(s.fields, vec!["Volume"]);
        assert!(s.tables.is_empty());
    }

    #[test]
    fn fenced_json() {
        let raw = "Here you go:\n```json\n{\"title\":\"Mail\",\"summary\":\"An inbox.\",\"headings\":[\"Inbox\"],\"buttons\":[\"Compose\"]}\n```\n";
        let s = parse_structured(raw);
        assert_eq!(s.title, "Mail");
        assert_eq!(s.summary, "An inbox.");
        assert_eq!(s.headings, vec!["Inbox"]);
        assert_eq!(s.buttons, vec!["Compose"]);
        assert!(s.links.is_empty());
    }

    #[test]
    fn prose_around_json() {
        let raw = "Sure! Here is the JSON for the screen: {\"title\":\"Files\",\"summary\":\"A file manager.\",\"links\":[\"Home\"]} That is all.";
        let s = parse_structured(raw);
        assert_eq!(s.title, "Files");
        assert_eq!(s.summary, "A file manager.");
        assert_eq!(s.links, vec!["Home"]);
        assert!(s.tables.is_empty());
    }

    #[test]
    fn garbage_falls_back_to_raw_text() {
        let raw = "  The screen shows a browser with a login form.  ";
        let s = parse_structured(raw);
        assert_eq!(s.summary, "The screen shows a browser with a login form.");
        assert_eq!(s.title, "");
        assert!(s.headings.is_empty());
        assert!(s.links.is_empty());
        assert!(s.buttons.is_empty());
        assert!(s.fields.is_empty());
        assert!(s.tables.is_empty());
    }

    #[test]
    fn invalid_json_with_braces_falls_back() {
        let raw = "{this is not: json at all}";
        let s = parse_structured(raw);
        assert_eq!(s.summary, "{this is not: json at all}");
        assert!(s.headings.is_empty());
    }

    #[test]
    fn missing_and_wrongly_typed_fields_default() {
        let raw = r#"{"summary": 42, "headings": "Lonely heading", "links": [1, {"bad": true}, "Real"]}"#;
        let s = parse_structured(raw);
        // "summary" is a number, not a string → default empty.
        assert_eq!(s.summary, "");
        // A bare string list becomes a one-item list.
        assert_eq!(s.headings, vec!["Lonely heading"]);
        // Scalars are stringified, objects dropped.
        assert_eq!(s.links, vec!["1", "Real"]);
    }

    #[test]
    fn prompt_asks_for_json_with_all_lists() {
        for needle in [
            "\"title\"",
            "\"summary\"",
            "\"headings\"",
            "\"links\"",
            "\"buttons\"",
            "\"fields\"",
            "\"tables\"",
            "ONLY JSON",
        ] {
            assert!(STRUCTURED_PROMPT.contains(needle), "missing {needle}");
        }
    }
}
