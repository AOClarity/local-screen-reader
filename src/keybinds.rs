//! Configurable keybinds: action names, chord strings, and the parser that
//! turns them into [`crate::lens::KeyEvent`] sequences.
//!
//! A binding is `action-name -> chord`, e.g.
//!
//! ```toml
//! [keybinds]
//! say_all = "Leader+Down"
//! speech_rate = "Leader+Space,R"
//! stop_speech = "Ctrl"
//! ```
//!
//! Chord grammar (case-insensitive, whitespace around `+` and `,` ignored):
//!
//! * optional leader prefix `Leader` (matches Insert *or* Caps Lock),
//! * optional modifiers `Ctrl`, `Shift`, `Alt` (any order, any combination),
//! * a key name — `Down`, `Up`, `Left`, `Right`, `PageUp`, `PageDown`, `Home`,
//!   `End`, `Tab`, `Space`, `Escape`, `Enter`, `Delete`, `F1`..`F12`, a single
//!   letter `A`-`Z`, or a digit `0`-`9`,
//! * a bare modifier (`Ctrl`, `Shift`, `Alt`, `Leader`) — for keys that *are*
//!   a modifier, e.g. "a bare Ctrl stops speech",
//! * a **layered** command, written `Leader+Space,<key>`: the first half enters
//!   the layer, the half after the comma is the key pressed inside it.
//!
//! Parsing never panics. A chord that does not parse yields a human-readable
//! error string; callers keep the default for that action and report the
//! problem through [`BindingSet::errors`].
//!
//! Pure logic: no I/O, no egui — unit-tested here and in `lens.rs`.

use std::collections::BTreeMap;
use std::fmt;

use crate::lens::{Action, Key, KeyEvent, Mods};

// ---------------------------------------------------------------------------
// Key names
// ---------------------------------------------------------------------------

/// The default name of a key in a chord string.
pub fn key_name(k: Key) -> String {
    match k {
        Key::Up => "Up".into(),
        Key::Down => "Down".into(),
        Key::Left => "Left".into(),
        Key::Right => "Right".into(),
        Key::PageUp => "PageUp".into(),
        Key::PageDown => "PageDown".into(),
        Key::Home => "Home".into(),
        Key::End => "End".into(),
        Key::Tab => "Tab".into(),
        Key::Space => "Space".into(),
        Key::Escape => "Escape".into(),
        Key::Enter => "Enter".into(),
        Key::Delete => "Delete".into(),
        Key::F(n) => format!("F{n}"),
        // Letters are rendered upper-case ("Leader+T"). The upper-case form
        // re-parses to the same lower-case key, so render -> parse is a
        // round trip.
        Key::Char(c) if c.is_ascii_alphabetic() => c.to_ascii_uppercase().to_string(),
        Key::Char(c) => c.to_string(),
    }
}

/// Parse one bare key name (no modifiers) into a [`Key`].
fn parse_key_name(name: &str) -> Option<Key> {
    let lower = name.to_ascii_lowercase();
    if lower.chars().count() == 1 {
        let c = lower.chars().next()?;
        if c.is_ascii_alphanumeric() {
            return Some(Key::Char(c));
        }
        return None;
    }
    Some(match lower.as_str() {
        "up" | "uparrow" => Key::Up,
        "down" | "downarrow" => Key::Down,
        "left" | "leftarrow" => Key::Left,
        "right" | "rightarrow" => Key::Right,
        "pageup" | "pgup" => Key::PageUp,
        "pagedown" | "pgdn" => Key::PageDown,
        "home" => Key::Home,
        "end" => Key::End,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "escape" | "esc" => Key::Escape,
        "enter" | "return" => Key::Enter,
        "delete" | "del" => Key::Delete,
        other => {
            let digits = other.strip_prefix('f')?;
            let n: u8 = digits.parse().ok()?;
            if (1..=12).contains(&n) {
                Key::F(n)
            } else {
                return None;
            }
        }
    })
}

/// Render one [`KeyEvent`] as a chord step (`Leader+Ctrl+T`, `Escape`, `Ctrl`).
pub fn render_step(ev: KeyEvent) -> String {
    let mut out = String::new();
    // Leader first, then modifiers in a fixed order, so the rendering is
    // canonical and stable.
    if ev.leader {
        out.push_str("Leader");
    }
    for (on, name) in [
        (ev.mods.ctrl, "Ctrl"),
        (ev.mods.shift, "Shift"),
        (ev.mods.alt, "Alt"),
    ] {
        if on {
            if !out.is_empty() {
                out.push('+');
            }
            out.push_str(name);
        }
    }
    match ev.key {
        Some(k) => {
            if !out.is_empty() {
                out.push('+');
            }
            out.push_str(&key_name(k));
        }
        // A bare modifier ("Ctrl", "Leader"): the prefix above is the whole
        // chord.
        None => {}
    }
    out
}

/// Parse one chord step (`Leader+Ctrl+T`, `Shift+H`, `Escape`, `Ctrl`, ...).
fn parse_step(raw: &str, leader_allowed: bool) -> Result<KeyEvent, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("empty chord".to_string());
    }
    // A single character is always the key itself (`T`, `6`, `0`), never a
    // modifier or a leader.
    if raw.chars().count() == 1 {
        let c = raw.chars().next().unwrap().to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            return Ok(KeyEvent::new(Mods::NONE, Some(Key::Char(c))));
        }
        return Err(format!("unknown key {:?}", raw));
    }

    let mut mods = Mods::NONE;
    let mut leader = false;
    let mut rest = raw;
    while let Some((head, tail)) = rest.split_once('+') {
        let name = head.trim().to_ascii_lowercase();
        match name.as_str() {
            "leader" => {
                if !leader_allowed {
                    return Err(format!(
                        "Leader is not allowed inside a layered chord half ({raw:?})"
                    ));
                }
                leader = true;
            }
            "ctrl" | "control" => mods.ctrl = true,
            "shift" => mods.shift = true,
            "alt" | "option" | "opt" => mods.alt = true,
            _ => return Err(format!("unknown modifier {head:?}")),
        }
        rest = tail.trim();
        if rest.is_empty() {
            return Err(format!("chord ends with '+' ({raw:?})"));
        }
    }

    let word = rest.to_ascii_lowercase();
    // A bare modifier as the whole chord: "Ctrl" stops speech.
    if matches!(
        word.as_str(),
        "ctrl" | "control" | "shift" | "alt" | "option" | "opt" | "leader"
    ) {
        if word.starts_with("ctrl") || word == "control" {
            mods.ctrl = true;
        } else if word == "shift" {
            mods.shift = true;
        } else if word == "leader" {
            if !leader_allowed {
                return Err(format!(
                    "Leader is not allowed inside a layered chord half ({raw:?})"
                ));
            }
            leader = true;
        } else {
            mods.alt = true;
        }
        return Ok(KeyEvent {
            key: None,
            mods,
            leader,
        });
    }

    let key = parse_key_name(&word).ok_or_else(|| format!("unknown key {rest:?}"))?;
    Ok(KeyEvent { key: Some(key), mods, leader })
}

// ---------------------------------------------------------------------------
// Chords
// ---------------------------------------------------------------------------

/// One parsed chord: a sequence of 1 (`Leader+T`) or 2 (`Leader+Space,R`)
/// [`KeyEvent`] steps that must be fed in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chord {
    /// Events pressed in order. Length 1 for a plain chord, 2 for a layered
    /// command (`Leader+Space` then `R`).
    pub steps: Vec<KeyEvent>,
}

impl Chord {
    /// The chord for a single key event.
    pub fn single(k: KeyEvent) -> Chord {
        Chord { steps: vec![k] }
    }

    /// A layered chord: the key that enters the layer, then the key pressed
    /// inside it.
    pub fn new_layered(enter: KeyEvent, key: KeyEvent) -> Chord {
        Chord {
            steps: vec![enter, key],
        }
    }

    /// `true` for layered chords (`<first>,<second>`).
    pub fn layered(&self) -> bool {
        self.steps.len() > 1
    }

    /// The chord string (what the GUI shows and writes back to config.toml).
    pub fn render(&self) -> String {
        self.steps
            .iter()
            .map(|e| render_step(*e))
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl fmt::Display for Chord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

/// Parse a full chord string (`Leader+Down`, `Leader+Space,R`, `Ctrl+Home`).
pub fn parse_chord(raw: &str) -> Result<Chord, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("empty chord".to_string());
    }
    let parts: Vec<&str> = raw.split(',').collect();
    match parts.len() {
        1 => Ok(Chord::single(parse_step(parts[0], true)?)),
        2 => {
            let first = parse_step(parts[0], true)?;
            let second = parse_step(parts[1], false)?;
            if first.key.is_none() && first.mods == Mods::NONE && !first.leader {
                return Err(format!("empty layer entry in chord {raw:?}"));
            }
            Ok(Chord::new_layered(first, second))
        }
        _ => Err(format!(
            "too many ',' parts in chord {raw:?} (expected '<entry>[,<key>]')"
        )),
    }
}

// ---------------------------------------------------------------------------
// Binding set
// ---------------------------------------------------------------------------

/// The parsed bindings of every action, plus any parse errors.
#[derive(Debug, Clone)]
pub struct BindingSet {
    map: BTreeMap<Action, Chord>,
    errors: Vec<BindingError>,
    quick: BTreeMap<KeyEvent, Action>,
}

/// One problem found while loading bindings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingError {
    /// The action the chord was meant for (`None` for an unknown action name).
    pub action: Option<Action>,
    /// The action name as written in the config.
    pub name: String,
    /// Why it was rejected.
    pub reason: String,
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.action {
            Some(a) => write!(
                f,
                "{} (action {}): {} — using the default chord",
                self.name,
                a.name(),
                self.reason
            ),
            None => write!(f, "{}: {}", self.name, self.reason),
        }
    }
}

impl Default for BindingSet {
    fn default() -> Self {
        BindingSet::from_pairs(&[])
    }
}

impl BindingSet {
    /// Build the set from an action-name -> chord-string map (as loaded from
    /// `config.toml`'s `[keybinds]` table or the environment).
    ///
    /// * unknown action names are reported and ignored,
    /// * a chord that fails to parse keeps the action's default and is
    ///   reported,
    /// * actions missing from the map take their default chord (or no chord
    ///   when the action has none by default, e.g. `quick_keys_off`).
    pub fn from_pairs(pairs: &[(String, String)]) -> BindingSet {
        let mut map: BTreeMap<Action, Chord> = BTreeMap::new();
        let mut errors: Vec<BindingError> = Vec::new();
        for a in Action::ALL {
            if let Some(chord) = default_chord(*a) {
                map.insert(*a, chord);
            }
        }
        for (name, chord_str) in pairs {
            let name = name.trim();
            let Some(action) = Action::from_name(name) else {
                errors.push(BindingError {
                    action: None,
                    name: name.to_string(),
                    reason: "unknown action".to_string(),
                });
                continue;
            };
            match parse_chord(chord_str) {
                Ok(chord) => {
                    map.insert(action, chord);
                }
                Err(reason) => errors.push(BindingError {
                    action: Some(action),
                    name: name.to_string(),
                    reason,
                }),
            }
        }
        BindingSet {
            map,
            errors,
            quick: quick_key_defaults(),
        }
    }

    /// Chords that failed to parse (those actions fell back to their default).
    pub fn errors(&self) -> &[BindingError] {
        &self.errors
    }

    pub fn get(&self, a: Action) -> Option<&Chord> {
        self.map.get(&a)
    }

    /// Chord string for `a`, or `"(unbound)"`.
    pub fn chord_text(&self, a: Action) -> String {
        self.map
            .get(&a)
            .map(|c| c.render())
            .unwrap_or_else(|| "(unbound)".to_string())
    }

    /// The quick-key map (key event -> action while quick-key mode is on).
    pub fn quick(&self) -> &BTreeMap<KeyEvent, Action> {
        &self.quick
    }

    /// Human-readable quick-key list, e.g. `H Headings, Shift+H Previous
    /// headings, ...`.
    pub fn quick_list(&self) -> String {
        let mut parts = Vec::new();
        for (ev, a) in &self.quick {
            let k = match ev.key {
                Some(Key::Char(c)) => {
                    if ev.mods.shift {
                        format!("Shift+{}", c.to_ascii_uppercase())
                    } else {
                        c.to_ascii_uppercase().to_string()
                    }
                }
                Some(k) => key_name(k),
                None => continue,
            };
            parts.push(format!("{k} {}", a.description()));
        }
        parts.join(", ")
    }

    /// The bound (chord, action, description) rows for the "Keyboard
    /// shortcuts" panel, `--keybinds` and the help commands.
    pub fn rows(&self) -> Vec<(String, Action, &'static str)> {
        let mut rows = Vec::new();
        for a in Action::ALL {
            if let Some(c) = self.map.get(a) {
                rows.push((c.render(), *a, a.description()));
            }
        }
        rows
    }

    /// The spoken help text for `Leader+H` / `Leader+F1` / `Leader+W`.
    pub fn help_text(&self) -> String {
        let mut out = String::from("Shortcuts. The leader key is Insert or Caps Lock. ");
        for (chord, _a, what) in self.rows() {
            out.push_str(&format!("{chord}: {what}. "));
        }
        let quick = self.quick_list();
        if !quick.is_empty() {
            out.push_str(&format!(
                "Quick keys, while quick-key mode is on: {quick}. Escape leaves quick keys."
            ));
        }
        out
    }

    /// Number of effective bindings.
    pub fn len(&self) -> usize {
        self.map.len()
    }
}

/// The layer-entry key (`Leader+Space`): the first step of the JAWS layered
/// commands, and the state the state machine enters on `Leader+Space`.
pub fn layer_entry() -> KeyEvent {
    KeyEvent::leader(Key::Space)
}

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

/// The quick-key defaults: plain (or Shift-ed) keys that act on the current
/// screen while **quick-key mode** is on.
///
/// `Shift+letter` is the JAWS "previous ..." variant; digits `1`..`6` read the
/// heading level. These never collide with the layered commands, which are
/// reached through `Leader+Space` first, so plain letters still type normally
/// when neither mode is active.
pub fn quick_key_defaults() -> BTreeMap<KeyEvent, Action> {
    let mut m = BTreeMap::new();
    // Navigation inside the quick-key mode.
    m.insert(
        KeyEvent::new(Mods::NONE, Some(Key::Down)),
        Action::SayAll,
    );
    m.insert(
        KeyEvent::new(Mods::NONE, Some(Key::Up)),
        Action::CurrentLine,
    );
    m.insert(
        KeyEvent::new(Mods::NONE, Some(Key::Space)),
        Action::SayAll,
    );
    // Headings: H next, Shift+H previous, 1..6 heading levels.
    m.insert(KeyEvent::letter('h'), Action::Headings);
    m.insert(KeyEvent::shift('h'), Action::PrevHeadings);
    for d in 1..=6u8 {
        m.insert(
            KeyEvent::new(Mods::NONE, Some(Key::Char((b'0' + d) as char))),
            Action::Headings,
        );
    }
    // Document elements.
    m.insert(KeyEvent::letter('k'), Action::Elements);
    m.insert(KeyEvent::letter('b'), Action::Buttons);
    m.insert(KeyEvent::letter('e'), Action::EditFields);
    m.insert(KeyEvent::shift('e'), Action::PrevFields);
    m.insert(KeyEvent::letter('f'), Action::FormFields);
    m.insert(KeyEvent::letter('t'), Action::Tables);
    m.insert(KeyEvent::letter('g'), Action::Graphic);
    m.insert(KeyEvent::letter('l'), Action::Lists);
    m.insert(KeyEvent::new(Mods::NONE, Some(Key::F(4))), Action::Elements);
    m.insert(KeyEvent::new(Mods::NONE, Some(Key::F(7))), Action::Elements);
    // Escape leaves quick-key mode.
    m.insert(
        KeyEvent::new(Mods::NONE, Some(Key::Escape)),
        Action::QuickKeysOff,
    );
    m
}

/// The default chord for `a`, or `None` when the action is unbound by default
/// (`QuickKeysOff` is reachable only through the quick-key map).
pub fn default_chord(a: Action) -> Option<Chord> {
    use Action as A;
    let one = |k: KeyEvent| Some(Chord::single(k));
    let layered = |c: char| Some(Chord::new_layered(layer_entry(), KeyEvent::letter(c)));
    match a {
        // --- basic navigation --------------------------------------------
        A::SayAll => one(KeyEvent::leader(Key::Down)),
        A::NextWord => one(KeyEvent::leader(Key::Right)),
        A::PreviousWord => one(KeyEvent::leader(Key::Left)),
        A::CurrentLine => one(KeyEvent::leader(Key::Up)),
        A::TopOfPage => one(KeyEvent::leader(Key::PageUp)),
        A::BottomOfPage => one(KeyEvent::leader(Key::PageDown)),
        A::StopSpeech => one(KeyEvent::new(
            Mods {
                ctrl: true,
                ..Mods::NONE
            },
            None,
        )),
        A::RefreshScreen => one(KeyEvent::leader(Key::Escape)),
        A::WindowTitle => one(KeyEvent::leader(Key::Char('t'))),
        A::ActiveItem => one(KeyEvent::leader(Key::Tab)),
        A::FormFields => one(KeyEvent::leader(Key::Char('f'))),
        // `Buttons` is a browse-mode quick key (plain `b`), not a leader chord;
        // `Leader+B` stays the JAWS "read current window" command (avoid a
        // chord collision with `ReadWindow`).
        A::Buttons => None,
        A::ReadWindow => one(KeyEvent::leader(Key::Char('b'))),
        A::Elements => one(KeyEvent::leader(Key::F(7))),
        A::Headings => one(KeyEvent::leader(Key::F(6))),
        // --- layered: Leader+Space, then the key -------------------------
        A::ToggleSpeech => layered('e'),
        A::SpeechToggle => layered('t'),
        A::SpeechRate => layered('r'),
        A::ChangeSpeechRate => layered('s'),
        A::AdjustSpeechRate => layered('a'),
        A::RateOption1 => layered('1'),
        A::RateOption2 => layered('2'),
        A::RateOption3 => layered('3'),
        A::RateOption4 => layered('4'),
        A::RateOption5 => layered('5'),
        A::SettingsCenter => layered('p'),
        A::OptionsMenu => layered('o'),
        A::LayeredHelp => layered('h'),
        // --- help & learning ---------------------------------------------
        A::AppWindow => one(KeyEvent::leader(Key::Char('j'))),
        A::Hotkeys => one(KeyEvent::leader(Key::Char('h'))),
        A::Help => one(KeyEvent::leader(Key::F(1))),
        A::AppKeystrokes => one(KeyEvent::leader(Key::Char('w'))),
        // --- table navigation --------------------------------------------
        A::TableCell => one(KeyEvent::new(
            Mods { ctrl: true, ..Mods::NONE },
            Some(Key::Char('t')),
        )
        .with_leader()),
        A::TableMoveUp => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Up),
        )),
        A::TableMoveDown => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Down),
        )),
        A::TableMoveLeft => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Left),
        )),
        A::TableMoveRight => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Right),
        )),
        // --- file / document navigation over the cached text -------------
        A::TopOfDocument => one(KeyEvent::ctrl(Key::Home)),
        A::BottomOfDocument => one(KeyEvent::ctrl(Key::End)),
        A::NextWordDoc => one(KeyEvent::ctrl(Key::Right)),
        A::PreviousWordDoc => one(KeyEvent::ctrl(Key::Left)),
        A::PreviousParagraph => one(KeyEvent::ctrl(Key::Up)),
        A::NextParagraph => one(KeyEvent::ctrl(Key::Down)),
        // --- character / sentence review over the cached text ------------
        // Character review is unbound by default: bare Left/Right are global
        // listen-only keys and would fire on every arrow press in any app.
        // Bind them to a leader/layered chord in `[keybinds]` if wanted.
        A::NextCharacter | A::PreviousCharacter => None,
        A::NextSentence => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Char('n')),
        )),
        A::PreviousSentence => one(KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Char('p')),
        )),
        // --- quick keys ----------------------------------------------------
        // Reachable only through the quick-key overlay (`quick_key_defaults`),
        // never as a plain key: a bare letter must keep typing normally.
        A::PrevHeadings | A::EditFields | A::PrevFields | A::Tables | A::Graphic | A::Lists => {
            None
        }
        // --- misc ----------------------------------------------------------
        A::Quit => one(KeyEvent::leader(Key::F(4))),
        // Quick-key mode has its own toggle (Leader+Q): Leader+Space is the
        // layered prefix now (JAWS semantics).
        A::QuickKeys => one(KeyEvent::leader(Key::Char('q'))),
        A::QuickKeysOff => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lens::Action as A;

    #[test]
    fn parses_plain_leader_chords() {
        assert_eq!(
            parse_chord("Leader+Down").unwrap(),
            Chord::single(KeyEvent::leader(Key::Down))
        );
        assert_eq!(
            parse_chord("leader+t").unwrap(),
            Chord::single(KeyEvent::leader(Key::Char('t')))
        );
        assert_eq!(
            parse_chord("Leader+F7").unwrap(),
            Chord::single(KeyEvent::leader(Key::F(7)))
        );
    }

    #[test]
    fn parses_modifier_chords() {
        assert_eq!(
            parse_chord("Ctrl+Home").unwrap(),
            Chord::single(KeyEvent::ctrl(Key::Home))
        );
        assert_eq!(
            parse_chord("Ctrl+Alt+Right").unwrap(),
            Chord::single(KeyEvent::new(
                Mods {
                    ctrl: true,
                    alt: true,
                    ..Mods::NONE
                },
                Some(Key::Right)
            ))
        );
        assert_eq!(
            parse_chord("Leader+Ctrl+T").unwrap(),
            Chord::single(
                KeyEvent::new(Mods { ctrl: true, ..Mods::NONE }, Some(Key::Char('t')))
                    .with_leader()
            )
        );
        assert_eq!(
            parse_chord("Shift+H").unwrap(),
            Chord::single(KeyEvent::shift('h'))
        );
    }

    #[test]
    fn parses_bare_modifier_and_bare_letters() {
        assert_eq!(
            parse_chord("Ctrl").unwrap(),
            Chord::single(KeyEvent::new(
                Mods {
                    ctrl: true,
                    ..Mods::NONE
                },
                None
            ))
        );
        assert_eq!(
            parse_chord("H").unwrap(),
            Chord::single(KeyEvent::letter('h'))
        );
        assert_eq!(
            parse_chord("6").unwrap(),
            Chord::single(KeyEvent::new(Mods::NONE, Some(Key::Char('6'))))
        );
    }

    #[test]
    fn parses_layered_chords() {
        let c = parse_chord("Leader+Space,R").unwrap();
        assert!(c.layered());
        assert_eq!(c.steps.len(), 2);
        assert_eq!(c.steps[0], KeyEvent::leader(Key::Space));
        assert_eq!(c.steps[1], KeyEvent::letter('r'));
        assert_eq!(c.render(), "Leader+Space,R");
        // Case-insensitive + whitespace tolerant.
        assert_eq!(parse_chord(" leader + space , r ").unwrap(), c);
    }

    #[test]
    fn rejects_bad_chords() {
        for bad in [
            "",
            "Leader+",
            "Bogus+X",
            "Leader+Space,R,Q",
            "Leader+NotAKey",
            "Ctrl+Bogus",
            "Leader+Space,Leader+A",
        ] {
            assert!(parse_chord(bad).is_err(), "{bad:?} should not parse");
        }
    }

    #[test]
    fn render_round_trips_through_parse() {
        let set = BindingSet::default();
        for a in A::ALL {
            if let Some(c) = set.get(*a).cloned() {
                let text = c.render();
                let again = parse_chord(&text)
                    .unwrap_or_else(|e| panic!("{}: {text:?} did not re-parse: {e}", a.name()));
                assert_eq!(again, c, "{}: render {text:?} changed the chord", a.name());
            }
        }
        assert!(set.errors().is_empty());
    }

    #[test]
    fn invalid_chord_falls_back_to_default_and_is_reported() {
        let set = BindingSet::from_pairs(&[("say_all".into(), "Leader+Bogus".into())]);
        assert_eq!(
            set.get(A::SayAll).unwrap(),
            &Chord::single(KeyEvent::leader(Key::Down))
        );
        assert_eq!(set.errors().len(), 1);
        assert!(set.errors()[0].reason.contains("unknown key"));
    }

    #[test]
    fn unknown_action_is_reported() {
        let set = BindingSet::from_pairs(&[("no_such_action".into(), "Leader+X".into())]);
        assert_eq!(set.errors().len(), 1);
        assert_eq!(set.errors()[0].reason, "unknown action");
        assert!(set.errors()[0].action.is_none());
    }

    #[test]
    fn overrides_replace_defaults() {
        let set = BindingSet::from_pairs(&[("say_all".into(), "Leader+Home".into())]);
        assert_eq!(
            set.get(A::SayAll).unwrap(),
            &Chord::single(KeyEvent::leader(Key::Home))
        );
        assert!(set.errors().is_empty());
    }

    #[test]
    fn defaults_are_layer_based_for_jaws_layered_commands() {
        let set = BindingSet::default();
        for a in [
            A::ToggleSpeech,
            A::SpeechRate,
            A::SettingsCenter,
            A::OptionsMenu,
            A::LayeredHelp,
            A::SpeechToggle,
            A::ChangeSpeechRate,
            A::AdjustSpeechRate,
        ] {
            let c = set.get(a).unwrap();
            assert!(c.layered(), "{} should be layered", a.name());
            assert_eq!(c.steps[0], KeyEvent::leader(Key::Space));
        }
    }

    #[test]
    fn help_text_lists_every_binding() {
        let set = BindingSet::default();
        let help = set.help_text();
        assert!(help.contains("Leader+Down"));
        assert!(help.contains("Say all"));
        assert!(help.contains("Leader+Space,R"));
    }

    #[test]
    fn rows_cover_actions() {
        let set = BindingSet::default();
        let rows = set.rows();
        assert_eq!(rows.len(), set.len());
        assert!(rows
            .iter()
            .any(|(c, a, _)| c == "Leader+Down" && *a == A::SayAll));
    }

    #[test]
    fn every_action_has_a_unique_name_and_a_description() {
        let mut names: Vec<&str> = A::ALL.iter().map(|a| a.name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate action names");
        for a in A::ALL {
            assert_eq!(A::from_name(a.name()), Some(*a));
            assert!(!a.description().is_empty(), "{} has no description", a.name());
        }
    }
}
