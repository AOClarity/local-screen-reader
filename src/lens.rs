//! The "lens" layer: targeted prompts (JAWS/NVDA-style commands), the
//! leader-key / layered-command state machine, and the cheap screen-change
//! detector used by realtime / live reading.
//!
//! Everything here is pure logic (no egui, no I/O) so it is unit-testable and
//! shared by the GUI and the `--live` CLI loop.
//!
//! Two layers of keys live here:
//!
//! * [`Lens`] — the *reads* (what the model/cache is asked about), each with a
//!   prompt instruction;
//! * [`Action`] — every user-facing *command* (reads plus session actions like
//!   "stop speech" or "speech rate"), each bound to a [`crate::keybinds::Chord`].
//!
//! The state machine ([`LeaderKey`]) is driven by the parsed binding map, not
//! by hard-coded matches: `binding map -> KeyEvent stream -> KeyAction`.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::config::Config;
use crate::keybinds::{parse_chord, BindingSet, Chord};

/// How long a leader key (Insert / Caps Lock) stays armed.
pub const LEADER_TIMEOUT: Duration = Duration::from_secs(2);

/// How long a layered command (`Leader+Space`) waits for its second key.
pub const LAYER_TIMEOUT: Duration = Duration::from_secs(2);

// ---------------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------------

/// Modifier flags that accompany a key event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, PartialOrd, Ord, Hash)]
pub struct Mods {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
}

impl Mods {
    /// No modifiers held.
    pub const NONE: Mods = Mods {
        shift: false,
        ctrl: false,
        alt: false,
    };
}

/// A key name, independent of the platform keycode it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Home,
    End,
    Tab,
    Space,
    Escape,
    Enter,
    Delete,
    /// `F1`..`F12`.
    F(u8),
    /// A letter (`'a'`..`'z'`, always lowercase) or a digit (`'0'`..`'9'`).
    Char(char),
}

/// One key press as the state machine sees it: which key, which modifiers,
/// and whether the leader key (Insert / Caps Lock) was used as the prefix.
///
/// Equality and ordering include every field, so a modifier or leader change
/// makes a different event (a map key).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct KeyEvent {
    pub key: Option<Key>,
    pub mods: Mods,
    /// `true` when the leader key (Insert / Caps Lock) is part of the chord.
    pub leader: bool,
}

impl KeyEvent {
    /// A plain key (no modifiers, no leader).
    pub fn new(mods: Mods, key: Option<Key>) -> KeyEvent {
        KeyEvent {
            key,
            mods,
            leader: false,
        }
    }

    /// The same key with the leader prefix set.
    pub fn with_leader(mut self) -> KeyEvent {
        self.leader = true;
        self
    }

    /// Leader + key (e.g. `Leader+Down`).
    pub fn leader(key: Key) -> KeyEvent {
        KeyEvent {
            key: Some(key),
            mods: Mods::NONE,
            leader: true,
        }
    }

    /// A plain letter (`'a'`..`'z'`, lowercase).
    pub fn letter(c: char) -> KeyEvent {
        KeyEvent::new(Mods::NONE, Some(Key::Char(c.to_ascii_lowercase())))
    }

    /// Shift + a letter (`Shift+H`).
    pub fn shift(c: char) -> KeyEvent {
        KeyEvent::new(
            Mods {
                shift: true,
                ..Mods::NONE
            },
            Some(Key::Char(c.to_ascii_lowercase())),
        )
    }

    /// Ctrl + key.
    pub fn ctrl(key: Key) -> KeyEvent {
        KeyEvent::new(
            Mods {
                ctrl: true,
                ..Mods::NONE
            },
            Some(key),
        )
    }

    /// `true` when this event carries no key at all (a bare modifier press such
    /// as `Ctrl` alone).
    pub fn is_bare_modifier(&self) -> bool {
        self.key.is_none()
    }

    /// Compare two events *ignoring the leader flag*, so that a `Leader+X`
    /// binding matches a platform event that mapped the keycode to `X` without
    /// knowing the leader (the state machine itself tracks whether the leader
    /// key was pressed).
    fn same_shape(&self, other: &KeyEvent) -> bool {
        self.key == other.key && self.mods == other.mods
    }
}

// ---------------------------------------------------------------------------
// Lenses (the target reads)
// ---------------------------------------------------------------------------

/// A targeted read: what the user asked the model to look at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lens {
    /// Leader + Down Arrow — "Say all": full description of the primary screen.
    SayAll,
    /// Leader + T — just the title of the current window / title bar.
    WindowTitle,
    /// Leader + F7 — list the links and buttons on screen.
    Elements,
    /// Leader + B — describe the active window.
    ReadWindow,
    /// Quick-key H — headings.
    Headings,
    /// Quick-key K — links (the Elements lens covers links + buttons; the
    /// variant is kept so a binding can name it directly).
    #[cfg_attr(not(test), allow(dead_code))]
    Links,
    /// Quick-key B — buttons.
    Buttons,
    /// Quick-key F — form fields.
    Fields,
    /// Quick-key T — tables.
    Tables,
    /// Quick-key E — edit fields (text boxes only).
    EditFields,
    /// Quick-key G — graphics / images.
    Graphic,
    /// Quick-key L — lists.
    Lists,
    /// Leader + Tab — the focused accessibility element.
    ActiveItem,
}

impl Lens {
    /// Short human-readable name, shown in the "last action" status line.
    pub fn name(self) -> &'static str {
        match self {
            Lens::SayAll => "Say all",
            Lens::WindowTitle => "Window title",
            Lens::Elements => "Elements list",
            Lens::ReadWindow => "Read window",
            Lens::Headings => "Headings",
            Lens::Links => "Links",
            Lens::Buttons => "Buttons",
            Lens::Fields => "Form fields",
            Lens::Tables => "Tables",
            Lens::EditFields => "Edit fields",
            Lens::Graphic => "Graphic",
            Lens::Lists => "Lists",
            Lens::ActiveItem => "Active item",
        }
    }

    /// Instruction appended to (and overriding) the configured base prompt.
    pub fn instruction(self) -> &'static str {
        match self {
            Lens::SayAll | Lens::ReadWindow => {
                "Describe this screen for a blind user. Read the visible text and explain the \
                 layout, focusing on the active window. Be brief and start with the most \
                 important item."
            }
            Lens::WindowTitle => {
                "Read ONLY the title of the active window or the title bar text at the top of \
                 the screen. Reply with the title text only — no explanation, no extra words."
            }
            Lens::Elements => {
                "List the interactive elements on this screen: links and buttons. Reply as a \
                 plain, comma-separated list of their labels, buttons first."
            }
            Lens::Headings => {
                "List the headings visible on this screen, in reading order. Reply as a plain \
                 list of heading texts only."
            }
            Lens::Links => {
                "List the links visible on this screen. Reply as a plain list of link texts only."
            }
            Lens::Buttons => {
                "List the buttons visible on this screen. Reply as a plain list of button labels \
                 only."
            }
            Lens::Fields => {
                "List the form fields visible on this screen (labels and any entered values). \
                 Reply as a plain list only."
            }
            Lens::Tables => {
                "Describe the tables visible on this screen: column headers and the visible rows. \
                 Reply as plain text only."
            }
            Lens::EditFields => {
                "List the editable text fields visible on this screen (labels and any entered \
                 values). Reply as a plain list only."
            }
            Lens::Graphic => {
                "List the images and graphics visible on this screen, each with its description \
                 or alt text. Reply as a plain list only."
            }
            Lens::Lists => {
                "List the lists visible on this screen, each with its items. Reply as plain text \
                 only."
            }
            Lens::ActiveItem => {
                "Describe ONLY the focused / active element on this screen: its role, label and \
                 any value it holds. Reply with one short sentence, no list."
            }
        }
    }

    /// Effective prompt = the user's configured prompt plus the lens instruction.
    pub fn prompt(self, base: &str) -> String {
        format!("{}\n\nTask: {}", base.trim(), self.instruction())
    }

    /// A copy of `cfg` whose `prompt` is this lens's effective prompt.
    pub fn config_for(self, cfg: &Config) -> Config {
        let mut cfg = cfg.clone();
        cfg.prompt = self.prompt(&cfg.prompt);
        cfg
    }
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

/// Every command a chord can be bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    // --- basic navigation ------------------------------------------------
    SayAll,
    NextWord,
    PreviousWord,
    CurrentLine,
    TopOfPage,
    BottomOfPage,
    StopSpeech,
    RefreshScreen,
    WindowTitle,
    ActiveItem,
    FormFields,
    Buttons,
    ReadWindow,
    Elements,
    Headings,
    // --- layered (Leader+Space, then key) --------------------------------
    ToggleSpeech,
    SpeechToggle,
    SpeechRate,
    ChangeSpeechRate,
    AdjustSpeechRate,
    RateOption1,
    RateOption2,
    RateOption3,
    RateOption4,
    RateOption5,
    SettingsCenter,
    OptionsMenu,
    LayeredHelp,
    // --- help & learning -------------------------------------------------
    AppWindow,
    Hotkeys,
    Help,
    AppKeystrokes,
    // --- table navigation -------------------------------------------------
    TableCell,
    TableMoveUp,
    TableMoveDown,
    TableMoveLeft,
    TableMoveRight,
    // --- file / document navigation over the cached text ------------------
    TopOfDocument,
    BottomOfDocument,
    NextWordDoc,
    PreviousWordDoc,
    PreviousParagraph,
    NextParagraph,
    // --- character / sentence review over the cached text -----------------
    NextCharacter,
    PreviousCharacter,
    NextSentence,
    PreviousSentence,
    // --- quick keys -------------------------------------------------------
    PrevHeadings,
    EditFields,
    PrevFields,
    Tables,
    Graphic,
    Lists,
    // --- misc --------------------------------------------------------------
    Quit,
    QuickKeys,
    QuickKeysOff,
}

impl Action {
    /// Every action, in the order shown in the shortcuts panel.
    pub const ALL: &'static [Action] = &[
        Action::SayAll,
        Action::NextWord,
        Action::PreviousWord,
        Action::CurrentLine,
        Action::TopOfPage,
        Action::BottomOfPage,
        Action::StopSpeech,
        Action::RefreshScreen,
        Action::WindowTitle,
        Action::ActiveItem,
        Action::FormFields,
        Action::Buttons,
        Action::ReadWindow,
        Action::Elements,
        Action::Headings,
        Action::ToggleSpeech,
        Action::SpeechToggle,
        Action::SpeechRate,
        Action::ChangeSpeechRate,
        Action::AdjustSpeechRate,
        Action::RateOption1,
        Action::RateOption2,
        Action::RateOption3,
        Action::RateOption4,
        Action::RateOption5,
        Action::SettingsCenter,
        Action::OptionsMenu,
        Action::LayeredHelp,
        Action::AppWindow,
        Action::Hotkeys,
        Action::Help,
        Action::AppKeystrokes,
        Action::TableCell,
        Action::TableMoveUp,
        Action::TableMoveDown,
        Action::TableMoveLeft,
        Action::TableMoveRight,
        Action::TopOfDocument,
        Action::BottomOfDocument,
        Action::NextWordDoc,
        Action::PreviousWordDoc,
        Action::PreviousParagraph,
        Action::NextParagraph,
        Action::NextCharacter,
        Action::PreviousCharacter,
        Action::NextSentence,
        Action::PreviousSentence,
        Action::PrevHeadings,
        Action::EditFields,
        Action::PrevFields,
        Action::Tables,
        Action::Graphic,
        Action::Lists,
        Action::Quit,
        Action::QuickKeys,
        Action::QuickKeysOff,
    ];

    /// The name used as the key in `[keybinds]` in `config.toml`.
    pub fn name(self) -> &'static str {
        match self {
            Action::SayAll => "say_all",
            Action::NextWord => "next_word",
            Action::PreviousWord => "previous_word",
            Action::CurrentLine => "current_line",
            Action::TopOfPage => "top_of_page",
            Action::BottomOfPage => "bottom_of_page",
            Action::StopSpeech => "stop_speech",
            Action::RefreshScreen => "refresh_screen",
            Action::WindowTitle => "window_title",
            Action::ActiveItem => "active_item",
            Action::FormFields => "form_fields",
            Action::Buttons => "buttons",
            Action::ReadWindow => "read_window",
            Action::Elements => "elements",
            Action::Headings => "headings",
            Action::ToggleSpeech => "toggle_speech",
            Action::SpeechToggle => "speech_toggle",
            Action::SpeechRate => "speech_rate",
            Action::ChangeSpeechRate => "change_speech_rate",
            Action::AdjustSpeechRate => "adjust_speech_rate",
            Action::RateOption1 => "rate_option_1",
            Action::RateOption2 => "rate_option_2",
            Action::RateOption3 => "rate_option_3",
            Action::RateOption4 => "rate_option_4",
            Action::RateOption5 => "rate_option_5",
            Action::SettingsCenter => "settings_center",
            Action::OptionsMenu => "options_menu",
            Action::LayeredHelp => "layered_help",
            Action::AppWindow => "app_window",
            Action::Hotkeys => "hotkeys",
            Action::Help => "help",
            Action::AppKeystrokes => "app_keystrokes",
            Action::TableCell => "table_cell",
            Action::TableMoveUp => "table_move_up",
            Action::TableMoveDown => "table_move_down",
            Action::TableMoveLeft => "table_move_left",
            Action::TableMoveRight => "table_move_right",
            Action::TopOfDocument => "top_of_document",
            Action::BottomOfDocument => "bottom_of_document",
            Action::NextWordDoc => "next_word_doc",
            Action::PreviousWordDoc => "previous_word_doc",
            Action::PreviousParagraph => "previous_paragraph",
            Action::NextParagraph => "next_paragraph",
            Action::NextCharacter => "next_character",
            Action::PreviousCharacter => "previous_character",
            Action::NextSentence => "next_sentence",
            Action::PreviousSentence => "previous_sentence",
            Action::PrevHeadings => "prev_headings",
            Action::EditFields => "edit_fields",
            Action::PrevFields => "prev_fields",
            Action::Tables => "tables",
            Action::Graphic => "graphic",
            Action::Lists => "lists",
            Action::Quit => "quit",
            Action::QuickKeys => "quick_keys",
            Action::QuickKeysOff => "quick_keys_off",
        }
    }

    /// Reverse lookup for the `[keybinds]` table.
    pub fn from_name(name: &str) -> Option<Action> {
        let name = name.trim().to_ascii_lowercase().replace('-', "_");
        Action::ALL.iter().copied().find(|a| a.name() == name)
    }

    /// Short English description for the shortcuts panel and help speech.
    pub fn description(self) -> &'static str {
        match self {
            Action::SayAll => "Say all — describe the whole screen",
            Action::NextWord => "Read the next word",
            Action::PreviousWord => "Read the previous word",
            Action::CurrentLine => "Read the current line",
            Action::TopOfPage => "Read the top of the page",
            Action::BottomOfPage => "Read the bottom of the page",
            Action::StopSpeech => "Stop speaking (bare Ctrl)",
            Action::RefreshScreen => "Refresh the screen (fresh capture)",
            Action::WindowTitle => "Read the window title",
            Action::ActiveItem => "Read the active item",
            Action::FormFields => "List the form fields",
            Action::Buttons => "Read the buttons on the page",
            Action::ReadWindow => "Read the active window",
            Action::Elements => "List the links and buttons",
            Action::Headings => "List the headings",
            Action::ToggleSpeech => "Toggle speech on/off",
            Action::SpeechToggle => "Toggle speech on/off",
            Action::SpeechRate => "Change the speech rate",
            Action::ChangeSpeechRate => "Change the speech rate",
            Action::AdjustSpeechRate => "Adjust the speech rate",
            Action::RateOption1 => "Set speech rate 1",
            Action::RateOption2 => "Set speech rate 2",
            Action::RateOption3 => "Set speech rate 3",
            Action::RateOption4 => "Set speech rate 4",
            Action::RateOption5 => "Set speech rate 5",
            Action::SettingsCenter => "Settings center",
            Action::OptionsMenu => "Options menu",
            Action::LayeredHelp => "Help with the layered commands",
            Action::AppWindow => "Open or raise the app window",
            Action::Hotkeys => "List the hotkeys",
            Action::Help => "Help for this window",
            Action::AppKeystrokes => "Keystrokes for the current application",
            Action::TableCell => "Read the current table cell",
            Action::TableMoveUp => "Move through the table (up)",
            Action::TableMoveDown => "Move through the table (down)",
            Action::TableMoveLeft => "Move through the table (left)",
            Action::TableMoveRight => "Move through the table (right)",
            Action::TopOfDocument => "Top of the document",
            Action::BottomOfDocument => "Bottom of the document",
            Action::NextWordDoc => "Next word in the document",
            Action::PreviousWordDoc => "Previous word in the document",
            Action::PreviousParagraph => "Previous paragraph",
            Action::NextParagraph => "Next paragraph",
            Action::NextCharacter => "Next character",
            Action::PreviousCharacter => "Previous character",
            Action::NextSentence => "Next sentence",
            Action::PreviousSentence => "Previous sentence",
            Action::PrevHeadings => "Previous heading",
            Action::EditFields => "Edit fields",
            Action::PrevFields => "Previous form field",
            Action::Tables => "Tables",
            Action::Graphic => "Graphics",
            Action::Lists => "Lists",
            Action::Quit => "Quit the app",
            Action::QuickKeys => "Toggle quick-key mode",
            Action::QuickKeysOff => "Leave quick-key mode",
        }
    }

    /// The quick-key mode help line shown in the status area.
    pub fn quick_key_help() -> &'static str {
        "quick keys on: H headings · Shift+H previous · 1-6 heading level · K links · \
         B buttons · E edit fields · F form fields · T tables · G graphics · L lists · \
         Space say all · Escape to exit"
    }

    /// The layered-mode help line shown in the status area.
    pub fn layered_help() -> &'static str {
        "layered mode: E speech on/off · T speech toggle · S or R speed · 1-5 rate · \
         P settings · O options · H help"
    }
}

/// What the UI should do after a key event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    /// Leader armed (waiting for a command key); expires after `LEADER_TIMEOUT`.
    LeaderArmed,
    /// `Leader+Space`: enter layered mode, waiting for the second key.
    LayerArmed,
    /// Run a targeted read.
    Read(Lens),
    /// A command that is not a read (stop speech, speech rate, help, ...).
    Command(Action),
    /// Escape: left quick-key mode.
    QuickKeysOff,
    /// Nothing to do.
    None,
}

// ---------------------------------------------------------------------------
// The state machine
// ---------------------------------------------------------------------------

/// Leader-key state machine (Insert / Caps Lock, like NVDA and JAWS), driven
/// by the binding map.
#[derive(Debug, Clone)]
pub struct LeaderKey {
    armed_at: Option<Instant>,
    layer_at: Option<Instant>,
    /// The chord entry the layer was opened with (`Leader+Space` by default).
    layer_entry: Option<KeyEvent>,
    quick_keys: bool,
    timeout: Duration,
    layer_timeout: Duration,
    /// action -> chord (the table view).
    bind: BTreeMap<Action, Chord>,
    /// key event -> action, for single-step chords (the dispatch view).
    reverse: BTreeMap<KeyEvent, Action>,
    /// layer entry event -> table of (second key -> action).
    layers: BTreeMap<KeyEvent, BTreeMap<KeyEvent, Action>>,
    /// quick-key mode map (key -> action).
    quick: BTreeMap<KeyEvent, Action>,
}

impl Default for LeaderKey {
    fn default() -> Self {
        // `Default` is the *empty* machine: no bindings, so nothing fires until
        // `load`/`with_bindings` is called (that is what makes the machine
        // driven by the binding map rather than by hard-coded matches).
        LeaderKey {
            armed_at: None,
            layer_at: None,
            layer_entry: None,
            quick_keys: false,
            timeout: LEADER_TIMEOUT,
            layer_timeout: LAYER_TIMEOUT,
            bind: BTreeMap::new(),
            reverse: BTreeMap::new(),
            layers: BTreeMap::new(),
            quick: BTreeMap::new(),
        }
    }
}

impl LeaderKey {
    /// A machine with the default bindings.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new() -> Self {
        Self::with_bindings(&BindingSet::default())
    }

    /// Build the state machine from a parsed binding set.
    pub fn with_bindings(set: &BindingSet) -> Self {
        let mut lk = LeaderKey {
            armed_at: None,
            layer_at: None,
            layer_entry: None,
            quick_keys: false,
            timeout: LEADER_TIMEOUT,
            layer_timeout: LAYER_TIMEOUT,
            bind: BTreeMap::new(),
            reverse: BTreeMap::new(),
            layers: BTreeMap::new(),
            quick: set.quick().clone(),
        };
        lk.load(set);
        lk
    }

    /// Replace the binding map, keeping the current mode (so an edit in the
    /// shortcuts panel applies without losing quick-key mode).
    pub fn load(&mut self, set: &BindingSet) {
        self.bind.clear();
        self.reverse.clear();
        self.layers.clear();
        self.quick = set.quick().clone();
        for a in Action::ALL {
            let Some(chord) = set.get(*a) else { continue };
            self.bind.insert(*a, chord.clone());
            match chord.steps.as_slice() {
                [entry, key] => {
                    self.layers
                        .entry(*entry)
                        .or_default()
                        .insert(*key, *a);
                }
                [only] => {
                    self.reverse.insert(*only, *a);
                    // A layered entry that is also bound to a plain action:
                    // the layer wins (checked first in `feed`).
                    if self.is_layer_entry(*only) {
                        self.reverse.remove(only);
                    }
                }
                _ => {}
            }
        }
        // Keep determinism if two actions claim the same single key: the first
        // one in `Action::ALL` wins.
        for a in Action::ALL {
            if let Some(c) = self.bind.get(a) {
                if let [only] = c.steps.as_slice() {
                    if !self.is_layer_entry(*only) {
                        self.reverse.entry(*only).or_insert(*a);
                    }
                }
            }
        }
    }

    /// Is `ev` the entry key of some layered chord?
    fn is_layer_entry(&self, ev: KeyEvent) -> bool {
        self.layers.contains_key(&ev)
    }

    /// Is a leader key currently armed (and not expired)?
    pub fn is_armed(&self) -> bool {
        self.armed_at.is_some()
    }

    /// Is the machine waiting for the second key of a layered command?
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_layered(&self) -> bool {
        self.layer_armed_at().is_some()
    }

    /// `now` has to be passed in by the caller; `is_layered` only reports the
    /// stored state.
    fn layer_armed_at(&self) -> Option<Instant> {
        self.layer_at
    }

    pub fn quick_keys(&self) -> bool {
        self.quick_keys
    }

    pub fn set_quick_keys(&mut self, on: bool) {
        self.quick_keys = on;
    }

    /// Forget an armed leader / layer (called when the window loses focus, or
    /// after a command was dispatched).
    pub fn reset(&mut self) {
        self.armed_at = None;
        self.layer_at = None;
        self.layer_entry = None;
    }

    /// The action bound to a single key event, if any (exposed for the GUI's
    /// "what does this key do" hints).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn action_for(&self, ev: &KeyEvent) -> Option<Action> {
        self.reverse.get(ev).copied()
    }

    /// The action bound to a layered key while `Leader+Space` is held: the
    /// "what does this next key do" hint for the LayeredHelp view.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn layered_action_for(&self, entry: KeyEvent, key: KeyEvent) -> Option<Action> {
        self.layers.get(&entry)?.get(&key).copied()
    }

    /// The (chord, action, description) rows of everything currently bound,
    /// generated from the binding map (never a hard-coded duplicate).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn rows(&self) -> Vec<(String, Action, &'static str)> {
        let mut rows = Vec::new();
        for a in Action::ALL {
            if let Some(c) = self.bind.get(a) {
                rows.push((c.render(), *a, a.description()));
            }
        }
        rows
    }

    /// The layer-entry chords (normally just `Leader+Space`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn layer_entries(&self) -> Vec<KeyEvent> {
        self.layers.keys().copied().collect()
    }

    /// Should the platform's "leader down" event be consumed at all?
    ///
    /// Used to decide whether a bare `Ctrl` press is a command: only when some
    /// binding actually starts with a bare Ctrl (the default `stop_speech`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn ctrl_stops_speech(&self) -> bool {
        self.reverse.contains_key(&KeyEvent::new(
            Mods {
                ctrl: true,
                ..Mods::NONE
            },
            None,
        ))
    }

    /// The chord bound to `a` (as configured).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn chord_for(&self, a: Action) -> Option<&Chord> {
        self.bind.get(&a)
    }

    /// Feed one key press. `now` is the current time.
    ///
    /// Order of consideration:
    ///  1. a pending layered command (`Leader+Space` was pressed),
    ///  2. a pending leader (`Insert`/`Caps Lock` was pressed),
    ///  3. quick-key mode (bare quick keys only),
    ///  4. single-step chords that carry no leader (`Ctrl`, `Ctrl+Home`, ...).
    pub fn feed(&mut self, key: KeyEvent, now: Instant) -> KeyAction {
        // A leader or a layer older than the timeout no longer counts.
        let armed = match self.armed_at {
            Some(t) if now.duration_since(t) <= self.timeout => true,
            _ => {
                self.armed_at = None;
                false
            }
        };
        let layered = match self.layer_at {
            Some(t) if now.duration_since(t) <= self.layer_timeout => true,
            _ => {
                self.layer_at = None;
                self.layer_entry = None;
                false
            }
        };

        // --- 1. layered command -----------------------------------------
        if layered {
            let entry = self.layer_entry.take();
            self.layer_at = None;
            let Some(table) = entry.and_then(|e| self.layers.get(&e)).cloned() else {
                return KeyAction::None;
            };
            // Exact match first: the key WITH its modifiers, so a plain `1`
            // inside the layer hits the layered rate option and not a quick
            // key's `Shift+1`-style binding. A shifted second key falls back to
            // a same-shape match only when there is no exact one.
            // Note: `.get(&key)` is a BTreeMap lookup — the whole event is the
            // key, so a digit (`Char('1')`) matches the layered binding that
            // was stored under the same event.
            if let Some(a) = table.get(&key).copied() {
                return self.action(a);
            }
            // A shifted second key (`Shift+H`-style) still matches the plain
            // key of the same name, but only after the exact lookup above.
            if let Some(a) = table
                .iter()
                .find(|(k, _)| k.same_shape(&key))
                .map(|(_, a)| *a)
            {
                return self.action(a);
            }
            // The platform may report a digit as its own key name; a digit
            // inside a layer also matches via its character.
            if let Some(Key::Char(c)) = key.key.filter(|_| true).filter(|k| matches!(k, Key::Char(_))) {
                if c.is_ascii_digit() {
                    if let Some(a) = table
                        .iter()
                        .find(|(k, _)| k.key == Some(Key::Char(c)) && k.mods == key.mods)
                        .map(|(_, a)| *a)
                    {
                        return self.action(a);
                    }
                }
            }
            // An unbound key inside a layer does nothing and leaves the layer.
            return KeyAction::None;
        }

        // --- 2. the leader key itself ------------------------------------
        if key.key.is_none() && key.leader && key.mods == Mods::NONE {
            // Pressing the leader twice disarms it (NVDA/Caps-Lock behaviour).
            if armed {
                self.armed_at = None;
                return KeyAction::None;
            }
            self.armed_at = Some(now);
            return KeyAction::LeaderArmed;
        }

        // --- 3. leader armed: the next key completes the chord -----------
        if armed {
            self.armed_at = None;
            // The platform maps the bare keycode regardless of the leader, so
            // reconstruct the leader form of the event.
            let as_leader = KeyEvent {
                key: key.key,
                mods: key.mods,
                leader: true,
            };
            // Layer entry (Leader+Space)?
            if let Some(entry) = self.layer_entry_event_for(&as_leader) {
                self.layer_at = Some(now);
                self.layer_entry = Some(entry);
                return KeyAction::LayerArmed;
            }
            if let Some(a) = self
                .reverse
                .get(&as_leader)
                .copied()
                .or_else(|| {
                    self.reverse
                        .iter()
                        .find(|(k, _)| k.same_shape(&as_leader))
                        .map(|(_, a)| *a)
                })
            {
                return self.action(a);
            }
            // Unbound leader command: swallow it, do nothing.
            return KeyAction::None;
        }

        // --- 4. a self-contained leader chord (platform mapped Leader+X) --
        if key.leader && key.key.is_some() {
            if let Some(entry) = self.layer_entry_event_for(&key) {
                self.layer_at = Some(now);
                self.layer_entry = Some(entry);
                return KeyAction::LayerArmed;
            }
            if let Some(a) = self
                .reverse
                .get(&key)
                .copied()
                .or_else(|| {
                    self.reverse
                        .iter()
                        .find(|(k, _)| k.same_shape(&key))
                        .map(|(_, a)| *a)
                })
            {
                return self.action(a);
            }
            return KeyAction::None;
        }

        // --- 5. quick-key mode -------------------------------------------
        if self.quick_keys {
            if let Some(a) = self.quick.get(&key).copied() {
                if a == Action::QuickKeysOff {
                    self.quick_keys = false;
                }
                return self.action(a);
            }
        }

        // --- 6. plain chords (no leader) ----------------------------------
        if let Some(a) = self.reverse.get(&key).copied() {
            return self.action(a);
        }
        // A key-less modifier event ("Ctrl") also matches in its key-less form.
        if key.key.is_none() && key.mods != Mods::NONE {
            if let Some(a) = self.reverse.get(&key).copied() {
                return self.action(a);
            }
        }
        KeyAction::None
    }

    /// Map a leader-carrying event onto the stored layer-entry event.
    fn layer_entry_event_for(&self, ev: &KeyEvent) -> Option<KeyEvent> {
        if self.layers.contains_key(ev) {
            Some(*ev)
        } else {
            self.layers.keys().find(|k| k.same_shape(ev)).copied()
        }
    }

    /// Turn an action into the [`KeyAction`] the UI understands.
    fn action(&mut self, a: Action) -> KeyAction {
        match a {
            Action::QuickKeysOff => KeyAction::QuickKeysOff,
            Action::SayAll => KeyAction::Read(Lens::SayAll),
            Action::WindowTitle => KeyAction::Read(Lens::WindowTitle),
            Action::Elements => KeyAction::Read(Lens::Elements),
            Action::ReadWindow => KeyAction::Read(Lens::ReadWindow),
            Action::Headings | Action::PrevHeadings => KeyAction::Read(Lens::Headings),
            Action::Buttons => KeyAction::Read(Lens::Buttons),
            Action::FormFields => KeyAction::Read(Lens::Fields),
            Action::EditFields | Action::PrevFields => KeyAction::Read(Lens::EditFields),
            Action::Tables => KeyAction::Read(Lens::Tables),
            Action::Graphic => KeyAction::Read(Lens::Graphic),
            Action::Lists => KeyAction::Read(Lens::Lists),
            Action::ActiveItem => KeyAction::Read(Lens::ActiveItem),
            other => KeyAction::Command(other),
        }
    }
}

/// Validate a chord string without building a set (the GUI's chord editor).
pub fn validate_chord(s: &str) -> Result<(), String> {
    parse_chord(s).map(|_| ())
}

// ---------------------------------------------------------------------------
// Screen hashing (unchanged)
// ---------------------------------------------------------------------------

/// Cheap perceptual hash of a PNG screenshot, for live-reading change
/// detection.
///
/// The PNG is decoded to an 8x8 grayscale thumbnail (average of RGB), binarised
/// against the mean brightness and packed into a `u64`: a 64-bit difference
/// hash (dHash). Two captures of the same screen produce the same hash; any
/// visible change flips a few bits.
pub fn screen_hash(png: &[u8]) -> Option<u64> {
    let img = image::load_from_memory(png).ok()?;
    let small = img.thumbnail_exact(8, 8).to_luma8();
    let luma: Vec<u8> = small.pixels().map(|p| p.0[0]).collect();
    if luma.len() < 64 {
        return None;
    }
    let mean = luma.iter().map(|&v| v as u32).sum::<u32>() / luma.len() as u32;
    let mut hash = 0u64;
    for (i, &v) in luma.iter().take(64).enumerate() {
        if v as u32 >= mean {
            hash |= 1u64 << i;
        }
    }
    Some(hash)
}

/// Minimum differing bits (of 64) that counts as "the screen changed".
/// Ignores cursor flicker / antialiasing noise (0-2 bits) so the model is not
/// spammed on a static screen. Shared by the observer, the screen cache and
/// the CLI `--live` loop.
pub const CHANGE_TOLERANCE: u32 = 4;

/// How many bits differ between two hashes (Hamming distance).
pub fn hash_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Has the screen changed enough to be worth re-describing?
///
/// `tolerance` is the minimum number of differing bits out of 64 that counts as
/// a change. A blink / antialiasing jitter / cursor flicker moves 0-2 bits; a
/// real content change (new window, new text) moves many more.
pub fn screen_changed(prev: u64, next: u64, tolerance: u32) -> bool {
    hash_distance(prev, next) >= tolerance
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keybinds::BindingSet;

    fn lk() -> LeaderKey {
        LeaderKey::new()
    }

    /// A bare leader press (Insert / Caps Lock): how the platform reports it.
    fn leader_press() -> KeyEvent {
        KeyEvent {
            key: None,
            mods: Mods::NONE,
            leader: true,
        }
    }

    /// Press the leader, then `key` — returns the action `key` produced.
    fn pair(lk: &mut LeaderKey, key: KeyEvent, now: Instant) -> KeyAction {
        assert_eq!(lk.feed(leader_press(), now), KeyAction::LeaderArmed);
        lk.feed(key, now)
    }

    /// Press Leader+Space, then `key` — returns the action `key` produced.
    fn layer_pair(lk: &mut LeaderKey, key: KeyEvent, now: Instant) -> KeyAction {
        assert_eq!(
            pair(lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), now),
            KeyAction::LayerArmed
        );
        lk.feed(key, now)
    }

    #[test]
    fn leader_arms_and_expires() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(lk.feed(leader_press(), t0), KeyAction::LeaderArmed);
        assert!(lk.is_armed());
        // Two seconds later the leader is stale: the letter does nothing.
        let t1 = t0 + Duration::from_secs(3);
        assert_eq!(lk.feed(KeyEvent::letter('t'), t1), KeyAction::None);
        assert!(!lk.is_armed());
    }

    #[test]
    fn leader_press_is_a_bare_leader_event() {
        // The platform sends the leader as a key-less leader event.
        let t0 = Instant::now();
        let mut lk = lk();
        let leader = KeyEvent {
            key: None,
            mods: Mods::NONE,
            leader: true,
        };
        assert_eq!(lk.feed(leader, t0), KeyAction::LeaderArmed);
        assert_eq!(lk.feed(KeyEvent::letter('t'), t0), KeyAction::Read(Lens::WindowTitle));
    }

    #[test]
    fn leader_commands_from_defaults() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Down)), t0),
            KeyAction::Read(Lens::SayAll)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('t'), t0),
            KeyAction::Read(Lens::WindowTitle)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('b'), t0),
            KeyAction::Read(Lens::ReadWindow)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::F(7))), t0),
            KeyAction::Read(Lens::Elements)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::F(6))), t0),
            KeyAction::Read(Lens::Headings)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::F(4))), t0),
            KeyAction::Command(Action::Quit)
        );
    }

    #[test]
    fn leader_twice_disarms() {
        let t0 = Instant::now();
        let mut lk = lk();
        let leader = KeyEvent {
            key: None,
            mods: Mods::NONE,
            leader: true,
        };
        assert_eq!(lk.feed(leader, t0), KeyAction::LeaderArmed);
        assert_eq!(lk.feed(leader, t0), KeyAction::None);
        assert!(!lk.is_armed());
        // ...and the next command key does nothing.
        assert_eq!(lk.feed(KeyEvent::letter('t'), t0), KeyAction::None);
    }

    #[test]
    fn leader_space_enters_layered_mode_not_quick_keys() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0),
            KeyAction::LayerArmed
        );
        assert!(lk.is_layered());
        assert!(!lk.quick_keys());
        // ...and then the layer key runs.
        assert_eq!(
            lk.feed(KeyEvent::letter('r'), t0),
            KeyAction::Command(Action::SpeechRate)
        );
        assert!(!lk.is_layered());
    }

    #[test]
    fn layered_key_unbound_exits_the_layer_without_acting() {
        let t0 = Instant::now();
        let mut lk = lk();
        pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0);
        assert_eq!(lk.feed(KeyEvent::letter('z'), t0), KeyAction::None);
        assert!(!lk.is_layered());
        // A second key now does nothing at all.
        assert_eq!(lk.feed(KeyEvent::letter('r'), t0), KeyAction::None);
    }

    #[test]
    fn layered_commands() {
        let t0 = Instant::now();
        let mut lk = lk();
        for (c, want) in [
            ('e', KeyAction::Command(Action::ToggleSpeech)),
            ('t', KeyAction::Command(Action::SpeechToggle)),
            ('r', KeyAction::Command(Action::SpeechRate)),
            ('s', KeyAction::Command(Action::ChangeSpeechRate)),
            ('a', KeyAction::Command(Action::AdjustSpeechRate)),
            ('p', KeyAction::Command(Action::SettingsCenter)),
            ('o', KeyAction::Command(Action::OptionsMenu)),
            ('h', KeyAction::Command(Action::LayeredHelp)),
            ('1', KeyAction::Command(Action::RateOption1)),
            ('5', KeyAction::Command(Action::RateOption5)),
        ] {
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0);
            let key = if c.is_ascii_digit() {
                KeyEvent::new(Mods::NONE, Some(Key::Char(c)))
            } else {
                KeyEvent::letter(c)
            };
            assert_eq!(lk.feed(key, t0), want, "layer key {c}");
        }
    }

    #[test]
    fn layer_expires_after_its_timeout() {
        let t0 = Instant::now();
        let mut lk = lk();
        pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0);
        let t1 = t0 + Duration::from_secs(3);
        assert_eq!(lk.feed(KeyEvent::letter('r'), t1), KeyAction::None);
    }

    #[test]
    fn quick_key_mode_toggle_is_its_own_binding() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('q'), t0),
            KeyAction::Command(Action::QuickKeys)
        );
    }

    #[test]
    fn quick_keys_mode() {
        let t0 = Instant::now();
        let mut lk = lk();
        lk.set_quick_keys(true);
        assert_eq!(lk.feed(KeyEvent::letter('h'), t0), KeyAction::Read(Lens::Headings));
        assert_eq!(lk.feed(KeyEvent::letter('k'), t0), KeyAction::Read(Lens::Elements));
        assert_eq!(lk.feed(KeyEvent::letter('b'), t0), KeyAction::Read(Lens::Buttons));
        assert_eq!(lk.feed(KeyEvent::letter('f'), t0), KeyAction::Read(Lens::Fields));
        assert_eq!(lk.feed(KeyEvent::letter('e'), t0), KeyAction::Read(Lens::EditFields));
        assert_eq!(lk.feed(KeyEvent::letter('g'), t0), KeyAction::Read(Lens::Graphic));
        assert_eq!(lk.feed(KeyEvent::letter('l'), t0), KeyAction::Read(Lens::Lists));
        assert_eq!(lk.feed(KeyEvent::shift('h'), t0), KeyAction::Read(Lens::Headings));
        assert_eq!(
            lk.feed(KeyEvent::new(Mods::NONE, Some(Key::Char('6'))), t0),
            KeyAction::Read(Lens::Headings)
        );
        assert_eq!(lk.feed(KeyEvent::letter('z'), t0), KeyAction::None);

        assert_eq!(lk.feed(KeyEvent::new(Mods::NONE, Some(Key::Escape)), t0), KeyAction::QuickKeysOff);
        assert!(!lk.quick_keys());
        assert_eq!(lk.feed(KeyEvent::letter('h'), t0), KeyAction::None);
    }

    #[test]
    fn quick_keys_and_layers_do_not_collide() {
        let t0 = Instant::now();
        let mut lk = lk();
        lk.set_quick_keys(true);
        // Plain letters are quick keys, the leader is still the leader.
        assert_eq!(lk.feed(KeyEvent::letter('b'), t0), KeyAction::Read(Lens::Buttons));
        pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0);
        // The layer key only works inside the layer.
        assert_eq!(lk.feed(KeyEvent::letter('r'), t0), KeyAction::Command(Action::SpeechRate));
    }

    #[test]
    fn plain_keys_do_nothing_without_leader() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(lk.feed(KeyEvent::letter('t'), t0), KeyAction::None);
        assert_eq!(lk.feed(KeyEvent::letter('b'), t0), KeyAction::None);
        assert_eq!(lk.feed(KeyEvent::new(Mods::NONE, Some(Key::Escape)), t0), KeyAction::None);
        assert_eq!(lk.feed(KeyEvent::new(Mods::NONE, Some(Key::PageUp)), t0), KeyAction::None);
        // ...because ordinary typing must never be hijacked: no letter is bound
        // on its own except the text-review pairs (explicitly requested JAWS
        // review keys), and those do not change what typing does.
        for c in 'a'..='z' {
            let action = lk.feed(KeyEvent::letter(c), t0);
            let review = matches!(
                action,
                KeyAction::Command(Action::NextSentence)
                    | KeyAction::Command(Action::PreviousSentence)
                    | KeyAction::Command(Action::NextCharacter)
                    | KeyAction::Command(Action::PreviousCharacter)
            );
            assert!(
                action == KeyAction::None || review,
                "letter {c} produced {action:?}"
            );
        }
    }

    #[test]
    fn bare_ctrl_stops_speech_without_leader() {
        let t0 = Instant::now();
        let mut lk = lk();
        let ctrl = KeyEvent::new(Mods { ctrl: true, ..Mods::NONE }, None);
        assert_eq!(lk.feed(ctrl, t0), KeyAction::Command(Action::StopSpeech));
    }

    #[test]
    fn ctrl_document_navigation_bindings() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::Home), t0), KeyAction::Command(Action::TopOfDocument));
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::End), t0), KeyAction::Command(Action::BottomOfDocument));
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::Right), t0), KeyAction::Command(Action::NextWordDoc));
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::Left), t0), KeyAction::Command(Action::PreviousWordDoc));
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::Up), t0), KeyAction::Command(Action::PreviousParagraph));
        assert_eq!(lk.feed(KeyEvent::ctrl(Key::Down), t0), KeyAction::Command(Action::NextParagraph));
    }

    #[test]
    fn table_navigation_bindings() {
        let t0 = Instant::now();
        let mut lk = lk();
        // Leader+Ctrl+T: leader armed, then Ctrl+T.
        assert_eq!(
            pair(&mut lk, KeyEvent::ctrl(Key::Char('t')), t0),
            KeyAction::Command(Action::TableCell)
        );
        let alt_ctrl_right = KeyEvent::new(
            Mods { ctrl: true, alt: true, ..Mods::NONE },
            Some(Key::Right),
        );
        assert_eq!(
            lk.feed(alt_ctrl_right, t0),
            KeyAction::Command(Action::TableMoveRight)
        );
    }

    #[test]
    fn text_review_bindings() {
        let t0 = Instant::now();
        let mut lk = lk();
        // Character review is unbound by default: bare Left/Right are global
        // listen-only keys and must NOT fire a read on every arrow press in a
        // foreign app (they stay None; bind them in [keybinds] if wanted).
        assert_eq!(
            lk.feed(KeyEvent::new(Mods::NONE, Some(Key::Right)), t0),
            KeyAction::None
        );
        assert_eq!(
            lk.feed(KeyEvent::new(Mods::NONE, Some(Key::Left)), t0),
            KeyAction::None
        );
        let ca = Mods { ctrl: true, alt: true, ..Mods::NONE };
        assert_eq!(
            lk.feed(KeyEvent::new(ca, Some(Key::Char('n'))), t0),
            KeyAction::Command(Action::NextSentence)
        );
        assert_eq!(
            lk.feed(KeyEvent::new(ca, Some(Key::Char('p'))), t0),
            KeyAction::Command(Action::PreviousSentence)
        );
    }

    #[test]
    fn help_actions() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('h'), t0),
            KeyAction::Command(Action::Hotkeys)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::F(1))), t0),
            KeyAction::Command(Action::Help)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('w'), t0),
            KeyAction::Command(Action::AppKeystrokes)
        );
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('j'), t0),
            KeyAction::Command(Action::AppWindow)
        );
    }

    #[test]
    fn refresh_screen_is_leader_escape() {
        let t0 = Instant::now();
        let mut lk = lk();
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Escape)), t0),
            KeyAction::Command(Action::RefreshScreen)
        );
    }

    #[test]
    fn custom_bindings_drive_the_machine() {
        let t0 = Instant::now();
        let set = BindingSet::from_pairs(&[
            ("say_all".into(), "Leader+Home".into()),
            ("speech_rate".into(), "Leader+Space,9".into()),
            ("stop_speech".into(), "Alt".into()),
        ]);
        let mut lk = LeaderKey::with_bindings(&set);
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Home)), t0),
            KeyAction::Read(Lens::SayAll)
        );
        pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Space)), t0);
        assert_eq!(lk.feed(KeyEvent::letter('9'), t0), KeyAction::Command(Action::SpeechRate));
        assert_eq!(
            lk.feed(KeyEvent::new(Mods { alt: true, ..Mods::NONE }, None), t0),
            KeyAction::Command(Action::StopSpeech)
        );
        // The old default no longer fires.
        assert_eq!(
            pair(&mut lk, KeyEvent::new(Mods::NONE, Some(Key::Down)), t0),
            KeyAction::None
        );
    }

    #[test]
    fn reloading_bindings_applies_to_the_same_machine() {
        let t0 = Instant::now();
        let mut lk = lk();
        let set = BindingSet::from_pairs(&[("window_title".into(), "Leader+T".into())]);
        lk.load(&set);
        assert_eq!(
            pair(&mut lk, KeyEvent::letter('t'), t0),
            KeyAction::Read(Lens::WindowTitle)
        );
    }

    #[test]
    fn config_for_replaces_prompt_only() {
        let cfg = Config::default();
        let c = Lens::Elements.config_for(&cfg);
        assert!(c.prompt.contains("links and buttons"));
        assert_eq!(c.base_url, cfg.base_url);
        assert_eq!(c.model, cfg.model);
    }

    #[test]
    fn prompt_includes_instruction() {
        let p = Lens::WindowTitle.prompt("Describe the screen.");
        assert!(p.starts_with("Describe the screen."));
        assert!(p.contains("Task:"));
        assert!(p.to_lowercase().contains("title"));
    }

    fn png_from_luma(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Vec<u8> {
        let buf: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                let v = f(x, y);
                [v, v, v]
            })
            .collect();
        let img = image::RgbImage::from_raw(w, h, buf).unwrap();
        let mut out = Vec::new();
        let mut cur = std::io::Cursor::new(&mut out);
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cur, image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn identical_screens_hash_equal() {
        let a = png_from_luma(64, 64, |x, y| ((x * 4 + y) % 256) as u8);
        let b = a.clone();
        let ha = screen_hash(&a).unwrap();
        let hb = screen_hash(&b).unwrap();
        assert_eq!(ha, hb);
        assert!(!screen_changed(ha, hb, 4));
    }

    #[test]
    fn changed_screen_hashes_differ() {
        let a = png_from_luma(64, 64, |x, _| if x < 32 { 0 } else { 255 });
        let b = png_from_luma(64, 64, |x, _| if x < 16 { 0 } else { 255 });
        let ha = screen_hash(&a).unwrap();
        let hb = screen_hash(&b).unwrap();
        assert_ne!(ha, hb);
        assert!(screen_changed(ha, hb, 4));
    }

    #[test]
    fn garbage_png_has_no_hash() {
        assert!(screen_hash(b"not a png").is_none());
        assert_eq!(hash_distance(0b1011, 0b0001), 2);
    }
}
