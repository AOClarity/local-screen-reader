//! The "lens" layer: targeted prompts (JAWS/NVDA-style commands), the
//! leader-key state machine, and the cheap screen-change detector used by
//! realtime / live reading.
//!
//! Everything here is pure logic (no egui, no I/O) so it is unit-testable and
//! shared by the GUI and the `--live` CLI loop.

use std::time::{Duration, Instant};

use crate::config::Config;

/// How long a leader key (Insert / Caps Lock) stays armed.
pub const LEADER_TIMEOUT: Duration = Duration::from_secs(2);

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
    /// Quick-key K — links.
    Links,
    /// Quick-key B — buttons.
    Buttons,
    /// Quick-key F — form fields.
    Fields,
    /// Quick-key T — tables.
    Tables,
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

/// Key events the leader/quick-key state machine reacts to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEvent {
    /// Insert or Caps Lock (remapped to Insert by the user's keymap).
    Leader,
    ArrowDown,
    /// A letter key, lowercase (`'a'`..`'z'`).
    Letter(char),
    F4,
    F7,
    Escape,
    Space,
    /// Any other key: disarms a pending leader without doing anything.
    Other,
}

/// What the UI should do after a key event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    /// Leader armed (waiting for a command key); expires after `LEADER_TIMEOUT`.
    LeaderArmed,
    /// Run a targeted read.
    Read(Lens),
    /// Leader + S: toggle speech output.
    ToggleSpeech,
    /// Leader + F4: quit the app.
    Quit,
    /// Leader + Space: toggle quick-key mode.
    ToggleQuickKeys,
    /// Escape: left quick-key mode.
    QuickKeysOff,
    /// Nothing to do.
    None,
}

/// Leader-key state machine (Insert / Caps Lock, like NVDA and JAWS).
#[derive(Debug, Clone)]
pub struct LeaderKey {
    armed_at: Option<Instant>,
    quick_keys: bool,
    timeout: Duration,
}

impl Default for LeaderKey {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaderKey {
    pub fn new() -> Self {
        LeaderKey {
            armed_at: None,
            quick_keys: false,
            timeout: LEADER_TIMEOUT,
        }
    }

    /// Only used by tests; the default timeout is [`LEADER_TIMEOUT`].
    #[cfg(test)]
    fn with_timeout(timeout: Duration) -> Self {
        LeaderKey {
            armed_at: None,
            quick_keys: false,
            timeout,
        }
    }

    /// Is a leader key currently armed (and not expired)?
    pub fn is_armed(&self) -> bool {
        self.armed_at.is_some()
    }

    pub fn quick_keys(&self) -> bool {
        self.quick_keys
    }

    pub fn set_quick_keys(&mut self, on: bool) {
        self.quick_keys = on;
    }

    /// Forget an armed leader (called when the window loses focus, or after a
    /// command was dispatched).
    pub fn reset(&mut self) {
        self.armed_at = None;
    }

    /// Feed one key press. `now` is the current time.
    pub fn feed(&mut self, key: KeyEvent, now: Instant) -> KeyAction {
        // A leader older than the timeout no longer counts.
        let armed = match self.armed_at {
            Some(t) if now.duration_since(t) <= self.timeout => true,
            _ => {
                self.armed_at = None;
                false
            }
        };

        match key {
            KeyEvent::Leader => {
                // Pressing the leader twice disarms it (NVDA/Caps-Lock behaviour).
                if armed {
                    self.armed_at = None;
                    KeyAction::None
                } else {
                    self.armed_at = Some(now);
                    KeyAction::LeaderArmed
                }
            }
            _ if armed => {
                self.armed_at = None;
                match key {
                    KeyEvent::ArrowDown => KeyAction::Read(Lens::SayAll),
                    KeyEvent::Letter('t') => KeyAction::Read(Lens::WindowTitle),
                    KeyEvent::Letter('b') => KeyAction::Read(Lens::ReadWindow),
                    KeyEvent::F7 => KeyAction::Read(Lens::Elements),
                    KeyEvent::Letter('s') => KeyAction::ToggleSpeech,
                    KeyEvent::F4 => KeyAction::Quit,
                    KeyEvent::Space => KeyAction::ToggleQuickKeys,
                    // Unbound leader command: swallow it, do nothing.
                    _ => KeyAction::None,
                }
            }
            _ if self.quick_keys => match key {
                KeyEvent::Escape => {
                    self.quick_keys = false;
                    KeyAction::QuickKeysOff
                }
                KeyEvent::Letter('h') => KeyAction::Read(Lens::Headings),
                KeyEvent::Letter('k') => KeyAction::Read(Lens::Links),
                KeyEvent::Letter('b') => KeyAction::Read(Lens::Buttons),
                KeyEvent::Letter('f') => KeyAction::Read(Lens::Fields),
                KeyEvent::Letter('t') => KeyAction::Read(Lens::Tables),
                _ => KeyAction::None,
            },
            _ => KeyAction::None,
        }
    }
}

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

    #[test]
    fn leader_arms_and_expires() {
        let t0 = Instant::now();
        let mut lk = LeaderKey::with_timeout(Duration::from_secs(2));
        assert_eq!(lk.feed(KeyEvent::Leader, t0), KeyAction::LeaderArmed);
        assert!(lk.is_armed());
        // Two seconds later the leader is stale: the letter does nothing.
        let t1 = t0 + Duration::from_secs(3);
        assert_eq!(lk.feed(KeyEvent::Letter('t'), t1), KeyAction::None);
        assert!(!lk.is_armed());
    }

    #[test]
    fn leader_commands() {
        let t0 = Instant::now();
        let mut lk = LeaderKey::new();
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::ArrowDown, t0), KeyAction::Read(Lens::SayAll));

        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Letter('t'), t0), KeyAction::Read(Lens::WindowTitle));
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Letter('b'), t0), KeyAction::Read(Lens::ReadWindow));
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::F7, t0), KeyAction::Read(Lens::Elements));
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Letter('s'), t0), KeyAction::ToggleSpeech);
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::F4, t0), KeyAction::Quit);
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Space, t0), KeyAction::ToggleQuickKeys);
    }

    #[test]
    fn leader_twice_disarms() {
        let t0 = Instant::now();
        let mut lk = LeaderKey::new();
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Leader, t0), KeyAction::None);
        assert!(!lk.is_armed());
        // ...and the next command key does nothing.
        assert_eq!(lk.feed(KeyEvent::Letter('t'), t0), KeyAction::None);
    }

    #[test]
    fn quick_keys_mode() {
        let t0 = Instant::now();
        let mut lk = LeaderKey::new();
        lk.feed(KeyEvent::Leader, t0);
        assert_eq!(lk.feed(KeyEvent::Space, t0), KeyAction::ToggleQuickKeys);
        lk.set_quick_keys(true);

        assert_eq!(lk.feed(KeyEvent::Letter('h'), t0), KeyAction::Read(Lens::Headings));
        assert_eq!(lk.feed(KeyEvent::Letter('k'), t0), KeyAction::Read(Lens::Links));
        assert_eq!(lk.feed(KeyEvent::Letter('b'), t0), KeyAction::Read(Lens::Buttons));
        assert_eq!(lk.feed(KeyEvent::Letter('f'), t0), KeyAction::Read(Lens::Fields));
        assert_eq!(lk.feed(KeyEvent::Letter('t'), t0), KeyAction::Read(Lens::Tables));
        assert_eq!(lk.feed(KeyEvent::Letter('z'), t0), KeyAction::None);

        assert_eq!(lk.feed(KeyEvent::Escape, t0), KeyAction::QuickKeysOff);
        assert!(!lk.quick_keys());
        assert_eq!(lk.feed(KeyEvent::Letter('h'), t0), KeyAction::None);
    }

    #[test]
    fn plain_keys_do_nothing_without_leader() {
        let t0 = Instant::now();
        let mut lk = LeaderKey::new();
        assert_eq!(lk.feed(KeyEvent::Letter('t'), t0), KeyAction::None);
        assert_eq!(lk.feed(KeyEvent::ArrowDown, t0), KeyAction::None);
        assert_eq!(lk.feed(KeyEvent::Escape, t0), KeyAction::None);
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
