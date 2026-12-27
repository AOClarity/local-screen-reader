//! System-wide keyboard listener (the `global-keys` feature).
//!
//! A screen reader has to read OTHER apps, so the JAWS/NVDA leader key must
//! work while Chrome / Terminal / anything else is frontmost. `rdev::listen`
//! installs a system-wide hook (X11 RECORD on Linux, a CGEventTap on macOS, a
//! `WH_KEYBOARD_LL` hook on Windows) and hands us every key press.
//!
//! Design:
//!   * `spawn()` starts ONE detached listener thread that forwards only
//!     `KeyPress` events to the UI thread over a callback (the GUI passes a
//!     closure that sends `WorkerMsg::GlobalKey` on its mpsc channel).
//!   * The keys are fed through the SAME `lens::LeaderKey` state machine as the
//!     in-window egui keys, so behaviour is identical on both paths.
//!   * The thread stops when `rdev::listen` returns — i.e. on the stop flag for
//!     Linux/Windows (the callback breaks the loop) or when the process exits
//!     (macOS: rdev's tap runs a CFRunLoop that rdev exposes no way to stop, so
//!     the thread is detached and simply dies with the process).
//!   * Errors are never fatal: a headless box (`DISPLAY` unset) gets
//!     `ListenError::MissingDisplayError`, macOS without Accessibility gets
//!     `EventTapError`; both are reported through `on_error` and the app keeps
//!     running with in-window keys only.
//!
//! Without the `global-keys` feature `spawn()` returns `None` and the listener
//! code is compiled out, so the rest of the crate is unchanged.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::lens::KeyEvent;
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
use std::sync::Mutex;
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
use crate::lens::{Key, Mods};

/// Why the global listener stopped (or could not start).
///
/// Always compiled so the GUI's quit path and message handling do not depend
/// on the feature; it is only ever constructed when `global-keys` is on.
#[cfg_attr(
    not(any(feature = "global-keys", test)),
    allow(dead_code)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListenFailure {
    /// `rdev::listen` returned an error. The payload is the `Debug` rendering
    /// of `rdev::ListenError`: "MissingDisplayError" (no X display),
    /// "EventTapError" (macOS: Accessibility permission missing), ...
    Backend(String),
    /// The listener thread panicked.
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    Panicked,
}

impl ListenFailure {
    /// A message for the status line / stderr.
    pub fn describe(&self) -> String {
        match self {
            ListenFailure::Backend(e) => format!("global key listener stopped: {e}"),
            ListenFailure::Panicked => "global key listener thread panicked".to_string(),
        }
    }

    /// `true` when the failure is almost certainly the macOS Accessibility
    /// permission being missing (a NULL CGEventTap).
    #[cfg_attr(not(any(feature = "global-keys", test)), allow(dead_code))]
    pub fn looks_like_permission(&self) -> bool {
        matches!(self, ListenFailure::Backend(e) if e.contains("EventTap"))
            || crate::accessibility::needs_permission()
    }
}

/// A running (or failed) global listener.
pub struct Listener {
    pub(crate) stop: Arc<AtomicBool>,
    /// Set to `true` by the thread once the listener has returned, i.e. the
    /// listener is no longer delivering keys.
    pub(crate) stopped: Arc<AtomicBool>,
}

impl Listener {
    /// Stop asking for events (best effort — see the module docs for the macOS
    /// caveat, where the thread's CFRunLoop cannot be interrupted).
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// Has the listener thread exited?
    #[cfg_attr(not(any(feature = "global-keys", test)), allow(dead_code))]
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

/// Start the global keyboard listener.
///
/// `on_key` is called (on the listener thread) for every `KeyPress` that maps
/// to an event the leader state machine understands; `on_error` is called once
/// if the backend fails to start or dies.
///
/// Returns `None` when the `global-keys` feature is not compiled in.
#[cfg(feature = "global-keys")]
pub fn spawn(
    on_key: impl Fn(KeyEvent) + Send + 'static,
    on_error: impl Fn(ListenFailure) + Send + Sync + 'static,
) -> Option<Listener> {
    // macOS uses our own CGEventTap: rdev's keycode→Key mapping calls the Text
    // Services Manager (`TSMCurrentKeyboardInputSourceRefCreate`), which asserts
    // it is on the main thread and traps (SIGTRAP) from the listener thread.
    #[cfg(target_os = "macos")]
    {
        return crate::macos_keys::spawn(on_key, on_error);
    }

    #[cfg(not(target_os = "macos"))]
    {
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let thread_stopped = Arc::clone(&stopped);
    // The thread consumes `on_error`; keep a clone-capable copy for the
    // spawn-failure path by boxing the shared callback.
    let on_error: Arc<dyn Fn(ListenFailure) + Send + Sync> = Arc::new(on_error);

    let thread_on_error = Arc::clone(&on_error);
    let spawned = std::thread::Builder::new()
        .name("lsr-global-keys".to_string())
        .spawn(move || {
            // The modifier keys rdev reports as ordinary presses are tracked
            // here so the *next* key event carries the right flags
            // (`Ctrl+Home`, `Shift+H`, `Leader+Ctrl+T`).
            let mods = Arc::new(Mutex::new(Mods::NONE));
            let listen_mods = Arc::clone(&mods);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rdev::listen(move |event| {
                    if thread_stop.load(Ordering::SeqCst) {
                        // Linux/Windows: rdev keeps calling us until the process
                        // exits, so an early return at least stops the work.
                        return;
                    }
                    match event.event_type {
                        // Only key presses: releases would double-fire every
                        // command — except modifier *releases*, which update the
                        // held-modifier state.
                        rdev::EventType::KeyPress(key) => {
                            let held = mods_for_key(key, *listen_mods.lock().unwrap_or_else(|e| e.into_inner()));
                            if let Ok(mut m) = listen_mods.lock() {
                                *m = held;
                            }
                            if let Some(ev) = rdev_key_to_event_with(key, held) {
                                on_key(ev);
                            }
                        }
                        rdev::EventType::KeyRelease(key) => {
                            if let Ok(mut m) = listen_mods.lock() {
                                *m = cleared_for_key(key, *m);
                            }
                        }
                        _ => {}
                    }
                })
            }));
            thread_stopped.store(true, Ordering::SeqCst);
            match result {
                Ok(Ok(())) => {}
                Ok(Err(e)) => thread_on_error(ListenFailure::Backend(format!("{e:?}"))),
                Err(_) => thread_on_error(ListenFailure::Panicked),
            }
        });

    match spawned {
        Ok(_handle) => Some(Listener { stop, stopped }),
        Err(e) => {
            on_error(ListenFailure::Backend(format!(
                "could not spawn listener thread: {e}"
            )));
            None
        }
    }
    }
}

/// `None` when the feature is compiled out — the GUI then only handles
/// in-window keys.
#[cfg(not(feature = "global-keys"))]
pub fn spawn(
    _on_key: impl Fn(KeyEvent) + Send + 'static,
    _on_error: impl Fn(ListenFailure) + Send + 'static,
) -> Option<Listener> {
    None
}

/// `true` when the global listener is compiled into this binary.
pub const fn compiled_in() -> bool {
    cfg!(feature = "global-keys")
}

/// One-line state for `--list-config`.
#[cfg(any(feature = "global-keys", feature = "gui"))]
pub fn status_summary() -> String {
    #[cfg(not(feature = "global-keys"))]
    {
        "not compiled in (rebuild with --features global-keys)".to_string()
    }
    #[cfg(all(feature = "global-keys", target_os = "macos"))]
    {
        format!(
            "system-wide listener via CGEventTap (accessibility: {})",
            crate::accessibility::status_summary()
        )
    }
    #[cfg(all(feature = "global-keys", not(target_os = "macos")))]
    {
        "system-wide listener via rdev".to_string()
    }
}

/// Map an `rdev::Key` onto the state machine's [`KeyEvent`].
///
/// This mirrors `gui::key_to_event`, which does the same for `egui::Key`: both
/// paths feed the SAME `lens::LeaderKey` state machine, so a chord behaves
/// identically whether the window has focus or not.
///
/// Modifiers are derived from the key itself (rdev reports the modifier keys
/// as ordinary keys, so `Ctrl+Home` arrives as `ControlLeft` then `Home` — the
/// state machine matches the `Home` event carrying `ctrl` via
/// [`rdev_event_to_key_event`], which knows the held-modifier state).
///
/// Returns `None` for keys the shortcuts do not use; callers treat those as
/// `KeyEvent::Other`-equivalent (nothing), which disarms a pending leader (like
/// NVDA/JAWS: an unbound key after Insert cancels it).
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
#[cfg_attr(not(test), allow(dead_code))]
pub fn rdev_key_to_event(key: rdev::Key) -> Option<KeyEvent> {
    rdev_key_to_event_with(key, Mods::NONE)
}

/// The held-modifier state after `key` was pressed.
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
fn mods_for_key(key: rdev::Key, mut held: Mods) -> Mods {
    use rdev::Key as K;
    match key {
        K::ControlLeft | K::ControlRight => held.ctrl = true,
        K::ShiftLeft | K::ShiftRight => held.shift = true,
        K::Alt | K::AltGr => held.alt = true,
        _ => {}
    }
    held
}

/// The held-modifier state after `key` was released.
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
fn cleared_for_key(key: rdev::Key, mut held: Mods) -> Mods {
    use rdev::Key as K;
    match key {
        K::ControlLeft | K::ControlRight => held.ctrl = false,
        K::ShiftLeft | K::ShiftRight => held.shift = false,
        K::Alt | K::AltGr => held.alt = false,
        _ => {}
    }
    held
}

/// Map an `rdev::Key` with the modifier flags known to be held.
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
pub fn rdev_key_to_event_with(key: rdev::Key, mods: Mods) -> Option<KeyEvent> {
    use rdev::Key as K;
    let key = match key {
        K::Insert | K::CapsLock => {
            // The leader key itself: a bare leader event (the state machine
            // arms on it, and it doubles as "Insert" inside a chord).
            return Some(KeyEvent {
                key: None,
                mods,
                leader: true,
            });
        }
        K::UpArrow => Key::Up,
        K::DownArrow => Key::Down,
        K::LeftArrow => Key::Left,
        K::RightArrow => Key::Right,
        K::PageUp => Key::PageUp,
        K::PageDown => Key::PageDown,
        K::Home => Key::Home,
        K::End => Key::End,
        K::Tab => Key::Tab,
        K::Space => Key::Space,
        K::Escape => Key::Escape,
        K::Return => Key::Enter,
        K::Delete => Key::Delete,
        K::F1 => Key::F(1),
        K::F2 => Key::F(2),
        K::F3 => Key::F(3),
        K::F4 => Key::F(4),
        K::F5 => Key::F(5),
        K::F6 => Key::F(6),
        K::F7 => Key::F(7),
        K::F8 => Key::F(8),
        K::F9 => Key::F(9),
        K::F10 => Key::F(10),
        K::F11 => Key::F(11),
        K::F12 => Key::F(12),
        // A bare Ctrl press is the "stop speaking" command.
        K::ControlLeft | K::ControlRight => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    ctrl: true,
                    ..mods
                },
                leader: false,
            });
        }
        K::ShiftLeft | K::ShiftRight => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    shift: true,
                    ..mods
                },
                leader: false,
            });
        }
        K::Alt | K::AltGr => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    alt: true,
                    ..mods
                },
                leader: false,
            });
        }
        K::KeyA => Key::Char('a'),
        K::KeyB => Key::Char('b'),
        K::KeyC => Key::Char('c'),
        K::KeyD => Key::Char('d'),
        K::KeyE => Key::Char('e'),
        K::KeyF => Key::Char('f'),
        K::KeyG => Key::Char('g'),
        K::KeyH => Key::Char('h'),
        K::KeyI => Key::Char('i'),
        K::KeyJ => Key::Char('j'),
        K::KeyK => Key::Char('k'),
        K::KeyL => Key::Char('l'),
        K::KeyM => Key::Char('m'),
        K::KeyN => Key::Char('n'),
        K::KeyO => Key::Char('o'),
        K::KeyP => Key::Char('p'),
        K::KeyQ => Key::Char('q'),
        K::KeyR => Key::Char('r'),
        K::KeyS => Key::Char('s'),
        K::KeyT => Key::Char('t'),
        K::KeyU => Key::Char('u'),
        K::KeyV => Key::Char('v'),
        K::KeyW => Key::Char('w'),
        K::KeyX => Key::Char('x'),
        K::KeyY => Key::Char('y'),
        K::KeyZ => Key::Char('z'),
        K::Num0 => Key::Char('0'),
        K::Num1 => Key::Char('1'),
        K::Num2 => Key::Char('2'),
        K::Num3 => Key::Char('3'),
        K::Num4 => Key::Char('4'),
        K::Num5 => Key::Char('5'),
        K::Num6 => Key::Char('6'),
        K::Num7 => Key::Char('7'),
        K::Num8 => Key::Char('8'),
        K::Num9 => Key::Char('9'),
        _ => return None,
    };
    Some(KeyEvent::new(mods, Some(key)))
}

#[cfg(all(test, feature = "global-keys", not(target_os = "macos")))]
mod rdev_mapping_tests {
    use super::*;
    use rdev::Key as K;

    #[test]
    fn rdev_mapping_covers_the_new_keys() {
        assert_eq!(rdev_key_to_event(K::Insert), Some(KeyEvent { key: None, mods: Mods::NONE, leader: true }));
        assert_eq!(rdev_key_to_event(K::CapsLock), Some(KeyEvent { key: None, mods: Mods::NONE, leader: true }));
        assert_eq!(rdev_key_to_event(K::DownArrow), Some(KeyEvent::new(Mods::NONE, Some(Key::Down))));
        assert_eq!(rdev_key_to_event(K::UpArrow), Some(KeyEvent::new(Mods::NONE, Some(Key::Up))));
        assert_eq!(rdev_key_to_event(K::LeftArrow), Some(KeyEvent::new(Mods::NONE, Some(Key::Left))));
        assert_eq!(rdev_key_to_event(K::RightArrow), Some(KeyEvent::new(Mods::NONE, Some(Key::Right))));
        assert_eq!(rdev_key_to_event(K::PageUp), Some(KeyEvent::new(Mods::NONE, Some(Key::PageUp))));
        assert_eq!(rdev_key_to_event(K::PageDown), Some(KeyEvent::new(Mods::NONE, Some(Key::PageDown))));
        assert_eq!(rdev_key_to_event(K::Home), Some(KeyEvent::new(Mods::NONE, Some(Key::Home))));
        assert_eq!(rdev_key_to_event(K::End), Some(KeyEvent::new(Mods::NONE, Some(Key::End))));
        assert_eq!(rdev_key_to_event(K::Tab), Some(KeyEvent::new(Mods::NONE, Some(Key::Tab))));
        assert_eq!(rdev_key_to_event(K::Space), Some(KeyEvent::new(Mods::NONE, Some(Key::Space))));
        assert_eq!(rdev_key_to_event(K::Escape), Some(KeyEvent::new(Mods::NONE, Some(Key::Escape))));
        assert_eq!(rdev_key_to_event(K::Return), Some(KeyEvent::new(Mods::NONE, Some(Key::Enter))));
        assert_eq!(rdev_key_to_event(K::F1), Some(KeyEvent::new(Mods::NONE, Some(Key::F(1)))));
        assert_eq!(rdev_key_to_event(K::F2), Some(KeyEvent::new(Mods::NONE, Some(Key::F(2)))));
        assert_eq!(rdev_key_to_event(K::F4), Some(KeyEvent::new(Mods::NONE, Some(Key::F(4)))));
        assert_eq!(rdev_key_to_event(K::F6), Some(KeyEvent::new(Mods::NONE, Some(Key::F(6)))));
        assert_eq!(rdev_key_to_event(K::F7), Some(KeyEvent::new(Mods::NONE, Some(Key::F(7)))));
        assert_eq!(rdev_key_to_event(K::KeyT), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('t')))));
        assert_eq!(rdev_key_to_event(K::KeyQ), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('q')))));
        assert_eq!(rdev_key_to_event(K::Num6), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('6')))));
        assert_eq!(rdev_key_to_event(K::Unknown(0xFF)), None);
    }

    #[test]
    fn bare_modifier_keys_are_bare_modifier_events() {
        let ctrl = rdev_key_to_event(K::ControlLeft).unwrap();
        assert!(ctrl.key.is_none());
        assert!(ctrl.mods.ctrl);
        let ctrl_r = rdev_key_to_event(K::ControlRight).unwrap();
        assert!(ctrl_r.mods.ctrl);
        let shift = rdev_key_to_event(K::ShiftLeft).unwrap();
        assert!(shift.mods.shift);
        let alt = rdev_key_to_event(K::Alt).unwrap();
        assert!(alt.mods.alt);
        // A plain letter is not a modifier event.
        let t = rdev_key_to_event(K::KeyT).unwrap();
        assert!(!t.mods.ctrl && !t.mods.shift && !t.mods.alt);
    }

    #[test]
    fn modifier_state_tracks_press_and_release() {
        let mut m = Mods::NONE;
        m = mods_for_key(K::ControlLeft, m);
        assert!(m.ctrl && !m.shift);
        m = mods_for_key(K::ShiftLeft, m);
        assert!(m.ctrl && m.shift);
        m = cleared_for_key(K::ControlLeft, m);
        assert!(!m.ctrl && m.shift);
        m = cleared_for_key(K::ShiftLeft, m);
        assert_eq!(m, Mods::NONE);
    }

    #[test]
    fn held_modifiers_are_carried_on_the_key_event() {
        let ctrl_home = rdev_key_to_event_with(
            K::Home,
            Mods { ctrl: true, ..Mods::NONE },
        )
        .unwrap();
        assert_eq!(ctrl_home, KeyEvent::ctrl(Key::Home));
        let shift_h = rdev_key_to_event_with(
            K::KeyH,
            Mods { shift: true, ..Mods::NONE },
        )
        .unwrap();
        assert_eq!(shift_h, KeyEvent::shift('h'));
        let ctrl_alt_right = rdev_key_to_event_with(
            K::RightArrow,
            Mods { ctrl: true, alt: true, ..Mods::NONE },
        )
        .unwrap();
        assert_eq!(
            ctrl_alt_right,
            KeyEvent::new(
                Mods { ctrl: true, alt: true, ..Mods::NONE },
                Some(Key::Right)
            )
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_predicate_matches_build() {
        assert_eq!(compiled_in(), cfg!(feature = "global-keys"));
        assert!(!status_summary().is_empty());
    }

    #[test]
    fn failure_description_is_non_empty() {
        assert!(ListenFailure::Backend("MissingDisplayError".into())
            .describe()
            .contains("global key listener"));
        assert!(!ListenFailure::Panicked.describe().is_empty());
    }
}
