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
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rdev::listen(move |event| {
                    if thread_stop.load(Ordering::SeqCst) {
                        // Linux/Windows: rdev keeps calling us until the process
                        // exits, so an early return at least stops the work.
                        return;
                    }
                    // Only key presses: releases would double-fire every command.
                    if let rdev::EventType::KeyPress(key) = event.event_type {
                        if let Some(ev) = rdev_key_to_event(key) {
                            on_key(ev);
                        }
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

/// Map an `rdev::Key` onto the leader state machine's [`KeyEvent`].
///
/// This mirrors `gui::key_to_event`, which does the same for `egui::Key`: both
/// paths feed the SAME `lens::LeaderKey` state machine, so a chord behaves
/// identically whether the window has focus or not.
///
/// Returns `None` for keys the shortcuts do not use; callers treat those as
/// `KeyEvent::Other`, which disarms a pending leader (like NVDA/JAWS: an
/// unbound key after Insert cancels it).
#[cfg(all(feature = "global-keys", not(target_os = "macos")))]
pub fn rdev_key_to_event(key: rdev::Key) -> Option<KeyEvent> {
    use rdev::Key;
    Some(match key {
        // Insert and Caps Lock are both the leader. On macOS the physical
        // Insert key only exists on external keyboards (keycode 114); Caps Lock
        // is the laptop-friendly alternative.
        Key::Insert | Key::CapsLock => KeyEvent::Leader,
        Key::DownArrow => KeyEvent::ArrowDown,
        Key::F4 => KeyEvent::F4,
        Key::F7 => KeyEvent::F7,
        Key::Escape => KeyEvent::Escape,
        Key::Space => KeyEvent::Space,
        Key::KeyT => KeyEvent::Letter('t'),
        Key::KeyB => KeyEvent::Letter('b'),
        Key::KeyS => KeyEvent::Letter('s'),
        Key::KeyH => KeyEvent::Letter('h'),
        Key::KeyK => KeyEvent::Letter('k'),
        Key::KeyF => KeyEvent::Letter('f'),
        _ => return None,
    })
}

#[cfg(all(test, feature = "global-keys", not(target_os = "macos")))]
mod rdev_mapping_tests {
    use super::*;
    use rdev::Key;

    #[test]
    fn rdev_mapping_covers_shortcuts() {
        assert_eq!(rdev_key_to_event(Key::Insert), Some(KeyEvent::Leader));
        assert_eq!(rdev_key_to_event(Key::CapsLock), Some(KeyEvent::Leader));
        assert_eq!(rdev_key_to_event(Key::DownArrow), Some(KeyEvent::ArrowDown));
        assert_eq!(rdev_key_to_event(Key::F4), Some(KeyEvent::F4));
        assert_eq!(rdev_key_to_event(Key::F7), Some(KeyEvent::F7));
        assert_eq!(rdev_key_to_event(Key::Escape), Some(KeyEvent::Escape));
        assert_eq!(rdev_key_to_event(Key::Space), Some(KeyEvent::Space));
        for (k, c) in [
            (Key::KeyT, 't'),
            (Key::KeyB, 'b'),
            (Key::KeyS, 's'),
            (Key::KeyH, 'h'),
            (Key::KeyK, 'k'),
            (Key::KeyF, 'f'),
        ] {
            assert_eq!(rdev_key_to_event(k), Some(KeyEvent::Letter(c)));
        }
        assert_eq!(rdev_key_to_event(Key::KeyZ), None);
        assert_eq!(rdev_key_to_event(Key::ShiftLeft), None);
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
