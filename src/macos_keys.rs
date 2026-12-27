//! macOS system-wide key listener via a raw `CGEventTap`.
//!
//! We do NOT use `rdev` on macOS: rdev's keycode→`Key` mapping calls
//! `TSMCurrentKeyboardInputSourceRefCreate` (Text Services Manager) to read the
//! keyboard layout, and that API asserts it runs on the MAIN thread. Run from
//! the listener thread it traps with `dispatch_assert_queue_fail` → SIGTRAP on
//! the first key press (crash reports show the faulting thread named
//! `lsr-global-keys`). So on macOS we install our own tap and map raw keycodes
//! ourselves (the ANSI keycodes are layout-independent), which needs no TSM.
//!
//! `rdev` remains the backend on Linux (X11 RECORD) and Windows.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::globalkeys::{ListenFailure, Listener};
use crate::lens::KeyEvent;

// --- CoreGraphics / CoreFoundation FFI ------------------------------------

type CGEventRef = *const c_void;
type CGEventTapProxy = *const c_void;
type CGEventTapRef = *const c_void;
type CGEventTapCallBack =
    extern "C" fn(CGEventTapProxy, u32, CGEventRef, *mut c_void) -> CGEventRef;

// CGEventType
const K_CG_EVENT_KEY_DOWN: u32 = 10;
const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
// CGEventField
const K_CG_EVENT_FIELD_KEYBOARD_KEYCODE: u32 = 9;
const K_CG_EVENT_FIELD_FLAGS_CHANGED: u32 = 12;
// Modifier flag bit for Caps Lock in the flags field (NX_DEVICELCTLKEYMASK).
const CAPS_LOCK_FLAG: i64 = 0x10;
// CGEventTapOptions: listen-only (we never consume or modify the event).
const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 0x1;
// CGEventTapLocation: kCGSessionEventTap.
const K_CG_SESSION_EVENT_TAP: u32 = 1;
// CGEventTapPlacement: kCGHeadInsertEventTap.
const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;

// Physical keycodes (kVK_ANSI_* / kVK_*). Layout-independent on macOS.
const KC_CAPS_LOCK: i64 = 57;
const KC_INSERT: i64 = 114; // Help/Insert (external keyboards)
const KC_DOWN: i64 = 125;
const KC_F4: i64 = 118;
const KC_F7: i64 = 98;
const KC_ESCAPE: i64 = 53;
const KC_SPACE: i64 = 49;
const KC_T: i64 = 17;
const KC_B: i64 = 11;
const KC_S: i64 = 1;
const KC_H: i64 = 4;
const KC_K: i64 = 40;
const KC_F: i64 = 3;

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: u64,
        callback: CGEventTapCallBack,
        user_info: *mut c_void,
    ) -> CGEventTapRef;
    fn CGEventTapEnable(tap: CGEventTapRef, enable: bool);
    fn CFMachPortCreateRunLoopSource(
        allocator: *const c_void,
        port: *const c_void,
        order: isize,
    ) -> *const c_void;
    fn CFRunLoopAddSource(rl: *const c_void, source: *const c_void, mode: *const c_void);
    fn CFRunLoopGetCurrent() -> *const c_void;
    fn CFRunLoopRun();
    fn CFRunLoopStop(rl: *const c_void);
    fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;

    // CoreFoundation global constants.
    static kCFRunLoopDefaultMode: *const c_void;
    static kCFAllocatorDefault: *const c_void;
}

// --- Keycode → KeyEvent mapping (mirrors globalkeys::rdev_key_to_event) -----

/// Map a macOS physical keycode onto the leader state machine's [`KeyEvent`].
/// Returns `None` for keys the shortcuts do not use (the caller leaves them
/// alone — the tap is listen-only, so nothing is ever consumed).
pub fn keycode_to_event(code: i64) -> Option<KeyEvent> {
    Some(match code {
        KC_INSERT => KeyEvent::Leader,
        KC_DOWN => KeyEvent::ArrowDown,
        KC_F4 => KeyEvent::F4,
        KC_F7 => KeyEvent::F7,
        KC_ESCAPE => KeyEvent::Escape,
        KC_SPACE => KeyEvent::Space,
        KC_T => KeyEvent::Letter('t'),
        KC_B => KeyEvent::Letter('b'),
        KC_S => KeyEvent::Letter('s'),
        KC_H => KeyEvent::Letter('h'),
        KC_K => KeyEvent::Letter('k'),
        KC_F => KeyEvent::Letter('f'),
        _ => return None,
    })
}

/// State passed through `userInfo` to the C callback trampoline.
struct CallbackState {
    on_key: Box<dyn Fn(KeyEvent) + Send>,
    stop: Arc<AtomicBool>,
}

/// C trampoline: runs on the tap's run-loop thread for every key/flags event.
extern "C" fn tap_callback(
    _proxy: CGEventTapProxy,
    event_type: u32,
    event: CGEventRef,
    user_info: *mut c_void,
) -> CGEventRef {
    unsafe {
        let state = &*(user_info as *const CallbackState);
        if state.stop.load(Ordering::SeqCst) {
            // Best-effort: break the run loop so the thread can exit.
            CFRunLoopStop(CFRunLoopGetCurrent());
            return event;
        }
        if event_type == K_CG_EVENT_KEY_DOWN {
            let code = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_KEYBOARD_KEYCODE);
            if let Some(ev) = keycode_to_event(code) {
                (state.on_key)(ev);
            }
        } else if event_type == K_CG_EVENT_FLAGS_CHANGED {
            // Caps Lock arrives as a flags-changed event, not a key press.
            let code = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_KEYBOARD_KEYCODE);
            if code == KC_CAPS_LOCK {
                let flags = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_FLAGS_CHANGED);
                if flags & CAPS_LOCK_FLAG != 0 {
                    (state.on_key)(KeyEvent::Leader);
                }
            }
        }
        event
    }
}

/// Start the macOS global key listener. Mirrors [`crate::globalkeys::spawn`].
pub fn spawn(
    on_key: impl Fn(KeyEvent) + Send + 'static,
    on_error: impl Fn(ListenFailure) + Send + Sync + 'static,
) -> Option<Listener> {
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let thread_stopped = Arc::clone(&stopped);
    let on_error: Arc<dyn Fn(ListenFailure) + Send + Sync> = Arc::new(on_error);
    let thread_on_error = Arc::clone(&on_error);

    let spawned = std::thread::Builder::new()
        .name("lsr-global-keys".to_string())
        .spawn(move || {
            let state = Box::new(CallbackState {
                on_key: Box::new(on_key),
                stop: Arc::clone(&thread_stop),
            });
            let state_ptr = Box::into_raw(state) as *mut c_void;

            unsafe {
                let mask: u64 = (1u64 << K_CG_EVENT_KEY_DOWN) | (1u64 << K_CG_EVENT_FLAGS_CHANGED);
                let tap = CGEventTapCreate(
                    K_CG_SESSION_EVENT_TAP,
                    K_CG_HEAD_INSERT_EVENT_TAP,
                    K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                    mask,
                    tap_callback,
                    state_ptr,
                );
                if tap.is_null() {
                    thread_on_error(ListenFailure::Backend(
                        "EventTapError: CGEventTapCreate returned NULL (Accessibility not granted?)"
                            .to_string(),
                    ));
                    thread_stopped.store(true, Ordering::SeqCst);
                    drop(Box::from_raw(state_ptr as *mut CallbackState));
                    return;
                }

                let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0);
                if source.is_null() {
                    thread_on_error(ListenFailure::Backend(
                        "EventTapError: CFMachPortCreateRunLoopSource returned NULL".to_string(),
                    ));
                    thread_stopped.store(true, Ordering::SeqCst);
                    drop(Box::from_raw(state_ptr as *mut CallbackState));
                    return;
                }

                let run_loop = CFRunLoopGetCurrent();
                CFRunLoopAddSource(run_loop, source, kCFRunLoopDefaultMode);
                CGEventTapEnable(tap, true);
                CFRunLoopRun();

                // Run loop returned (stop flag observed in the callback).
                drop(Box::from_raw(state_ptr as *mut CallbackState));
            }
            thread_stopped.store(true, Ordering::SeqCst);
        });

    match spawned {
        Ok(_) => Some(Listener { stop, stopped }),
        Err(e) => {
            on_error(ListenFailure::Backend(format!(
                "could not spawn listener thread: {e}"
            )));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycode_mapping_covers_shortcuts() {
        assert_eq!(keycode_to_event(KC_INSERT), Some(KeyEvent::Leader));
        assert_eq!(keycode_to_event(KC_DOWN), Some(KeyEvent::ArrowDown));
        assert_eq!(keycode_to_event(KC_F4), Some(KeyEvent::F4));
        assert_eq!(keycode_to_event(KC_F7), Some(KeyEvent::F7));
        assert_eq!(keycode_to_event(KC_ESCAPE), Some(KeyEvent::Escape));
        assert_eq!(keycode_to_event(KC_SPACE), Some(KeyEvent::Space));
        assert_eq!(keycode_to_event(KC_T), Some(KeyEvent::Letter('t')));
        assert_eq!(keycode_to_event(KC_B), Some(KeyEvent::Letter('b')));
        assert_eq!(keycode_to_event(KC_S), Some(KeyEvent::Letter('s')));
        assert_eq!(keycode_to_event(KC_H), Some(KeyEvent::Letter('h')));
        assert_eq!(keycode_to_event(KC_K), Some(KeyEvent::Letter('k')));
        assert_eq!(keycode_to_event(KC_F), Some(KeyEvent::Letter('f')));
        assert_eq!(keycode_to_event(0), None); // 'a' — not a shortcut
        assert_eq!(keycode_to_event(KC_CAPS_LOCK), None); // handled via flags-changed
    }
}
