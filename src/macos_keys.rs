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

// The keycode tables and the pure mapping helpers are compiled on every
// platform (so `cargo test` covers them), but only the macOS listener uses
// them at runtime — off macOS they are unit-tested only.
use crate::globalkeys::{ListenFailure, Listener};
use crate::lens::{Key, KeyEvent, Mods};

// --- Keycode → KeyEvent mapping (mirrors globalkeys::rdev_key_to_event) -----

/// Map a macOS physical keycode onto the state machine's [`KeyEvent`].
///
/// `mods` are the modifiers held for this press (from the event's
/// `CGEventFlags`). Returns `None` for keys the shortcuts do not use (the
/// caller leaves them alone — the tap is listen-only, so nothing is ever
/// consumed).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn keycode_to_event_with(code: i64, mods: Mods) -> Option<KeyEvent> {
    // The leader key (Insert / Help, Caps Lock via flagsChanged) is a bare
    // leader event: the state machine arms on it.
    if code == KC_INSERT || code == KC_CAPS_LOCK {
        return Some(KeyEvent {
            key: None,
            mods,
            leader: true,
        });
    }
    // A bare Ctrl press is the "stop speaking" command: it must work with no
    // leader armed (JAWS "control").
    match code {
        KC_LEFT_CTRL | KC_RIGHT_CTRL => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    ctrl: true,
                    ..mods
                },
                leader: false,
            });
        }
        KC_LEFT_SHIFT | KC_RIGHT_SHIFT => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    shift: true,
                    ..mods
                },
                leader: false,
            });
        }
        KC_LEFT_ALT | KC_RIGHT_ALT => {
            return Some(KeyEvent {
                key: None,
                mods: Mods {
                    alt: true,
                    ..mods
                },
                leader: false,
            });
        }
        _ => {}
    }
    let key = match code {
        KC_DOWN => Key::Down,
        KC_UP => Key::Up,
        KC_LEFT => Key::Left,
        KC_RIGHT => Key::Right,
        KC_PAGE_UP => Key::PageUp,
        KC_PAGE_DOWN => Key::PageDown,
        KC_HOME => Key::Home,
        KC_END => Key::End,
        KC_TAB => Key::Tab,
        KC_SPACE => Key::Space,
        KC_ESCAPE => Key::Escape,
        KC_RETURN => Key::Enter,
        KC_DELETE | KC_FORWARD_DELETE => Key::Delete,
        KC_F1 => Key::F(1),
        KC_F2 => Key::F(2),
        KC_F3 => Key::F(3),
        KC_F4 => Key::F(4),
        KC_F5 => Key::F(5),
        KC_F6 => Key::F(6),
        KC_F7 => Key::F(7),
        KC_F8 => Key::F(8),
        KC_F9 => Key::F(9),
        KC_F10 => Key::F(10),
        KC_F11 => Key::F(11),
        KC_F12 => Key::F(12),
        KC_A => Key::Char('a'),
        KC_S => Key::Char('s'),
        KC_D => Key::Char('d'),
        KC_F => Key::Char('f'),
        KC_H => Key::Char('h'),
        KC_G => Key::Char('g'),
        KC_Z => Key::Char('z'),
        KC_X => Key::Char('x'),
        KC_C => Key::Char('c'),
        KC_V => Key::Char('v'),
        KC_B => Key::Char('b'),
        KC_Q => Key::Char('q'),
        KC_W => Key::Char('w'),
        KC_E => Key::Char('e'),
        KC_R => Key::Char('r'),
        KC_Y => Key::Char('y'),
        KC_T => Key::Char('t'),
        KC_O => Key::Char('o'),
        KC_U => Key::Char('u'),
        KC_I => Key::Char('i'),
        KC_P => Key::Char('p'),
        KC_L => Key::Char('l'),
        KC_J => Key::Char('j'),
        KC_K => Key::Char('k'),
        KC_N => Key::Char('n'),
        KC_M => Key::Char('m'),
        KC_NUM_0 => Key::Char('0'),
        KC_NUM_1 => Key::Char('1'),
        KC_NUM_2 => Key::Char('2'),
        KC_NUM_3 => Key::Char('3'),
        KC_NUM_4 => Key::Char('4'),
        KC_NUM_5 => Key::Char('5'),
        KC_NUM_6 => Key::Char('6'),
        KC_NUM_7 => Key::Char('7'),
        KC_NUM_8 => Key::Char('8'),
        KC_NUM_9 => Key::Char('9'),
        _ => return None,
    };
    Some(KeyEvent::new(mods, Some(key)))
}

/// Map a macOS physical keycode onto the state machine's [`KeyEvent`] with no
/// modifiers held.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn keycode_to_event(code: i64) -> Option<KeyEvent> {
    keycode_to_event_with(code, Mods::NONE)
}

/// The modifier flags of a `CGEventFlags` value, minus Cmd (which is never a
/// shortcut prefix and would make bottoms rows of a chord un-bindable).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn mods_from_flags(flags: i64) -> Mods {
    if flags & FLAG_COMMAND != 0 {
        return Mods::NONE;
    }
    Mods {
        shift: flags & FLAG_SHIFT != 0,
        ctrl: flags & FLAG_CONTROL != 0,
        alt: flags & FLAG_ALTERNATE != 0,
    }
}


#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_SHIFT: i64 = 0x0002_0000; // kCGEventFlagMaskShift
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_CONTROL: i64 = 0x0004_0000; // kCGEventFlagMaskControl
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_ALTERNATE: i64 = 0x0008_0000; // kCGEventFlagMaskAlternate (Option)
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_COMMAND: i64 = 0x0010_0000; // kCGEventFlagMaskCommand

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
// Physical keycodes (kVK_ANSI_* / kVK_*). Layout-independent on macOS.
const KC_CAPS_LOCK: i64 = 57;
const KC_INSERT: i64 = 114; // Help/Insert (external keyboards)
const KC_DOWN: i64 = 125;
const KC_UP: i64 = 126;
const KC_LEFT: i64 = 123;
const KC_RIGHT: i64 = 124;
const KC_PAGE_DOWN: i64 = 121;
const KC_PAGE_UP: i64 = 116;
const KC_TAB: i64 = 48;
const KC_RETURN: i64 = 36;
const KC_ESCAPE: i64 = 53;
const KC_SPACE: i64 = 49;
const KC_DELETE: i64 = 51; // Backspace
const KC_FORWARD_DELETE: i64 = 117;
const KC_HOME: i64 = 115;
const KC_END: i64 = 119;
const KC_F1: i64 = 122;
const KC_F2: i64 = 120;
const KC_F3: i64 = 99;
const KC_F4: i64 = 118;
const KC_F5: i64 = 96;
const KC_F6: i64 = 97;
const KC_F7: i64 = 98;
const KC_F8: i64 = 100;
const KC_F9: i64 = 101;
const KC_F10: i64 = 109;
const KC_F11: i64 = 103;
const KC_F12: i64 = 111;
// Modifier keycodes (arrive as keydown + flagsChanged).
const KC_LEFT_CTRL: i64 = 59;
const KC_RIGHT_CTRL: i64 = 62;
const KC_LEFT_SHIFT: i64 = 56;
const KC_RIGHT_SHIFT: i64 = 60;
const KC_LEFT_ALT: i64 = 58;
const KC_RIGHT_ALT: i64 = 61;
// Letters / digits (ANSI).
const KC_A: i64 = 0;
const KC_S: i64 = 1;
const KC_D: i64 = 2;
const KC_F: i64 = 3;
const KC_H: i64 = 4;
const KC_G: i64 = 5;
const KC_Z: i64 = 6;
const KC_X: i64 = 7;
const KC_C: i64 = 8;
const KC_V: i64 = 9;
const KC_B: i64 = 11;
const KC_Q: i64 = 12;
const KC_W: i64 = 13;
const KC_E: i64 = 14;
const KC_R: i64 = 15;
const KC_Y: i64 = 16;
const KC_T: i64 = 17;
const KC_O: i64 = 31;
const KC_U: i64 = 32;
const KC_I: i64 = 34;
const KC_P: i64 = 35;
const KC_L: i64 = 37;
const KC_J: i64 = 38;
const KC_K: i64 = 40;
const KC_N: i64 = 45;
const KC_M: i64 = 46;
const KC_NUM_0: i64 = 29;
const KC_NUM_1: i64 = 18;
const KC_NUM_2: i64 = 19;
const KC_NUM_3: i64 = 20;
const KC_NUM_4: i64 = 21;
const KC_NUM_5: i64 = 23;
const KC_NUM_6: i64 = 22;
const KC_NUM_7: i64 = 26;
const KC_NUM_8: i64 = 28;
const KC_NUM_9: i64 = 25;

/// macOS-only: the CGEventTap FFI, the callback trampoline and the listener.
#[cfg(target_os = "macos")]
mod tap {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::globalkeys::{ListenFailure, Listener};

    type CGEventRef = *const c_void;
    type CGEventTapProxy = *const c_void;
    type CGEventTapRef = *const c_void;
    type CGEventTapCallBack =
        extern "C" fn(CGEventTapProxy, u32, CGEventRef, *mut c_void) -> CGEventRef;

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
    // CGEventFlags (the modifier bits carried on every key event).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_SHIFT: i64 = 0x0002_0000; // kCGEventFlagMaskShift
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_CONTROL: i64 = 0x0004_0000; // kCGEventFlagMaskControl
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_ALTERNATE: i64 = 0x0008_0000; // kCGEventFlagMaskAlternate (Option)
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FLAG_COMMAND: i64 = 0x0010_0000; // kCGEventFlagMaskCommand
    // CGEventTapOptions: listen-only (we never consume or modify the event).
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 0x1;
    // CGEventTapLocation: kCGSessionEventTap.
    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    // CGEventTapPlacement: kCGHeadInsertEventTap.
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;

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
                let flags = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_FLAGS_CHANGED);
                if let Some(ev) = keycode_to_event_with(code, mods_from_flags(flags)) {
                    (state.on_key)(ev);
                }
            } else if event_type == K_CG_EVENT_FLAGS_CHANGED {
                // Caps Lock arrives as a flags-changed event, not a key press.
                let code = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_KEYBOARD_KEYCODE);
                let flags = CGEventGetIntegerValueField(event, K_CG_EVENT_FIELD_FLAGS_CHANGED);
                if code == KC_CAPS_LOCK {
                    if flags & CAPS_LOCK_FLAG != 0 {
                        (state.on_key)(KeyEvent {
                            key: None,
                            mods: Mods::NONE,
                            leader: true,
                        });
                    }
                } else {
                    // Other modifier presses arrive as flagsChanged on macOS: a
                    // bare Ctrl press (no leader armed) is the stop-speaking
                    // command, so report it when the flag turns on.
                    let bare = match code {
                        KC_LEFT_CTRL | KC_RIGHT_CTRL => KeyEvent {
                            key: None,
                            mods: Mods { ctrl: true, ..Mods::NONE },
                            leader: false,
                        },
                        KC_LEFT_SHIFT | KC_RIGHT_SHIFT => KeyEvent {
                            key: None,
                            mods: Mods { shift: true, ..Mods::NONE },
                            leader: false,
                        },
                        KC_LEFT_ALT | KC_RIGHT_ALT => KeyEvent {
                            key: None,
                            mods: Mods { alt: true, ..Mods::NONE },
                            leader: false,
                        },
                        _ => return event,
                    };
                    let on = match code {
                        KC_LEFT_CTRL | KC_RIGHT_CTRL => flags & FLAG_CONTROL != 0,
                        KC_LEFT_SHIFT | KC_RIGHT_SHIFT => flags & FLAG_SHIFT != 0,
                        _ => flags & FLAG_ALTERNATE != 0,
                    };
                    if on {
                        (state.on_key)(bare);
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
}

/// Start the macOS global key listener. Mirrors [`crate::globalkeys::spawn`].
///
/// Only called from `globalkeys::spawn` under `cfg(target_os = "macos")`; off
/// macOS this is a stub returning `None`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn spawn(
    on_key: impl Fn(KeyEvent) + Send + 'static,
    on_error: impl Fn(ListenFailure) + Send + Sync + 'static,
) -> Option<Listener> {
    #[cfg(target_os = "macos")]
    {
        tap::spawn(on_key, on_error)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (on_key, on_error);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycode_mapping_covers_shortcuts() {
        let leader = KeyEvent { key: None, mods: Mods::NONE, leader: true };
        assert_eq!(keycode_to_event(KC_INSERT), Some(leader));
        assert_eq!(keycode_to_event(KC_CAPS_LOCK), Some(leader));
        assert_eq!(keycode_to_event(KC_DOWN), Some(KeyEvent::new(Mods::NONE, Some(Key::Down))));
        assert_eq!(keycode_to_event(KC_UP), Some(KeyEvent::new(Mods::NONE, Some(Key::Up))));
        assert_eq!(keycode_to_event(KC_LEFT), Some(KeyEvent::new(Mods::NONE, Some(Key::Left))));
        assert_eq!(keycode_to_event(KC_RIGHT), Some(KeyEvent::new(Mods::NONE, Some(Key::Right))));
        assert_eq!(keycode_to_event(KC_PAGE_UP), Some(KeyEvent::new(Mods::NONE, Some(Key::PageUp))));
        assert_eq!(keycode_to_event(KC_PAGE_DOWN), Some(KeyEvent::new(Mods::NONE, Some(Key::PageDown))));
        assert_eq!(keycode_to_event(KC_HOME), Some(KeyEvent::new(Mods::NONE, Some(Key::Home))));
        assert_eq!(keycode_to_event(KC_END), Some(KeyEvent::new(Mods::NONE, Some(Key::End))));
        assert_eq!(keycode_to_event(KC_TAB), Some(KeyEvent::new(Mods::NONE, Some(Key::Tab))));
        assert_eq!(keycode_to_event(KC_ESCAPE), Some(KeyEvent::new(Mods::NONE, Some(Key::Escape))));
        assert_eq!(keycode_to_event(KC_SPACE), Some(KeyEvent::new(Mods::NONE, Some(Key::Space))));
        assert_eq!(keycode_to_event(KC_RETURN), Some(KeyEvent::new(Mods::NONE, Some(Key::Enter))));
        assert_eq!(keycode_to_event(KC_F1), Some(KeyEvent::new(Mods::NONE, Some(Key::F(1)))));
        assert_eq!(keycode_to_event(KC_F2), Some(KeyEvent::new(Mods::NONE, Some(Key::F(2)))));
        assert_eq!(keycode_to_event(KC_F4), Some(KeyEvent::new(Mods::NONE, Some(Key::F(4)))));
        assert_eq!(keycode_to_event(KC_F6), Some(KeyEvent::new(Mods::NONE, Some(Key::F(6)))));
        assert_eq!(keycode_to_event(KC_F7), Some(KeyEvent::new(Mods::NONE, Some(Key::F(7)))));
        assert_eq!(keycode_to_event(KC_T), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('t')))));
        assert_eq!(keycode_to_event(KC_Q), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('q')))));
        assert_eq!(keycode_to_event(KC_NUM_6), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('6')))));
        assert_eq!(keycode_to_event(0), Some(KeyEvent::new(Mods::NONE, Some(Key::Char('a')))));
        assert_eq!(keycode_to_event(200), None);
    }

    #[test]
    fn bare_ctrl_keycodes_are_stop_speech_events() {
        for code in [KC_LEFT_CTRL, KC_RIGHT_CTRL] {
            let ev = keycode_to_event(code).unwrap();
            assert!(ev.key.is_none());
            assert!(ev.mods.ctrl);
            assert!(!ev.leader);
        }
        let shift = keycode_to_event(KC_LEFT_SHIFT).unwrap();
        assert!(shift.mods.shift && shift.key.is_none());
        let alt = keycode_to_event(KC_RIGHT_ALT).unwrap();
        assert!(alt.mods.alt && alt.key.is_none());
    }

    #[test]
    fn held_modifiers_are_carried_on_the_key_event() {
        let ctrl = Mods { ctrl: true, ..Mods::NONE };
        assert_eq!(
            keycode_to_event_with(KC_HOME, ctrl),
            Some(KeyEvent::ctrl(Key::Home))
        );
        let shift = Mods { shift: true, ..Mods::NONE };
        assert_eq!(
            keycode_to_event_with(KC_H, shift),
            Some(KeyEvent::shift('h'))
        );
        let both = Mods { ctrl: true, alt: true, ..Mods::NONE };
        assert_eq!(
            keycode_to_event_with(KC_RIGHT, both),
            Some(KeyEvent::new(both, Some(Key::Right)))
        );
    }

    #[test]
    fn flags_ignore_command_and_decode_the_rest() {
        assert_eq!(mods_from_flags(FLAG_COMMAND), Mods::NONE);
        assert_eq!(
            mods_from_flags(FLAG_CONTROL | FLAG_SHIFT),
            Mods { ctrl: true, shift: true, ..Mods::NONE }
        );
        assert_eq!(
            mods_from_flags(FLAG_ALTERNATE | FLAG_COMMAND),
            Mods::NONE
        );
    }
}
