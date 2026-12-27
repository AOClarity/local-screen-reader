//! macOS **Accessibility** permission handling (`AXIsProcessTrusted`).
//!
//! A global keyboard listener is an event tap over *all* processes, and macOS
//! refuses to install one unless the app is trusted for Accessibility. This is
//! a DIFFERENT permission from Screen Recording (see `src/screenshare.rs`):
//! Screen Recording lets us read pixels, Accessibility lets us read keys typed
//! into other apps. Both are needed for a screen reader.
//!
//! Without it `CGEventTapCreate` returns NULL — `rdev::listen` then fails with
//! `ListenError::EventTapError` and no key ever reaches the leader state
//! machine, which looks like "the shortcuts do nothing".
//!
//! On macOS we therefore:
//!   1. `is_trusted()` — ask ApplicationServices whether we may install a tap,
//!   2. `prompt()`      — trigger the system "… would like to control this
//!      computer using accessibility features" prompt once,
//!   3. surface a clear, actionable message (GUI banner + `--list-config`) and
//!      a button that opens the exact System Settings pane.
//!
//! On every other platform this module compiles to no-ops so the Linux build is
//! unaffected.

use anyhow::Result;

/// Message shown to the user when Accessibility is not granted.
pub const PERMISSION_MESSAGE: &str = "Accessibility permission needed — System Settings → \
    Privacy & Security → Accessibility";

/// `x-apple.systempreferences:` URL that opens the Accessibility pane.
#[cfg_attr(
    not(any(target_os = "macos", test)),
    allow(dead_code)
)]
pub const PERMISSION_PANE_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";

/// macOS-only FFI into ApplicationServices. Declared by hand (two `bool`-returning
/// C functions) so we do not need a new `objc2`/`core-foundation` dependency.
#[cfg(target_os = "macos")]
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    /// `Boolean AXIsProcessTrusted(void)`
    fn AXIsProcessTrusted() -> bool;
}

/// `AXIsProcessTrusted` — is this process trusted for Accessibility?
///
/// Off macOS there is no such permission, so this is always `true`.
pub fn is_trusted() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { AXIsProcessTrusted() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

/// Ask the system to grant Accessibility to this process.
///
/// Returns `true` when the permission is (now) granted. On macOS this triggers
/// the system prompt the first time; afterwards it is a no-op returning `false`
/// until the user flips the switch in System Settings.
pub fn request() -> bool {
    #[cfg(target_os = "macos")]
    {
        if is_trusted() {
            return true;
        }
        // Raises the "… would like to control this computer using accessibility
        // features" dialog: `AXIsProcessTrustedWithOptions` with
        // kAXTrustedCheckOptionPrompt = true, bridged through CoreFoundation so
        // the FFI stays a handful of C symbols.
        prompt_via_options();
        is_trusted()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

/// Trigger the Accessibility prompt by calling
/// `AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: true})`.
#[cfg(target_os = "macos")]
fn prompt_via_options() {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: *const std::ffi::c_void;
        static kCFTypeDictionaryKeyCallBacks: std::ffi::c_void;
        static kCFTypeDictionaryValueCallBacks: std::ffi::c_void;
        fn CFDictionaryCreate(
            allocator: *const std::ffi::c_void,
            keys: *const *const std::ffi::c_void,
            values: *const *const std::ffi::c_void,
            num_values: isize,
            key_callbacks: *const std::ffi::c_void,
            value_callbacks: *const std::ffi::c_void,
        ) -> *const std::ffi::c_void;
        fn CFStringCreateWithCString(
            allocator: *const std::ffi::c_void,
            c_str: *const i8,
            encoding: u32,
        ) -> *const std::ffi::c_void;
        fn CFRelease(cf: *const std::ffi::c_void);
    }
    // "AXTrustedCheckOptionPrompt" — the documented option key.
    const PROMPT_KEY: &[u8] = b"AXTrustedCheckOptionPrompt\0";

    unsafe {
        let key = CFStringCreateWithCString(
            std::ptr::null(),
            PROMPT_KEY.as_ptr() as *const i8,
            0x0800_0100, // kCFStringEncodingUTF8
        );
        if key.is_null() {
            return;
        }
        let keys = [key as *const std::ffi::c_void];
        let values = [kCFBooleanTrue];
        let dict = CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            1,
            &kCFTypeDictionaryKeyCallBacks as *const _ as *const std::ffi::c_void,
            &kCFTypeDictionaryValueCallBacks as *const _ as *const std::ffi::c_void,
        );
        if !dict.is_null() {
            let _ = AXIsProcessTrustedWithOptions(dict);
            CFRelease(dict);
        }
        CFRelease(key as *const std::ffi::c_void);
    }
}

/// `true` when the listener is allowed to run — i.e. Accessibility is granted,
/// or we are not on macOS.
pub fn is_granted() -> bool {
    is_trusted()
}

/// `true` when a global keyboard listener will silently get no events because
/// the macOS Accessibility permission is missing.
#[cfg_attr(
    not(any(target_os = "macos", feature = "global-keys", test)),
    allow(dead_code)
)]
pub fn needs_permission() -> bool {
    !is_trusted()
}

/// Open the Accessibility pane of System Settings (macOS only).
pub fn open_settings_pane() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("open")
            .arg(PERMISSION_PANE_URL)
            .status()
            .map_err(|e| anyhow::anyhow!("running `open` to show System Settings: {e}"))?;
        if !status.success() {
            anyhow::bail!("`open {PERMISSION_PANE_URL}` exited with {status}");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        anyhow::bail!("the Accessibility permission only exists on macOS")
    }
}

/// One-line state for `--list-config` diagnostics.
pub fn status_summary() -> String {
    if is_granted() {
        if cfg!(target_os = "macos") {
            "granted".to_string()
        } else {
            "not required on this platform".to_string()
        }
    } else {
        format!("NOT granted — {PERMISSION_MESSAGE}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granted_off_macos() {
        #[cfg(not(target_os = "macos"))]
        {
            assert!(is_trusted());
            assert!(is_granted());
            assert!(!needs_permission());
            assert_eq!(status_summary(), "not required on this platform");
        }
        // The message and pane URL are shared constants; make sure they are
        // descriptive on every platform.
        assert!(PERMISSION_MESSAGE.contains("Accessibility"));
        assert!(PERMISSION_PANE_URL.contains("Privacy_Accessibility"));
    }
}
