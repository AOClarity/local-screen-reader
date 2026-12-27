//! macOS Screen Recording permission handling (`TCC` / ScreenCaptureAccess).
//!
//! macOS requires the user to grant "Screen Recording" before any process may
//! read the screen contents. Without it `xcap` / `CGDisplayCreateImage` returns
//! a blank (wallpaper-only) image or fails outright, which is very confusing.
//!
//! On macOS we therefore:
//!   1. `preflight()` — ask the system whether we already have the permission,
//!   2. `request()`   — trigger the system prompt when we don't,
//!   3. surface a clear, actionable message (GUI banner + `--list-config`) and
//!      a button that opens the exact System Settings pane.
//!
//! On every other platform this module compiles to no-ops so the Linux build is
//! unaffected.

use anyhow::Result;

/// Message shown to the user when Screen Recording is not granted.
pub const PERMISSION_MESSAGE: &str = "Screen Recording permission needed — System Settings → \
    Privacy & Security → Screen Recording";

/// `x-apple.systempreferences:` URL that opens the Screen Recording pane.
pub const PERMISSION_PANE_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture";

/// Result of the pre-capture permission check.
// `NotRequired`/`Needed` are matched on; `Granted` only ever appears on macOS,
// so on Linux it would otherwise be flagged as a never-constructed variant.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScreenRecording {
    /// Platform has no such permission (Linux / Windows) — capture is allowed.
    NotRequired,
    /// macOS: permission already granted.
    Granted,
    /// macOS: permission missing; the system prompt was triggered.
    Needed,
}

/// Check whether we may record the screen, and trigger the macOS prompt when
/// not. Cheap: on Linux this is a constant-time no-op (no FFI, no allocation).
pub fn check() -> ScreenRecording {
    #[cfg(target_os = "macos")]
    {
        use core_graphics::access::ScreenCaptureAccess;

        let access = ScreenCaptureAccess;
        if access.preflight() {
            ScreenRecording::Granted
        } else {
            // Triggers the "… would like to record this computer's screen" prompt
            // the first time; afterwards it is a no-op returning false.
            let _ = access.request();
            ScreenRecording::Needed
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ScreenRecording::NotRequired
    }
}

/// `true` when capture is allowed to proceed (always true off macOS).
pub fn is_granted() -> bool {
    check() != ScreenRecording::Needed
}

/// `true` when we know the screen cannot be read because the permission is
/// missing. GUI code uses this to show the banner instead of a generic error.
pub fn needs_permission() -> bool {
    check() == ScreenRecording::Needed
}

/// Open the Screen Recording pane of System Settings (macOS only).
///
/// Returns `Ok(())` when the `open` command was launched; on other platforms
/// this is an error because there is no such pane.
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
        anyhow::bail!("Screen Recording permission only exists on macOS")
    }
}

/// If a capture error was caused by a missing Screen Recording permission,
/// return `Some(PERMISSION_MESSAGE)`; otherwise `None`.
///
/// Detection is deliberately generous: a denied `CGDisplayCreateImage` (null
/// image) and the usual wording variants all map to the same guidance, and we
/// double-check with `preflight()` when we can.
#[cfg_attr(not(any(feature = "capture", target_os = "macos")), allow(dead_code))]
pub fn permission_hint(err: &anyhow::Error) -> Option<&'static str> {
    let msg = format!("{err:#}").to_ascii_lowercase();
    let mentions_permission = msg.contains("permission")
        || msg.contains("screen recording")
        || msg.contains("screen capture access")
        || msg.contains("tcc")
        || msg.contains("not authorized")
        || msg.contains("denied")
        || msg.contains("null image")
        || msg.contains("capture_image failed");
    if mentions_permission {
        return Some(PERMISSION_MESSAGE);
    }
    #[cfg(target_os = "macos")]
    {
        // On macOS a capture failure with no permission is *always* a TCC
        // problem, even if the backend's error text doesn't say so.
        if needs_permission() {
            return Some(PERMISSION_MESSAGE);
        }
    }
    None
}

/// One-line state for `--list-config` diagnostics.
pub fn status_summary() -> String {
    match check() {
        ScreenRecording::NotRequired => "not required on this platform".to_string(),
        ScreenRecording::Granted => "granted".to_string(),
        ScreenRecording::Needed => format!("NOT granted — {PERMISSION_MESSAGE}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_error_is_recognised() {
        let e = anyhow::anyhow!("screen capture: could not create display image (permission denied)");
        assert_eq!(permission_hint(&e), Some(PERMISSION_MESSAGE));
    }

    #[test]
    fn unrelated_error_is_not_permission() {
        let e = anyhow::anyhow!("screen capture unavailable: DISPLAY is not set");
        assert_eq!(permission_hint(&e), None);
    }

    #[test]
    fn check_is_granted_off_macos() {
        #[cfg(not(target_os = "macos"))]
        assert_eq!(check(), ScreenRecording::NotRequired);
        assert!(status_summary().len() > 5);
    }
}
