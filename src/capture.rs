//! Screen capture and image loading. Returns PNG bytes.
//!
//! Backends:
//!   - `xcap` (macOS / Windows; Linux too when built with the `xcap-linux` feature)
//!   - direct X11 via `xcb` on Linux (`capture-x11` feature) — avoids the
//!     pipewire dev headers that xcap's Linux backend requires
//!
//! Every path degrades gracefully: no display → clear error, never a panic.
//!
//! On macOS the Screen Recording permission is checked *before* capturing
//! (see [`crate::screenshare`]): if it is missing we trigger the system prompt
//! and return an error carrying the exact guidance for the user, instead of a
//! generic "capture failed".

use anyhow::{Context, Result};
use std::path::Path;

use crate::screenshare;

/// Capture the primary monitor and return PNG-encoded bytes.
///
/// Backend selection:
///   - `capture` feature (xcap): macOS/Windows, and Linux if explicitly enabled
///   - `capture-x11` feature (xcb): Linux default, no extra system libraries
#[cfg(feature = "capture")]
pub fn capture_primary_screen_png() -> Result<Vec<u8>> {
    ensure_screen_recording()?;
    let result = xcap_capture_png();
    with_permission_guidance(result)
}

#[cfg(all(not(feature = "capture"), feature = "capture-x11", target_os = "linux"))]
pub fn capture_primary_screen_png() -> Result<Vec<u8>> {
    ensure_screen_recording()?;
    let result = x11_capture_png();
    with_permission_guidance(result)
}

/// Before capturing: on macOS, check Screen Recording access and trigger the
/// system prompt when it is missing. No-op on every other platform (and when
/// no capture backend is compiled in).
#[allow(dead_code)]
fn ensure_screen_recording() -> Result<()> {
    match screenshare::check() {
        screenshare::ScreenRecording::Needed => {
            // The system prompt was triggered by `check()`; guide the user.
            anyhow::bail!("{}", screenshare::PERMISSION_MESSAGE);
        }
        _ => Ok(()),
    }
}

/// Turn a capture error caused by a missing macOS permission into the
/// actionable guidance message instead of a generic "capture failed".
#[allow(dead_code)]
fn with_permission_guidance<T>(result: Result<T>) -> Result<T> {
    match result {
        Ok(v) => Ok(v),
        Err(e) => match screenshare::permission_hint(&e) {
            Some(hint) => Err(e.context(hint.to_string())),
            None => Err(e),
        },
    }
}

#[cfg(not(any(
    feature = "capture",
    all(feature = "capture-x11", target_os = "linux")
)))]
pub fn capture_primary_screen_png() -> Result<Vec<u8>> {
    anyhow::bail!(
        "screen capture support is not compiled in (build with the `capture` feature, or \
         `capture-x11` on Linux)"
    )
}

#[cfg(feature = "capture")]
fn xcap_capture_png() -> Result<Vec<u8>> {
    use anyhow::anyhow;

    let monitors = std::panic::catch_unwind(|| xcap::Monitor::all())
        .map_err(|info| anyhow!("screen capture unavailable: {}", panic_message(info)))?
        .context("screen capture unavailable: enumerating monitors failed (no display?)")?;

    if monitors.is_empty() {
        anyhow::bail!("screen capture unavailable: no monitors found (headless display?)");
    }

    // Prefer a primary monitor, otherwise take the first one.
    let primary = monitors
        .iter()
        .find(|m| m.is_primary().unwrap_or(false))
        .or_else(|| monitors.first())
        .expect("non-empty monitor list");

    let image = primary
        .capture_image()
        .context("screen capture: primary monitor capture failed")?;

    encode_png(&image)
}

/// Direct X11 screenshot on Linux: connect to the display named by $DISPLAY,
/// read the root window's image, convert BGRX → RGB, encode PNG.
#[cfg(all(feature = "capture-x11", target_os = "linux"))]
fn x11_capture_png() -> Result<Vec<u8>> {
    use anyhow::anyhow;
    use xcb::x;

    if std::env::var("DISPLAY").map(|d| d.trim().is_empty()).unwrap_or(true) {
        anyhow::bail!(
            "screen capture unavailable: DISPLAY is not set (headless or Wayland session?)"
        );
    }

    let (conn, screen_num) = xcb::Connection::connect(None).map_err(|e| {
        anyhow!("screen capture unavailable: cannot connect to X display ({e})")
    })?;
    let setup = conn.get_setup();
    let screen = setup
        .roots()
        .nth(screen_num as usize)
        .ok_or_else(|| anyhow!("screen capture: X display has no screen {screen_num}"))?;

    let width = screen.width_in_pixels();
    let height = screen.height_in_pixels();
    if width == 0 || height == 0 {
        anyhow::bail!("screen capture: X root window has zero size ({width}x{height})");
    }

    let cookie = conn.send_request(&x::GetImage {
        format: x::ImageFormat::ZPixmap,
        drawable: x::Drawable::Window(screen.root()),
        x: 0,
        y: 0,
        width,
        height,
        plane_mask: u32::MAX,
    });

    let reply = conn
        .wait_for_reply(cookie)
        .map_err(|e| anyhow!("screen capture: GetImage on root window failed ({e})"))?;

    let raw = reply.data();
    let expected = width as usize * height as usize * 4;
    if raw.len() < expected {
        anyhow::bail!(
            "screen capture: short image data ({} of {} bytes)",
            raw.len(),
            expected
        );
    }

    // The image comes back as 32-bit BGRX; reorder to RGB.
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for chunk in raw[..expected].chunks_exact(4) {
        rgb.push(chunk[2]); // R
        rgb.push(chunk[1]); // G
        rgb.push(chunk[0]); // B
    }

    let buf = image::RgbImage::from_raw(width as u32, height as u32, rgb)
        .ok_or_else(|| anyhow!("screen capture: failed to build image buffer"))?;
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    image::DynamicImage::ImageRgb8(buf)
        .write_to(&mut cursor, image::ImageFormat::Png)
        .context("encoding capture as PNG")?;
    Ok(out)
}

#[cfg(feature = "capture")]
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Encode an image buffer as PNG.
#[allow(dead_code)]
pub fn encode_png(img: &image::RgbaImage) -> Result<Vec<u8>> {
    let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    rgb.write_to(&mut cursor, image::ImageFormat::Png)
        .context("encoding capture as PNG")?;
    Ok(out)
}

/// Load an image file from disk and return PNG bytes (re-encoding if needed).
pub fn png_bytes_from_file(path: &Path) -> Result<Vec<u8>> {
    let img = image::open(path).with_context(|| format!("loading image file {}", path.display()))?;
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    img.write_to(&mut cursor, image::ImageFormat::Png)
        .with_context(|| format!("encoding image file {} to PNG", path.display()))?;
    Ok(out)
}

/// Human-readable size of a PNG payload, for verbose logging.
pub fn describe_png(bytes: &[u8]) -> String {
    match image::load_from_memory_with_format(bytes, image::ImageFormat::Png) {
        Ok(img) => format!("{}x{} png, {} bytes", img.width(), img.height(), bytes.len()),
        Err(_) => format!("{} bytes", bytes.len()),
    }
}
