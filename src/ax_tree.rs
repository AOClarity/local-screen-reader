//! Native **accessibility tree** reader (macOS AXUIElement API).
//!
//! The screen reader's job is to read the screen. Two sources can do that:
//!
//!   1. the OS accessibility tree — the same information VoiceOver / NVDA /
//!      JAWS read: roles, titles, values, URLs, in reading order. Instant
//!      (single-digit milliseconds) and exact; *this* is what a native screen
//!      reader should use first, and
//!   2. a VLM looking at a screenshot — 25-40 s, approximate, no structure.
//!
//! So the always-on observer asks *this* module first (`read_frontmost`) and
//! only spends a VLM call to fill the gaps the tree leaves (see the merge
//! policy in `crate::gui::merge_screens`).
//!
//! Everything here is macOS-only. On other platforms [`read_frontmost`] is a
//! no-op returning `None`, and the pure helpers (classification, the reading
//! order summary) are still compiled + unit-tested.
//!
//! The FFI is declared by hand against the ApplicationServices / CoreFoundation
//! frameworks (the same approach `src/accessibility.rs` already takes) so no
//! new crates are pulled in.
//!
//! The walk is bounded twice — [`MAX_DEPTH`] levels and [`MAX_NODES`] nodes —
//! so it can never hang the observer thread, and it short-circuits to `None`
//! when the Accessibility permission is missing.

use crate::structured::StructuredScreen;

/// Maximum tree depth walked below the focused window's content root.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub const MAX_DEPTH: usize = 8;
/// Maximum number of AX elements visited in one walk.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub const MAX_NODES: usize = 400;
/// Labelled elements (headings/links/buttons/fields/tables + text items)
/// needed before the AX screen counts as "real content" on its own.
pub const MIN_AX_ELEMENTS: usize = 2;

/// One element of the accessibility tree, in reading order, flattened.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub struct AxElement {
    /// Raw AX role, e.g. `AXButton`, `AXStaticText`.
    pub role: String,
    /// Best human label: title, else description, else value.
    pub label: String,
    /// `kax("AXValue")`, when the element has one (form state).
    pub value: Option<String>,
    /// `kax("AXURL")`, when the element has one (links).
    pub url: Option<String>,
}

/// What one AX walk produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AxScreen {
    /// The tree projected into the shape the rest of the reader speaks.
    pub screen: StructuredScreen,
    /// Number of AX nodes visited (capped at [`MAX_NODES`]).
    pub node_count: usize,
    /// Unix seconds when the walk finished.
    pub at_secs: u64,
}

impl AxScreen {
    /// Enough real, labelled elements (or a window title) to answer without
    /// asking the model.
    pub fn has_content(&self) -> bool {
        screen_has_content(&self.screen)
    }

    /// Count of labelled items across the lists (used for the thresholds and
    /// the diagnostics line).
    pub fn labelled_count(&self) -> usize {
        screen_labelled_count(&self.screen)
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (platform independent, unit-tested everywhere)
// ---------------------------------------------------------------------------

/// How an AX role maps into the reader's `StructuredScreen` shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub enum AxKind {
    Heading,
    Link,
    Button,
    Field,
    Table,
    Text,
    /// Structural / invisible to the reader (grouping, app, window, ...).
    Skip,
}

/// Classify an AX role string into the reader's categories.
///
/// Unknown roles are skipped rather than guessed at: the VLM path still
/// fills the gaps with whatever the tree could not answer.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn classify_role(role: &str) -> AxKind {
    match role {
        "AXHeading" => AxKind::Heading,
        "AXLink" => AxKind::Link,
        "AXButton" | "AXDisclosureTriangle" | "AXMenuItem" | "AXMenuButton" => AxKind::Button,
        "AXTextField" | "AXTextArea" | "AXComboBox" | "AXCheckBox" | "AXRadioButton"
        | "AXSlider" | "AXPopUpButton" | "AXSearchField" | "AXIncrementor" => AxKind::Field,
        "AXTable" | "AXOutline" | "AXRow" | "AXColumn" => AxKind::Table,
        "AXStaticText" | "AXImage" => AxKind::Text,
        _ => AxKind::Skip,
    }
}

/// Count of labelled items in `s` across all lists (headings, links, buttons,
/// fields, tables).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn screen_labelled_count(s: &StructuredScreen) -> usize {
    s.headings.iter().filter(|x| !x.trim().is_empty()).count()
        + s.links.iter().filter(|x| !x.trim().is_empty()).count()
        + s.buttons.iter().filter(|x| !x.trim().is_empty()).count()
        + s.fields.iter().filter(|x| !x.trim().is_empty()).count()
        + s.tables.iter().filter(|x| !x.trim().is_empty()).count()
}

/// Does this AX screen stand on its own? True when it has a window title or
/// at least [`MIN_AX_ELEMENTS`] labelled elements *and* a non-empty summary
/// (the summary is what Say-all speaks).
pub fn screen_has_content(s: &StructuredScreen) -> bool {
    if s.summary.trim().is_empty() {
        return false;
    }
    let labelled = screen_labelled_count(s);
    !s.title.trim().is_empty() || labelled >= MIN_AX_ELEMENTS
}

/// Build the deterministic, plain-English reading-order summary for a screen:
/// "Chrome window, title 'Inbox'. Heading 'Messages'. Link 'Compose'. Button
/// 'Send'." No model, no guessing — pass 1 gets the prologue from `role` +
/// `title`, pass 2 adds one clause per classified element in reading order.
///
/// Capped at [`SUMMARY_ITEM_CAP`] clauses so a 400-node tree still speaks in a
/// few seconds; the count of what was left out is announced.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn build_summary(app: &str, role: &str, title: &str, elements: &[AxElement]) -> String {
    let mut out = String::new();

    // Prologue: "<App> window, title '<title>'."
    let mut prologue = String::new();
    if !app.trim().is_empty() {
        prologue.push_str(app.trim());
        prologue.push(' ');
    }
    // `AXWindow` → "window", so the prologue reads "Chrome window, title '…'".
    let role = role.trim().trim_start_matches("AX").to_lowercase();
    prologue.push_str(if role.is_empty() { "window" } else { &role });
    let title = title.trim();
    if !title.is_empty() {
        prologue.push_str(", title '");
        prologue.push_str(title);
        prologue.push('\'');
    }
    prologue.push('.');
    out.push_str(&prologue);

    let mut shown = 0usize;
    for el in elements {
        let label = el.label.trim();
        if label.is_empty() {
            continue;
        }
        let kind = classify_role(&el.role);
        let clause = match kind {
            AxKind::Skip => continue,
            AxKind::Heading => format!("Heading '{label}'."),
            AxKind::Link => match el.url.as_deref().filter(|u| !u.trim().is_empty()) {
                Some(u) => format!("Link '{label}' ({u})."),
                None => format!("Link '{label}'."),
            },
            AxKind::Button => format!("Button '{label}'."),
            AxKind::Field => match el.value.as_deref().map(str::trim) {
                Some(v) if !v.is_empty() => format!("Field '{label}', value '{v}'."),
                _ => format!("Field '{label}'."),
            },
            AxKind::Table => format!("Table '{label}'."),
            AxKind::Text => format!("Text '{label}'."),
        };
        if shown >= SUMMARY_ITEM_CAP {
            continue;
        }
        shown += 1;
        out.push(' ');
        out.push_str(&clause);
    }

    let skipped = elements
        .iter()
        .filter(|e| !e.label.trim().is_empty() && classify_role(&e.role) != AxKind::Skip)
        .count()
        .saturating_sub(shown);
    if skipped > 0 {
        out.push_str(&format!(" ({skipped} more not read.)"));
    }
    out
}

/// At most this many element clauses in the AX summary.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub const SUMMARY_ITEM_CAP: usize = 20;

/// Project a flat, reading-order element list into the reader's
/// `StructuredScreen` shape. `app`/`role`/`window_title` describe the focused
/// window; the elements come from the walk. Pure: testable off macOS.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn screen_from_elements(
    app: &str,
    role: &str,
    window_title: &str,
    elements: &[AxElement],
) -> StructuredScreen {
    let mut s = StructuredScreen {
        title: window_title.trim().to_string(),
        ..Default::default()
    };
    for el in elements {
        let label = el.label.trim();
        if label.is_empty() {
            continue;
        }
        match classify_role(&el.role) {
            AxKind::Heading => push_unique(&mut s.headings, label),
            AxKind::Link => {
                let item = match el.url.as_deref().map(str::trim) {
                    Some(u) if !u.is_empty() => format!("{label} ({u})"),
                    _ => label.to_string(),
                };
                push_unique(&mut s.links, &item);
            }
            AxKind::Button => push_unique(&mut s.buttons, label),
            AxKind::Field => {
                let item = match el.value.as_deref().map(str::trim) {
                    Some(v) if !v.is_empty() => format!("{label}: {v}"),
                    _ => label.to_string(),
                };
                push_unique(&mut s.fields, &item);
            }
            AxKind::Table => push_unique(&mut s.tables, label),
            // Text nodes are read in the summary but are not one of the
            // navigable lists.
            AxKind::Text | AxKind::Skip => {}
        }
    }
    s.summary = build_summary(app, role, window_title, elements);
    s
}

/// Push `item` unless the list already has it (AX trees repeat labels a lot:
/// a button's title and its child static text, a link's text twice, ...).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn push_unique(list: &mut Vec<String>, item: &str) {
    if item.is_empty() {
        return;
    }
    if list.iter().any(|x| x == item) {
        return;
    }
    list.push(item.to_string());
}

/// Is a node worth emitting, given its attributes? Pure: drives the walk and
/// tested off macOS.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn element_from_parts(
    role: &str,
    title: &str,
    description: &str,
    value: &str,
    url: &str,
) -> Option<AxElement> {
    let pick = |s: &str| -> Option<String> {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    };
    let value = pick(value);
    let url = pick(url);
    let label = pick(title)
        .or_else(|| pick(description))
        .or_else(|| value.clone())
        .unwrap_or_default();
    // A role we cannot classify contributes nothing to the reader.
    if classify_role(role) == AxKind::Skip && label.is_empty() {
        return None;
    }
    // Skip unlabelled nodes except fields, whose *value* is the form state.
    if label.is_empty() {
        return None;
    }
    Some(AxElement {
        role: role.to_string(),
        label,
        value,
        url,
    })
}

// ---------------------------------------------------------------------------
// macOS implementation
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use crate::accessibility;
    use std::ffi::c_void;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// `AXError.success` from the ApplicationServices headers.
    const K_AX_ERROR_SUCCESS: i32 = 0;

    /// `CFNumberType` value for a 32-bit int (the PID attribute).
    const K_CF_NUMBER_SINT32_TYPE: i32 = 1;
    /// `kCFNumberSInt64Type`.
    const K_CF_NUMBER_SINT64_TYPE: i32 = 4;

    /// A UI element that has not answered within this many seconds is
    /// treated as "no answer" instead of hanging the walk.
    const AX_MESSAGING_TIMEOUT_SECS: f32 = 0.5;

    // ApplicationServices: the AXUIElement C API (declared by hand, like
    // `src/accessibility.rs`, so no new dependency is needed).
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXUIElementCreateSystemWide() -> *mut c_void;
        fn AXUIElementCreateApplication(pid: i32) -> *mut c_void;
        fn AXUIElementCopyAttributeValue(
            element: *mut c_void,
            attribute: *const c_void,
            value: *mut *mut c_void,
        ) -> i32;
        fn AXUIElementSetMessagingTimeout(element: *mut c_void, timeout_secs: f32) -> i32;

    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: *const c_void);
        fn CFRetain(cf: *const c_void) -> *const c_void;
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFArrayGetTypeID() -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFStringCreateWithCString(
            alloc: *const c_void,
            cstr: *const std::os::raw::c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFStringGetLength(s: *const c_void) -> isize;
        fn CFStringGetCharacters(s: *const c_void, range: CFRange, buf: *mut u16);
        fn CFArrayGetCount(arr: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(arr: *const c_void, idx: isize) -> *const c_void;
        fn CFNumberGetValue(num: *const c_void, kind: i32, out: *mut c_void) -> bool;
    }

    /// `CFRange` — location + length of a UTF-16 slice of a CFString.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct CFRange {
        location: isize,
        length: isize,
    }

    /// Attribute-name CFStrings (`"AXRole"`, `"AXTitle"`, ...), created at
    /// runtime and memoized. The `kAX*Attribute` symbols are not exported by
    /// the ApplicationServices stub on modern macOS, so we build the strings
    /// ourselves instead of linking the constants.
    fn kax(name: &str) -> *const c_void {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = cache.lock().unwrap();
        if let Some(p) = map.get(name) {
            return *p as *const c_void;
        }
        // SAFETY: CFStringCreateWithCString with a valid NUL-terminated UTF-8
        // C string never dereferences beyond it.
        let p = unsafe {
            let cstr = std::ffi::CString::new(name).expect("attribute name");
            CFStringCreateWithCString(std::ptr::null(), cstr.as_ptr(), 0x0800_0100)
        };
        map.insert(name.to_string(), p as usize);
        p
    }

    /// Owned CFTypeRef: released on drop.
    struct CfRef(*mut c_void);

    impl CfRef {
        /// Wrap a +1 reference; `None` for NULL.
        fn new(ptr: *mut c_void) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(CfRef(ptr))
            }
        }

        fn is(&self, type_id: unsafe extern "C" fn() -> usize) -> bool {
            // SAFETY: `self.0` is a live CF object; CFGetTypeID accepts any.
            unsafe { CFGetTypeID(self.0) == type_id() }
        }
    }

    impl Drop for CfRef {
        fn drop(&mut self) {
            // SAFETY: every CfRef owns a +1 reference to a live CF object.
            unsafe { CFRelease(self.0) };
        }
    }

    /// Copy a CFString into an owned Rust `String`.
    ///
    /// SAFETY: `ptr` must be a valid CFStringRef (or NULL).
    unsafe fn cfstring_to_string(ptr: *const c_void) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let len = CFStringGetLength(ptr);
        if len <= 0 {
            return None;
        }
        // UTF-16 covers everything C strings can miss (emoji, non-BMP).
        let mut buf: Vec<u16> = vec![0; len as usize];
        CFStringGetCharacters(
            ptr,
            CFRange {
                location: 0,
                length: len,
            },
            buf.as_mut_ptr(),
        );
        String::from_utf16(&buf).ok()
    }

    /// Read one string attribute (`attribute` is a CFStringRef constant).
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef and `attribute` a
    /// valid CFStringRef attribute constant.
    unsafe fn copy_string_attr(element: *mut c_void, attribute: *const c_void) -> Option<String> {
        let mut value: *mut c_void = std::ptr::null_mut();
        let err = AXUIElementCopyAttributeValue(element, attribute, &mut value);
        if err != K_AX_ERROR_SUCCESS || value.is_null() {
            return None;
        }
        let owned = CfRef::new(value)?;
        if !owned.is(CFStringGetTypeID) {
            return None;
        }
        cfstring_to_string(owned.0)
    }

    /// Read one integer attribute (the PID of the focused application).
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef and `attribute` a
    /// CFStringRef attribute constant holding a CFNumber.
    unsafe fn copy_int_attr(element: *mut c_void, attribute: *const c_void) -> Option<i32> {
        let mut value: *mut c_void = std::ptr::null_mut();
        let err = AXUIElementCopyAttributeValue(element, attribute, &mut value);
        if err != K_AX_ERROR_SUCCESS || value.is_null() {
            return None;
        }
        let owned = CfRef::new(value)?;
        if !owned.is(CFNumberGetTypeID) {
            return None;
        }
        let mut out: i32 = 0;
        if CFNumberGetValue(
            owned.0,
            K_CF_NUMBER_SINT32_TYPE,
            &mut out as *mut i32 as *mut c_void,
        ) {
            return Some(out);
        }
        // Some AX integer attributes (e.g. AXPID) come back as 64-bit CFNumbers
        // that refuse a lossless narrowing to SInt32 — read them as SInt64.
        let mut out64: i64 = 0;
        if CFNumberGetValue(
            owned.0,
            K_CF_NUMBER_SINT64_TYPE,
            &mut out64 as *mut i64 as *mut c_void,
        ) {
            return Some(out64 as i32);
        }
        None
    }

    /// Ordered children of `element` (AXChildren), each retained so it stays
    /// valid for as long as the caller uses it.
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef.
    unsafe fn children_of(element: *mut c_void) -> Vec<CfRef> {
        let mut value: *mut c_void = std::ptr::null_mut();
        let err = AXUIElementCopyAttributeValue(element, kax("AXChildren"), &mut value);
        if err != K_AX_ERROR_SUCCESS || value.is_null() {
            return Vec::new();
        }
        let Some(owned) = CfRef::new(value) else {
            return Vec::new();
        };
        if !owned.is(CFArrayGetTypeID) {
            return Vec::new();
        }
        let count = CFArrayGetCount(owned.0).max(0) as usize;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let child = CFArrayGetValueAtIndex(owned.0, i as isize) as *mut c_void;
            if child.is_null() {
                continue;
            }
            // Retain the child so it outlives the AXChildren array.
            let retained = CFRetain(child) as *mut c_void;
            if let Some(r) = CfRef::new(retained) {
                out.push(r);
            }
        }
        out
    }

    /// Count of rows in a table-like element, from its AXRows array.
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef.
    unsafe fn row_count(element: *mut c_void) -> Option<usize> {
        let mut value: *mut c_void = std::ptr::null_mut();
        let err = AXUIElementCopyAttributeValue(element, kax("AXRows"), &mut value);
        if err != K_AX_ERROR_SUCCESS || value.is_null() {
            return None;
        }
        let owned = CfRef::new(value)?;
        if !owned.is(CFArrayGetTypeID) {
            return None;
        }
        let count = CFArrayGetCount(owned.0).max(0) as usize;
        if count == 0 {
            None
        } else {
            Some(count)
        }
    }

    /// One node's attributes, as the walk needs them.
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef.
    unsafe fn read_node(element: *mut c_void) -> (String, String, String, String, String) {
        let role = copy_string_attr(element, kax("AXRole")).unwrap_or_default();
        let title = copy_string_attr(element, kax("AXTitle")).unwrap_or_default();
        let description = copy_string_attr(element, kax("AXDescription")).unwrap_or_default();
        let value = copy_string_attr(element, kax("AXValue")).unwrap_or_default();
        let url = copy_string_attr(element, kax("AXURL")).unwrap_or_default();
        (role, title, description, value, url)
    }

    /// Bounded depth-first walk in reading order, appending to `out`.
    ///
    /// `visited` counts every node seen (the [`MAX_NODES`] cap) and `depth`
    /// is the recursion depth (the [`MAX_DEPTH`] cap), so a pathological tree
    /// can never run away.
    ///
    /// SAFETY: `element` must be a valid AXUIElementRef.
    unsafe fn walk(
        element: *mut c_void,
        depth: usize,
        visited: &mut usize,
        out: &mut Vec<AxElement>,
    ) {
        if depth > MAX_DEPTH || *visited >= MAX_NODES {
            return;
        }
        *visited += 1;
        let (role, title, description, value, url) = read_node(element);

        match element_from_parts(&role, &title, &description, &value, &url) {
            Some(el) => out.push(el),
            None => {
                // A table with no title of its own still says how big it is.
                if classify_role(&role) == AxKind::Table {
                    if let Some(rows) = row_count(element) {
                        out.push(AxElement {
                            role: role.clone(),
                            label: format!("table: {rows} rows"),
                            value: None,
                            url: None,
                        });
                    }
                }
            }
        }

        if *visited >= MAX_NODES || depth >= MAX_DEPTH {
            return;
        }
        for child in children_of(element) {
            if *visited >= MAX_NODES {
                break;
            }
            walk(child.0, depth + 1, visited, out);
        }
    }

    /// The focused window's title, from `kax("AXTitle")` (a text field, or
    /// a document proxy, exposes it as the value instead).
    ///
    /// SAFETY: `window` must be a valid AXUIElementRef.
    unsafe fn window_title(window: *mut c_void) -> String {
        copy_string_attr(window, kax("AXTitle")).unwrap_or_default()
    }

    /// The application's own name, from `AXTitle` of its application element
    /// (used for the summary prologue "Chrome window, title 'Inbox'.").
    ///
    /// SAFETY: `pid` is a process identifier reported by AX.
    unsafe fn app_name(pid: i32) -> String {
        if pid <= 0 {
            return String::new();
        }
        let Some(app) = CfRef::new(AXUIElementCreateApplication(pid)) else {
            return String::new();
        };
        let _ = AXUIElementSetMessagingTimeout(app.0, AX_MESSAGING_TIMEOUT_SECS);
        copy_string_attr(app.0, kax("AXTitle")).unwrap_or_default()
    }

    /// The frontmost application's pid from LaunchServices (`lsappinfo`).
    ///
    /// `lsappinfo front` prints an ASN (`ASN:0x0-0x…:`); `lsappinfo info
    /// -only pid <asn>` prints `"pid"=<n>`.
    fn front_pid_lsappinfo() -> Option<i32> {
        let asn = std::process::Command::new("/usr/bin/lsappinfo")
            .arg("front")
            .output()
            .ok()?;
        if !asn.status.success() {
            return None;
        }
        let asn = String::from_utf8_lossy(&asn.stdout).trim().to_string();
        if asn.is_empty() {
            return None;
        }
        let info = std::process::Command::new("/usr/bin/lsappinfo")
            .args(["info", "-only", "pid", &asn])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&info.stdout);
        for line in text.lines() {
            if let Some((_, v)) = line.split_once('=') {
                if let Ok(p) = v.trim().trim_matches('"').parse::<i32>() {
                    if p > 0 {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    /// The macOS implementation of [`super::read_frontmost`].
    pub fn read_frontmost() -> Option<AxScreen> {
        if !accessibility::is_trusted() {
            // No Accessibility permission: AX returns errors for every call.
            // The permission banner path already tells the user what to do.
            return None;
        }

        // SAFETY: the AX C API is called on retained CF objects; every pointer
        // is NULL-checked before use and released through `CfRef`.
        unsafe {
            let dbg = std::env::var_os("LSR_AX_DEBUG").is_some();

            // 1) The application element. Prefer the system-wide focused
            //    application; if that fails (it returns kAXErrorCannotComplete
            //    when the caller is not attached to the GUI session, e.g. run
            //    over SSH), ask LaunchServices for the frontmost app's pid and
            //    build the application element from that.
            let mut focused_app: Option<CfRef> = None;
            let mut pid: i32 = 0;
            if let Some(sys) = CfRef::new(AXUIElementCreateSystemWide()) {
                let _ = AXUIElementSetMessagingTimeout(sys.0, AX_MESSAGING_TIMEOUT_SECS);
                let mut app: *mut c_void = std::ptr::null_mut();
                let err = AXUIElementCopyAttributeValue(
                    sys.0,
                    kax("AXFocusedApplication"),
                    &mut app,
                );
                if dbg {
                    eprintln!("[ax] focusedApplication err={err} ptr_null={}", app.is_null());
                }
                if err == K_AX_ERROR_SUCCESS && !app.is_null() {
                    if let Some(a) = CfRef::new(app) {
                        let _ = AXUIElementSetMessagingTimeout(a.0, AX_MESSAGING_TIMEOUT_SECS);
                        pid = copy_int_attr(a.0, kax("AXPID")).unwrap_or(0);
                        focused_app = Some(a);
                    }
                }
            }
            if focused_app.is_none() {
                pid = front_pid_lsappinfo().unwrap_or(0);
                if dbg {
                    eprintln!("[ax] fallback lsappinfo front pid={pid}");
                }
                if pid <= 0 {
                    return None;
                }
                focused_app = CfRef::new(AXUIElementCreateApplication(pid));
                if let Some(a) = &focused_app {
                    let _ = AXUIElementSetMessagingTimeout(a.0, AX_MESSAGING_TIMEOUT_SECS);
                }
            }
            let focused_app = focused_app?;

            // 2) The window: the focused window, else the app's main window.
            let mut window: *mut c_void = std::ptr::null_mut();
            let fwin_err =
                AXUIElementCopyAttributeValue(focused_app.0, kax("AXFocusedWindow"), &mut window);
            if dbg {
                eprintln!("[ax] focusedWindow err={fwin_err} ptr_null={}", window.is_null());
            }
            if fwin_err != K_AX_ERROR_SUCCESS || window.is_null() {
                let mut main: *mut c_void = std::ptr::null_mut();
                let mwin_err =
                    AXUIElementCopyAttributeValue(focused_app.0, kax("AXMainWindow"), &mut main);
                if dbg {
                    eprintln!("[ax] mainWindow err={mwin_err} ptr_null={}", main.is_null());
                }
                if mwin_err != K_AX_ERROR_SUCCESS || main.is_null() {
                    return None;
                }
                window = main;
            }
            let window = CfRef::new(window)?;

            let title = window_title(window.0);

            // 3) Walk the window's subtree (its children — the window element
            // itself is structural) in reading order.
            let mut visited = 0usize;
            let mut elements: Vec<AxElement> = Vec::new();
            for child in children_of(window.0) {
                if visited >= MAX_NODES {
                    break;
                }
                walk(child.0, 1, &mut visited, &mut elements);
            }

            // 4) Project into the reader's shape. `visited + 1` accounts for
            // the window element itself, which the walk never counted.
            let app = app_name(pid);
            if dbg {
                eprintln!(
                    "[ax] pid={pid} app={app:?} title={title:?} visited={visited} elements={} children={}",
                    elements.len(),
                    children_of(window.0).len()
                );
            }
            let screen = screen_from_elements(&app, "window", &title, &elements);
            if dbg {
                eprintln!(
                    "[ax] labelled={} summary_len={}",
                    screen_labelled_count(&screen),
                    screen.summary.len()
                );
            }
            if screen_labelled_count(&screen) == 0 && title.trim().is_empty() {
                return None;
            }
            let at_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            Some(AxScreen {
                screen,
                node_count: visited + 1,
                at_secs,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Read the frontmost application's focused window through the OS
/// accessibility tree.
///
/// Returns `None` when there is nothing useful (no permission, no focused
/// window, a tree with no labelled elements) — the caller then spends a VLM
/// call, exactly as before this module existed.
///
/// Off macOS this is a no-op returning `None`.
pub fn read_frontmost() -> Option<AxScreen> {
    #[cfg(target_os = "macos")]
    {
        mac::read_frontmost()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Where a cached screen came from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScreenSource {
    /// The OS accessibility tree answered on its own — no VLM call made.
    Native,
    /// The VLM answered (AX had nothing usable, or AX is not available on this
    /// platform).
    Vlm,
    /// Both: AX supplied the elements it could, the VLM filled the rest.
    #[default]
    Merged,
}

impl ScreenSource {
    /// Short label shown in the UI cache line / status: `native`, `vlm`,
    /// `native+vlm`.
    pub fn label(self) -> &'static str {
        match self {
            ScreenSource::Native => "native",
            ScreenSource::Vlm => "vlm",
            ScreenSource::Merged => "native+vlm",
        }
    }
}

/// Result of combining the native AX screen with the VLM's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedScreen {
    pub screen: StructuredScreen,
    pub source: ScreenSource,
    /// The VLM still has to be asked for this screen (AX was partial or
    /// empty). `false` means the AX screen answers on its own — no model call.
    pub needs_vlm: bool,
}

/// Decide what to do with the native accessibility tree for one screen:
/// answer from it outright, ask the VLM to fill its gaps, or (when the tree
/// gave nothing) fall back to the VLM-only path.
///
/// * `ax` = the AX walk result, if any.
/// * `screen_has_content` is the threshold predicate (a title, or at least
///   [`MIN_AX_ELEMENTS`] labelled elements, plus a non-empty summary).
///
/// Returns `None` when the caller should run the VLM-only path exactly as it
/// did before: no AX screen, or an AX screen with nothing labelled in it.
pub fn plan_from_ax(
    ax: Option<&AxScreen>,
    screen_has_content: fn(&StructuredScreen) -> bool,
) -> Option<MergedScreen> {
    let ax = ax?;
    if ax.labelled_count() == 0 {
        return None;
    }
    if screen_has_content(&ax.screen) {
        Some(MergedScreen {
            screen: ax.screen.clone(),
            source: ScreenSource::Native,
            needs_vlm: false,
        })
    } else {
        // The tree described something but not enough to read from: keep it
        // and let the VLM fill only the fields it left empty.
        Some(MergedScreen {
            screen: ax.screen.clone(),
            source: ScreenSource::Merged,
            needs_vlm: true,
        })
    }
}

/// Merge the native AX screen with the VLM's answer.
///
/// **Merge policy** — AX first, VLM only for gaps:
///   * `title`   — AX's if non-empty, else the VLM's;
///   * `summary` — AX's if non-empty, else the VLM's;
///   * each list — AX's items when AX produced any, else the VLM's list
///     (never concatenated: AX is a superset of what is on screen, and mixing
///     the two would read the same button twice).
///
/// The returned source is `Native` when the VLM contributed nothing, else
/// `Merged`.
pub fn merge_screens(ax: Option<&StructuredScreen>, vlm: &StructuredScreen) -> MergedScreen {
    let Some(ax) = ax else {
        return MergedScreen {
            screen: vlm.clone(),
            source: ScreenSource::Vlm,
            needs_vlm: false,
        };
    };

    let pick = |a: &str, v: &str| -> String {
        if a.trim().is_empty() {
            v.to_string()
        } else {
            a.to_string()
        }
    };
    let pick_list = |a: &[String], v: &[String]| -> Vec<String> {
        if a.iter().any(|x| !x.trim().is_empty()) {
            a.to_vec()
        } else {
            v.to_vec()
        }
    };

    let screen = StructuredScreen {
        title: pick(&ax.title, &vlm.title),
        summary: pick(&ax.summary, &vlm.summary),
        headings: pick_list(&ax.headings, &vlm.headings),
        links: pick_list(&ax.links, &vlm.links),
        buttons: pick_list(&ax.buttons, &vlm.buttons),
        fields: pick_list(&ax.fields, &vlm.fields),
        tables: pick_list(&ax.tables, &vlm.tables),
    };

    let vlm_contributed = ax.title.trim().is_empty() && !vlm.title.trim().is_empty()
        || ax.summary.trim().is_empty() && !vlm.summary.trim().is_empty()
        || [
            (&ax.headings, &vlm.headings),
            (&ax.links, &vlm.links),
            (&ax.buttons, &vlm.buttons),
            (&ax.fields, &vlm.fields),
            (&ax.tables, &vlm.tables),
        ]
        .iter()
        .any(|(a, v)| {
            !a.iter().any(|x| !x.trim().is_empty()) && v.iter().any(|x| !x.trim().is_empty())
        });

    MergedScreen {
        screen,
        source: if vlm_contributed {
            ScreenSource::Merged
        } else {
            ScreenSource::Native
        },
        needs_vlm: false,
    }
}

/// Human-readable one-liner for diagnostics (`--list-config`, `--ax`).
pub fn status_summary() -> String {
    if cfg!(target_os = "macos") {
        if !crate::accessibility::is_trusted() {
            format!("unavailable — {}", crate::accessibility::PERMISSION_MESSAGE)
        } else {
            "available (AXUIElement, depth <= 8, nodes <= 400)".to_string()
        }
    } else {
        "not available on this platform (macOS only)".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn el(role: &str, label: &str) -> AxElement {
        AxElement {
            role: role.to_string(),
            label: label.to_string(),
            value: None,
            url: None,
        }
    }

    #[test]
    fn classifies_roles_into_the_reader_shape() {
        assert_eq!(classify_role("AXHeading"), AxKind::Heading);
        assert_eq!(classify_role("AXLink"), AxKind::Link);
        assert_eq!(classify_role("AXButton"), AxKind::Button);
        assert_eq!(classify_role("AXTextField"), AxKind::Field);
        assert_eq!(classify_role("AXTextArea"), AxKind::Field);
        assert_eq!(classify_role("AXComboBox"), AxKind::Field);
        assert_eq!(classify_role("AXCheckBox"), AxKind::Field);
        assert_eq!(classify_role("AXRadioButton"), AxKind::Field);
        assert_eq!(classify_role("AXSlider"), AxKind::Field);
        assert_eq!(classify_role("AXPopUpButton"), AxKind::Field);
        assert_eq!(classify_role("AXTable"), AxKind::Table);
        assert_eq!(classify_role("AXStaticText"), AxKind::Text);
        assert_eq!(classify_role("AXGroup"), AxKind::Skip);
        assert_eq!(classify_role("AXApplication"), AxKind::Skip);
    }

    #[test]
    fn element_from_parts_prefers_title_then_description_then_value() {
        let a = element_from_parts("AXButton", "Send", "sends", "", "").unwrap();
        assert_eq!(a.label, "Send");
        assert_eq!(a.value, None);
        let b = element_from_parts("AXButton", "", "Send", "", "").unwrap();
        assert_eq!(b.label, "Send");
        // A field with only a value is still a labelled element (its state).
        let c = element_from_parts("AXTextField", "", "", "hello", "").unwrap();
        assert_eq!(c.label, "hello");
        assert_eq!(c.value.as_deref(), Some("hello"));
        // Completely empty nodes are dropped.
        assert!(element_from_parts("AXStaticText", "", "", "", "").is_none());
        assert!(element_from_parts("AXGroup", "", "", "", "").is_none());
    }

    #[test]
    fn screen_from_elements_fills_the_structured_lists() {
        let elements = vec![
            el("AXHeading", "Inbox"),
            el("AXStaticText", "You have 3 unread messages."),
            AxElement {
                role: "AXLink".into(),
                label: "Compose".into(),
                value: None,
                url: Some("https://mail.example/compose".into()),
            },
            el("AXButton", "Send"),
            AxElement {
                role: "AXTextField".into(),
                label: "Subject".into(),
                value: Some("Hi".into()),
                url: None,
            },
            el("AXTable", "table: 4 rows"),
        ];
        let s = screen_from_elements("Mail", "window", "Inbox", &elements);
        assert_eq!(s.title, "Inbox");
        assert_eq!(s.headings, vec!["Inbox"]);
        assert_eq!(s.links, vec!["Compose (https://mail.example/compose)"]);
        assert_eq!(s.buttons, vec!["Send"]);
        assert_eq!(s.fields, vec!["Subject: Hi"]);
        assert_eq!(s.tables, vec!["table: 4 rows"]);
        assert!(s.summary.contains("Mail window, title 'Inbox'."));
        assert!(s.summary.contains("Heading 'Inbox'."));
        assert!(s.summary.contains("Text 'You have 3 unread messages."));
        assert!(s.summary.contains("Button 'Send'."));
        assert!(s.summary.contains("Field 'Subject', value 'Hi'."));
    }

    #[test]
    fn duplicate_labels_are_collapsed() {
        let elements = vec![
            el("AXButton", "OK"),
            el("AXButton", "OK"),
            el("AXStaticText", "OK"),
        ];
        let s = screen_from_elements("", "window", "", &elements);
        assert_eq!(s.buttons, vec!["OK"]);
        // ...but the reading-order summary still mentions what is there.
        assert!(s.summary.contains("Button 'OK'."));
        assert!(s.summary.contains("Text 'OK'."));
    }

    #[test]
    fn summary_without_title_or_elements_is_just_the_window() {
        assert_eq!(build_summary("", "", "", &[]), "window.");
        assert_eq!(
            build_summary("Chrome", "AXWindow", "Inbox", &[]),
            "Chrome window, title 'Inbox'."
        );
    }

    #[test]
    fn summary_caps_the_number_of_clauses() {
        let elements: Vec<AxElement> = (0..(SUMMARY_ITEM_CAP + 5))
            .map(|i| el("AXButton", &format!("B{i}")))
            .collect();
        let s = build_summary("", "window", "", &elements);
        let clauses = s.matches("Button '").count();
        assert_eq!(clauses, SUMMARY_ITEM_CAP);
        assert!(s.contains("(5 more not read.)"));
    }

    #[test]
    fn has_content_needs_a_summary_and_a_title_or_two_labelled_items() {
        let titled = StructuredScreen {
            title: "Inbox".into(),
            summary: "Chrome window, title 'Inbox'.".into(),
            ..Default::default()
        };
        assert!(screen_has_content(&titled));

        let two_items = screen_from_elements(
            "",
            "window",
            "",
            &[el("AXButton", "OK"), el("AXButton", "Cancel")],
        );
        assert!(screen_has_content(&two_items));

        let one_item = screen_from_elements("", "window", "", &[el("AXButton", "OK")]);
        assert!(!screen_has_content(&one_item));

        let no_summary = StructuredScreen {
            title: "Inbox".into(),
            summary: String::new(),
            ..Default::default()
        };
        assert!(!screen_has_content(&no_summary));
    }

    #[test]
    fn labelled_count_counts_real_content() {
        let ax = AxScreen {
            screen: screen_from_elements("", "window", "", &[el("AXButton", "OK")]),
            node_count: 3,
            at_secs: 1,
        };
        assert!(!ax.has_content());
        assert_eq!(ax.labelled_count(), 1);
        assert_eq!(screen_labelled_count(&StructuredScreen::default()), 0);
    }

    #[test]
    fn read_frontmost_is_none_off_macos() {
        // On Linux the AX walk is compiled out, so there is never an AX screen.
        #[cfg(not(target_os = "macos"))]
        assert!(read_frontmost().is_none());
    }

    #[test]
    fn status_summary_describes_the_platform() {
        let s = status_summary();
        assert!(s.contains("macOS") || s.contains("AXUIElement"));
    }

    fn vlm_screen() -> StructuredScreen {
        StructuredScreen {
            title: "Inbox — Mail".into(),
            summary: "An email inbox with a list of messages.".into(),
            headings: vec!["Inbox".into()],
            links: vec!["Compose".into()],
            buttons: vec!["Send".into(), "Reply".into()],
            fields: vec!["Search: ".into()],
            tables: vec!["Messages".into()],
        }
    }

    fn ax_screen() -> StructuredScreen {
        screen_from_elements(
            "Mail",
            "window",
            "Inbox",
            &[
                el("AXHeading", "Inbox"),
                el("AXButton", "Send"),
                AxElement {
                    role: "AXTextField".into(),
                    label: "Search".into(),
                    value: Some("unread".into()),
                    url: None,
                },
                el("AXTable", "table: 12 rows"),
            ],
        )
    }

    // --- merge policy: native-only / vlm-only / merged / empty-AX fallback ---

    #[test]
    fn merge_native_only_keeps_everything_from_ax() {
        let ax = ax_screen();
        let m = merge_screens(Some(&ax), &StructuredScreen::default());
        assert_eq!(m.source, ScreenSource::Native);
        assert!(!m.needs_vlm);
        assert_eq!(m.screen, ax);
    }

    #[test]
    fn merge_vlm_only_when_there_is_no_ax() {
        let vlm = vlm_screen();
        let m = merge_screens(None, &vlm);
        assert_eq!(m.source, ScreenSource::Vlm);
        assert_eq!(m.screen, vlm);
        assert!(!m.needs_vlm);
    }

    #[test]
    fn merge_prefers_ax_and_fills_only_the_empty_fields() {
        // AX had buttons + title, but no links and no headings.
        let ax = StructuredScreen {
            title: "Inbox".into(),
            summary: "Mail window, title 'Inbox'.".into(),
            buttons: vec!["Send".into()],
            ..Default::default()
        };
        let vlm = vlm_screen();
        let m = merge_screens(Some(&ax), &vlm);
        assert_eq!(m.source, ScreenSource::Merged);
        // AX wins where it had something.
        assert_eq!(m.screen.title, "Inbox");
        assert_eq!(m.screen.summary, "Mail window, title 'Inbox'.");
        assert_eq!(m.screen.buttons, vec!["Send"]);
        // VLM fills the gaps.
        assert_eq!(m.screen.headings, vlm.headings);
        assert_eq!(m.screen.links, vlm.links);
        assert_eq!(m.screen.fields, vlm.fields);
        assert_eq!(m.screen.tables, vlm.tables);
    }

    #[test]
    fn merge_keeps_ax_lists_unmodified_and_never_duplicates() {
        let ax = screen_from_elements("", "window", "", &[el("AXButton", "Send")]);
        let vlm = StructuredScreen {
            buttons: vec!["Send".into(), "Reply".into()],
            ..Default::default()
        };
        let m = merge_screens(Some(&ax), &vlm);
        // AX has buttons → its list is used verbatim, not concatenated.
        assert_eq!(m.screen.buttons, vec!["Send"]);
    }

    #[test]
    fn merge_ax_with_empty_summary_takes_the_vlm_summary() {
        let ax = StructuredScreen {
            summary: String::new(),
            buttons: vec!["OK".into()],
            ..Default::default()
        };
        let vlm = vlm_screen();
        let m = merge_screens(Some(&ax), &vlm);
        assert_eq!(m.screen.summary, vlm.summary);
        assert_eq!(m.screen.buttons, vec!["OK"]);
        assert_eq!(m.source, ScreenSource::Merged);
    }

    #[test]
    fn plan_empty_ax_falls_back_to_the_vlm_only_path() {
        // No AX screen at all.
        assert!(plan_from_ax(None, screen_has_content).is_none());
        // An AX screen with nothing labelled in it is the same as nothing.
        let blank = AxScreen {
            screen: StructuredScreen {
                title: "Inbox".into(),
                summary: "Mail window, title 'Inbox'.".into(),
                ..Default::default()
            },
            node_count: 40,
            at_secs: 1,
        };
        assert!(plan_from_ax(Some(&blank), screen_has_content).is_none());
    }

    #[test]
    fn plan_full_ax_answers_without_a_model_call() {
        let ax = AxScreen {
            screen: ax_screen(),
            node_count: 5,
            at_secs: 1,
        };
        let plan = plan_from_ax(Some(&ax), screen_has_content).unwrap();
        assert_eq!(plan.source, ScreenSource::Native);
        assert!(!plan.needs_vlm);
        assert_eq!(plan.screen, ax.screen);
    }

    #[test]
    fn plan_partial_ax_asks_the_vlm_and_merges() {
        let ax = AxScreen {
            screen: screen_from_elements("", "window", "", &[el("AXButton", "OK")]),
            node_count: 3,
            at_secs: 1,
        };
        let plan = plan_from_ax(Some(&ax), screen_has_content).unwrap();
        assert!(plan.needs_vlm);
        assert_eq!(plan.source, ScreenSource::Merged);
        // Its fields survive into the merge.
        let merged = merge_screens(Some(&plan.screen), &vlm_screen());
        assert_eq!(merged.screen.buttons, vec!["OK"]);
        assert_eq!(merged.screen.links, vec!["Compose"]);
    }

    #[test]
    fn source_labels_are_the_ones_the_ui_shows() {
        assert_eq!(ScreenSource::Native.label(), "native");
        assert_eq!(ScreenSource::Vlm.label(), "vlm");
        assert_eq!(ScreenSource::Merged.label(), "native+vlm");
        assert_eq!(ScreenSource::default().label(), "native+vlm");
    }
}
