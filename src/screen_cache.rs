//! The screen cache: what the always-on observer has read, keyed by the cheap
//! 64-bit screen hash.
//!
//! The observer fills this in continuously; the leader-key commands read from
//! it, so "Insert+Down" answers from the cache in microseconds instead of
//! waiting for a fresh capture + model call. Keying by hash means a screen the
//! observer has already described is answered instantly even if the user
//! switches away and comes back to it.
//!
//! `best_for` has a **fuzzy** fallback: a hash that does not match exactly but
//! is within `CHANGE_TOLERANCE` bits of the newest record is treated as the
//! same screen (cursor blink, antialiasing, a 1-pixel scroll jitter), so a
//! command pressed right after a change still gets an immediate answer.

use std::collections::VecDeque;

use crate::ax_tree::ScreenSource;
use crate::lens::{screen_changed, CHANGE_TOLERANCE};

/// How many described screens are kept (a small ring, newest last).
pub const CACHE_CAPACITY: usize = 8;

/// One described screen: the structured VLM answer plus the System One
/// classification / verification verdicts.
#[derive(Debug, Clone, Default)]
pub struct ScreenRecord {
    /// Cheap 64-bit difference hash of the screenshot (`lens::screen_hash`).
    pub hash: u64,
    /// Unix seconds when the VLM described it.
    #[allow(dead_code)] // retained for a future cache browser / staleness check
    pub at_secs: u64,
    pub title: String,
    /// Say-all / full description.
    pub summary: String,
    pub headings: Vec<String>,
    pub links: Vec<String>,
    pub buttons: Vec<String>,
    pub fields: Vec<String>,
    pub tables: Vec<String>,
    /// System One classification label (browser, app, document, terminal,
    /// media, form, other) — empty when no decision was made.
    pub kind: String,
    #[allow(dead_code)] // classification confidence, kept for the record
    pub kind_conf: f64,
    /// System One verification verdict for `summary`: `Some(true)` means the
    /// description was judged accurate.
    pub accurate: Option<bool>,
    pub accurate_prob: f64,
    /// Where the screen came from: the native OS accessibility tree, the VLM,
    /// or both (see `crate::ax_tree::ScreenSource`). The UI cache line shows
    /// it as `native` / `vlm` / `native+vlm`.
    pub source: ScreenSource,
}

/// The one-line cache diagnostic shown in the UI:
/// `cache: N screens · kind: browser · native · verified (98%)`.
///
/// Pure (record + cache length), so it is unit-testable without a GUI.
#[allow(dead_code)] // used by ScreenCache::cache_line in the GUI, unit-tested here
pub fn cache_line(len: usize, r: &ScreenRecord) -> String {
    let kind = if r.kind.is_empty() { "—" } else { r.kind.as_str() };
    let verdict = match r.accurate {
        Some(true) => format!("verified ({:.0}%)", r.accurate_prob * 100.0),
        Some(false) => format!("unverified ({:.0}%)", r.accurate_prob * 100.0),
        None => "unchecked".to_string(),
    };
    format!(
        "cache: {} screens · kind: {} · {} · {}",
        len,
        kind,
        r.source.label(),
        verdict
    )
}

impl ScreenCache {
    /// The UI cache line for the newest record, or `cache: 0 screens`.
    pub fn cache_line(&self) -> String {
        match self.latest() {
            Some(r) => cache_line(self.len(), r),
            None => "cache: 0 screens".to_string(),
        }
    }
}

/// Ring of the last [`CACHE_CAPACITY`] screens, newest last.
#[derive(Debug, Default)]
pub struct ScreenCache {
    recs: VecDeque<ScreenRecord>,
}

impl ScreenCache {
    pub fn new() -> Self {
        ScreenCache {
            recs: VecDeque::with_capacity(CACHE_CAPACITY),
        }
    }

    /// Exact hash lookup.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn get(&self, hash: u64) -> Option<&ScreenRecord> {
        self.recs.iter().find(|r| r.hash == hash)
    }

    /// The most recently inserted record.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn latest(&self) -> Option<&ScreenRecord> {
        self.recs.back()
    }

    /// Insert a record. A record with the same hash is replaced (and moved to
    /// the newest position); the ring is trimmed to [`CACHE_CAPACITY`].
    pub fn insert(&mut self, rec: ScreenRecord) {
        if let Some(pos) = self.recs.iter().position(|r| r.hash == rec.hash) {
            self.recs.remove(pos);
        }
        self.recs.push_back(rec);
        while self.recs.len() > CACHE_CAPACITY {
            self.recs.pop_front();
        }
    }

    /// Best record for `hash`: an exact hit, else the newest record when the
    /// screen has not changed enough to matter (within `CHANGE_TOLERANCE`).
    pub fn best_for(&self, hash: u64) -> Option<&ScreenRecord> {
        if let Some(exact) = self.get(hash) {
            return Some(exact);
        }
        let latest = self.latest()?;
        if screen_changed(hash, latest.hash, CHANGE_TOLERANCE) {
            None
        } else {
            Some(latest)
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn len(&self) -> usize {
        self.recs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(hash: u64, summary: &str) -> ScreenRecord {
        ScreenRecord {
            hash,
            at_secs: 1,
            title: format!("title-{hash}"),
            summary: summary.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn insert_and_get() {
        let mut c = ScreenCache::new();
        assert!(c.latest().is_none());
        assert_eq!(c.len(), 0);
        c.insert(rec(0b1010, "first"));
        assert_eq!(c.len(), 1);
        assert_eq!(c.get(0b1010).unwrap().summary, "first");
        assert!(c.get(0b1111).is_none());
        assert_eq!(c.latest().unwrap().hash, 0b1010);
    }

    #[test]
    fn replace_same_hash_moves_to_newest() {
        let mut c = ScreenCache::new();
        c.insert(rec(1, "one"));
        c.insert(rec(2, "two"));
        c.insert(rec(1, "one-again"));
        assert_eq!(c.len(), 2);
        assert_eq!(c.get(1).unwrap().summary, "one-again");
        // Replaced entry is now the newest.
        assert_eq!(c.latest().unwrap().hash, 1);
    }

    #[test]
    fn trims_to_capacity() {
        let mut c = ScreenCache::new();
        for h in 1..=(CACHE_CAPACITY as u64 + 4) {
            c.insert(rec(h, &format!("s{h}")));
        }
        assert_eq!(c.len(), CACHE_CAPACITY);
        // Oldest four fell off (12 inserted − 8 capacity = 4 evicted).
        for gone in 1..=4u64 {
            assert!(c.get(gone).is_none(), "hash {gone} should have been evicted");
        }
        assert!(c.get(5).is_some());
        assert_eq!(c.latest().unwrap().hash, CACHE_CAPACITY as u64 + 4);
    }

    #[test]
    fn best_for_exact_hit() {
        let mut c = ScreenCache::new();
        c.insert(rec(0b1010, "one"));
        c.insert(rec(0xFFFF_FFFF_FFFF_FFFF, "two"));
        assert_eq!(c.best_for(0b1010).unwrap().summary, "one");
    }

    #[test]
    fn best_for_fuzzy_match_within_tolerance() {
        let mut c = ScreenCache::new();
        // 0b1010 → 0b1011 differs by 1 bit (< CHANGE_TOLERANCE = 4).
        c.insert(rec(0b1010, "one"));
        assert_eq!(c.best_for(0b1011).unwrap().summary, "one");
        // 0b0101 differs by 4 bits → changed → no match.
        assert!(c.best_for(0b0101).is_none());
    }

    #[test]
    fn best_for_empty_cache_is_none() {
        assert!(ScreenCache::new().best_for(42).is_none());
    }

    #[test]
    fn cache_line_shows_the_source_label() {
        let mut c = ScreenCache::new();
        assert_eq!(c.cache_line(), "cache: 0 screens");

        c.insert(ScreenRecord {
            hash: 1,
            at_secs: 1,
            title: "Inbox".into(),
            summary: "An inbox.".into(),
            kind: "browser".into(),
            accurate: Some(true),
            accurate_prob: 0.98,
            source: ScreenSource::Native,
            ..Default::default()
        });
        assert_eq!(
            c.cache_line(),
            "cache: 1 screens · kind: browser · native · verified (98%)"
        );

        c.insert(ScreenRecord {
            hash: 2,
            at_secs: 2,
            summary: "An inbox.".into(),
            source: ScreenSource::Vlm,
            ..Default::default()
        });
        assert_eq!(
            c.cache_line(),
            "cache: 2 screens · kind: — · vlm · unchecked"
        );

        c.insert(ScreenRecord {
            hash: 3,
            at_secs: 3,
            summary: "An inbox.".into(),
            kind: "form".into(),
            accurate: Some(false),
            accurate_prob: 0.4,
            source: ScreenSource::Merged,
            ..Default::default()
        });
        assert_eq!(
            c.cache_line(),
            "cache: 3 screens · kind: form · native+vlm · unverified (40%)"
        );
    }

    #[test]
    fn cache_line_defaults_to_the_merged_label() {
        let r = rec(9, "anything");
        // `ScreenRecord::default()`'s source is Merged (the default derive).
        assert!(cache_line(1, &r).contains("native+vlm"));
    }
}
