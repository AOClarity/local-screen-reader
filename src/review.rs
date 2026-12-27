//! The **review cursor**: a text position inside the last described screen.
//!
//! JAWS and NVDA let you walk back over what was just spoken — word by word,
//! line by line, character by character — without re-reading the screen. Here
//! the "document" is the cached screen record: its summary, title and element
//! lists flattened into one text, in reading order.
//!
//! Everything in this module is pure (no egui, no I/O) and unit-tested:
//!
//! ```
//! let mut rc = ReviewCursor::new();
//! rc.set_text("The quick brown fox.");
//! assert_eq!(rc.next_word(), Some("The".to_string()));
//! assert_eq!(rc.next_word(), Some("quick".to_string()));
//! assert_eq!(rc.prev_word(), Some("The".to_string()));
//! ```
//!
//! Positions are byte offsets into the text (always on a `char` boundary).
//! Every movement clamps at the ends, so a cursor can never panic or point
//! outside the text.

use crate::screen_cache::ScreenRecord;

/// The review cursor over one text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReviewCursor {
    text: String,
    pos: usize,
}

impl ReviewCursor {
    pub fn new() -> Self {
        ReviewCursor {
            text: String::new(),
            pos: 0,
        }
    }

    /// Replace the document (a new screen was described) and reset the cursor
    /// to the top.
    pub fn set_text(&mut self, text: &str) {
        self.text = text.to_string();
        self.pos = 0;
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// Byte offset of the cursor.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// `pos` as a `char` index, for display ("char 42 of 300").
    pub fn char_index(&self) -> usize {
        self.text[..self.pos].chars().count()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn len(&self) -> usize {
        self.text.len()
    }

    fn clamp(&self, pos: usize) -> usize {
        let mut pos = pos.min(self.text.len());
        while pos > 0 && !self.text.is_char_boundary(pos) {
            pos -= 1;
        }
        pos
    }

    /// Move to a byte offset (clamped to the text).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_pos(&mut self, pos: usize) {
        self.pos = self.clamp(pos);
    }

    // --- words -----------------------------------------------------------

    fn skip_ws(&self, mut i: usize) -> usize {
        while i < self.text.len() {
            let c = self.text[i..].chars().next().unwrap();
            if c.is_whitespace() {
                i += c.len_utf8();
            } else {
                break;
            }
        }
        i
    }

    fn word_end(&self, start: usize) -> usize {
        let mut i = start;
        while i < self.text.len() {
            let c = self.text[i..].chars().next().unwrap();
            if c.is_whitespace() {
                break;
            }
            i += c.len_utf8();
        }
        i
    }

    fn word_start(&self, end: usize) -> usize {
        let mut i = end;
        while i > 0 {
            let c = self.text[..i].chars().next_back().unwrap();
            if c.is_whitespace() {
                break;
            }
            i -= c.len_utf8();
        }
        i
    }

    /// The word at/after the cursor, advancing past it. `None` at the end.
    pub fn next_word(&mut self) -> Option<String> {
        let start = self.skip_ws(self.pos);
        if start >= self.text.len() {
            self.pos = self.text.len();
            return None;
        }
        let end = self.word_end(start);
        self.pos = end;
        Some(self.text[start..end].to_string())
    }

    /// The word before the cursor, moving back to its start. `None` at the top.
    pub fn prev_word(&mut self) -> Option<String> {
        let mut end = self.pos;
        // Skip any whitespace directly before the cursor.
        while end > 0 {
            let c = self.text[..end].chars().next_back().unwrap();
            if c.is_whitespace() {
                end -= c.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            self.pos = 0;
            return None;
        }
        let start = self.word_start(end);
        self.pos = start;
        Some(self.text[start..end].to_string())
    }

    // --- lines -----------------------------------------------------------

    fn line_bounds(&self) -> (usize, usize) {
        let start = self.text[..self.pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let end = self.text[self.pos..]
            .find('\n')
            .map(|i| self.pos + i)
            .unwrap_or(self.text.len());
        (start, end)
    }

    /// The whole line the cursor is on (without the newline).
    pub fn current_line(&mut self) -> String {
        let (start, end) = self.line_bounds();
        // Park the cursor at the start of the line so a following `next_word`
        // continues from the same place.
        self.pos = start;
        self.text[start..end].to_string()
    }

    /// The first line of the document (top of page / top of document).
    pub fn top_of_text(&mut self) -> String {
        self.pos = 0;
        self.current_line()
    }

    /// The last line of the document (bottom of page / bottom of document).
    pub fn bottom_of_text(&mut self) -> String {
        self.pos = self.text.trim_end().len();
        self.pos = self.clamp(self.pos);
        let start = self.text[..self.pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
        self.pos = start;
        self.text[start..].trim_end().to_string()
    }

    /// Move down one line, keeping the column where possible.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn next_line(&mut self) -> String {
        let (_start, end) = self.line_bounds();
        if end >= self.text.len() {
            self.pos = self.text.len();
            return String::new();
        }
        self.pos = end + 1;
        self.current_line()
    }

    /// Move up one line.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn prev_line(&mut self) -> String {
        let (start, _end) = self.line_bounds();
        if start == 0 {
            self.pos = 0;
            return self.current_line();
        }
        // The newline that ends the previous line is at `start - 1`.
        let prev_end = start.saturating_sub(1);
        let prev_start = self.text[..prev_end]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        self.pos = prev_start;
        self.text[prev_start..prev_end].to_string()
    }

    // --- paragraphs -------------------------------------------------------

    /// The paragraph at/after the cursor: everything up to the next blank line.
    pub fn next_paragraph(&mut self) -> String {
        // Skip blank space at the cursor.
        let mut i = self.pos;
        while i < self.text.len() {
            let c = self.text[i..].chars().next().unwrap();
            if c == '\n' || c.is_whitespace() {
                i += c.len_utf8();
            } else {
                break;
            }
        }
        if i >= self.text.len() {
            self.pos = self.text.len();
            return String::new();
        }
        let start = i;
        // Find a blank line ("\n\n") after the start.
        let end = self.text[start..]
            .find("\n\n")
            .map(|p| start + p)
            .unwrap_or(self.text.len());
        self.pos = end;
        self.text[start..end].trim_end().to_string()
    }

    /// The paragraph before the cursor.
    pub fn prev_paragraph(&mut self) -> String {
        let mut end = self.pos;
        // Skip the whitespace directly before the cursor.
        while end > 0 {
            let c = self.text[..end].chars().next_back().unwrap();
            if c.is_whitespace() {
                end -= c.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            self.pos = 0;
            return String::new();
        }
        let start = self.text[..end]
            .rfind("\n\n")
            .map(|i| i + 2)
            .unwrap_or(0);
        self.pos = start;
        self.text[start..end].trim_end().to_string()
    }

    // --- sentences --------------------------------------------------------

    fn is_sentence_end(c: char) -> bool {
        matches!(c, '.' | '!' | '?')
    }

    /// The sentence at/after the cursor, advancing past it.
    pub fn next_sentence(&mut self) -> String {
        let mut i = self.skip_ws(self.pos);
        if i >= self.text.len() {
            self.pos = self.text.len();
            return String::new();
        }
        let start = i;
        while i < self.text.len() {
            let c = self.text[i..].chars().next().unwrap();
            i += c.len_utf8();
            if Self::is_sentence_end(c) {
                // Swallow trailing '.' / '"' / ')' close punctuation.
                while i < self.text.len() {
                    let n = self.text[i..].chars().next().unwrap();
                    if Self::is_sentence_end(n) || n == '"' || n == '\'' || n == ')' {
                        i += n.len_utf8();
                    } else {
                        break;
                    }
                }
                break;
            }
        }
        self.pos = i;
        self.text[start..i].trim().to_string()
    }

    /// The sentence before the cursor, moving the cursor back to its start.
    ///
    /// The cursor is left *inside* the sentence that was just spoken (its
    /// start), so calling this again walks back one sentence at a time.
    pub fn prev_sentence(&mut self) -> String {
        // Skip the whitespace directly before the cursor.
        let mut end = self.pos;
        while end > 0 {
            let c = self.text[..end].chars().next_back().unwrap();
            if c.is_whitespace() {
                end -= c.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            self.pos = 0;
            return String::new();
        }
        // The last sentence terminator at or before `end` belongs to the
        // sentence that ends here. Look for one *before* the current sentence
        // (skipping the terminator run at the very end).
        let mut scan = end;
        // Skip a terminator run that the cursor is sitting right after.
        while scan > 0 {
            let c = self.text[..scan].chars().next_back().unwrap();
            if Self::is_sentence_end(c) || c == '"' || c == '\'' || c == ')' {
                scan -= c.len_utf8();
            } else {
                break;
            }
        }
        if scan == 0 {
            self.pos = 0;
            return String::new();
        }
        // Find the previous terminator; the sentence starts after it.
        let mut start = 0;
        let mut i = scan;
        while i > 0 {
            let c = self.text[..i].chars().next_back().unwrap();
            i -= c.len_utf8();
            if Self::is_sentence_end(c) {
                start = i + c.len_utf8();
                // Include any close punctuation that belongs to the
                // terminator, then skip the whitespace before the sentence.
                start = self.skip_ws(start).min(scan);
                break;
            }
        }
        self.pos = start;
        self.text[start..end].trim().to_string()
    }

    // --- characters -------------------------------------------------------

    /// The character at the cursor, advancing one char.
    pub fn next_char(&mut self) -> Option<String> {
        if self.pos >= self.text.len() {
            return None;
        }
        let c = self.text[self.pos..].chars().next().unwrap();
        self.pos = self.clamp(self.pos + c.len_utf8());
        Some(c.to_string())
    }

    /// The character before the cursor, moving back one char.
    pub fn prev_char(&mut self) -> Option<String> {
        if self.pos == 0 {
            return None;
        }
        let c = self.text[..self.pos].chars().next_back().unwrap();
        self.pos = self.clamp(self.pos - c.len_utf8());
        Some(c.to_string())
    }
}

// ---------------------------------------------------------------------------
// The document of a cached screen
// ---------------------------------------------------------------------------

/// Flatten a cached screen record into the text the review cursor walks over:
/// the title, the summary, then every element list, in reading order.
pub fn review_text(r: &ScreenRecord) -> String {
    let mut out = String::new();
    let mut push = |s: &str| {
        let s = s.trim();
        if !s.is_empty() {
            out.push_str(s);
            out.push('\n');
        }
    };
    push(&r.title);
    push(&r.summary);
    for item in &r.headings {
        push(item);
    }
    for item in &r.links {
        push(item);
    }
    for item in &r.buttons {
        push(item);
    }
    for item in &r.fields {
        push(item);
    }
    for item in &r.tables {
        push(item);
    }
    out
}

/// Best-effort "current table cell" answer for the cached record (JAWS
/// "read current cell" mapped onto what a screen-capture reader can know).
pub fn current_table_cell(r: &ScreenRecord) -> Option<String> {
    if let Some(t) = r.tables.first() {
        return Some(t.clone());
    }
    if let Some(l) = r.links.first() {
        return Some(l.clone());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cursor(text: &str) -> ReviewCursor {
        let mut c = ReviewCursor::new();
        c.set_text(text);
        c
    }

    #[test]
    fn next_and_prev_word() {
        let mut c = cursor("The quick brown fox.");
        assert_eq!(c.next_word().as_deref(), Some("The"));
        assert_eq!(c.next_word().as_deref(), Some("quick"));
        assert_eq!(c.next_word().as_deref(), Some("brown"));
        assert_eq!(c.next_word().as_deref(), Some("fox."));
        assert_eq!(c.next_word(), None);
        assert_eq!(c.prev_word().as_deref(), Some("fox."));
        assert_eq!(c.prev_word().as_deref(), Some("brown"));
        assert_eq!(c.prev_word().as_deref(), Some("quick"));
        assert_eq!(c.prev_word().as_deref(), Some("The"));
        assert_eq!(c.prev_word(), None);
    }

    #[test]
    fn word_movement_across_newlines() {
        let mut c = cursor("alpha\nbeta gamma");
        assert_eq!(c.next_word().as_deref(), Some("alpha"));
        assert_eq!(c.next_word().as_deref(), Some("beta"));
        c.set_pos(c.text().len());
        assert_eq!(c.prev_word().as_deref(), Some("gamma"));
        assert_eq!(c.prev_word().as_deref(), Some("beta"));
    }

    #[test]
    fn current_line_and_top_bottom() {
        let mut c = cursor("first line\nsecond line\nthird line");
        assert_eq!(c.current_line(), "first line");
        assert_eq!(c.next_line(), "second line");
        assert_eq!(c.current_line(), "second line");
        assert_eq!(c.next_line(), "third line");
        assert_eq!(c.next_line(), "");
        assert_eq!(c.bottom_of_text(), "third line");
        assert_eq!(c.top_of_text(), "first line");
    }

    #[test]
    fn paragraphs() {
        let mut c = cursor("para one line one\nline two\n\npara two here\n\nlast");
        assert_eq!(c.next_paragraph(), "para one line one\nline two");
        assert_eq!(c.next_paragraph(), "para two here");
        assert_eq!(c.next_paragraph(), "last");
        assert_eq!(c.next_paragraph(), "");
        // The cursor sits at the end of "last": the paragraph before it is "last".
        assert_eq!(c.prev_paragraph(), "last");
        // Move back to the top and walk forward again.
        c.set_pos(0);
        assert_eq!(c.next_paragraph(), "para one line one\nline two");
        assert_eq!(c.next_paragraph(), "para two here");
        assert_eq!(c.next_paragraph(), "last");
    }

    #[test]
    fn sentences() {
        let mut c = cursor("First sentence. Second one! Third?");
        assert_eq!(c.next_sentence(), "First sentence.");
        assert_eq!(c.next_sentence(), "Second one!");
        assert_eq!(c.next_sentence(), "Third?");
        assert_eq!(c.next_sentence(), "");
        // Backwards from the end: the first step re-reads the last sentence.
        assert_eq!(c.prev_sentence(), "Third?");
        assert_eq!(c.prev_sentence(), "Second one!");
        assert_eq!(c.prev_sentence(), "First sentence.");
        assert_eq!(c.prev_sentence(), "");
    }

    #[test]
    fn characters_and_utf8() {
        let mut c = cursor("héllo");
        assert_eq!(c.next_char().as_deref(), Some("h"));
        assert_eq!(c.next_char().as_deref(), Some("é"));
        assert_eq!(c.prev_char().as_deref(), Some("é"));
        assert_eq!(c.prev_char().as_deref(), Some("h"));
        assert_eq!(c.prev_char(), None);
        c.set_pos(1000); // clamped
        assert_eq!(c.pos(), c.text().len());
    }

    #[test]
    fn char_index_counts_chars_not_bytes() {
        let mut c = cursor("héllo");
        c.next_char();
        c.next_char();
        assert_eq!(c.char_index(), 2);
        assert!(c.pos() > 2); // é is two bytes
    }

    #[test]
    fn empty_document_is_safe() {
        let mut c = cursor("");
        assert!(c.is_empty());
        assert_eq!(c.next_word(), None);
        assert_eq!(c.prev_word(), None);
        assert_eq!(c.current_line(), "");
        assert_eq!(c.next_char(), None);
        assert_eq!(c.prev_char(), None);
        assert_eq!(c.next_paragraph(), "");
        assert_eq!(c.prev_sentence(), "");
        assert_eq!(c.bottom_of_text(), "");
    }

    #[test]
    fn review_text_flattens_the_record() {
        let mut r = ScreenRecord::default();
        r.title = "Inbox".into();
        r.summary = "An inbox with two messages.".into();
        r.headings = vec!["Messages".into()];
        r.links = vec!["Open".into()];
        let text = review_text(&r);
        assert!(text.contains("Inbox"));
        assert!(text.contains("An inbox with two messages."));
        assert!(text.contains("Messages"));
        assert!(text.contains("Open"));
        // Empty fields add nothing.
        assert!(!text.contains("\n\n\n"));
    }

    #[test]
    fn table_cell_falls_back() {
        let mut r = ScreenRecord::default();
        assert_eq!(current_table_cell(&r), None);
        r.links = vec!["Rows".into()];
        assert_eq!(current_table_cell(&r), Some("Rows".into()));
        r.tables = vec!["Column A: 1 | Column B: 2".into()];
        assert_eq!(
            current_table_cell(&r),
            Some("Column A: 1 | Column B: 2".into())
        );
    }
}
