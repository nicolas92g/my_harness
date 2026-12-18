//! Live preview of the model's reasoning, erased once the answer arrives.
//!
//! Only the last `MAX_ROWS` rows are shown, redrawn in place: a box that never
//! grows taller than the screen can always be erased (rows that scrolled off the
//! top could not be).
//!
//! The box is drawn from the cursor position. After each draw the cursor sits at
//! the start of the line below the box, so the next draw moves up `drawn_rows`
//! and overwrites it.

use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

use unicode_width::UnicodeWidthChar;

use super::ansi::{DIM, ITALIC, MAGENTA, RESET};

const MAX_ROWS: usize = 6;
/// Redraw at most this often: reasoning arrives a few characters at a time.
const REDRAW_EVERY: Duration = Duration::from_millis(80);
const INDENT: &str = "  ";

pub struct ThinkingView {
    text: String,
    drawn_rows: usize,
    last_draw: Option<Instant>,
    /// False when the output is not a terminal: nothing is shown.
    enabled: bool,
}

impl ThinkingView {
    pub fn new() -> Self {
        Self { text: String::new(), drawn_rows: 0, last_draw: None, enabled: std::io::stdout().is_terminal() }
    }

    /// Adds reasoning text and redraws the box (throttled).
    pub fn push(&mut self, delta: &str) {
        if !self.enabled {
            return;
        }
        self.text.push_str(delta);
        if self.last_draw.is_none_or(|t| t.elapsed() >= REDRAW_EVERY) {
            self.draw();
        }
    }

    /// Erases the box. Later reasoning starts a new one.
    pub fn clear(&mut self) {
        if self.drawn_rows > 0 {
            let mut out = self.move_to_top();
            out.push_str(&"\x1b[2K\n".repeat(self.drawn_rows));
            out.push_str(&format!("\x1b[{}A", self.drawn_rows));
            write(&out);
        }
        self.text.clear();
        self.drawn_rows = 0;
        self.last_draw = None;
    }

    fn draw(&mut self) {
        let width = terminal_size::terminal_size().map_or(80, |(w, _)| w.0 as usize);
        // -1: a row exactly as wide as the terminal would wrap on some terminals.
        let text_width = width.saturating_sub(INDENT.len() + 1).max(10);

        let mut rows = vec![format!("{MAGENTA}{ITALIC}thinking…{RESET}")];
        let wrapped = wrap(&self.text, text_width);
        let skip = wrapped.len().saturating_sub(MAX_ROWS - 1);
        rows.extend(wrapped[skip..].iter().map(|row| format!("{INDENT}{DIM}{ITALIC}{row}{RESET}")));

        let mut out = self.move_to_top();
        for row in &rows {
            out.push_str("\x1b[2K");
            out.push_str(row);
            out.push('\n');
        }
        // Fewer rows than last time (e.g. the window got wider): clear the leftovers.
        let leftover = self.drawn_rows.saturating_sub(rows.len());
        if leftover > 0 {
            out.push_str(&"\x1b[2K\n".repeat(leftover));
            out.push_str(&format!("\x1b[{leftover}A"));
        }
        write(&out);
        self.drawn_rows = rows.len();
        self.last_draw = Some(Instant::now());
    }

    /// Moves the cursor back to the first row of the box.
    fn move_to_top(&self) -> String {
        match self.drawn_rows {
            0 => "\r".to_string(),
            n => format!("\r\x1b[{n}A"),
        }
    }
}

/// Splits text into rows at most `width` columns wide, without blank rows.
/// Widths are measured in terminal columns: an emoji or a CJK character takes 2,
/// so counting characters would underestimate the rows and break the erasing.
/// Control characters (tabs, ANSI escapes...) are dropped for the same reason.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for line in text.lines().map(str::trim_end).filter(|l| !l.trim().is_empty()) {
        let mut row = String::new();
        let mut used = 0;
        for c in line.chars().filter(|c| !c.is_control()) {
            let w = c.width().unwrap_or(0);
            if used + w > width {
                rows.push(std::mem::take(&mut row));
                used = 0;
            }
            row.push(c);
            used += w;
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    rows
}

/// One write per draw, so the status bar's own writes cannot cut it in half.
fn write(out: &str) {
    let mut stdout = std::io::stdout();
    let _ = stdout.write_all(out.as_bytes());
    let _ = stdout.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_long_lines_and_drops_blank_ones() {
        assert_eq!(wrap("abcdef\n\n  \ngh", 4), ["abcd", "ef", "gh"]);
    }

    #[test]
    fn wide_characters_count_double() {
        assert_eq!(wrap("日本語の", 4), ["日本", "語の"]);
        assert_eq!(wrap("a\tb\x1b[31m", 10), ["ab[31m"]);
    }
}
