//! Markdown -> terminal rendering, while streaming.
//!
//! The difficulty: the text arrives in small pieces, and a marker can be split
//! in two (`*` in one chunk, `*bold**` in the next). Waiting for the full reply
//! would lose the "stream" effect.
//!
//! Solution: a state machine that reads character by character and only holds
//! back the bare minimum:
//!   - at the start of a line, the few characters that decide the line type
//!     (`## `, `- `, `1. `, ``` ``` ```, `> `...);
//!   - inside the line, a pending `*` or `~`, to know if it is single or double;
//!   - a `[text](url)` link in progress, printed at once when complete.
//!
//! Supported: headings, **bold**, *italic*, ~~strikethrough~~, `code`, code
//! blocks, lists, quotes, `---` rules, links.
//!
//! A heading, code block or rule at the very start of the reply begins on its
//! own line (the reply is printed right after the `agent ›` prefix).

use super::ansi::{BLUE, BOLD, CYAN, DIM, ITALIC, RESET, STRIKE, UNDERLINE, YELLOW};

const CODE: &str = YELLOW;
const RULE_WIDTH: usize = 40;
/// Past this, a `[` without `]` is treated as plain text (avoids stalling the display).
const MAX_LINK_TEXT: usize = 200;

/// Reading a `[text](url)` link, step by step.
#[derive(Default)]
enum Link {
    #[default]
    None,
    /// After `[`: reading the text.
    Text(String),
    /// After `]`: waiting for `(`.
    AfterText(String),
    /// After `(`: reading the URL.
    Url(String, String),
}

#[derive(Default)]
pub struct MarkdownRenderer {
    /// True as long as no '\n' has been seen.
    first_line: bool,
    /// True until the type of the current line has been decided.
    at_line_start: bool,
    /// Start of line held back until a decision can be made.
    line_prefix: String,

    /// We are on a ``` line (opening or closing a code block).
    in_fence_line: bool,
    /// What follows ``` (the language, e.g. "rust").
    fence_info: String,
    in_code_block: bool,

    /// Style applied to the whole line (heading, quote).
    line_style: &'static str,
    bold: bool,
    italic: bool,
    strike: bool,
    code: bool,
    /// A `*`, `**`, `~` or `~~` marker seen but not interpreted yet.
    pending: String,
    link: Link,
}

impl MarkdownRenderer {
    pub fn new() -> Self {
        Self {
            first_line: true,
            at_line_start: true,
            ..Default::default()
        }
    }

    /// Consumes a piece of text, returns what to print (with ANSI codes).
    pub fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for c in text.chars() {
            self.feed(c, &mut out);
        }
        out
    }

    /// End of the stream: flushes what was held back and resets the terminal style.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        let link_open = !matches!(self.link, Link::None);
        if self.in_fence_line || link_open || !self.line_prefix.is_empty() || !self.pending.is_empty()
        {
            self.flush_line(&mut out);
        }
        out.push_str(RESET);
        *self = Self::new();
        out
    }

    // ------------------------------------------------------------------

    fn feed(&mut self, c: char, out: &mut String) {
        if c == '\r' {
            return;
        }
        if c == '\n' {
            self.end_line(out);
        } else if self.in_fence_line {
            self.fence_info.push(c);
        } else if self.at_line_start {
            self.line_prefix.push(c);
            self.resolve_line_start(out);
        } else if self.in_code_block {
            out.push(c); // inside a code block: raw text
        } else {
            self.inline(c, out);
        }
    }

    /// Tries to determine the line type from the held-back start.
    /// Each `return` without `end_prefix()` means: "not enough info yet, wait".
    fn resolve_line_start(&mut self, out: &mut String) {
        let p = self.line_prefix.clone();
        let t = p.trim_start();
        let indent = &p[..p.len() - t.len()];
        let Some(first) = t.chars().next() else {
            return; // only spaces so far
        };

        // ``` code block (opening or closing)
        if t.len() < 3 && "```".starts_with(t) {
            return;
        }
        if t.starts_with("```") {
            self.end_prefix();
            self.in_fence_line = true;
            return;
        }
        if self.in_code_block {
            self.end_prefix();
            out.push_str(&format!("{DIM}│{RESET} {CODE}{p}"));
            return;
        }

        // Headings: "# ", "## ", ...
        let hashes = t.chars().take_while(|&c| c == '#').count();
        if hashes == t.len() && hashes <= 6 {
            return;
        }
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            self.end_prefix();
            self.block_break(out);
            self.line_style = header_style(hashes);
            out.push_str(&self.style());
            return;
        }

        // Bullet lists "- ", "* ", "+ " and "---" rules
        if matches!(first, '-' | '*' | '+' | '_') {
            if t.len() == 1 {
                return;
            }
            if first != '_' && t[1..].starts_with(' ') {
                self.end_prefix();
                out.push_str(&format!("{indent}{CYAN}•{RESET} "));
                return;
            }
            if first != '+' && t.chars().all(|c| c == first) {
                return; // maybe a "---" rule: wait for the end of the line
            }
        }

        // Numbered lists "1. "
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits > 0 {
            let rest = &t[digits..];
            if rest.is_empty() || rest == "." || rest == ")" {
                return;
            }
            if rest == ". " || rest == ") " {
                self.end_prefix();
                out.push_str(&format!("{indent}{CYAN}{}{RESET} ", t.trim_end()));
                return;
            }
        }

        // Quotes "> "
        if first == '>' {
            if t.len() == 1 {
                return;
            }
            self.end_prefix();
            out.push_str(&format!("{indent}{DIM}│{RESET} "));
            self.line_style = ITALIC;
            out.push_str(&self.style());
            for c in t[1..].trim_start().chars() {
                self.inline(c, out);
            }
            return;
        }

        // Plain text line
        self.end_prefix();
        for c in p.chars() {
            self.inline(c, out);
        }
    }

    fn end_prefix(&mut self) {
        self.at_line_start = false;
        self.line_prefix.clear();
    }

    /// A block element at the very start of the reply goes to a new line
    /// (otherwise it would be stuck to the `agent ›` prefix).
    fn block_break(&self, out: &mut String) {
        if self.first_line {
            out.push('\n');
        }
    }

    /// Formatting inside a line: bold, italic, code, links...
    fn inline(&mut self, c: char, out: &mut String) {
        if self.code {
            if c == '`' {
                self.code = false;
                out.push_str(&self.style());
            } else {
                out.push(c);
            }
            return;
        }

        if !matches!(self.link, Link::None) {
            self.link_char(c, out);
            return;
        }

        if let Some(marker) = self.pending.chars().next() {
            if c == marker && self.pending.len() == 1 {
                self.pending.push(c); // "*" becomes "**"
                return;
            }
            self.resolve_pending(Some(c), out);
        }

        match c {
            '`' => {
                self.code = true;
                out.push_str(&self.style());
            }
            '[' => self.link = Link::Text(String::new()),
            '*' | '~' => self.pending.push(c),
            _ => out.push(c),
        }
    }

    /// Advances through a `[text](url)` link.
    fn link_char(&mut self, c: char, out: &mut String) {
        match std::mem::take(&mut self.link) {
            Link::None => unreachable!(),

            Link::Text(text) if c == ']' => self.link = Link::AfterText(text),
            Link::Text(text) if text.len() >= MAX_LINK_TEXT => {
                out.push('[');
                out.push_str(&text);
                self.inline(c, out);
            }
            Link::Text(mut text) => {
                text.push(c);
                self.link = Link::Text(text);
            }

            Link::AfterText(text) if c == '(' => self.link = Link::Url(text, String::new()),
            Link::AfterText(text) => {
                // "[1]" or "[ ]": not a link after all
                out.push_str(&format!("[{text}]"));
                self.inline(c, out);
            }

            Link::Url(text, url) if c == ')' => {
                let style = self.style();
                out.push_str(&format!("{UNDERLINE}{BLUE}{text}{style}"));
                if url != text {
                    out.push_str(&format!(" {DIM}({url}){style}"));
                }
            }
            Link::Url(text, url) if c.is_whitespace() => {
                // A URL has no spaces: not a link after all
                out.push_str(&format!("[{text}]({url}"));
                self.inline(c, out);
            }
            Link::Url(text, mut url) => {
                url.push(c);
                self.link = Link::Url(text, url);
            }
        }
    }

    /// Incomplete link at the end of the line: printed as is.
    fn flush_link(&mut self, out: &mut String) {
        match std::mem::take(&mut self.link) {
            Link::None => {}
            Link::Text(text) => out.push_str(&format!("[{text}")),
            Link::AfterText(text) => out.push_str(&format!("[{text}]")),
            Link::Url(text, url) => out.push_str(&format!("[{text}]({url}")),
        }
    }

    /// Decides whether the pending marker opens/closes a style or is plain text.
    fn resolve_pending(&mut self, next: Option<char>, out: &mut String) {
        let marker = std::mem::take(&mut self.pending);
        // A marker followed by a space opens nothing: "2 * 3" stays as is.
        let next_is_space = next.is_none_or(|c| c.is_whitespace());

        let flag = match marker.as_str() {
            "**" => &mut self.bold,
            "*" => &mut self.italic,
            "~~" => &mut self.strike,
            _ => {
                out.push_str(&marker); // lone "~": plain text
                return;
            }
        };

        if *flag || !next_is_space {
            *flag = !*flag;
            out.push_str(&self.style());
        } else {
            out.push_str(&marker);
        }
    }

    fn end_line(&mut self, out: &mut String) {
        self.flush_line(out);
        out.push_str(RESET);
        out.push('\n');
        self.at_line_start = true;
        self.first_line = false;
    }

    /// Ends the current line (without writing the '\n').
    fn flush_line(&mut self, out: &mut String) {
        if self.in_fence_line {
            self.in_fence_line = false;
            let lang = std::mem::take(&mut self.fence_info);
            if self.in_code_block {
                out.push_str(&format!("{DIM}└─{RESET}"));
            } else {
                self.block_break(out);
                out.push_str(&format!("{DIM}┌─ {}{RESET}", lang.trim()));
            }
            self.in_code_block = !self.in_code_block;
        } else if self.at_line_start {
            // Line never "decided": empty, "---", "#", "-"...
            let p = std::mem::take(&mut self.line_prefix);
            if self.in_code_block {
                out.push_str(&format!("{DIM}│{RESET} {CODE}{p}"));
            } else if is_rule(&p) {
                self.block_break(out);
                out.push_str(&format!("{DIM}{}{RESET}", "─".repeat(RULE_WIDTH)));
            } else {
                for c in p.chars() {
                    self.inline(c, out);
                }
            }
        }

        self.flush_link(out);
        if !self.pending.is_empty() {
            self.resolve_pending(None, out);
        }

        // Inline styles never spill onto the next line.
        self.line_style = "";
        self.bold = false;
        self.italic = false;
        self.strike = false;
        self.code = false;
    }

    /// ANSI sequence for the current state (always starts from RESET).
    fn style(&self) -> String {
        let mut s = String::from(RESET);
        s.push_str(self.line_style);
        if self.bold {
            s.push_str(BOLD);
        }
        if self.italic {
            s.push_str(ITALIC);
        }
        if self.strike {
            s.push_str(STRIKE);
        }
        if self.code {
            s.push_str(CODE);
        }
        s
    }
}

fn header_style(level: usize) -> &'static str {
    match level {
        1 => "\x1b[1m\x1b[4m\x1b[35m", // bold + underline + magenta
        2 => "\x1b[1m\x1b[36m",        // bold + cyan
        _ => "\x1b[1m",                // bold
    }
}

fn is_rule(line: &str) -> bool {
    let t: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    t.len() >= 3 && ['-', '*', '_'].iter().any(|&m| t.chars().all(|c| c == m))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(chunks: &[&str]) -> String {
        let mut md = MarkdownRenderer::new();
        let mut out: String = chunks.iter().map(|c| md.push(c)).collect();
        out.push_str(&md.finish());
        out
    }

    /// Strips the ANSI codes to compare the visible text.
    fn visible(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn bold_and_italic() {
        let out = render(&["some **bold** and *italic*"]);
        assert!(out.contains(&format!("{BOLD}bold")));
        assert!(out.contains(&format!("{ITALIC}italic")));
        assert_eq!(visible(&out), "some bold and italic");
    }

    #[test]
    fn marker_split_across_chunks() {
        let out = render(&["some *", "*bo", "ld*", "* !"]);
        assert!(out.contains(&format!("{BOLD}bo")));
        assert_eq!(visible(&out), "some bold !");
    }

    #[test]
    fn same_output_whatever_the_chunking() {
        let text = "# Title\n- **a** and *b* `c`\n1. a [link](https://a.b)\n> quoted\n---\n```rust\nlet x = 1;\n```\nend [1]\n";
        let one_char_chunks: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = one_char_chunks.iter().map(String::as_str).collect();
        assert_eq!(render(&[text]), render(&refs));
    }

    #[test]
    fn lone_star_is_kept() {
        assert_eq!(visible(&render(&["2 * 3 = 6"])), "2 * 3 = 6");
    }

    #[test]
    fn snake_case_is_untouched() {
        assert_eq!(visible(&render(&["my_test_file.rs"])), "my_test_file.rs");
    }

    #[test]
    fn block_elements() {
        let out = visible(&render(&["## Title\n- item\n3. three\n> quoted\n---\n"]));
        let rule = "─".repeat(RULE_WIDTH);
        assert_eq!(out, format!("\nTitle\n• item\n3. three\n│ quoted\n{rule}\n"));
    }

    #[test]
    fn code_block_is_raw() {
        let out = visible(&render(&["```rust\nlet **x** = 1;\n```\n"]));
        assert_eq!(out, "\n┌─ rust\n│ let **x** = 1;\n└─\n");
    }

    #[test]
    fn leading_block_goes_to_new_line_only_at_start() {
        assert_eq!(visible(&render(&["# Title\n# Other\n"])), "\nTitle\nOther\n");
        assert_eq!(visible(&render(&["Intro\n## Title\n"])), "Intro\nTitle\n");
    }

    #[test]
    fn links() {
        let out = render(&["see [the docs](https://doc.rs) here"]);
        assert!(out.contains(&format!("{UNDERLINE}{BLUE}the docs")));
        assert_eq!(visible(&out), "see the docs (https://doc.rs) here");

        // text == url: the URL is not repeated
        assert_eq!(visible(&render(&["[https://a.b](https://a.b)"])), "https://a.b");
    }

    #[test]
    fn brackets_that_are_not_links() {
        assert_eq!(visible(&render(&["note [1] and [a](b c"])), "note [1] and [a](b c");
        assert_eq!(visible(&render(&["- [ ] task"])), "• [ ] task");
        assert_eq!(visible(&render(&["[unclosed"])), "[unclosed");
    }
}
