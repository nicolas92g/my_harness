//! `read`: reads a text file, with line numbers (like `cat -n`).

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{ReadTracker, blocking};
use super::{Tool, ToolFuture, truncate_chars};

const DEFAULT_LIMIT: usize = 2000;
/// Very long lines (minified files...) would eat the context for nothing.
const MAX_LINE_CHARS: usize = 2000;

pub struct Read {
    reads: ReadTracker,
}

impl Read {
    pub fn new(reads: ReadTracker) -> Self {
        Self { reads }
    }
}

#[derive(Deserialize)]
struct Args {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

impl Tool for Read {
    fn name(&self) -> &'static str {
        "read"
    }

    fn description(&self) -> &'static str {
        "Read a text file. Each line is prefixed with its line number. By default returns \
         the first 2000 lines; use 'offset' and 'limit' to read other parts of long files."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path of the file, absolute or relative to the current working directory." },
                "offset": { "type": "integer", "description": "Line number to start from (1-based). Defaults to 1." },
                "limit": { "type": "integer", "description": "Maximum number of lines to return. Defaults to 2000." }
            },
            "required": ["path"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            let bytes = tokio::fs::read(&args.path).await.with_context(|| format!("cannot read {}", args.path))?;
            self.reads.record(std::path::Path::new(&args.path));
            blocking(move || Ok(format_lines(&bytes, args.offset.unwrap_or(1), args.limit.unwrap_or(DEFAULT_LIMIT))))
                .await
        })
    }
}

fn format_lines(bytes: &[u8], offset: usize, limit: usize) -> String {
    if bytes.contains(&0) {
        return "[Binary file: not displayed.]".to_string();
    }
    let text = String::from_utf8_lossy(bytes);
    let total = text.lines().count();
    let start = offset.max(1);
    if total == 0 {
        return "[Empty file.]".to_string();
    }
    if start > total {
        return format!("[Offset {start} is past the end: the file has {total} lines.]");
    }

    let mut out: Vec<String> = text
        .lines()
        .enumerate()
        .skip(start - 1)
        .take(limit)
        .map(|(i, line)| format!("{:>6}\t{}", i + 1, truncate_chars(line, MAX_LINE_CHARS)))
        .collect();
    let end = start - 1 + out.len();
    if end < total {
        out.push(format!("[Lines {start}–{end} of {total}. To read on: offset={}]", end + 1));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_lines_and_paginates() {
        let out = format_lines(b"a\nb\nc\n", 2, 1);
        assert_eq!(out, "     2\tb\n[Lines 2–2 of 3. To read on: offset=3]");
        assert!(format_lines(b"a\0b", 1, 10).starts_with("[Binary"));
    }
}
