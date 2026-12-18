//! `edit`: replaces an exact piece of a file, like Claude Code's Edit tool.
//!
//! The model quotes the text to change (`old_string`) instead of giving line
//! numbers: line numbers shift after each edit and models count them badly,
//! while copying text is easy. Requiring a unique match is the safety net: if
//! the file does not contain what the model thinks, the edit fails instead of
//! changing the wrong place.
//!
//! Rules: the file must be inside the workspace, must have been read first and
//! not changed since (see `files::ReadTracker`).

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{ReadTracker, relative, resolve_inside};
use super::{Tool, ToolFuture, truncate_chars};

/// Lines of context shown around the change in the result.
const SNIPPET_CONTEXT: usize = 3;
const SNIPPET_MAX_LINES: usize = 30;

pub struct Edit {
    workspace: PathBuf,
    reads: ReadTracker,
}

impl Edit {
    pub fn new(workspace: PathBuf, reads: ReadTracker) -> Self {
        Self { workspace, reads }
    }
}

#[derive(Deserialize)]
struct Args {
    file_path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    replace_all: bool,
}

impl Tool for Edit {
    fn name(&self) -> &'static str {
        "edit"
    }

    fn description(&self) -> &'static str {
        "Replace an exact piece of text in a file. The file must have been read first. \
         'old_string' must match the file exactly, including indentation and whitespace, and \
         without the line-number prefixes added by read. It must appear exactly once: include \
         enough surrounding lines to make it unique, or set 'replace_all' to change every \
         occurrence (e.g. to rename a variable). Only files inside the working directory can \
         be edited. To create a file, use write."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path of the file to edit, absolute or relative to the current working directory." },
                "old_string": { "type": "string", "description": "The exact text to replace." },
                "new_string": { "type": "string", "description": "The text to put in its place (must differ from old_string)." },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence of old_string. Defaults to false." }
            },
            "required": ["file_path", "old_string", "new_string"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            let path = resolve_inside(&self.workspace, &args.file_path)?;
            if !path.is_file() {
                bail!("{} does not exist (use write to create a file)", args.file_path);
            }
            self.reads.check(&path)?;

            let content = tokio::fs::read_to_string(&path)
                .await
                .with_context(|| format!("cannot read {} as UTF-8 text", args.file_path))?;
            let edited = replace(&content, &args.old_string, &args.new_string, args.replace_all)?;
            tokio::fs::write(&path, &edited.content)
                .await
                .with_context(|| format!("cannot write {}", args.file_path))?;
            // The model knows the new content: it can edit again without reading.
            self.reads.record(&path);

            Ok(summary(&path, &self.workspace, &edited))
        })
    }
}

/// The file after the replacement, and where it happened.
struct Edited {
    content: String,
    count: usize,
    /// Byte position of the first replacement, and the length of what was put there.
    first_at: usize,
    new_len: usize,
}

fn replace(content: &str, old: &str, new: &str, replace_all: bool) -> anyhow::Result<Edited> {
    if old.is_empty() {
        bail!("old_string is empty (use write to create or overwrite a file)");
    }
    if old == new {
        bail!("old_string and new_string are identical: nothing to change");
    }

    // A file with Windows line endings: the model writes '\n', match '\r\n'.
    let (old, new) = if !content.contains(old) && content.contains("\r\n") {
        (old.replace('\n', "\r\n"), new.replace('\n', "\r\n"))
    } else {
        (old.to_string(), new.to_string())
    };

    let count = content.matches(old.as_str()).count();
    match count {
        0 => bail!(
            "old_string was not found in the file. It must match exactly, including \
             indentation and whitespace: read the file again and copy the text"
        ),
        n if n > 1 && !replace_all => bail!(
            "old_string appears {n} times: add surrounding lines to make it unique, \
             or set replace_all to change them all"
        ),
        _ => {}
    }

    let first_at = content.find(old.as_str()).unwrap_or(0);
    let content = if replace_all { content.replace(&old, &new) } else { content.replacen(&old, &new, 1) };
    Ok(Edited { content, count, first_at, new_len: new.len() })
}

/// A short confirmation with the edited lines, numbered like `read`, so the
/// model can check the result without reading the whole file again.
fn summary(path: &Path, workspace: &Path, edited: &Edited) -> String {
    let name = relative(path, workspace);
    if edited.count > 1 {
        return format!("Edited {name}: replaced {} occurrences.", edited.count);
    }

    let first_line = edited.content[..edited.first_at].matches('\n').count();
    let changed = edited.content[edited.first_at..edited.first_at + edited.new_len].matches('\n').count();
    let start = first_line.saturating_sub(SNIPPET_CONTEXT);
    let end = (first_line + changed + SNIPPET_CONTEXT + 1).min(start + SNIPPET_MAX_LINES);

    let snippet: Vec<String> = edited
        .content
        .lines()
        .enumerate()
        .skip(start)
        .take(end - start)
        .map(|(i, line)| format!("{:>6}\t{}", i + 1, truncate_chars(line, 200)))
        .collect();
    format!("Edited {name}:\n{}", snippet.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_a_unique_match() {
        let edited = replace("a\nb\nc\n", "b", "B", false).unwrap();
        assert_eq!(edited.content, "a\nB\nc\n");
        assert_eq!(edited.count, 1);
    }

    #[test]
    fn refuses_ambiguous_missing_or_useless_edits() {
        let err = |r: anyhow::Result<Edited>| r.err().unwrap().to_string();
        assert!(err(replace("x x", "x", "y", false)).contains("appears 2 times"));
        assert!(err(replace("abc", "zz", "y", false)).contains("not found"));
        assert!(err(replace("abc", "a", "a", false)).contains("identical"));
        assert!(err(replace("abc", "", "y", false)).contains("empty"));
        assert_eq!(replace("x x", "x", "y", true).unwrap().content, "y y");
    }

    #[test]
    fn matches_windows_line_endings() {
        let edited = replace("a\r\nb\r\n", "a\nb", "a\nc", false).unwrap();
        assert_eq!(edited.content, "a\r\nc\r\n");
    }

    #[tokio::test]
    async fn must_read_before_editing_and_again_after_an_outside_change() {
        let root = std::env::temp_dir().join(format!("my_harness_edit_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("main.rs");
        std::fs::write(&file, "fn main() {\n    println!(\"hi\");\n}\n").unwrap();

        let reads = ReadTracker::default();
        let tool = Edit::new(root.clone(), reads.clone());
        let args = |old: &str, new: &str| json!({"file_path": "main.rs", "old_string": old, "new_string": new});

        let not_read = tool.run(args("hi", "hello")).await.unwrap_err();
        assert!(not_read.to_string().contains("not been read"));

        reads.record(&file);
        let out = tool.run(args("hi", "hello")).await.unwrap();
        assert!(out.contains("Edited main.rs:") && out.contains("     2\t    println!(\"hello\");"), "{out}");

        // A second edit right after is fine: the tool recorded the new version.
        tool.run(args("hello", "hey")).await.unwrap();

        // Changed by someone else: must be read again.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(&file, "changed").unwrap();
        let stale = tool.run(args("changed", "x")).await.unwrap_err();
        assert!(stale.to_string().contains("changed since it was read"));

        std::fs::remove_dir_all(&root).unwrap();
    }
}
