//! `grep`: searches file contents with a regular expression.

use std::path::{Path, PathBuf};

use anyhow::Context;
use regex::Regex;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{blocking, is_dir, relative, truncated_note, walk};
use super::{Tool, ToolFuture, truncate_chars};

const MAX_MATCHES: usize = 100;
const MAX_LINE_CHARS: usize = 300;

pub struct Grep;

#[derive(Deserialize)]
struct Args {
    pattern: String,
    path: Option<String>,
    include: Option<String>,
    #[serde(default)]
    all: bool,
}

impl Tool for Grep {
    fn name(&self) -> &'static str {
        "grep"
    }

    fn description(&self) -> &'static str {
        "Search file contents with a regular expression (Rust regex syntax). Returns matching \
         lines as 'path:line: text' (up to 100). 'path' can be a file or a directory, searched \
         recursively. Use 'include' to only search some files, e.g. \"*.rs\". Binary files are skipped, \
         and so are files ignored by .gitignore and build/cache/dependency directories (target, \
         node_modules, dist, .git...) unless 'all' is true."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression to search for." },
                "path": { "type": "string", "description": "File or directory to search. Defaults to the current working directory." },
                "include": { "type": "string", "description": "Glob pattern matched against file names, e.g. \"*.rs\" or \"*.{ts,tsx}\"." },
                "all": { "type": "boolean", "description": "Also search git-ignored files and build/cache/dependency directories. Defaults to false." }
            },
            "required": ["pattern"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            blocking(move || search(args)).await
        })
    }
}

fn search(args: Args) -> anyhow::Result<String> {
    let root = PathBuf::from(args.path.as_deref().unwrap_or("."));
    let regex = Regex::new(&args.pattern).context("invalid regex")?;
    let include = args
        .include
        .as_deref()
        .map(include_patterns)
        .transpose()?
        .unwrap_or_default();

    let mut matches = Vec::new();
    let mut search_file = |path: &Path| -> bool {
        // Not UTF-8 (binary, or another encoding): skipped.
        let Ok(text) = std::fs::read_to_string(path) else { return true };
        for (i, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                if matches.len() == MAX_MATCHES {
                    return false;
                }
                let shown = relative(path, &root);
                let shown = if shown.is_empty() { path.display().to_string() } else { shown };
                matches.push(format!("{shown}:{}: {}", i + 1, truncate_chars(line.trim(), MAX_LINE_CHARS)));
            }
        }
        true
    };

    let complete = if root.is_file() {
        search_file(&root)
    } else {
        anyhow::ensure!(root.is_dir(), "{} does not exist", root.display());
        let mut complete = true;
        for entry in walk(&root, args.all, &[], None)?.filter(|e| !is_dir(e)) {
            let name = entry.file_name().to_string_lossy();
            let included = include.is_empty() || include.iter().any(|p| p.matches(&name));
            if included && !search_file(entry.path()) {
                complete = false;
                break;
            }
        }
        complete
    };

    if matches.is_empty() {
        return Ok(format!("No matches for \"{}\".", args.pattern));
    }
    let mut out = matches.join("\n");
    if !complete {
        out.push_str(&truncated_note(MAX_MATCHES));
    }
    Ok(out)
}

/// The `glob` crate has no `{a,b}`: "*.{ts,tsx}" is expanded into "*.ts" and "*.tsx".
fn include_patterns(include: &str) -> anyhow::Result<Vec<glob::Pattern>> {
    let expanded = match (include.find('{'), include.find('}')) {
        (Some(open), Some(close)) if open < close => include[open + 1..close]
            .split(',')
            .map(|alt| format!("{}{alt}{}", &include[..open], &include[close + 1..]))
            .collect(),
        _ => vec![include.to_string()],
    };
    expanded
        .iter()
        .map(|p| glob::Pattern::new(p).with_context(|| format!("invalid include pattern {p}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_braces_in_include() {
        let patterns = include_patterns("*.{ts,tsx}").unwrap();
        assert!(patterns.iter().any(|p| p.matches("a.tsx")));
        assert!(!patterns.iter().any(|p| p.matches("a.rs")));
    }

    #[test]
    fn finds_matches_in_this_crate() {
        let out = search(Args { pattern: "fn include_patterns".into(), path: Some("src/tools".into()), include: Some("*.rs".into()), all: false }).unwrap();
        assert!(out.contains("grep.rs:"), "{out}");
    }
}
