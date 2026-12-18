//! `glob`: finds files whose path matches a pattern like `src/**/*.rs`.

use std::path::PathBuf;

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{blocking, is_dir, relative, truncated_note, walk};
use super::{Tool, ToolFuture};

const MAX_RESULTS: usize = 200;

pub struct Glob;

#[derive(Deserialize)]
struct Args {
    pattern: String,
    path: Option<String>,
    #[serde(default)]
    all: bool,
}

impl Tool for Glob {
    fn name(&self) -> &'static str {
        "glob"
    }

    fn description(&self) -> &'static str {
        "Find files by path pattern, e.g. \"**/*.rs\" or \"src/**/mod.rs\". '*' matches within a \
         single path component, '**' matches any number of directories. Returns matching file \
         paths relative to 'path' (up to 200). Files ignored by .gitignore and build/cache/dependency \
         directories (target, node_modules, dist, .git...) are skipped unless 'all' is true."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern, matched against paths relative to 'path'." },
                "path": { "type": "string", "description": "Directory to search in. Defaults to the current working directory." },
                "all": { "type": "boolean", "description": "Also search git-ignored files and build/cache/dependency directories. Defaults to false." }
            },
            "required": ["pattern"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            blocking(move || find(args)).await
        })
    }
}

fn find(args: Args) -> anyhow::Result<String> {
    let root = PathBuf::from(args.path.as_deref().unwrap_or("."));
    anyhow::ensure!(root.is_dir(), "{} is not a directory", root.display());
    let pattern = glob::Pattern::new(&args.pattern).context("invalid glob pattern")?;
    // Without this, '*' would also match '/' and "*.rs" would find files in subdirectories.
    let options = glob::MatchOptions { require_literal_separator: true, ..Default::default() };

    let mut matches = Vec::new();
    let mut complete = true;
    for entry in walk(&root, args.all, &[], None)?.filter(|e| !is_dir(e)) {
        let rel = relative(entry.path(), &root);
        if pattern.matches_with(&rel, options) {
            if matches.len() == MAX_RESULTS {
                complete = false;
                break;
            }
            matches.push(rel);
        }
    }

    if matches.is_empty() {
        return Ok(format!("No files match \"{}\".", args.pattern));
    }
    let mut out = matches.join("\n");
    if !complete {
        out.push_str(&truncated_note(MAX_RESULTS));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_outputs_are_skipped_unless_all() {
        // `target/` holds files named like `*.d`; the sources have none.
        let args = |all| Args { pattern: "**/*.d".into(), path: Some(".".into()), all };
        assert!(find(args(false)).unwrap().starts_with("No files match"));
        assert!(find(args(true)).unwrap().contains("target/"));
    }
}
