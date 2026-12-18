//! `list`: recursive listing of a directory, like `find <path>`.
//! Git-ignored files and build/cache directories are skipped (see `files::walk`).

use std::path::PathBuf;

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{blocking, is_dir, relative, truncated_note, walk};
use super::{Tool, ToolFuture};

const DEFAULT_MAX: usize = 200;

pub struct List;

#[derive(Deserialize)]
struct Args {
    path: String,
    #[serde(default)]
    ignore: Vec<String>,
    depth: Option<usize>,
    max: Option<usize>,
    #[serde(default)]
    all: bool,
}

impl Tool for List {
    fn name(&self) -> &'static str {
        "list"
    }

    fn description(&self) -> &'static str {
        "Recursively list the files and directories under a path. Directories end with '/'. \
         The path can be absolute or relative to the current working directory. By default, \
         files ignored by .gitignore and build/cache/dependency directories (target, \
         node_modules, dist, .git, __pycache__...) are skipped; set 'all' to true to include \
         them. To explore, start with a small 'depth' (1 = direct children only) and then list \
         the interesting subdirectories. Use 'ignore' to skip more names and 'max' to cap the \
         number of entries returned (200 by default)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory to list, absolute or relative to the current working directory." },
                "ignore": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Extra glob patterns matched against file and directory names to skip (e.g. \"docs\", \"*.log\")."
                },
                "depth": { "type": "integer", "description": "How many levels to descend: 1 = direct children only, 2 = also their children, etc. Unlimited by default." },
                "max": { "type": "integer", "description": "Maximum number of files and directories to return. Defaults to 200." },
                "all": { "type": "boolean", "description": "Also list git-ignored files and build/cache/dependency directories. Defaults to false." }
            },
            "required": ["path"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            blocking(move || list(args)).await
        })
    }
}

fn list(args: Args) -> anyhow::Result<String> {
    let root = PathBuf::from(&args.path);
    anyhow::ensure!(root.is_dir(), "{} is not a directory", args.path);
    let max = args.max.unwrap_or(DEFAULT_MAX);
    let depth = args.depth.map(|d| d.max(1));

    let mut lines = Vec::new();
    let mut complete = true;
    for entry in walk(&root, args.all, &args.ignore, depth)? {
        if lines.len() == max {
            complete = false;
            break;
        }
        let slash = if is_dir(&entry) { "/" } else { "" };
        lines.push(format!("{}{slash}", relative(entry.path(), &root)));
    }

    if lines.is_empty() {
        return Ok("[Empty directory.]".to_string());
    }
    let mut out = lines.join("\n");
    if !complete {
        out.push_str(&truncated_note(max));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(depth: Option<usize>) -> String {
        list(Args { path: "src".into(), ignore: vec![], depth, max: None, all: false }).unwrap()
    }

    #[test]
    fn depth_limits_the_levels() {
        let shallow = run(Some(1));
        assert!(shallow.lines().any(|l| l == "tools/"));
        assert!(!shallow.contains("tools/list.rs"));
        assert!(run(Some(2)).contains("tools/list.rs"));
    }

    #[test]
    fn ignored_files_are_skipped_unless_all() {
        let args = |all| Args { path: ".".into(), ignore: vec![], depth: Some(1), max: None, all };
        let default = list(args(false)).unwrap();
        assert!(default.lines().any(|l| l == "src/"));
        assert!(!default.lines().any(|l| l == "target/" || l == ".git/"), "{default}");

        let everything = list(args(true)).unwrap();
        assert!(everything.lines().any(|l| l == "target/"), "{everything}");
    }
}
