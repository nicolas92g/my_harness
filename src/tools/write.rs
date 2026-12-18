//! `write`: creates a file, or replaces its whole content.
//!
//! Missing parent directories are created. The result is short on purpose: the
//! model already knows the content it sent, repeating it would only cost tokens.
//!
//! Only inside the workspace: any other path is refused (see `files::resolve_inside`).

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Value, json};

use super::files::{ReadTracker, relative, resolve_inside};
use super::{Tool, ToolFuture};

pub struct Write {
    workspace: PathBuf,
    reads: ReadTracker,
}

impl Write {
    pub fn new(workspace: PathBuf, reads: ReadTracker) -> Self {
        Self { workspace, reads }
    }
}

#[derive(Deserialize)]
struct Args {
    file_path: String,
    content: String,
}

impl Tool for Write {
    fn name(&self) -> &'static str {
        "write"
    }

    fn description(&self) -> &'static str {
        "Write a text file: creates it, or overwrites it entirely if it already exists. \
         Missing parent directories are created. Only files inside the working directory can \
         be written. 'content' must be the complete new content of the file. An existing file \
         must be read first. To change part of a file, prefer edit."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": "Path of the file to create or overwrite, absolute or relative to the current working directory." },
                "content": { "type": "string", "description": "The complete text content of the file." }
            },
            "required": ["file_path", "content"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            let path = resolve_inside(&self.workspace, &args.file_path)?;
            if path.exists() {
                self.reads.check(&path)?;
            }
            let action = write(&path, &args.content).await?;
            self.reads.record(&path);
            let lines = args.content.lines().count();
            Ok(format!(
                "{action} {} ({lines} lines, {} bytes).",
                relative(&path, &self.workspace),
                args.content.len()
            ))
        })
    }
}

/// Writes the file and says whether it was "Created" or "Overwrote".
async fn write(path: &Path, content: &str) -> anyhow::Result<&'static str> {
    if path.is_dir() {
        anyhow::bail!("{} is a directory", path.display());
    }
    let existed = path.exists();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("cannot create directory {}", parent.display()))?;
    }
    tokio::fs::write(path, content)
        .await
        .with_context(|| format!("cannot write {}", path.display()))?;

    Ok(if existed { "Overwrote" } else { "Created" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn creates_parents_then_overwrites() {
        let dir = std::env::temp_dir().join(format!("my_harness_write_{}", std::process::id()));
        let file = dir.join("a/b/notes.txt");

        assert_eq!(write(&file, "one\ntwo\n").await.unwrap(), "Created");
        assert_eq!(write(&file, "three").await.unwrap(), "Overwrote");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "three");
        assert!(write(&dir, "x").await.is_err()); // a directory

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn the_tool_refuses_paths_outside_the_workspace() {
        let root = std::env::temp_dir().join(format!("my_harness_write_ws_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let tool = Write::new(root.clone(), ReadTracker::default());

        let ok = tool.run(json!({"file_path": "notes.md", "content": "hi"})).await.unwrap();
        assert_eq!(ok, "Created notes.md (1 lines, 2 bytes).");
        let escape = tool.run(json!({"file_path": "../escaped.md", "content": "x"})).await;
        assert!(escape.unwrap_err().to_string().contains("outside the workspace"));
        assert!(!root.parent().unwrap().join("escaped.md").exists());

        std::fs::remove_dir_all(&root).unwrap();
    }
}
