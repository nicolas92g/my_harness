//! Shared helpers for the file tools (read, list, glob, grep).

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use anyhow::Context;
use ignore::{DirEntry, WalkBuilder};

/// Names skipped by default even without a `.gitignore`: version control,
/// dependencies, build outputs, caches and virtual environments.
const DEFAULT_IGNORED: &[&str] = &[
    ".git", ".hg", ".svn",
    "node_modules", "vendor", ".venv", "venv",
    "target", "dist", "build", "out", "bin", "obj", ".next", ".nuxt", ".zig-cache", "zig-out",
    ".cache", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".gradle",
    "coverage", ".DS_Store", "*.pyc", "*.class", "*.o",
];

/// Every entry under `root` (not `root` itself), sorted by name, depth first.
///
/// Unless `all` is set, what is useless to the model is skipped: files ignored
/// by git (`.gitignore`, including the ones of parent directories and nested
/// ones) and `DEFAULT_IGNORED`. `extra_ignore` adds glob patterns matched against
/// names. Skipping a directory also skips everything inside it. Symlinks are not
/// followed and unreadable entries are skipped.
///
/// The walking is done by the `ignore` crate, the one ripgrep uses.
pub fn walk(
    root: &Path,
    all: bool,
    extra_ignore: &[String],
    depth: Option<usize>,
) -> anyhow::Result<impl Iterator<Item = DirEntry>> {
    let defaults: &[&str] = if all { &[] } else { DEFAULT_IGNORED };
    let ignore = defaults
        .iter()
        .copied()
        .chain(extra_ignore.iter().map(String::as_str))
        .map(|p| glob::Pattern::new(p).with_context(|| format!("invalid ignore pattern {p}")))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let walker = WalkBuilder::new(root)
        // .gitignore, .ignore, global git excludes... unless `all`.
        .standard_filters(!all)
        // Hidden files (.env.example, .github/...) are often useful: keep them.
        .hidden(false)
        // Honor .gitignore even outside a git repository.
        .require_git(false)
        .max_depth(depth)
        .sort_by_file_name(|a, b| a.cmp(b))
        .filter_entry(move |entry| {
            let name = entry.file_name().to_string_lossy();
            !ignore.iter().any(|p| p.matches(&name))
        })
        .build();
    // The first entry is `root` itself (depth 0).
    Ok(walker.flatten().filter(|entry| entry.depth() > 0))
}

/// Resolves `path` (relative to `root`, or absolute) to the real location it
/// would write to, and refuses it unless that location is inside `root`.
///
/// Used by every tool that modifies files. Escapes it blocks:
///   - `../x`, `a/../../x`, `/etc/passwd`: checked after removing `..`;
///   - a symlink inside `root` pointing outside: the existing part of the path is
///     resolved with `canonicalize`, which follows symlinks;
///   - a symlink as the last component (even dangling): refused outright, since
///     writing to it would follow it.
/// The caller must write to the returned path, not to the original one.
///
/// Limit: the check and the write are two steps; a process changing the
/// directory tree in between could still race it.
pub fn resolve_inside(root: &Path, path: &str) -> anyhow::Result<PathBuf> {
    let root = root.canonicalize().with_context(|| format!("cannot resolve {}", root.display()))?;
    let outside = || anyhow::anyhow!("{path} is outside the workspace {}: refused", root.display());

    // Lexical clean-up: drop `.`, apply `..` (an absolute `path` replaces `root`).
    let mut lexical = PathBuf::new();
    for component in root.join(path).components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !lexical.pop() {
                    return Err(outside());
                }
            }
            other => lexical.push(other),
        }
    }

    if lexical.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        anyhow::bail!("{path} is a symbolic link: refused");
    }

    // Resolve the deepest existing ancestor (following symlinks), then add the
    // components that do not exist yet (they cannot be symlinks).
    let mut existing = lexical.as_path();
    let mut missing = Vec::new();
    while !existing.exists() {
        missing.push(existing.file_name().ok_or_else(outside)?.to_owned());
        existing = existing.parent().ok_or_else(outside)?;
    }
    let mut resolved = existing.canonicalize()?;
    resolved.extend(missing.iter().rev());

    if resolved.starts_with(&root) && resolved != root {
        Ok(resolved)
    } else {
        Err(outside())
    }
}

/// The files the model has read in this conversation, with their modification
/// time at that moment. Shared by `read`, `write` and `edit` (cloning shares it).
///
/// Rule (as in Claude Code): an existing file can only be modified after being
/// read, and only if nothing changed it since. Otherwise the model would edit
/// from a guess, or from an outdated version.
#[derive(Clone, Default)]
pub struct ReadTracker(Arc<Mutex<HashMap<PathBuf, Option<SystemTime>>>>);

impl ReadTracker {
    /// The model now knows the current content of `path` (read, or just written).
    pub fn record(&self, path: &Path) {
        if let Ok(real) = path.canonicalize() {
            let time = modified(&real);
            self.lock().insert(real, time);
        }
    }

    /// Fails unless `path` was read and has not changed since.
    pub fn check(&self, path: &Path) -> anyhow::Result<()> {
        let real = path.canonicalize()?;
        match self.lock().get(&real) {
            None => anyhow::bail!("{} has not been read yet: read it first", path.display()),
            Some(seen) if *seen != modified(&real) => {
                anyhow::bail!("{} changed since it was read: read it again", path.display())
            }
            Some(_) => Ok(()),
        }
    }

    /// New conversation (/clear, /resume): the model has read nothing yet.
    pub fn clear(&self) {
        self.lock().clear();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<PathBuf, Option<SystemTime>>> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// True if the entry is a directory (symlinks are not followed).
pub fn is_dir(entry: &DirEntry) -> bool {
    entry.file_type().is_some_and(|t| t.is_dir())
}

/// `path` relative to `root`, for shorter output (falls back to the full path).
pub fn relative(path: &Path, root: &Path) -> String {
    path.strip_prefix(root).unwrap_or(path).display().to_string()
}

/// Runs blocking filesystem work off the async runtime, so Ctrl+C stays responsive.
pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> anyhow::Result<T> {
    tokio::task::spawn_blocking(work).await?
}

/// The note appended when a result was cut at `max` entries.
pub fn truncated_note(max: usize) -> String {
    format!("\n[Truncated at {max} entries: raise the limit or narrow the path/pattern.]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_cannot_leave_the_workspace() {
        let base = std::env::temp_dir().join(format!("my_harness_sandbox_{}", std::process::id()));
        let root = base.join("sandbox");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::create_dir_all(base.join("outside")).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(base.join("outside"), root.join("link")).unwrap();
            std::os::unix::fs::symlink(base.join("nowhere"), root.join("dangling")).unwrap();
        }

        let ok = |p: &str| resolve_inside(&root, p).unwrap();
        let root_real = root.canonicalize().unwrap();
        assert_eq!(ok("a/b.txt"), root_real.join("a/b.txt"));
        assert_eq!(ok("./sub/../c.txt"), root_real.join("c.txt"));
        assert_eq!(ok(&root.join("d.txt").display().to_string()), root_real.join("d.txt"));

        for escape in ["../x", "sub/../../x", "/etc/passwd", ".", "", "link/x", "dangling"] {
            assert!(resolve_inside(&root, escape).is_err(), "{escape} should be refused");
        }
        std::fs::remove_dir_all(&base).unwrap();
    }
}
