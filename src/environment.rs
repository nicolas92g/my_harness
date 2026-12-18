//! The "Environment" section appended to the system prompt: the model cannot
//! see the machine, so it is told where it runs. Computed once at startup.
//!
//!   ## Environment
//!   - Working directory: /home/me/project (relative paths are resolved from here)
//!   - Platform: linux
//!   - Date: 2026-12-18 (UTC)
//!   - Git: repository, branch master
//!
//!   ## Shell sandbox (bash tool)
//!   - No network. Only the working directory is writable; /tmp is private ...
//!   - Installed: python3, git, gcc, make, ...
//!   - Not installed: node, npm, cargo, ...
//!
//! Telling the model what exists saves steps: otherwise it tries `node`, gets
//! "command not found", then works around it.

use std::path::Path;
use std::process::Command;

use crate::clock;
use crate::tools::bash::SANDBOX_PATH;

/// Commands worth announcing, grouped by use. The model is told which exist.
const KNOWN_COMMANDS: &[&str] = &[
    // languages and runtimes
    "python3", "pip3", "node", "npm", "npx", "deno", "bun", "ruby", "perl", "php", "java", "go",
    // build
    "cargo", "rustc", "gcc", "g++", "clang", "make", "cmake",
    // tools
    "git", "sqlite3", "jq", "rg", "fd", "tree", "zip", "unzip", "tar", "file",
];

pub fn describe() -> String {
    let cwd = std::env::current_dir()
        .map(|dir| dir.display().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let git = match git_branch() {
        Some(branch) => format!("repository, branch {branch}"),
        None => "not a git repository".to_string(),
    };
    format!(
        "## Environment\n\
         - Working directory: {cwd} (relative paths are resolved from here)\n\
         - Platform: {}\n\
         - Date: {} (UTC)\n\
         - Git: {git}\n\n{}",
        std::env::consts::OS,
        clock::utc_date(clock::now()),
        sandbox(),
    )
}

/// What the bash tool can and cannot do (see `tools::bash`).
fn sandbox() -> String {
    let (installed, missing): (Vec<&str>, Vec<&str>) =
        KNOWN_COMMANDS.iter().partition(|name| is_installed(name));
    format!(
        "## Shell sandbox (bash tool)\n\
         - No network access (no downloads, no package installs). Only the working directory \
         is writable; /tmp is private and emptied after each command.\n\
         - Installed: {}\n\
         - Not installed: {}",
        list_or_none(&installed),
        list_or_none(&missing),
    )
}

/// True if an executable named `name` is in the sandbox's PATH. The sandbox sees
/// the real filesystem (read-only), so checking it from here is accurate.
fn is_installed(name: &str) -> bool {
    use std::os::unix::fs::PermissionsExt;
    SANDBOX_PATH.split(':').any(|dir| {
        std::fs::metadata(Path::new(dir).join(name)).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    })
}

fn list_or_none(names: &[&str]) -> String {
    if names.is_empty() { "none".to_string() } else { names.join(", ") }
}

/// The current branch, or `None` outside a git repository (or without git).
fn git_branch() -> Option<String> {
    let output = Command::new("git").args(["rev-parse", "--abbrev-ref", "HEAD"]).output().ok()?;
    let branch = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (output.status.success() && !branch.is_empty()).then_some(branch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_section_lists_commands() {
        let text = sandbox();
        println!("{text}");
        assert!(text.contains("- Installed: ") && text.contains("- Not installed: "));
        assert!(is_installed("bash") && !is_installed("surely-not-a-command"));
    }
}
