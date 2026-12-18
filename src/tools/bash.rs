//! `bash`: runs a shell command, isolated with bubblewrap (`bwrap`).
//!
//! A shell cannot be confined by checking paths (`echo x > ../f`, scripts...),
//! so the isolation is enforced by the kernel, like Claude Code does on Linux:
//!
//!   bwrap --ro-bind / /                 the whole system, read-only
//!         --tmpfs /run                  hides sockets (docker, D-Bus, systemd...)
//!         --dev /dev --proc /proc --tmpfs /tmp
//!         --bind <workspace> <workspace>  the only writable place
//!         --unshare-all                 own network (none), PIDs, IPC...
//!         --new-session --die-with-parent
//!         --chdir <workspace>  bash -c <command>
//!
//! Why each piece:
//!   - a read-only mount still lets a program connect to a Unix socket, and the
//!     Docker or systemd sockets would allow running anything outside: `/run`
//!     (and `/var/run`, a link to it) is replaced by an empty directory;
//!   - abstract Unix sockets (X11...) and the network belong to the network
//!     namespace: `--unshare-all` gives the command an empty one, so there is no
//!     network at all;
//!   - the environment is cleared: the harness loaded `.env`, so its API keys
//!     are in its own environment and must not leak to the command.
//!
//! Each call starts a fresh shell in the workspace: `cd` does not carry over.
//! If bwrap is missing, the tool fails: it never runs a command unsandboxed.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, ToolFuture};

/// The only variable besides HOME/LANG/TERM given to sandboxed commands.
pub const SANDBOX_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const MAX_TIMEOUT_MS: u64 = 600_000;
/// Longer output is cut in the middle: the start and the end (errors, summaries)
/// are usually what matters.
const MAX_OUTPUT_CHARS: usize = 30_000;

pub struct Bash {
    workspace: PathBuf,
}

impl Bash {
    pub fn new(workspace: PathBuf) -> Self {
        Self { workspace }
    }
}

#[derive(Deserialize)]
struct Args {
    command: String,
    timeout: Option<u64>,
}

impl Tool for Bash {
    fn name(&self) -> &'static str {
        "bash"
    }

    fn description(&self) -> &'static str {
        "Run a shell command with bash, in a sandbox: the working directory is the only \
         writable place (the rest of the filesystem is read-only, /tmp is private and \
         temporary), there is no network access, and no environment variables are inherited. \
         Each call starts a fresh shell in the working directory, so 'cd' does not carry over: \
         chain commands with && instead. Returns stdout, stderr and the exit code. \
         Prefer read, list, glob and grep to read or search files."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "The command to run." },
                "description": { "type": "string", "description": "What the command does, in 5-10 words." },
                "timeout": { "type": "integer", "description": "Timeout in milliseconds. Defaults to 120000, at most 600000." }
            },
            "required": ["command"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            let timeout = args.timeout.unwrap_or(DEFAULT_TIMEOUT_MS).clamp(1_000, MAX_TIMEOUT_MS);
            run_sandboxed(&self.workspace, &args.command, Duration::from_millis(timeout)).await
        })
    }
}

async fn run_sandboxed(workspace: &PathBuf, command: &str, timeout: Duration) -> anyhow::Result<String> {
    let ws = workspace.as_os_str();
    let child = tokio::process::Command::new("bwrap")
        .args(["--ro-bind", "/", "/", "--tmpfs", "/run"])
        .args(["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"])
        // Last: mounts are applied in order, and a later `--tmpfs /tmp` would hide
        // a workspace that lives under /tmp.
        .arg("--bind").arg(ws).arg(ws)
        .args(["--unshare-all", "--new-session", "--die-with-parent"])
        .arg("--chdir").arg(ws)
        .args(["/bin/bash", "-c", command])
        .env_clear()
        .env("PATH", SANDBOX_PATH)
        .env("HOME", ws)
        .env("LANG", "C.UTF-8")
        .env("TERM", "dumb")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Ctrl+C drops this future: the sandbox is killed with it.
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::NotFound => {
                anyhow::anyhow!("bwrap (bubblewrap) is not installed: the bash tool needs it")
            }
            _ => anyhow::Error::new(err).context("cannot start bwrap"),
        })?;

    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(output) => output?,
        Err(_) => bail!("timed out after {}s (the command was killed)", timeout.as_secs()),
    };
    Ok(format_output(
        &String::from_utf8_lossy(&output.stdout),
        &String::from_utf8_lossy(&output.stderr),
        output.status.code(),
    ))
}

/// `stdout`, then `[stderr]` and `[exit code N]` only when there is something to say.
fn format_output(stdout: &str, stderr: &str, code: Option<i32>) -> String {
    let mut out = stdout.trim_end().to_string();
    if !stderr.trim().is_empty() {
        out.push_str(&format!("\n[stderr]\n{}", stderr.trim_end()));
    }
    match code {
        Some(0) => {}
        Some(code) => out.push_str(&format!("\n[exit code {code}]")),
        None => out.push_str("\n[killed by a signal]"),
    }
    let out = out.trim_start_matches('\n');
    if out.is_empty() { "[no output]".to_string() } else { cut_middle(out, MAX_OUTPUT_CHARS) }
}

/// Keeps the first third and the last two thirds of `max` characters.
fn cut_middle(text: &str, max: usize) -> String {
    let total = text.chars().count();
    if total <= max {
        return text.to_string();
    }
    let head: String = text.chars().take(max / 3).collect();
    let tail: String = text.chars().skip(total - (max - max / 3)).collect();
    format!("{head}\n[… {} characters cut …]\n{tail}", total - max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_format() {
        assert_eq!(format_output("hi\n", "", Some(0)), "hi");
        assert_eq!(format_output("", "", Some(0)), "[no output]");
        assert_eq!(format_output("", "boom\n", Some(2)), "[stderr]\nboom\n[exit code 2]");
        assert_eq!(cut_middle("abcdefghij", 6), "ab\n[… 4 characters cut …]\nghij");
    }

    /// Needs bwrap and unprivileged user namespaces: skipped where unavailable.
    #[tokio::test]
    async fn the_sandbox_only_writes_to_the_workspace() {
        if std::process::Command::new("bwrap").arg("--version").output().is_err() {
            return;
        }
        // Not under /tmp: inside the sandbox /tmp is a private, writable tmpfs, so
        // writing next to the workspace would "succeed" there (without reaching the
        // real disk) and prove nothing.
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("target/bash_test_{}", std::process::id()));
        let ws = base.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let ws = ws.canonicalize().unwrap();
        let run = |cmd: &'static str| run_sandboxed(&ws, cmd, Duration::from_secs(10));

        assert_eq!(run("echo hi > a.txt && cat a.txt").await.unwrap(), "hi");
        let escape = run("echo x > ../escape.txt").await.unwrap();
        assert!(escape.contains("Read-only file system"), "{escape}");
        assert!(!base.join("escape.txt").exists());

        // No secret from the harness environment, and no network.
        assert_eq!(run("echo \"[$OPENROUTER_API_KEY]\"").await.unwrap(), "[]");
        let timeout = run_sandboxed(&ws, "sleep 5", Duration::from_millis(200)).await;
        assert!(timeout.unwrap_err().to_string().contains("timed out"));

        std::fs::remove_dir_all(&base).unwrap();
    }
}
