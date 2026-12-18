//! Startup configuration: the model comes from `settings.json` (see `settings`),
//! the system prompt from `prompts/system.md` (plus the environment, see
//! `environment`), the secrets from `.env`.

use std::env;
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::compaction::CompactionSettings;
use crate::environment;
use crate::settings::{ModelChoice, Settings};

/// The provider behind the API: each one exposes extra info (credits, VRAM...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    OpenRouter,
    Ollama,
    Other,
}

impl Backend {
    /// Guesses the provider from the URL.
    pub fn detect(base_url: &str) -> Self {
        if base_url.contains("openrouter.ai") {
            Backend::OpenRouter
        } else if base_url.contains(":11434") || base_url.contains("ollama") {
            Backend::Ollama
        } else {
            Backend::Other
        }
    }
}

pub struct Config {
    /// The model used at startup.
    pub model: ModelChoice,
    /// The agent's working directory (absolute, canonical): it is also the current
    /// directory of the process, and the only place the agent can write to.
    pub workspace: PathBuf,
    pub system_prompt: String,
    /// Optional: Jina Reader also works without a key, with a lower rate limit.
    pub jina_api_key: Option<String>,
    pub compaction: CompactionSettings,
}

impl Config {
    pub fn load() -> anyhow::Result<Self> {
        let settings = Settings::load()?;
        // Before the system prompt: it tells the model its working directory.
        let workspace = enter_workspace(settings.workspace.as_deref())?;
        Ok(Self {
            model: settings.default,
            workspace,
            system_prompt: load_system_prompt()?,
            jina_api_key: optional_env("JINA_API_KEY"),
            compaction: settings.compaction,
        })
    }
}

/// Creates the workspace if needed and makes it the current directory, so the
/// tools resolve relative paths from there. A relative `workspace` is relative to
/// the project root, not to where the harness was started.
fn enter_workspace(workspace: Option<&str>) -> anyhow::Result<PathBuf> {
    if let Some(dir) = workspace {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
        std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        std::env::set_current_dir(&dir).with_context(|| format!("cannot enter {}", dir.display()))?;
    }
    Ok(std::env::current_dir()?.canonicalize()?)
}

/// Path fixed at compile time, like `settings.json`: the directory of `Cargo.toml`.
const SYSTEM_PROMPT_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/prompts/system.md");

/// Read once at startup: an edit applies on the next run (`/clear` keeps the
/// current system message).
fn load_system_prompt() -> anyhow::Result<String> {
    let prompt = std::fs::read_to_string(SYSTEM_PROMPT_FILE)
        .with_context(|| format!("cannot read {SYSTEM_PROMPT_FILE}"))?;
    Ok(format!("{}\n\n{}", prompt.trim(), environment::describe()))
}

fn optional_env(key: &str) -> Option<String> {
    env::var(key).ok().filter(|value| !value.is_empty())
}
