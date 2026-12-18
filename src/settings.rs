//! `settings.json` at the project root: the providers and the models offered by
//! `/model`. Secrets stay in `.env`: a provider only names the variable that holds
//! its key (`api_key_env`).
//!
//! `workspace` is the agent's working directory: it can only write inside it
//! (see `tools::files::resolve_inside`).
//!
//! `compaction` (optional) tunes context compaction (see `compaction`).
//!
//! The file is read again on every `/model`, so it can be edited while the harness
//! runs.

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::compaction::CompactionSettings;

/// Path fixed at compile time, like `.sessions/`: the directory of `Cargo.toml`.
const SETTINGS_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/settings.json");

#[derive(Deserialize)]
struct File {
    default_provider: String,
    default_model: String,
    workspace: Option<String>,
    #[serde(default)]
    compaction: CompactionSettings,
    /// A JSON object, read as a `Map` so the providers keep the file's order
    /// (serde_json's `preserve_order` feature).
    providers: Map<String, Value>,
}

#[derive(Deserialize)]
struct Provider {
    base_url: String,
    api_key_env: Option<String>,
    #[serde(default)]
    models: Vec<String>,
}

/// A model that can be selected, with everything needed to call it.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelChoice {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
}

pub struct Settings {
    /// Every model of every provider, in file order.
    pub models: Vec<ModelChoice>,
    pub default: ModelChoice,
    /// The agent's working directory, relative to the project root (or absolute).
    /// `None`: the directory the harness was started from.
    pub workspace: Option<String>,
    pub compaction: CompactionSettings,
}

impl Settings {
    pub fn load() -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(SETTINGS_FILE)
            .with_context(|| format!("cannot read {SETTINGS_FILE}"))?;
        Self::parse(&text).context("invalid settings.json")
    }

    fn parse(text: &str) -> anyhow::Result<Self> {
        let file: File = serde_json::from_str(text)?;
        file.compaction.validate()?;
        let mut models = Vec::new();
        let mut default = None;

        for (name, value) in file.providers {
            let provider: Provider =
                serde_json::from_value(value).with_context(|| format!("provider \"{name}\""))?;
            let choice = |model: &str| ModelChoice {
                provider: name.clone(),
                base_url: provider.base_url.trim_end_matches('/').to_string(),
                model: model.to_string(),
                api_key: provider
                    .api_key_env
                    .as_deref()
                    .and_then(|var| std::env::var(var).ok())
                    .filter(|key| !key.is_empty()),
            };
            if name == file.default_provider {
                default = Some(choice(&file.default_model));
            }
            models.extend(provider.models.iter().map(|m| choice(m)));
        }

        let default = default.with_context(|| {
            format!("default_provider \"{}\" is not in providers", file.default_provider)
        })?;
        Ok(Self { models, default, workspace: file.workspace, compaction: file.compaction })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_providers_in_file_order() {
        let settings = Settings::parse(
            r#"{
                "default_provider": "b",
                "default_model": "y",
                "providers": {
                    "b": { "base_url": "http://b/v1/", "models": ["y", "z"] },
                    "a": { "base_url": "http://a/v1", "api_key_env": "MY_HARNESS_TEST_UNSET", "models": ["x"] }
                }
            }"#,
        )
        .unwrap();
        let names: Vec<_> = settings.models.iter().map(|m| format!("{}/{}", m.provider, m.model)).collect();
        assert_eq!(names, ["b/y", "b/z", "a/x"]);
        assert_eq!(settings.default.base_url, "http://b/v1");
        assert_eq!(settings.models[2].api_key, None);
    }

    #[test]
    fn unknown_default_provider_is_an_error() {
        let text = r#"{"default_provider": "c", "default_model": "m", "providers": {}}"#;
        assert!(Settings::parse(text).is_err());
    }
}
