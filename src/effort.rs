//! Reasoning effort of models that think before answering.
//!
//! The higher the effort, the more the model thinks (reasoning tokens): better
//! answers on hard problems, but slower and more expensive.
//!
//! The available levels depend on the model. OpenRouter publishes them in
//! `/models` (`supported_efforts`) for some models; for the others, we offer the
//! standard `low` / `medium` / `high` levels, with no guarantee.

use crate::llm::ModelInfo;

/// All known levels, from weakest to strongest (used to sort them).
const ORDER: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const STANDARD: [&str; 3] = ["low", "medium", "high"];

#[derive(Debug, PartialEq)]
pub enum Levels {
    /// Levels announced by the provider for this model.
    Announced(Vec<String>),
    /// The model supports reasoning, but the provider does not list the levels.
    Standard(Vec<String>),
    /// The model does not reason: nothing to set.
    Unsupported,
}

#[derive(Debug)]
pub struct EffortOptions {
    pub levels: Levels,
    pub default: Option<String>,
    /// Extra note to display (e.g. model picked at random by `openrouter/free`).
    pub note: Option<String>,
}

impl EffortOptions {
    /// From the model's OpenRouter entry (`None` = model missing from the list).
    pub fn from_openrouter(info: Option<&ModelInfo>, model: &str) -> Self {
        let note = (model == "openrouter/free").then(|| {
            "openrouter/free picks a model at random: the level is sent, \
             but only applied if the picked model supports reasoning"
                .to_string()
        });

        let Some(info) = info else {
            return Self {
                levels: Levels::Standard(standard_levels(true)),
                default: None,
                note: Some(format!("{model} is missing from the OpenRouter model list")),
            };
        };
        let reasoning = &info.reasoning;

        let levels = if !reasoning.supported {
            Levels::Unsupported
        } else if !reasoning.efforts.is_empty() {
            Levels::Announced(sorted(reasoning.efforts.clone()))
        } else {
            Levels::Standard(standard_levels(!reasoning.mandatory))
        };
        Self { levels, default: reasoning.default_effort.clone(), note }
    }

    /// From the model's Ollama capabilities (`["completion", "tools", "thinking"]`).
    pub fn from_ollama(capabilities: &[String]) -> Self {
        let thinks = capabilities.iter().any(|c| c == "thinking");
        Self {
            levels: if thinks { Levels::Standard(standard_levels(false)) } else { Levels::Unsupported },
            default: None,
            note: None,
        }
    }

    /// Unknown provider: nothing can be checked.
    pub fn unknown() -> Self {
        Self {
            levels: Levels::Standard(standard_levels(false)),
            default: None,
            note: Some("unknown provider: cannot check what the model accepts".into()),
        }
    }

    /// Checks that a level can be used with this model.
    pub fn validate(&self, level: &str) -> Result<(), String> {
        match &self.levels {
            Levels::Unsupported => Err("this model does not support a reasoning setting".into()),
            Levels::Announced(levels) if !levels.iter().any(|l| l == level) => Err(format!(
                "level \"{level}\" is not offered by this model (available: {})",
                levels.join(", ")
            )),
            Levels::Standard(_) if !ORDER.contains(&level) => Err(format!(
                "unknown level \"{level}\" (possible levels: {})",
                ORDER.join(", ")
            )),
            _ => Ok(()),
        }
    }
}

/// `none` (disable reasoning) is only offered if the model allows it.
fn standard_levels(can_disable: bool) -> Vec<String> {
    let mut levels: Vec<String> = STANDARD.iter().map(|s| s.to_string()).collect();
    if can_disable {
        levels.insert(0, "none".into());
    }
    levels
}

/// Sorts from weakest to strongest (unknown levels go last).
fn sorted(mut levels: Vec<String>) -> Vec<String> {
    levels.sort_by_key(|l| ORDER.iter().position(|o| o == l).unwrap_or(ORDER.len()));
    levels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ReasoningSupport;

    fn info(supported: bool, mandatory: bool, efforts: &[&str], default: Option<&str>) -> ModelInfo {
        ModelInfo {
            context_length: None,
            pricing: None,
            reasoning: ReasoningSupport {
                supported,
                mandatory,
                efforts: efforts.iter().map(|s| s.to_string()).collect(),
                default_effort: default.map(String::from),
            },
        }
    }

    #[test]
    fn announced_levels_are_sorted() {
        let model = info(true, true, &["high", "max", "low", "medium", "xhigh"], Some("medium"));
        let options = EffortOptions::from_openrouter(Some(&model), "openai/x");
        assert_eq!(
            options.levels,
            Levels::Announced(vec!["low".into(), "medium".into(), "high".into(), "xhigh".into(), "max".into()])
        );
        assert_eq!(options.default.as_deref(), Some("medium"));
        assert!(options.validate("max").is_ok());
        assert!(options.validate("minimal").is_err());
    }

    #[test]
    fn standard_levels_when_not_announced() {
        let optional = EffortOptions::from_openrouter(Some(&info(true, false, &[], None)), "m");
        assert_eq!(optional.levels, Levels::Standard(vec!["none".into(), "low".into(), "medium".into(), "high".into()]));

        let mandatory = EffortOptions::from_openrouter(Some(&info(true, true, &[], None)), "m");
        assert_eq!(mandatory.levels, Levels::Standard(vec!["low".into(), "medium".into(), "high".into()]));
        assert!(mandatory.validate("xhigh").is_ok()); // not guaranteed, but not refused
        assert!(mandatory.validate("turbo").is_err());
    }

    #[test]
    fn unsupported_models_refuse_any_level() {
        let options = EffortOptions::from_openrouter(Some(&info(false, false, &[], None)), "m");
        assert_eq!(options.levels, Levels::Unsupported);
        assert!(options.validate("low").is_err());

        let ollama = EffortOptions::from_ollama(&["completion".into(), "tools".into()]);
        assert_eq!(ollama.levels, Levels::Unsupported);
        let thinking = EffortOptions::from_ollama(&["completion".into(), "thinking".into()]);
        assert!(thinking.validate("high").is_ok());
    }

    #[test]
    fn openrouter_free_gets_a_note() {
        let options = EffortOptions::from_openrouter(Some(&info(true, false, &[], None)), "openrouter/free");
        assert!(options.note.is_some());
    }
}
