//! Le degré de réflexion ("effort") des modèles qui réfléchissent avant de répondre.
//!
//! Plus l'effort est élevé, plus le modèle réfléchit (tokens de réflexion) :
//! meilleures réponses sur les problèmes difficiles, mais plus lent et plus cher.
//!
//! Les niveaux possibles dépendent du modèle. OpenRouter les publie dans `/models`
//! (`supported_efforts`) pour certains modèles ; pour les autres, on propose les
//! niveaux standards `low` / `medium` / `high`, sans garantie.

use crate::llm::ModelInfo;

/// Tous les niveaux connus, du plus faible au plus fort (sert à les trier).
const ORDER: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const STANDARD: [&str; 3] = ["low", "medium", "high"];

#[derive(Debug, PartialEq)]
pub enum Levels {
    /// Niveaux annoncés par le fournisseur pour ce modèle.
    Announced(Vec<String>),
    /// Le modèle gère la réflexion, mais le fournisseur ne précise pas les niveaux.
    Standard(Vec<String>),
    /// Le modèle ne réfléchit pas : aucun réglage possible.
    Unsupported,
}

#[derive(Debug)]
pub struct EffortOptions {
    pub levels: Levels,
    pub default: Option<String>,
    /// Précision à afficher (ex: modèle tiré au hasard par `openrouter/free`).
    pub note: Option<String>,
}

impl EffortOptions {
    /// D'après la fiche OpenRouter du modèle (`None` = modèle absent de la liste).
    pub fn from_openrouter(info: Option<&ModelInfo>, model: &str) -> Self {
        let note = (model == "openrouter/free").then(|| {
            "openrouter/free tire un modèle au hasard : le niveau est transmis, \
             mais seulement appliqué si le modèle tiré gère la réflexion"
                .to_string()
        });

        let Some(info) = info else {
            return Self {
                levels: Levels::Standard(standard_levels(true)),
                default: None,
                note: Some(format!("{model} est absent de la liste des modèles OpenRouter")),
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

    /// D'après les capacités Ollama du modèle (`["completion", "tools", "thinking"]`).
    pub fn from_ollama(capabilities: &[String]) -> Self {
        let thinks = capabilities.iter().any(|c| c == "thinking");
        Self {
            levels: if thinks { Levels::Standard(standard_levels(false)) } else { Levels::Unsupported },
            default: None,
            note: None,
        }
    }

    /// Fournisseur inconnu : on ne peut rien vérifier.
    pub fn unknown() -> Self {
        Self {
            levels: Levels::Standard(standard_levels(false)),
            default: None,
            note: Some("fournisseur inconnu : impossible de vérifier ce que le modèle accepte".into()),
        }
    }

    /// Vérifie qu'un niveau est utilisable avec ce modèle.
    pub fn validate(&self, level: &str) -> Result<(), String> {
        match &self.levels {
            Levels::Unsupported => Err("ce modèle ne gère pas de réglage de réflexion".into()),
            Levels::Announced(levels) if !levels.iter().any(|l| l == level) => Err(format!(
                "niveau « {level} » non proposé par ce modèle (disponibles : {})",
                levels.join(", ")
            )),
            Levels::Standard(_) if !ORDER.contains(&level) => Err(format!(
                "niveau « {level} » inconnu (niveaux possibles : {})",
                ORDER.join(", ")
            )),
            _ => Ok(()),
        }
    }
}

/// `none` (désactiver la réflexion) n'est proposé que si le modèle le permet.
fn standard_levels(can_disable: bool) -> Vec<String> {
    let mut levels: Vec<String> = STANDARD.iter().map(|s| s.to_string()).collect();
    if can_disable {
        levels.insert(0, "none".into());
    }
    levels
}

/// Trie du plus faible au plus fort (les niveaux inconnus vont à la fin).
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
        assert!(mandatory.validate("xhigh").is_ok()); // non garanti, mais pas refusé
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
