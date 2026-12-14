use std::env;

/// Le fournisseur derrière l'API : chacun expose des infos en plus (crédits, VRAM...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    OpenRouter,
    Ollama,
    Other,
}

pub struct Config {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub system_prompt: String,
    /// Optionnelle : sans clé, Jina Reader marche aussi, avec une limite de débit plus basse.
    pub jina_api_key: Option<String>,
}

impl Config {
    

    pub fn from_env() -> Self {
        Self {
            base_url: get_env("LLM_BASE_URL"),
            model: get_env("LLM_MODEL"),
            api_key: env::var("OPENROUTER_API_KEY").ok().filter(|k| !k.is_empty()),
            system_prompt: get_env("LLM_SYSTEM_PROMPT"),
            jina_api_key: env::var("JINA_API_KEY").ok().filter(|k| !k.is_empty()),
        }
    }

    /// Devine le fournisseur à partir de l'url.
    pub fn backend(&self) -> Backend {
        if self.base_url.contains("openrouter.ai") {
            Backend::OpenRouter
        } else if self.base_url.contains(":11434") || self.base_url.contains("ollama") {
            Backend::Ollama
        } else {
            Backend::Other
        }
    }
}

fn get_env(key: &str) -> String{
    env::var(key).unwrap_or_else(|_| panic!("{key} manque dans le .env"))
}
