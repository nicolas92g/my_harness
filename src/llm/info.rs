//! Infos complémentaires, hors du flux de réponse : limites des modèles,
//! crédits du compte, modèle chargé en mémoire...
//!
//! Ces routes ne sont pas standard : chaque fournisseur a les siennes.

use std::collections::HashMap;

use serde::Deserialize;

use super::client::LlmClient;

/// Ce qu'OpenRouter dit d'un modèle.
#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub context_length: Option<u64>,
    pub reasoning: ReasoningSupport,
}

/// Le modèle accepte-t-il un réglage de réflexion, et lesquels ?
#[derive(Debug, Clone, Default)]
pub struct ReasoningSupport {
    pub supported: bool,
    /// Vrai si la réflexion ne peut pas être désactivée.
    pub mandatory: bool,
    /// Niveaux annoncés par le fournisseur (vide = non précisé).
    pub efforts: Vec<String>,
    pub default_effort: Option<String>,
}

/// État du compte OpenRouter (route `/key`).
#[derive(Debug, Clone)]
pub struct OpenRouterAccount {
    /// Plafond de dépense de la clé, en dollars (None = pas de plafond).
    pub limit: Option<f64>,
    pub limit_remaining: Option<f64>,
    /// Dépenses (en dollars) au total et aujourd'hui.
    pub usage: Option<f64>,
    pub usage_daily: Option<f64>,
    /// Requêtes gratuites (modèles `:free`) du jour.
    pub free_requests_used: Option<u64>,
    pub free_requests_limit: Option<u64>,
}

/// Modèle chargé en mémoire par Ollama (route `/api/ps`).
#[derive(Debug, Clone)]
pub struct OllamaLoadedModel {
    /// Taille de contexte réellement allouée (`num_ctx`) : au-delà, Ollama tronque !
    pub context_length: Option<u64>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    /// Mémoire totale et part en VRAM (GPU), en octets.
    pub size: u64,
    pub size_vram: u64,
}

impl LlmClient {
    /// Liste de tous les modèles OpenRouter, avec leurs limites et leur gestion de
    /// la réflexion (`GET /models`). Exemple pour un modèle :
    ///   "supported_parameters": ["reasoning", "tools", ...],
    ///   "reasoning": {"mandatory": true, "supported_efforts": ["low","medium","high"], "default_effort": "medium"}
    pub async fn openrouter_models(&self) -> anyhow::Result<HashMap<String, ModelInfo>> {
        #[derive(Deserialize)]
        struct Response {
            data: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
            context_length: Option<u64>,
            #[serde(default)]
            supported_parameters: Vec<String>,
            reasoning: Option<Reasoning>,
        }
        #[derive(Deserialize)]
        struct Reasoning {
            #[serde(default)]
            mandatory: bool,
            #[serde(default)]
            supported_efforts: Vec<String>,
            default_effort: Option<String>,
        }

        let response: Response = self
            .get(format!("{}/models", self.base_url))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        Ok(response
            .data
            .into_iter()
            .map(|m| {
                let accepts_param = m
                    .supported_parameters
                    .iter()
                    .any(|p| p == "reasoning" || p == "reasoning_effort");
                let reasoning = ReasoningSupport {
                    supported: accepts_param || m.reasoning.is_some(),
                    mandatory: m.reasoning.as_ref().is_some_and(|r| r.mandatory),
                    efforts: m.reasoning.as_ref().map(|r| r.supported_efforts.clone()).unwrap_or_default(),
                    default_effort: m.reasoning.and_then(|r| r.default_effort),
                };
                (m.id, ModelInfo { context_length: m.context_length, reasoning })
            })
            .collect())
    }

    /// Capacités du modèle Ollama (`POST /api/show`), ex: ["completion", "tools", "thinking"].
    pub async fn ollama_capabilities(&self) -> anyhow::Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Response {
            #[serde(default)]
            capabilities: Vec<String>,
        }

        let root = self.base_url.trim_end_matches("/v1");
        let response: Response = self
            .http
            .post(format!("{root}/api/show"))
            .json(&serde_json::json!({ "model": self.model }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(response.capabilities)
    }

    /// Crédits et quotas de la clé OpenRouter (`GET /key`).
    pub async fn openrouter_account(&self) -> anyhow::Result<OpenRouterAccount> {
        #[derive(Deserialize)]
        struct Response {
            data: Key,
        }
        #[derive(Deserialize)]
        struct Key {
            limit: Option<f64>,
            limit_remaining: Option<f64>,
            usage: Option<f64>,
            usage_daily: Option<f64>,
            free_model_daily_requests: Option<FreeRequests>,
        }
        #[derive(Deserialize)]
        struct FreeRequests {
            used: Option<u64>,
            limit: Option<u64>,
        }

        let key = self
            .get(format!("{}/key", self.base_url))
            .send()
            .await?
            .error_for_status()?
            .json::<Response>()
            .await?
            .data;

        Ok(OpenRouterAccount {
            limit: key.limit,
            limit_remaining: key.limit_remaining,
            usage: key.usage,
            usage_daily: key.usage_daily,
            free_requests_used: key.free_model_daily_requests.as_ref().and_then(|f| f.used),
            free_requests_limit: key.free_model_daily_requests.as_ref().and_then(|f| f.limit),
        })
    }

    /// Le modèle courant s'il est chargé en mémoire par Ollama (`GET /api/ps`).
    /// Cette route est hors de l'API OpenAI : elle est sur `http://host:11434/api/...`.
    pub async fn ollama_loaded_model(&self) -> anyhow::Result<Option<OllamaLoadedModel>> {
        #[derive(Deserialize)]
        struct Response {
            models: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            name: String,
            size: u64,
            #[serde(default)]
            size_vram: u64,
            context_length: Option<u64>,
            details: Option<Details>,
        }
        #[derive(Deserialize)]
        struct Details {
            parameter_size: Option<String>,
            quantization_level: Option<String>,
        }

        let root = self.base_url.trim_end_matches("/v1");
        let response: Response = self
            .get(format!("{root}/api/ps"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        Ok(response
            .models
            .into_iter()
            .find(|m| m.name == self.model)
            .map(|m| OllamaLoadedModel {
                context_length: m.context_length,
                parameter_size: m.details.as_ref().and_then(|d| d.parameter_size.clone()),
                quantization: m.details.as_ref().and_then(|d| d.quantization_level.clone()),
                size: m.size,
                size_vram: m.size_vram,
            }))
    }
}
