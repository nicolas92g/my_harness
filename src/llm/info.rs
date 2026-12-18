//! Extra info, outside the reply stream: model limits, account credits,
//! model loaded in memory...
//!
//! These routes are not standard: each provider has its own.

use std::collections::HashMap;

use serde::Deserialize;

use super::client::LlmClient;

/// What OpenRouter says about a model.
#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub context_length: Option<u64>,
    pub reasoning: ReasoningSupport,
    /// `None` when the price is unknown or variable (e.g. `openrouter/auto`).
    pub pricing: Option<Pricing>,
}

/// Price in dollars per token (OpenRouter publishes it as strings, e.g. "0.0000003").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pricing {
    pub prompt: f64,
    pub completion: f64,
}

impl Pricing {
    pub fn is_free(&self) -> bool {
        self.prompt == 0.0 && self.completion == 0.0
    }
}

/// Does the model accept a reasoning setting, and which ones?
#[derive(Debug, Clone, Default)]
pub struct ReasoningSupport {
    pub supported: bool,
    /// True if reasoning cannot be disabled.
    pub mandatory: bool,
    /// Levels announced by the provider (empty = not specified).
    pub efforts: Vec<String>,
    pub default_effort: Option<String>,
}

/// OpenRouter account state (`/key` route).
#[derive(Debug, Clone)]
pub struct OpenRouterAccount {
    /// Spending limit of the key, in dollars (None = no limit).
    pub limit: Option<f64>,
    pub limit_remaining: Option<f64>,
    /// Spending (in dollars), total and today.
    pub usage: Option<f64>,
    pub usage_daily: Option<f64>,
    /// Free requests (`:free` models) today.
    pub free_requests_used: Option<u64>,
    pub free_requests_limit: Option<u64>,
}

/// Model loaded in memory by Ollama (`/api/ps` route).
#[derive(Debug, Clone)]
pub struct OllamaLoadedModel {
    /// Context size actually allocated (`num_ctx`): past it, Ollama truncates!
    pub context_length: Option<u64>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    /// Total memory and the share in VRAM (GPU), in bytes.
    pub size: u64,
    pub size_vram: u64,
}

impl LlmClient {
    /// List of all OpenRouter models, with their limits and reasoning support
    /// (`GET /models`). Example for one model:
    ///   "supported_parameters": ["reasoning", "tools", ...],
    ///   "reasoning": {"mandatory": true, "supported_efforts": ["low","medium","high"], "default_effort": "medium"}
    ///   "pricing": {"prompt": "0.0000003", "completion": "0.0000012", ...}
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
            pricing: Option<RawPricing>,
        }
        #[derive(Deserialize)]
        struct RawPricing {
            prompt: Option<String>,
            completion: Option<String>,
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
                // "-1" means the price depends on the model picked by the router.
                let price = |p: &Option<String>| p.as_deref()?.parse::<f64>().ok().filter(|v| *v >= 0.0);
                let pricing = m.pricing.and_then(|p| {
                    Some(Pricing { prompt: price(&p.prompt)?, completion: price(&p.completion)? })
                });
                (m.id, ModelInfo { context_length: m.context_length, reasoning, pricing })
            })
            .collect())
    }

    /// Capabilities of the Ollama model (`POST /api/show`), e.g. ["completion", "tools", "thinking"].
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

    /// Credits and quotas of the OpenRouter key (`GET /key`).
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

    /// The current model if Ollama has it loaded in memory (`GET /api/ps`).
    /// This route is outside the OpenAI API: it lives at `http://host:11434/api/...`.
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
            .find(|m| same_ollama_model(&m.name, &self.model))
            .map(|m| OllamaLoadedModel {
                context_length: m.context_length,
                parameter_size: m.details.as_ref().and_then(|d| d.parameter_size.clone()),
                quantization: m.details.as_ref().and_then(|d| d.quantization_level.clone()),
                size: m.size,
                size_vram: m.size_vram,
            }))
    }
}

/// Ollama completes untagged names with `:latest`: `/api/ps` returns
/// `my-model:latest` when we asked for `my-model`.
fn same_ollama_model(loaded: &str, wanted: &str) -> bool {
    loaded == wanted || loaded.strip_suffix(":latest") == Some(wanted)
}

#[cfg(test)]
mod tests {
    use super::same_ollama_model;

    #[test]
    fn matches_the_implicit_latest_tag() {
        assert!(same_ollama_model("mon-modele:latest", "mon-modele"));
        assert!(same_ollama_model("mon-modele:latest", "mon-modele:latest"));
        assert!(same_ollama_model("qwen3.5:4b", "qwen3.5:4b"));
        assert!(!same_ollama_model("qwen3.5:4b", "qwen3.5"));
    }
}
