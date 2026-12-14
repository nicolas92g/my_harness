//! Client HTTP : envoie la requête et renvoie un flux de réponse.

use anyhow::{Context, bail};
use serde_json::{Value, json};

use super::stream::ChatStream;
use super::types::{ChatRequest, Message, StreamOptions};
use crate::config::{Backend, Config};

/// `Clone` est peu coûteux : `reqwest::Client` partage déjà ses connexions en interne.
/// Ça permet d'utiliser le client dans des tâches en arrière-plan.
#[derive(Clone)]
pub struct LlmClient {
    pub(super) http: reqwest::Client,
    pub(super) base_url: String,
    pub(super) model: String,
    pub(super) api_key: Option<String>,
    pub(super) backend: Backend,
}

impl LlmClient {
    pub fn new(config: &Config) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: config.base_url.trim_end_matches('/').to_string(),
            model: config.model.clone(),
            api_key: config.api_key.clone(),
            backend: config.backend(),
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// GET authentifié (pour les routes d'infos).
    pub(super) fn get(&self, url: String) -> reqwest::RequestBuilder {
        let request = self.http.get(url);
        match &self.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    /// Lance une complétion en streaming. Les morceaux se lisent ensuite
    /// avec `ChatStream::next_event()`.
    ///
    /// `tools` : les outils que le modèle a le droit d'appeler (vide = aucun).
    /// `effort` : degré de réflexion (`None` = défaut du modèle).
    pub async fn stream_chat(
        &self,
        messages: &[Message],
        tools: &[Value],
        effort: Option<&str>,
    ) -> anyhow::Result<ChatStream> {
        // Le même réglage s'écrit différemment selon le fournisseur.
        let (reasoning, reasoning_effort) = match (self.backend, effort) {
            (_, None) => (None, None),
            (Backend::OpenRouter, Some(level)) => (Some(json!({ "effort": level })), None),
            (_, Some(level)) => (None, Some(level)),
        };

        let body = ChatRequest {
            model: &self.model,
            messages,
            tools,
            reasoning,
            reasoning_effort,
            stream: true,
            stream_options: StreamOptions { include_usage: true },
        };

        let mut request = self
            .http
            .post(format!("{}/chat/completions", self.base_url))
            .json(&body);

        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key); // header "Authorization: Bearer <clé>"
        }

        let response = request
            .send()
            .await
            .with_context(|| format!("impossible de joindre {}", self.base_url))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            bail!("HTTP {status} : {body}");
        }

        Ok(ChatStream::new(response))
    }
}
