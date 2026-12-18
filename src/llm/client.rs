//! HTTP client: sends the request and returns a response stream.

use anyhow::{Context, bail};
use serde_json::{Value, json};

use super::stream::ChatStream;
use super::types::{ChatRequest, Message, StreamOptions};
use crate::config::Backend;
use crate::settings::ModelChoice;

/// `Clone` is cheap: `reqwest::Client` already shares its connections internally.
/// This lets background tasks use the client.
#[derive(Clone)]
pub struct LlmClient {
    pub(super) http: reqwest::Client,
    pub(super) base_url: String,
    pub(super) model: String,
    pub(super) api_key: Option<String>,
    pub(super) backend: Backend,
}

impl LlmClient {
    pub fn new(choice: &ModelChoice) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: choice.base_url.clone(),
            model: choice.model.clone(),
            api_key: choice.api_key.clone(),
            backend: Backend::detect(&choice.base_url),
        }
    }

    /// Switches to another model (possibly of another provider), keeping the
    /// HTTP connection pool.
    pub fn switch_model(&mut self, choice: &ModelChoice) {
        let http = self.http.clone();
        *self = Self { http, ..Self::new(choice) };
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

    /// Authenticated GET (for the info routes).
    pub(super) fn get(&self, url: String) -> reqwest::RequestBuilder {
        let request = self.http.get(url);
        match &self.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    /// Starts a streaming completion. Chunks are then read with
    /// `ChatStream::next_event()`.
    ///
    /// `tools`: the tools the model may call (empty = none).
    /// `effort`: reasoning effort (`None` = model default).
    pub async fn stream_chat(
        &self,
        messages: &[Message],
        tools: &[Value],
        effort: Option<&str>,
    ) -> anyhow::Result<ChatStream> {
        // The same setting is spelled differently depending on the provider.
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
            request = request.bearer_auth(key); // header "Authorization: Bearer <key>"
        }

        let response = request
            .send()
            .await
            .with_context(|| format!("cannot reach {}", self.base_url))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            bail!("HTTP {status}: {body}");
        }

        Ok(ChatStream::new(response))
    }
}
