//! Module LLM : tout ce qui parle à l'API compatible OpenAI (Ollama, OpenRouter...).

mod client;
mod info;
mod stream;
mod types;

pub use client::LlmClient;
pub use info::{ModelInfo, OllamaLoadedModel, OpenRouterAccount};
#[cfg(test)]
pub use info::ReasoningSupport;
pub use stream::{StreamEvent, StreamResult};
pub use types::{Message, ResponseMeta, ToolCall};
