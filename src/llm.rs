//! LLM module: everything that talks to the OpenAI-compatible API (Ollama, OpenRouter...).

mod client;
mod info;
mod stream;
mod types;

pub use client::LlmClient;
pub use info::{ModelInfo, OllamaLoadedModel, OpenRouterAccount, Pricing};
#[cfg(test)]
pub use info::ReasoningSupport;
pub use stream::{StreamEvent, StreamResult};
pub use types::{Message, ResponseMeta, ToolCall, Usage};
#[cfg(test)]
pub use types::FunctionCall;
