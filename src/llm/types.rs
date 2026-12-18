//! JSON structures exchanged with the `/chat/completions` API.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------- Messages ----------
//
// The conversation is a flat list of messages. An agent loop gives:
//
//   user       "What is the latest version of Tokio?"
//   assistant  tool_calls: [web_search {...}]        <- asks for an action
//   tool       tool_call_id: "call_1", "1. ..."       <- result, linked by id
//   assistant  tool_calls: [fetch_url {...}]
//   tool       tool_call_id: "call_2", "# Releases..."
//   assistant  "The latest version is..."             <- final answer

/// `#[serde(tag = "role")]`: the JSON "role" field picks the variant, and each
/// variant only has the fields that concern it. It is impossible, for example, to
/// create a `tool` message without a `tool_call_id`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        /// Absent (null) when the model only calls tools.
        content: Option<String>,
        /// The model's reasoning, sent back during the tool loop so it can pick up
        /// its train of thought. Removed on the next user message
        /// (see `Conversation::push`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        /// Same thing in OpenRouter's structured format (may contain signed or
        /// encrypted blocks, to send back as is). Takes precedence over `reasoning`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        reasoning_details: Vec<Value>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: String,
    },
}

/// A tool call request made by the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    /// Always "function" (the only tool type in the API).
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// The arguments are a *string* containing JSON, not an object.
    pub arguments: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self::System { content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::User { content: content.into() }
    }

    pub fn assistant(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self::Assistant { content, reasoning: None, reasoning_details: vec![], tool_calls }
    }

    /// Attaches reasoning to an assistant message (no effect on the others).
    /// If OpenRouter provided `reasoning_details`, the plain text is redundant.
    pub fn with_reasoning(mut self, text: String, details: Vec<Value>) -> Self {
        if let Self::Assistant { reasoning, reasoning_details, .. } = &mut self {
            *reasoning = (details.is_empty() && !text.is_empty()).then_some(text);
            *reasoning_details = details;
        }
        self
    }

    /// Removes the reasoning (assistant message of a finished turn).
    pub fn strip_reasoning(&mut self) {
        if let Self::Assistant { reasoning, reasoning_details, .. } = self {
            *reasoning = None;
            reasoning_details.clear();
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::Tool { tool_call_id: tool_call_id.into(), content: content.into() }
    }
}

// ---------- Request ----------

/// Uses references: no need to clone the history on every call.
#[derive(Serialize)]
pub struct ChatRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [Message],
    /// The available tools (see `ToolRegistry::definitions`). Omitted if empty.
    #[serde(skip_serializing_if = "is_empty")]
    pub tools: &'a [Value],
    /// Reasoning effort, OpenRouter format: `{"effort": "high"}`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    /// Reasoning effort, OpenAI format (Ollama, others): `"high"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<&'a str>,
    pub stream: bool,
    pub stream_options: StreamOptions,
}

fn is_empty(tools: &&[Value]) -> bool {
    tools.is_empty()
}

#[derive(Serialize)]
pub struct StreamOptions {
    /// Asks the server to send a final chunk containing `usage` (the tokens consumed).
    pub include_usage: bool,
}

// ---------- Streaming response ----------
// Each `data: {...}` line of the SSE stream holds a "chunk" like:
// {"model":"...","choices":[{"delta":{"content":"Hel"}}]}
// The last chunk also holds `usage` (and often `choices: []`).
//
// Every field is optional: each provider sends a different subset.

#[derive(Deserialize)]
pub struct StreamChunk {
    /// Model actually used (with `openrouter/free`, OpenRouter picks it).
    pub model: Option<String>,
    /// Actual provider behind OpenRouter (e.g. "Nvidia").
    pub provider: Option<String>,
    #[serde(default)]
    pub choices: Vec<StreamChoice>,
    pub usage: Option<Usage>,
    /// Error that happened after the reply started (the HTTP status was already 200).
    pub error: Option<Value>,
}

#[derive(Deserialize)]
pub struct StreamChoice {
    #[serde(default)]
    pub delta: Delta,
    /// "stop" (finished normally), "length" (token limit reached), "tool_calls"...
    pub finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
pub struct Delta {
    pub content: Option<String>,
    /// Reasoning of "thinking" models (OpenRouter, Ollama).
    pub reasoning: Option<String>,
    /// Same thing, name used by other providers (DeepSeek, vLLM...).
    pub reasoning_content: Option<String>,
    /// Structured reasoning (OpenRouter), in fragments to merge by `index`.
    pub reasoning_details: Option<Vec<Value>>,
    /// Tool call fragments, to merge (see `stream.rs`).
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// A fragment of a tool call. The first one carries `id` and `name`, the next ones
/// add pieces of `arguments`. `index` says which call it belongs to.
#[derive(Deserialize)]
pub struct ToolCallDelta {
    pub index: Option<usize>,
    pub id: Option<String>,
    pub function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
pub struct FunctionDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Token usage, sent in the last chunk.
#[derive(Deserialize, Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// Cost in dollars (OpenRouter only).
    pub cost: Option<f64>,
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct PromptTokensDetails {
    /// Prompt tokens read from the cache (cheaper, faster).
    pub cached_tokens: Option<u64>,
    /// Tokens written to the cache for the next calls.
    pub cache_write_tokens: Option<u64>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct CompletionTokensDetails {
    /// Reasoning tokens (included in `completion_tokens`).
    pub reasoning_tokens: Option<u64>,
}

impl Usage {
    pub fn prompt(&self) -> u64 {
        self.prompt_tokens.unwrap_or(0)
    }
    pub fn completion(&self) -> u64 {
        self.completion_tokens.unwrap_or(0)
    }
    pub fn cached(&self) -> u64 {
        self.prompt_tokens_details.as_ref().and_then(|d| d.cached_tokens).unwrap_or(0)
    }
    pub fn cache_write(&self) -> u64 {
        self.prompt_tokens_details.as_ref().and_then(|d| d.cache_write_tokens).unwrap_or(0)
    }
    pub fn reasoning(&self) -> u64 {
        self.completion_tokens_details.as_ref().and_then(|d| d.reasoning_tokens).unwrap_or(0)
    }
}

/// Everything learned about a reply, besides its text.
#[derive(Debug, Clone, Default)]
pub struct ResponseMeta {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn messages_serialize_to_the_api_format() {
        let call = ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: FunctionCall { name: "web_search".into(), arguments: r#"{"query":"x"}"#.into() },
        };
        let messages = [
            Message::user("hi"),
            Message::assistant(None, vec![call]),
            Message::tool("call_1", "result"),
            Message::assistant(Some("done".into()), vec![]),
        ];
        assert_eq!(
            serde_json::to_value(messages).unwrap(),
            json!([
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "call_1", "type": "function",
                      "function": { "name": "web_search", "arguments": "{\"query\":\"x\"}" } }
                ]},
                { "role": "tool", "tool_call_id": "call_1", "content": "result" },
                { "role": "assistant", "content": "done" }
            ])
        );
    }

    #[test]
    fn tools_are_omitted_when_empty() {
        let request = ChatRequest {
            model: "m",
            messages: &[],
            tools: &[],
            reasoning: None,
            reasoning_effort: None,
            stream: true,
            stream_options: StreamOptions { include_usage: true },
        };
        assert!(serde_json::to_value(&request).unwrap().get("tools").is_none());
    }
}
