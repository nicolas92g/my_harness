//! Decoding of the SSE (Server-Sent Events) stream returned when `stream: true`.
//!
//! The server sends lines of text, as they come:
//!
//!   data: {"choices":[{"delta":{"content":"Hel"}}]}
//!   data: {"choices":[{"delta":{"content":"lo"}}]}
//!   data: {"choices":[],"usage":{"prompt_tokens":12,...}}
//!   data: [DONE]
//!
//! Careful: a network packet can hold several lines, or cut a line in two. So
//! bytes are accumulated in a buffer and only complete lines (ending with '\n')
//! are processed.
//!
//! Tool calls also arrive in fragments, to merge by `index`:
//!
//!   {"tool_calls":[{"index":0,"id":"call_1","function":{"name":"web_search","arguments":""}}]}
//!   {"tool_calls":[{"index":0,"function":{"arguments":"{\"que"}}]}
//!   {"tool_calls":[{"index":0,"function":{"arguments":"ry\":\"tokio\"}"}}]}

use std::collections::VecDeque;

use anyhow::Context;
use serde_json::Value;

use super::types::{FunctionCall, ResponseMeta, StreamChunk, ToolCall, ToolCallDelta};

/// A piece of the reply.
pub enum StreamEvent {
    /// The model's reasoning (not meant for the user).
    Reasoning(String),
    /// Text of the reply.
    Content(String),
    /// The model starts writing a tool call.
    ToolCallStarted,
}

/// Everything the stream produced, besides the text.
pub struct StreamResult {
    pub tool_calls: Vec<ToolCall>,
    pub meta: ResponseMeta,
    /// All the reasoning (sent back to the model during the tool loop).
    pub reasoning: String,
    /// OpenRouter's structured reasoning, merged.
    pub reasoning_details: Vec<Value>,
}

/// The HTTP stream + its decoder.
pub struct ChatStream {
    response: reqwest::Response,
    parser: SseParser,
}

impl ChatStream {
    pub(super) fn new(response: reqwest::Response) -> Self {
        Self { response, parser: SseParser::default() }
    }

    /// Returns the next event, or `None` when the reply is finished.
    ///
    /// If this future is abandoned (e.g. Ctrl+C) and the `ChatStream` is dropped,
    /// the HTTP connection is closed and the server stops generating.
    pub async fn next_event(&mut self) -> anyhow::Result<Option<StreamEvent>> {
        loop {
            if let Some(event) = self.parser.pending.pop_front() {
                return Ok(Some(event));
            }
            if self.parser.done {
                return Ok(None);
            }

            match self.response.chunk().await.context("stream interrupted")? {
                Some(bytes) => self.parser.feed(&bytes)?,
                None => self.parser.done = true, // the server closed the connection
            }
        }
    }

    /// To call once the stream is finished: tool calls, model, tokens...
    pub fn finish(self) -> StreamResult {
        self.parser.finish()
    }
}

/// Pure decoder, no network: feed it bytes, it produces events.
/// (Separate from `ChatStream` so it can be tested without a server.)
#[derive(Default)]
struct SseParser {
    /// Bytes received but not processed yet (incomplete line).
    buffer: Vec<u8>,
    /// Decoded events, ready to be returned.
    pending: VecDeque<StreamEvent>,
    /// Tool calls being rebuilt (position = `index`).
    tool_calls: Vec<ToolCall>,
    /// Metadata collected across chunks (model, usage...).
    meta: ResponseMeta,
    reasoning: String,
    reasoning_details: Vec<Value>,
    done: bool,
}

impl SseParser {
    fn feed(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.buffer.extend_from_slice(bytes);
        while let Some(pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.buffer.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&raw).trim().to_string();
            self.process_line(&line)?;
        }
        Ok(())
    }

    fn finish(mut self) -> StreamResult {
        // Some providers send no id: make one up, the API needs it to link the
        // result (`tool` message) to the call.
        for (i, call) in self.tool_calls.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{i}");
            }
        }
        self.tool_calls.retain(|call| !call.function.name.is_empty());
        StreamResult {
            tool_calls: self.tool_calls,
            meta: self.meta,
            reasoning: self.reasoning,
            reasoning_details: self.reasoning_details,
        }
    }

    fn process_line(&mut self, line: &str) -> anyhow::Result<()> {
        // Ignore empty lines and SSE comments (": OPENROUTER PROCESSING"...)
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();

        if data == "[DONE]" {
            self.done = true;
            return Ok(());
        }

        let chunk: StreamChunk = serde_json::from_str(data)
            .with_context(|| format!("invalid JSON chunk: {data}"))?;

        if let Some(error) = chunk.error {
            anyhow::bail!("server error during the reply: {error}");
        }

        if chunk.model.is_some() {
            self.meta.model = chunk.model;
        }
        if chunk.provider.is_some() {
            self.meta.provider = chunk.provider;
        }
        if chunk.usage.is_some() {
            self.meta.usage = chunk.usage;
        }

        for choice in chunk.choices {
            let delta = choice.delta;
            if let Some(text) = delta.reasoning.or(delta.reasoning_content).filter(|t| !t.is_empty()) {
                self.reasoning.push_str(&text);
                self.pending.push_back(StreamEvent::Reasoning(text));
            }
            for detail in delta.reasoning_details.unwrap_or_default() {
                self.merge_reasoning_detail(detail);
            }
            if let Some(text) = delta.content.filter(|t| !t.is_empty()) {
                self.pending.push_back(StreamEvent::Content(text));
            }
            for fragment in delta.tool_calls.unwrap_or_default() {
                self.merge_tool_call(fragment);
            }
            if choice.finish_reason.is_some() {
                self.meta.finish_reason = choice.finish_reason;
            }
        }
        Ok(())
    }

    /// Merges a `reasoning_details` fragment. A block arrives in several fragments
    /// with the same `index`: texts are concatenated, and the other fields are
    /// kept (e.g. `signature`, which only arrives at the end).
    fn merge_reasoning_detail(&mut self, detail: Value) {
        let Value::Object(fragment) = detail else { return };
        let same_block = self.reasoning_details.last().is_some_and(|last| {
            last.get("index") == fragment.get("index") && last.get("type") == fragment.get("type")
        });
        if !same_block {
            self.reasoning_details.push(Value::Object(fragment));
            return;
        }
        let Some(Value::Object(block)) = self.reasoning_details.last_mut() else { return };
        for (key, value) in fragment {
            match (block.get_mut(&key), value) {
                (Some(Value::String(existing)), Value::String(more)) if is_text_field(&key) => {
                    existing.push_str(&more)
                }
                (_, Value::Null) => {}
                (_, value) => {
                    block.insert(key, value);
                }
            }
        }
    }

    /// Adds a tool call fragment to the call it belongs to.
    fn merge_tool_call(&mut self, fragment: ToolCallDelta) {
        let id = fragment.id.filter(|id| !id.is_empty());

        // Normally, `index` identifies the call. Without an index: a new id = a new
        // call, otherwise it continues the last one.
        let mut index = fragment.index.unwrap_or(match id {
            Some(_) => self.tool_calls.len(),
            None => self.tool_calls.len().saturating_sub(1),
        });
        // Some servers send several complete calls with the same index: an id that
        // differs from the known one then signals a new call.
        if let (Some(id), Some(existing)) = (&id, self.tool_calls.get(index))
            && !existing.id.is_empty()
            && existing.id != *id
        {
            index = self.tool_calls.len();
        }

        while self.tool_calls.len() <= index {
            self.tool_calls.push(ToolCall {
                id: String::new(),
                kind: "function".to_string(),
                function: FunctionCall::default(),
            });
        }
        let call = &mut self.tool_calls[index];

        if let Some(id) = id {
            call.id = id;
        }
        if let Some(function) = fragment.function {
            if let Some(name) = function.name.filter(|n| !n.is_empty())
                && call.function.name.is_empty()
            {
                call.function.name = name;
                self.pending.push_back(StreamEvent::ToolCallStarted);
            }
            if let Some(arguments) = function.arguments {
                call.function.arguments.push_str(&arguments);
            }
        }
    }
}

/// Fields of `reasoning_details` that arrive in fragments.
fn is_text_field(key: &str) -> bool {
    matches!(key, "text" | "summary" | "data")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(lines: &[&str]) -> StreamResult {
        let mut parser = SseParser::default();
        for line in lines {
            parser.feed(format!("data: {line}\n").as_bytes()).unwrap();
        }
        parser.finish()
    }

    #[test]
    fn reassembles_streamed_tool_call() {
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"web_search","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"que"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ry\":\"tokio\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].id, "call_1");
        assert_eq!(result.tool_calls[0].function.name, "web_search");
        assert_eq!(result.tool_calls[0].function.arguments, r#"{"query":"tokio"}"#);
        assert_eq!(result.meta.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn parallel_calls_by_index() {
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"fetch_url","arguments":"{\"url\":"}},{"index":1,"id":"b","function":{"name":"fetch_url","arguments":"{\"url\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"https://b\"}"}},{"index":0,"function":{"arguments":"\"https://a\"}"}}]}}]}"#,
        ]);
        let args: Vec<_> = result.tool_calls.iter().map(|c| c.function.arguments.as_str()).collect();
        assert_eq!(args, [r#"{"url":"https://a"}"#, r#"{"url":"https://b"}"#]);
    }

    #[test]
    fn complete_calls_with_same_index() {
        // Variant seen with some servers: complete calls, same index.
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"web_search","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"y","function":{"name":"fetch_url","arguments":"{}"}}]}}]}"#,
        ]);
        let names: Vec<_> = result.tool_calls.iter().map(|c| c.function.name.as_str()).collect();
        assert_eq!(names, ["web_search", "fetch_url"]);

        let without_id = parse(&[r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"web_search","arguments":"{}"}}]}}]}"#]);
        assert_eq!(without_id.tool_calls[0].id, "call_0");
    }

    #[test]
    fn reassembles_reasoning_details() {
        let result = parse(&[
            r#"{"choices":[{"delta":{"reasoning":"I ","reasoning_details":[{"type":"reasoning.text","text":"I ","index":0,"signature":null}]}}]}"#,
            r#"{"choices":[{"delta":{"reasoning":"search","reasoning_details":[{"type":"reasoning.text","text":"search","index":0}]}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"","index":0,"signature":"sig"}]}}]}"#,
        ]);
        assert_eq!(result.reasoning, "I search");
        assert_eq!(
            result.reasoning_details,
            [serde_json::json!({"type":"reasoning.text","text":"I search","index":0,"signature":"sig"})]
        );
    }

    #[test]
    fn line_split_across_network_packets() {
        let mut parser = SseParser::default();
        parser.feed(br#"data: {"choices":[{"delta":{"content":"Hel"#).unwrap();
        assert!(parser.pending.is_empty());
        parser.feed(b"lo\"}}]}\n").unwrap();
        assert!(matches!(parser.pending.pop_front(), Some(StreamEvent::Content(t)) if t == "Hello"));
    }

    #[test]
    fn error_in_the_middle_of_the_stream_is_reported() {
        let mut parser = SseParser::default();
        let result = parser.feed(b"data: {\"error\":{\"message\":\"oops\"}}\n");
        assert!(result.unwrap_err().to_string().contains("oops"));
    }
}
