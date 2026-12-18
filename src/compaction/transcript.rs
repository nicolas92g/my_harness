//! Fallback when the summary request does not fit in the window: the history is
//! turned into one text transcript, cleaned up, then shortened oldest first.
//!
//! Clean-up (always):
//! - a `read` result whose file is read, written or edited again later is outdated;
//! - the result of a call made again later with the same arguments is redundant;
//! - `write` / `edit` results keep their first line.
//!
//! Shortening, by unit (a user message, or an assistant message with the results
//! of its calls), one level at a time: every unit reaches a level, oldest first,
//! before any reaches the next one.
//!   1. tool outputs clipped
//!   2. tool outputs removed, tool inputs clipped
//!   3. only the user's text (clipped)
//!   4. omitted
//! The newest unit never goes past level 2.

use std::collections::HashMap;
use std::ops::Range;

use serde_json::Value;

use crate::llm::{Message, ToolCall};

/// Characters kept (half from the start, half from the end) of a clipped text.
const CLIP: usize = 2_000;
const OUTPUTS_CLIPPED: u8 = 1;
const OUTPUTS_REMOVED: u8 = 2;
const USER_ONLY: u8 = 3;
const OMITTED: u8 = 4;

/// The transcript of `messages` (without the system prompt) within `budget`
/// tokens, or `None` if it cannot fit even shortened.
pub fn render(messages: &[Message], budget: u64) -> Option<String> {
    let messages = clean(messages);
    let units = units(&messages);
    let sizes: Vec<[u64; 5]> = units
        .iter()
        .map(|range| std::array::from_fn(|level| tokens(&render_unit(&messages[range.clone()], level as u8))))
        .collect();

    let mut levels = vec![0u8; units.len()];
    let mut total: u64 = sizes.iter().map(|s| s[0]).sum();
    'shorten: for level in OUTPUTS_CLIPPED..=OMITTED {
        for i in 0..units.len() {
            if total <= budget {
                break 'shorten;
            }
            if level > OUTPUTS_REMOVED && i + 1 == units.len() {
                break;
            }
            total = total - sizes[i][levels[i] as usize] + sizes[i][level as usize];
            levels[i] = level;
        }
    }
    if total > budget {
        return None;
    }

    let parts: Vec<String> = units
        .iter()
        .zip(&levels)
        .map(|(range, &level)| render_unit(&messages[range.clone()], level))
        .filter(|text| !text.is_empty())
        .collect();
    Some(parts.join("\n"))
}

fn tokens(text: &str) -> u64 {
    text.len() as u64 / 4
}

/// The units: each user message alone, each assistant message with what follows it.
fn units(messages: &[Message]) -> Vec<Range<usize>> {
    let mut units: Vec<Range<usize>> = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        match (message, units.last_mut()) {
            (Message::Tool { .. }, Some(last)) => last.end = i + 1,
            _ => units.push(i..i + 1),
        }
    }
    units
}

/// The messages with outdated or redundant tool results replaced.
fn clean(messages: &[Message]) -> Vec<Message> {
    // Every call, in order: (name, parsed arguments, raw arguments).
    let calls: Vec<&ToolCall> = messages
        .iter()
        .flat_map(|m| match m {
            Message::Assistant { tool_calls, .. } => tool_calls.as_slice(),
            _ => &[],
        })
        .collect();
    let position: HashMap<&str, usize> = calls.iter().enumerate().map(|(i, c)| (c.id.as_str(), i)).collect();
    let target = |call: &ToolCall| -> Option<String> {
        let args: Value = serde_json::from_str(&call.function.arguments).ok()?;
        let key = if call.function.name == "read" { "path" } else { "file_path" };
        args.get(key)?.as_str().map(str::to_string)
    };
    let touches_files = |name: &str| matches!(name, "read" | "write" | "edit");

    messages
        .iter()
        .map(|message| {
            let Message::Tool { tool_call_id, content } = message else { return message.clone() };
            let Some(&p) = position.get(tool_call_id.as_str()) else { return message.clone() };
            let call = calls[p];
            let later = &calls[p + 1..];
            let name = call.function.name.as_str();

            let replaced = if later.iter().any(|c| c.function == call.function) {
                "[result omitted: the same call was made again later]".to_string()
            } else if name == "read"
                && let Some(path) = target(call)
                && later.iter().any(|c| touches_files(&c.function.name) && target(c).as_deref() == Some(&path))
            {
                "[outdated: this file was read or changed again later]".to_string()
            } else if matches!(name, "write" | "edit") {
                content.lines().next().unwrap_or_default().to_string()
            } else {
                return message.clone();
            };
            Message::tool(tool_call_id, replaced)
        })
        .collect()
}

/// The messages kept beside a summary: cleaned up, long tool outputs clipped,
/// reasoning removed.
pub fn tidy(messages: Vec<Message>) -> Vec<Message> {
    clean(&messages)
        .into_iter()
        .map(|mut message| {
            message.strip_reasoning();
            if let Message::Tool { content, .. } = &mut message {
                *content = clip(content);
            }
            message
        })
        .collect()
}

/// One unit as transcript lines at a shortening level (empty if left out).
fn render_unit(messages: &[Message], level: u8) -> String {
    if level >= OMITTED {
        return String::new();
    }
    let mut lines = Vec::new();
    for message in messages {
        match message {
            Message::System { .. } => {}
            Message::User { content } => {
                let text = if level >= USER_ONLY { clip(content) } else { content.clone() };
                lines.push(format!("[User]: {text}"));
            }
            _ if level >= USER_ONLY => {}
            Message::Assistant { content, tool_calls, .. } => {
                if let Some(text) = content.as_deref().filter(|t| !t.is_empty()) {
                    lines.push(format!("[Assistant]: {text}"));
                }
                for call in tool_calls {
                    let args = &call.function.arguments;
                    let args = if level >= OUTPUTS_REMOVED { clip(args) } else { args.clone() };
                    lines.push(format!("[Assistant tool call]: {}({args})", call.function.name));
                }
            }
            Message::Tool { content, .. } => {
                let text = match level {
                    0 => content.clone(),
                    OUTPUTS_CLIPPED => clip(content),
                    _ => "[omitted]".to_string(),
                };
                lines.push(format!("[Tool result]: {text}"));
            }
        }
    }
    lines.join("\n")
}

/// `text` cut to `CLIP` characters, from its start and its end.
fn clip(text: &str) -> String {
    let count = text.chars().count();
    if count <= CLIP {
        return text.to_string();
    }
    let half = CLIP / 2;
    let start: String = text.chars().take(half).collect();
    let end: String = text.chars().skip(count - half).collect();
    format!("{start}\n[… {} characters omitted …]\n{end}", count - CLIP)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::FunctionCall;

    fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall { name: name.into(), arguments: arguments.into() },
        }
    }

    #[test]
    fn outdated_and_repeated_results_are_replaced() {
        let messages = vec![
            Message::user("fix it"),
            Message::assistant(None, vec![call("1", "read", r#"{"path":"a.rs"}"#)]),
            Message::tool("1", "old content"),
            Message::assistant(None, vec![call("2", "edit", r#"{"file_path":"a.rs","old_string":"x"}"#)]),
            Message::tool("2", "Edited a.rs\n  1 | new"),
            Message::assistant(None, vec![call("3", "bash", r#"{"command":"ls"}"#)]),
            Message::tool("3", "first ls"),
            Message::assistant(None, vec![call("4", "bash", r#"{"command":"ls"}"#)]),
            Message::tool("4", "second ls"),
        ];
        let cleaned = clean(&messages);
        let content = |i: usize| match &cleaned[i] {
            Message::Tool { content, .. } => content.clone(),
            _ => panic!("not a tool message"),
        };
        assert!(content(2).starts_with("[outdated"));
        assert_eq!(content(4), "Edited a.rs");
        assert!(content(6).starts_with("[result omitted"));
        assert_eq!(content(8), "second ls");
    }

    #[test]
    fn kept_messages_are_tidied() {
        let messages = vec![
            Message::user("go"),
            Message::assistant(None, vec![call("1", "bash", r#"{"command":"a"}"#)])
                .with_reasoning("thinking".into(), vec![]),
            Message::tool("1", "z".repeat(10_000)),
        ];
        let tidied = tidy(messages);
        assert!(matches!(&tidied[1], Message::Assistant { reasoning: None, .. }));
        assert!(matches!(&tidied[2], Message::Tool { content, .. } if content.len() < 2_100));
    }

    #[test]
    fn oldest_units_are_shortened_first_and_the_newest_is_kept() {
        let output = "y".repeat(20_000);
        let messages = vec![
            Message::user("old question"),
            Message::assistant(None, vec![call("1", "bash", r#"{"command":"a"}"#)]),
            Message::tool("1", output.clone()),
            Message::user("new question"),
            Message::assistant(None, vec![call("2", "bash", r#"{"command":"b"}"#)]),
            Message::tool("2", output),
        ];
        // Enough room for one full output: only the old one gets clipped.
        let text = render(&messages, 6_000).unwrap();
        assert!(text.contains("characters omitted"));
        assert_eq!(text.matches(&"y".repeat(20_000)).count(), 1);

        // Less room: outputs removed everywhere.
        let text = render(&messages, 200).unwrap();
        assert!(text.contains("[omitted]") && !text.contains("yyy"));

        // Very little room: the user messages and the newest unit remain.
        let text = render(&messages, 30).unwrap();
        assert!(text.contains("old question") && text.contains("new question"));
        assert!(!text.contains("command\":\"a") && text.contains("command\":\"b"));

        assert!(render(&messages, 1).is_none());
    }
}
