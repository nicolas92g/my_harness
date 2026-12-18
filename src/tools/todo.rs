//! `todo_write`: the model's task list for the current work.
//!
//! Each call sends the whole list, which replaces the previous one: the last call
//! in the conversation is therefore always the current state. The harness keeps a
//! copy to show it, to put it back after a compaction (the calls are summarized
//! away) and to rebuild it on /resume.

use std::sync::{Arc, Mutex};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Tool, ToolFuture};
use crate::llm::Message;

pub const NAME: &str = "todo_write";
/// Heading of the list in a compaction summary (see `TodoList::section`).
const SECTION: &str = "## Todo List";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pending,
    InProgress,
    Completed,
}

impl Status {
    fn mark(self) -> &'static str {
        match self {
            Status::Pending => "[ ]",
            Status::InProgress => "[>]",
            Status::Completed => "[x]",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Todo {
    pub content: String,
    pub status: Status,
}

#[derive(Deserialize)]
struct Args {
    todos: Vec<Todo>,
}

/// The current list, shared between the tool and the agent.
#[derive(Clone, Default)]
pub struct TodoList(Arc<Mutex<Vec<Todo>>>);

impl TodoList {
    fn set(&self, todos: Vec<Todo>) {
        *self.0.lock().unwrap() = todos;
    }

    /// The list as text, one task per line: `[x] done`, `[>] doing`, `[ ] to do`.
    pub fn render(&self) -> String {
        let todos = self.0.lock().unwrap();
        todos.iter().map(|t| format!("{} {}", t.status.mark(), t.content)).collect::<Vec<_>>().join("\n")
    }

    /// The list as a summary section, or nothing when it is empty or finished
    /// (a finished list is history, the summary already tells it).
    pub fn section(&self) -> Option<String> {
        let unfinished = self.0.lock().unwrap().iter().any(|t| t.status != Status::Completed);
        unfinished.then(|| format!("{SECTION}\n{}", self.render()))
    }

    /// Rebuilds the list from a conversation (/resume): the last `todo_write`
    /// call, or else the list put in the last compaction summary.
    pub fn restore(&self, messages: &[Message]) {
        let todos = messages.iter().rev().find_map(|message| match message {
            Message::Assistant { tool_calls, .. } => tool_calls
                .iter()
                .rev()
                .filter(|call| call.function.name == NAME)
                .find_map(|call| serde_json::from_str::<Args>(&call.function.arguments).ok())
                .map(|args| args.todos),
            Message::User { content } if crate::compaction::is_checkpoint(message) => Some(parse_section(content)),
            _ => None,
        });
        self.set(todos.unwrap_or_default());
    }
}

/// Reads back the lines written by `section`.
fn parse_section(text: &str) -> Vec<Todo> {
    let Some(start) = text.find(SECTION) else { return Vec::new() };
    text[start + SECTION.len()..]
        .lines()
        .skip(1)
        .map_while(|line| {
            let (mark, content) = line.split_at_checked(3)?;
            let status = [Status::Pending, Status::InProgress, Status::Completed]
                .into_iter()
                .find(|s| s.mark() == mark)?;
            Some(Todo { content: content.trim().to_string(), status })
        })
        .collect()
}

pub struct TodoWrite {
    list: TodoList,
}

impl TodoWrite {
    pub fn new(list: TodoList) -> Self {
        Self { list }
    }
}

impl Tool for TodoWrite {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        "Create or update the task list for the current work. Use it for work with three steps \
         or more, or when the user gives several tasks: it keeps track of progress and shows it \
         to the user. Skip it for a single simple task. Each call sends the complete list, which \
         replaces the previous one. Keep exactly one task in_progress while working, mark a task \
         completed as soon as it is done (not in batches), and add tasks discovered along the way. \
         Only mark a task completed when it is fully done: not when tests fail or the work is \
         partial."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The complete, updated task list.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": { "type": "string", "description": "The task, in a short imperative sentence." },
                            "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                        },
                        "required": ["content", "status"]
                    }
                }
            },
            "required": ["todos"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            if args.todos.iter().any(|t| t.content.trim().is_empty()) {
                anyhow::bail!("a task has an empty content");
            }
            let empty = args.todos.is_empty();
            self.list.set(args.todos);
            Ok(if empty { "Todo list cleared.".to_string() } else { self.list.render() })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{FunctionCall, ToolCall};

    #[tokio::test]
    async fn the_list_is_replaced_and_rendered() {
        let list = TodoList::default();
        let tool = TodoWrite::new(list.clone());
        let output = tool
            .run(json!({"todos": [
                {"content": "Add parser", "status": "completed"},
                {"content": "Write tests", "status": "in_progress"},
                {"content": "Update docs", "status": "pending"}
            ]}))
            .await
            .unwrap();
        assert_eq!(output, "[x] Add parser\n[>] Write tests\n[ ] Update docs");
        assert!(tool.run(json!({"todos": [{"content": " ", "status": "pending"}]})).await.is_err());
        assert_eq!(tool.run(json!({"todos": []})).await.unwrap(), "Todo list cleared.");
        assert_eq!(list.section(), None);
    }

    #[test]
    fn the_list_is_restored_from_the_conversation() {
        let list = TodoList::default();
        list.set(vec![
            Todo { content: "Add parser".into(), status: Status::Completed },
            Todo { content: "Write tests".into(), status: Status::InProgress },
        ]);
        let summary = format!("## Objective\nX\n\n{}", list.section().unwrap());
        let checkpoint = crate::compaction::checkpoint_message(&summary);

        let restored = TodoList::default();
        restored.restore(&[Message::System { content: "s".into() }, checkpoint.clone()]);
        assert_eq!(restored.render(), list.render());

        // A later call wins over the summary.
        let call = Message::Assistant {
            content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![ToolCall {
                id: "1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: NAME.into(),
                    arguments: r#"{"todos":[{"content":"Ship","status":"pending"}]}"#.into(),
                },
            }],
        };
        restored.restore(&[checkpoint, call]);
        assert_eq!(restored.render(), "[ ] Ship");
    }
}
