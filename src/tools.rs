//! The tools the agent can call.
//!
//! A tool = a name + a description + a JSON Schema of its parameters
//! (that is what the LLM reads to decide to call it), and a `run` function.
//!
//! The LLM runs nothing: it asks "call web_search with {query: ...}", and the
//! harness runs it and sends back the text of the result.

mod fetch_url;
mod files;
mod glob;
mod grep;
mod list;
pub mod bash;
mod edit;
mod read;
mod todo;
mod web_search;
mod write;

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use serde_json::{Value, json};

use fetch_url::FetchUrl;
use glob::Glob;
use grep::Grep;
use list::List;
use bash::Bash;
use edit::Edit;
use files::ReadTracker;
use read::Read;
pub use todo::{NAME as TODO_WRITE, TodoList};
use todo::TodoWrite;
use web_search::WebSearch;
use write::Write;

/// Past this, a network tool gives up (otherwise the agent could hang).
const HTTP_TIMEOUT: Duration = Duration::from_secs(20);
/// Some sites (DuckDuckGo among them) reject clients that do not look like a browser.
const BROWSER_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";

/// The future returned by `Tool::run`.
///
/// Why not a plain `async fn run`? An `async fn` in a trait prevents using it as
/// `dyn Tool` (each implementation would return a different future type). So the
/// future is boxed to give it a common type.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>>;

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    /// Read by the LLM: this is what tells it when to use the tool.
    fn description(&self) -> &'static str;
    /// JSON Schema of the arguments.
    fn parameters(&self) -> Value;
    fn run(&self, args: Value) -> ToolFuture<'_>;
}

pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
    /// Which files the model has read (shared with read, write and edit).
    reads: ReadTracker,
    /// The model's task list (shared with todo_write).
    todos: TodoList,
}

impl ToolRegistry {
    /// `workspace`: the only directory the tools may modify.
    pub fn new(jina_api_key: Option<String>, workspace: PathBuf) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .user_agent(BROWSER_USER_AGENT)
            .build()?;

        let reads = ReadTracker::default();
        let todos = TodoList::default();
        Ok(Self {
            tools: vec![
                Box::new(WebSearch::new(http.clone(), jina_api_key.clone())),
                Box::new(FetchUrl::new(http, jina_api_key)),
                Box::new(Read::new(reads.clone())),
                Box::new(List),
                Box::new(Glob),
                Box::new(Grep),
                Box::new(Write::new(workspace.clone(), reads.clone())),
                Box::new(Edit::new(workspace.clone(), reads.clone())),
                Box::new(Bash::new(workspace)),
                Box::new(TodoWrite::new(todos.clone())),
            ],
            reads,
            todos,
        })
    }

    /// New conversation (/clear, /resume): files must be read again before
    /// being modified.
    pub fn forget_reads(&self) {
        self.reads.clear();
    }

    pub fn todos(&self) -> &TodoList {
        &self.todos
    }

    /// The tools in the format the API expects, for the request's `tools` field:
    /// `[{"type": "function", "function": {"name", "description", "parameters"}}]`
    pub fn definitions(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name(),
                        "description": tool.description(),
                        "parameters": tool.parameters(),
                    }
                })
            })
            .collect()
    }

    /// Runs a tool. `arguments` is the JSON string as the API gives it.
    ///
    /// Never returns a Rust error: an error becomes an "Error: ..." text that
    /// the LLM reads and can act on (another URL, another search...).
    pub async fn call(&self, name: &str, arguments: &str) -> String {
        let Some(tool) = self.tools.iter().find(|t| t.name() == name) else {
            return format!("Error: unknown tool \"{name}\"");
        };
        let args: Value = match serde_json::from_str(arguments) {
            Ok(args) => args,
            Err(err) => return format!("Error: invalid JSON arguments ({err})"),
        };
        match tool.run(args).await {
            Ok(output) => output,
            Err(err) => format!("Error: {err:#}"),
        }
    }
}

/// Cuts a text at `max` characters (not bytes: an 'é' is never split in two).
pub(crate) fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate() {
        assert_eq!(truncate_chars("héllo", 10), "héllo");
        assert_eq!(truncate_chars("héllo world", 6), "héllo…");
    }

    #[tokio::test]
    async fn errors_are_returned_as_text() {
        let tools = ToolRegistry::new(None, std::env::temp_dir()).unwrap();
        assert!(tools.call("unknown", "{}").await.starts_with("Error: unknown tool"));
        assert!(tools.call("web_search", "not json").await.contains("invalid JSON"));
        assert!(tools.call("fetch_url", r#"{"url": "ftp://x"}"#).await.starts_with("Error"));
    }

    #[test]
    fn definitions_have_the_api_format() {
        let tools = ToolRegistry::new(None, std::env::temp_dir()).unwrap();
        let defs = tools.definitions();
        assert_eq!(defs.len(), 10);
        assert_eq!(defs[0]["type"], "function");
        assert_eq!(defs[0]["function"]["name"], "web_search");
        assert_eq!(defs[0]["function"]["parameters"]["required"][0], "query");
    }
}
