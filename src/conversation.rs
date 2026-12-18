//! Conversation history: this is THE context sent to the LLM on every turn.
//! The API is stateless: everything the model "remembers" is here.

use std::collections::HashSet;
use std::path::Path;

use anyhow::Context;

use crate::compaction;
use crate::llm::Message;
use crate::session::{SavedSession, SessionLog};

pub struct Conversation {
    messages: Vec<Message>,
    /// On-disk log (absent in tests).
    log: Option<SessionLog>,
    /// Changes whenever the history is replaced (clear, resume, compaction): a
    /// summary written for one history must not be applied to another.
    generation: u64,
}

impl Conversation {
    pub fn new(system_prompt: &str) -> Self {
        Self {
            messages: vec![Message::system(system_prompt)],
            log: None,
            generation: 0,
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Enables saving the session as JSONL.
    pub fn with_log(mut self) -> Self {
        self.log = Some(SessionLog::new());
        self
    }

    /// Replaces the history with a saved session, and keeps writing to its file.
    /// The current system prompt replaces the session's one.
    pub fn resume(&mut self, saved: SavedSession) -> anyhow::Result<()> {
        let log = SessionLog::reopen(&saved.path)?;
        self.messages.truncate(1);
        self.messages.extend(saved.messages.into_iter().filter(|m| !matches!(m, Message::System { .. })));

        // Same rule as live: reasoning does not outlive the turn it was produced in.
        let last_user = self.messages.iter().rposition(|m| matches!(m, Message::User { .. })).unwrap_or(0);
        self.messages[..last_user].iter_mut().for_each(Message::strip_reasoning);

        self.log = Some(log);
        self.generation += 1;
        // Session cut in the middle of a tool call: fill in so the API accepts it.
        self.answer_pending_tool_calls("The session ended before the tool finished.");
        Ok(())
    }

    /// Names the session (creates the file if it does not exist yet).
    pub fn rename(&mut self, title: &str) -> anyhow::Result<()> {
        let log = self.log.as_mut().context("session saving is disabled")?;
        if !log.started() {
            log.append(&self.messages[0])?;
        }
        log.set_title(title)
    }

    /// The file of the current session.
    pub fn log_path(&self) -> Option<&Path> {
        self.log.as_ref().map(SessionLog::path)
    }

    /// Adds a message to the history and to the session file.
    /// The file gets the message as is, reasoning included, even though the
    /// reasoning will later be removed from the context.
    fn record(&mut self, message: Message) {
        self.write_log(|log| log.append(&message));
        self.messages.push(message);
    }

    /// Writes to the session file (after the system prompt, if it is the first
    /// line). On error, saving stops for the rest of the session.
    fn write_log(&mut self, write: impl FnOnce(&mut SessionLog) -> anyhow::Result<()>) {
        let Some(log) = &mut self.log else { return };
        let mut result = Ok(());
        if !log.started() {
            result = log.append(&self.messages[0]);
        }
        if let Err(err) = result.and_then(|()| write(log)) {
            eprintln!("\r[session saving disabled: {err:#}]");
            self.log = None;
        }
    }

    /// Compaction: the messages before `keep_from` are replaced by `summary`, the
    /// kept ones are tidied (see `compaction::tidy`).
    pub fn apply_checkpoint(&mut self, summary: &str, keep_from: usize) {
        let kept: Vec<Message> = self.messages.drain(keep_from.min(self.messages.len())..).collect();
        let kept = compaction::tidy(kept);
        self.messages.truncate(1);
        self.generation += 1;

        self.write_log(SessionLog::mark_checkpoint);
        self.record(compaction::checkpoint_message(summary));
        for message in kept {
            self.record(message);
        }
    }

    /// An empty assistant message (no text, no tool call) is not kept: Ollama would
    /// then reject every request (400, `content: null`).
    ///
    /// A user message starts a new turn: the reasoning of previous turns is
    /// removed (expensive, and useless once the answer is given).
    pub fn push(&mut self, message: Message) {
        match &message {
            Message::Assistant { content: None, tool_calls, .. } if tool_calls.is_empty() => return,
            Message::User { .. } => self.messages.iter_mut().for_each(Message::strip_reasoning),
            _ => {}
        }
        self.record(message);
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Clears the history, keeping the system prompt. Starts a new file.
    pub fn clear(&mut self) {
        self.messages.truncate(1);
        self.generation += 1;
        if self.log.is_some() {
            self.log = Some(SessionLog::new());
        }
    }

    /// Removes the last message if it comes from the user (useful when the call failed).
    pub fn pop_last_user(&mut self) {
        if matches!(self.messages.last(), Some(Message::User { .. })) {
            self.messages.pop();
        }
    }

    /// API rule: every `tool_call` of an assistant message must have its `tool`
    /// reply, otherwise the next request is rejected (400 error).
    /// If we stopped halfway (Ctrl+C, error), fill in with `reason`.
    pub fn answer_pending_tool_calls(&mut self, reason: &str) {
        let Some(pos) = self
            .messages
            .iter()
            .rposition(|m| matches!(m, Message::Assistant { .. }))
        else {
            return;
        };

        let missing: Vec<String> = {
            let Message::Assistant { tool_calls, .. } = &self.messages[pos] else {
                return;
            };
            let answered: HashSet<&str> = self.messages[pos + 1..]
                .iter()
                .filter_map(|m| match m {
                    Message::Tool { tool_call_id, .. } => Some(tool_call_id.as_str()),
                    _ => None,
                })
                .collect();
            tool_calls
                .iter()
                .filter(|call| !answered.contains(call.id.as_str()))
                .map(|call| call.id.clone())
                .collect()
        };

        for id in missing {
            self.record(Message::tool(id, reason));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCall;

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: Default::default(),
        }
    }

    #[test]
    fn completes_unanswered_tool_calls() {
        let mut conv = Conversation::new("system");
        conv.push(Message::user("question"));
        conv.push(Message::assistant(None, vec![call("a"), call("b"), call("c")]));
        conv.push(Message::tool("a", "ok"));

        conv.answer_pending_tool_calls("Interrupted");

        let tail: Vec<_> = conv.messages()[4..]
            .iter()
            .map(|m| match m {
                Message::Tool { tool_call_id, content } => format!("{tool_call_id}:{content}"),
                _ => panic!("expected a tool message"),
            })
            .collect();
        assert_eq!(tail, ["b:Interrupted", "c:Interrupted"]);

        // Already complete: adds nothing
        conv.answer_pending_tool_calls("Interrupted");
        assert_eq!(conv.messages().len(), 6);
    }

    #[test]
    fn empty_assistant_messages_are_not_kept() {
        let mut conv = Conversation::new("system");
        conv.push(Message::assistant(None, vec![]));
        assert_eq!(conv.messages().len(), 1);

        // No text but a tool call: kept
        conv.push(Message::assistant(None, vec![call("a")]));
        assert_eq!(conv.messages().len(), 2);
    }

    #[test]
    fn reasoning_is_kept_during_the_turn_only() {
        let has_reasoning = |conv: &Conversation| {
            matches!(&conv.messages()[2], Message::Assistant { reasoning: Some(_), .. })
        };
        let mut conv = Conversation::new("system");
        conv.push(Message::user("question"));
        conv.push(Message::assistant(None, vec![call("a")]).with_reasoning("searching".into(), vec![]));
        conv.push(Message::tool("a", "result"));
        assert!(has_reasoning(&conv));

        conv.push(Message::user("follow-up"));
        assert!(!has_reasoning(&conv));
    }

    #[test]
    fn checkpoint_replaces_the_old_messages() {
        let mut conv = Conversation::new("system");
        conv.push(Message::user("old"));
        conv.push(Message::assistant(Some("old answer".into()), vec![]));
        conv.push(Message::user("new"));
        conv.push(Message::assistant(None, vec![call("a")]).with_reasoning("thinking".into(), vec![]));
        let generation = conv.generation();

        conv.apply_checkpoint("## Objective\n- test", 3);
        let m = conv.messages();
        assert_eq!(m.len(), 4);
        assert!(compaction::is_checkpoint(&m[1]));
        assert!(matches!(&m[2], Message::User { content } if content == "new"));
        assert!(matches!(&m[3], Message::Assistant { reasoning: None, .. }));
        assert_ne!(conv.generation(), generation);
    }

    #[test]
    fn pop_last_user_only_pops_user_messages() {
        let mut conv = Conversation::new("system");
        conv.push(Message::user("question"));
        conv.push(Message::tool("a", "result"));
        conv.pop_last_user();
        assert_eq!(conv.messages().len(), 3);
    }
}
