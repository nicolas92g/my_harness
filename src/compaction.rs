//! Context compaction: when the conversation nears the model's context window,
//! the model summarizes it and the summary replaces the old messages.
//!
//!   before:  [system][u1 a1 t1 … u7 a7 t7][u8 a8 t8]
//!   after:   [system][checkpoint (summary)][u8 a8 t8]   <- newest ~`keep_tokens`, tidied
//!
//! The kept part always starts at a user message: a long tool loop in the middle
//! of a turn is summarized rather than kept half.
//!
//! The summary request is the conversation exactly as the agent sends it, plus a
//! last user message (`prompts/compaction.md`), with the same model, tools and
//! effort: the provider reads it from its prompt cache instead of processing the
//! whole history again.
//!
//! Background mode: once the context is within `lead` of the threshold, a task
//! writes the summary while the agent keeps working; it is swapped in when the
//! threshold is reached (see `Agent::compact`).
//!
//! Fallback: when the summary request itself does not fit in the window, the
//! history is sent as a cleaned-up text transcript, shortened oldest first (see
//! `transcript`).

mod transcript;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, anyhow, bail};
use serde::Deserialize;
use serde_json::Value;
use tokio::task::JoinHandle;

use crate::llm::{LlmClient, Message, StreamEvent, Usage};

/// Path fixed at compile time, like `prompts/system.md`. Read on every compaction,
/// so it can be edited while the harness runs.
const PROMPT_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/prompts/compaction.md");

/// Share of the window kept free by default, and the least kept free (for the last
/// reply before compaction, and for the summary itself).
const RESERVE_SHARE: f64 = 0.15;
const RESERVE_MIN: u64 = 16_000;
/// A background summary starts this many tokens before the threshold (at most):
/// writing it takes a while, and the conversation keeps growing meanwhile.
const LEAD_MAX: u64 = 60_000;
/// A ready summary is dropped when the messages to keep beside it exceed this share
/// of the threshold: the context would stay too full after the swap.
const STALE_TAIL_SHARE: f64 = 0.4;
/// Output room left for the summary itself, below the window.
pub const SUMMARY_ROOM: u64 = RESERVE_MIN;
/// Failed background summaries after which none starts until the next compaction.
pub const MAX_BACKGROUND_FAILURES: u32 = 2;

const CHECKPOINT_OPEN: &str = "<conversation-checkpoint>";

const INTRO_NEW: &str = "Summarize the conversation above into a structured summary. It will be given to another agent so it can continue the work.";
const INTRO_UPDATE: &str = "The conversation above starts with an earlier summary (<conversation-checkpoint>). Update it into one consolidated summary. Newer history takes precedence: keep earlier information unless newer history contradicts, supersedes or resolves it. Move completed work out of Active, remove resolved blockers and answered questions.";
const INTRO_TRANSCRIPT: &str = "Below is the transcript of a conversation between a user and an assistant (some parts are shortened). Summarize it into a structured summary. It will be given to another agent so it can continue the work. If the transcript starts with an earlier summary (<conversation-checkpoint>), merge it in: newer history takes precedence.";
const NUDGE: &str = "Your previous answer did not follow the format. Do not call tools: return the summary as text, with the exact section headings of the format.";

// ---------- Settings ----------

/// The `compaction` section of `settings.json`. Every field is optional.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompactionSettings {
    /// Compact automatically near the threshold (`/compact` always works).
    pub auto: bool,
    /// Write the summary in the background ahead of the threshold (never on Ollama).
    pub background: bool,
    /// Room kept free below the window: a share such as `"20%"`, or tokens.
    /// Default: 15% of the window, and at least 16k.
    pub reserve: Option<Reserve>,
    /// Tokens of the newest messages kept as they are beside the summary.
    pub keep_tokens: u64,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self { auto: true, background: true, reserve: None, keep_tokens: 8_000 }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Reserve {
    Tokens(u64),
    Share(String),
}

impl CompactionSettings {
    pub fn validate(&self) -> anyhow::Result<()> {
        if let Some(Reserve::Share(text)) = &self.reserve {
            share(text).with_context(|| format!("compaction.reserve: \"{text}\" is not a share from 1% to 99%"))?;
        }
        Ok(())
    }

    /// The context size, in tokens, from which compaction runs.
    pub fn threshold(&self, window: u64) -> u64 {
        let configured = match &self.reserve {
            Some(Reserve::Tokens(tokens)) => Some(*tokens),
            Some(Reserve::Share(text)) => share(text).map(|s| (window as f64 * s) as u64),
            None => None,
        };
        // A reserve that leaves no room (set for a bigger model) is ignored.
        let reserve = configured.filter(|&r| r < window).unwrap_or_else(|| {
            let min = if window >= 2 * RESERVE_MIN { RESERVE_MIN } else { 0 };
            ((window as f64 * RESERVE_SHARE) as u64).max(min)
        });
        window - reserve
    }
}

/// `"15%"` -> 0.15.
fn share(text: &str) -> Option<f64> {
    let percent: f64 = text.trim().strip_suffix('%')?.trim().parse().ok()?;
    (1.0..100.0).contains(&percent).then_some(percent / 100.0)
}

/// How many tokens before the threshold a background summary starts. Capped at a
/// quarter of the threshold, for small windows.
pub fn lead(threshold: u64) -> u64 {
    LEAD_MAX.min(threshold / 4)
}

/// True if the messages kept beside a ready summary are too big for it to be worth it.
pub fn is_stale(tail_tokens: u64, threshold: u64) -> bool {
    tail_tokens as f64 > threshold as f64 * STALE_TAIL_SHARE
}

// ---------- Sizes and boundaries ----------

/// Rough token count (4 characters per token), on what is sent to the model.
pub fn estimate(messages: &[Message]) -> u64 {
    messages.iter().map(estimate_message).sum()
}

fn estimate_message(message: &Message) -> u64 {
    let chars = match message {
        Message::System { content } | Message::User { content } | Message::Tool { content, .. } => content.len(),
        Message::Assistant { content, reasoning, reasoning_details, tool_calls } => {
            content.as_ref().map_or(0, String::len)
                + reasoning.as_ref().map_or(0, String::len)
                + reasoning_details.iter().map(|d| d.to_string().len()).sum::<usize>()
                + tool_calls.iter().map(|c| c.function.name.len() + c.function.arguments.len()).sum::<usize>()
        }
    };
    // + a few tokens for the role and the separators.
    chars as u64 / 4 + 4
}

fn estimate_text(text: &str) -> u64 {
    text.len() as u64 / 4
}

/// The kept messages, cleaned up like the transcript: outdated reads and repeated
/// calls replaced, long tool outputs clipped. Their reasoning is removed too: it
/// was produced with the full history in front of it.
pub fn tidy(messages: Vec<Message>) -> Vec<Message> {
    transcript::tidy(messages)
}

/// The message that replaces the summarized history.
pub fn checkpoint_message(summary: &str) -> Message {
    Message::user(format!(
        "{CHECKPOINT_OPEN}\n<summary>\n{}\n</summary>\n</conversation-checkpoint>\n\n\
         The earlier conversation was replaced by this summary. Continue from where the conversation stops.",
        summary.trim()
    ))
}

pub fn is_checkpoint(message: &Message) -> bool {
    matches!(message, Message::User { content } if content.starts_with(CHECKPOINT_OPEN))
}

/// Index of the first message that can be summarized: after the system prompt and
/// the previous checkpoint (which is always the second message).
fn first_compactable(messages: &[Message]) -> usize {
    if messages.get(1).is_some_and(is_checkpoint) { 2 } else { 1 }
}

/// Where the kept messages start: the newest whole turns within `keep` tokens, so
/// always on a user message (never on a `tool` message, whose call would be
/// summarized away). If the current turn alone is too big, nothing is kept: the
/// summary carries the request. `None` when there is nothing to summarize.
pub fn split_point(messages: &[Message], keep: u64) -> Option<usize> {
    let first = first_compactable(messages);
    if messages.len() <= first {
        return None;
    }

    let mut start = messages.len();
    let mut total = 0;
    while start > first {
        let next = total + estimate_message(&messages[start - 1]);
        if next > keep {
            break;
        }
        total = next;
        start -= 1;
    }
    let is_user = |m: &Message| matches!(m, Message::User { .. });
    if start == first {
        // Everything fits: keep the last turn only, rather than the whole
        // conversation beside its own summary.
        start = messages.iter().rposition(is_user).filter(|&i| i > first).unwrap_or(messages.len());
    }
    while start < messages.len() && !is_user(&messages[start]) {
        start += 1;
    }
    (start > first).then_some(start)
}

// ---------- The summary request ----------

pub struct Summary {
    pub text: String,
    /// One entry per model call (a retry makes two).
    pub usage: Vec<Usage>,
}

/// Everything a summary needs, owned, so it can run in a background task.
pub struct Job {
    pub client: LlmClient,
    /// The conversation as the agent sends it.
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub effort: Option<String>,
    /// Instructions typed after `/compact`.
    pub instructions: Option<String>,
    /// The largest request the model accepts, if known.
    pub budget: Option<u64>,
}

impl Job {
    pub async fn run(self) -> anyhow::Result<Summary> {
        let prompt = std::fs::read_to_string(PROMPT_FILE).with_context(|| format!("cannot read {PROMPT_FILE}"))?;
        let fits = self
            .budget
            .is_none_or(|budget| estimate(&self.messages) + estimate_text(&prompt) <= budget);
        if fits {
            match self.direct(&prompt).await {
                Err(err) if is_overflow(&err) => {} // estimate too low: shorten
                other => return other,
            }
        }
        self.from_transcript(&prompt).await
    }

    /// The conversation as is + the prompt: reads the prompt cache.
    async fn direct(&self, prompt: &str) -> anyhow::Result<Summary> {
        let update = self.messages.get(1).is_some_and(is_checkpoint);
        let intro = if update { INTRO_UPDATE } else { INTRO_NEW };
        let mut messages = self.messages.clone();
        messages.push(Message::user(self.full_prompt(intro, prompt)));
        self.ask(messages, &self.tools).await
    }

    /// The conversation as a shortened text transcript, without tools.
    async fn from_transcript(&self, prompt: &str) -> anyhow::Result<Summary> {
        let system = self.messages[0].clone();
        let target = self.budget.unwrap_or_else(|| estimate(&self.messages) * 7 / 10);
        let room = target.saturating_sub(estimate(std::slice::from_ref(&system)) + estimate_text(prompt) + 500);
        let text = transcript::render(&self.messages[1..], room)
            .context("the conversation is too long to be summarized, even shortened")?;
        let request = format!(
            "<transcript>\n{text}\n</transcript>\n\n{}",
            self.full_prompt(INTRO_TRANSCRIPT, prompt)
        );
        self.ask(vec![system, Message::user(request)], &[]).await
    }

    fn full_prompt(&self, intro: &str, prompt: &str) -> String {
        let mut text = format!("{intro}\n\n{}", prompt.trim());
        if let Some(instructions) = &self.instructions {
            text.push_str(&format!("\n\nAdditional instructions from the user: {instructions}"));
        }
        text
    }

    /// Sends the request; one retry with a reminder if the reply is not a summary.
    async fn ask(&self, mut messages: Vec<Message>, tools: &[Value]) -> anyhow::Result<Summary> {
        let mut usage = Vec::new();
        for _ in 0..2 {
            let (text, call_usage) = complete(&self.client, &messages, tools, self.effort.as_deref()).await?;
            usage.extend(call_usage);
            if let Some(text) = clean_summary(&text) {
                return Ok(Summary { text, usage });
            }
            if let Some(Message::User { content }) = messages.last_mut() {
                content.push_str(&format!("\n\n{NUDGE}"));
            }
        }
        bail!("the model did not return a summary")
    }
}

/// Reads a whole reply without showing it: its text and its usage.
async fn complete(
    client: &LlmClient,
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
) -> anyhow::Result<(String, Option<Usage>)> {
    let mut stream = client.stream_chat(messages, tools, effort).await?;
    let mut text = String::new();
    while let Some(event) = stream.next_event().await? {
        if let StreamEvent::Content(chunk) = event {
            text.push_str(&chunk);
        }
    }
    Ok((text, stream.finish().meta.usage))
}

/// The summary without any preamble, if the reply has the expected headings.
fn clean_summary(reply: &str) -> Option<String> {
    let start = if reply.starts_with("## ") { 0 } else { reply.find("\n## ")? + 1 };
    Some(reply[start..].trim().to_string())
}

/// True if the provider rejected the request because it is too long.
pub fn is_overflow(err: &anyhow::Error) -> bool {
    const SIGNS: &[&str] = &[
        "context length",
        "context_length",
        "context window",
        "maximum context",
        "too many tokens",
        "too long",
        "reduce the length",
        "exceeds the context",
    ];
    let text = format!("{err:#}").to_lowercase();
    text.contains("http 413") || (text.contains("http 4") && SIGNS.iter().any(|sign| text.contains(sign)))
}

// ---------- Background ----------

/// A summary being written by a task, for the conversation as it was when it
/// started. Dropping it stops the task.
pub struct Background {
    task: JoinHandle<anyhow::Result<Summary>>,
    failed: Arc<AtomicBool>,
    /// Where the messages kept beside the summary start.
    pub keep_from: usize,
    /// Number of messages the summary covers.
    pub covered: usize,
    /// `Conversation::generation` at the start: the summary only applies to it.
    pub generation: u64,
}

impl Background {
    /// `on_done` runs in the task, with the result (to update the status bar).
    pub fn spawn(
        job: Job,
        keep_from: usize,
        generation: u64,
        on_done: impl FnOnce(&anyhow::Result<Summary>) + Send + 'static,
    ) -> Self {
        let covered = job.messages.len();
        let failed = Arc::new(AtomicBool::new(false));
        let flag = failed.clone();
        let task = tokio::spawn(async move {
            let result = job.run().await;
            flag.store(result.is_err(), Ordering::Relaxed);
            on_done(&result);
            result
        });
        Self { task, failed, keep_from, covered, generation }
    }

    /// True once the task has ended with an error.
    pub fn has_failed(&self) -> bool {
        self.task.is_finished() && self.failed.load(Ordering::Relaxed)
    }

    /// Waits for the summary (immediate if it is ready).
    pub async fn wait(&mut self) -> anyhow::Result<Summary> {
        (&mut self.task).await.map_err(|err| anyhow!("summary task: {err}"))?
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCall;

    fn call(id: &str) -> ToolCall {
        ToolCall { id: id.into(), kind: "function".into(), function: Default::default() }
    }

    fn big(chars: usize) -> String {
        "x".repeat(chars)
    }

    #[test]
    fn thresholds() {
        let default = CompactionSettings::default();
        assert_eq!(default.threshold(200_000), 170_000); // 15%
        assert_eq!(default.threshold(64_000), 48_000); // 15% < 16k
        assert_eq!(default.threshold(20_000), 17_000); // too small for the minimum

        let share = CompactionSettings { reserve: Some(Reserve::Share("20%".into())), ..default.clone() };
        assert_eq!(share.threshold(100_000), 80_000);
        let tokens = CompactionSettings { reserve: Some(Reserve::Tokens(500_000)), ..default };
        assert_eq!(tokens.threshold(200_000), 170_000); // leaves no room: ignored

        assert!(CompactionSettings { reserve: Some(Reserve::Share("150%".into())), ..Default::default() }
            .validate()
            .is_err());
    }

    #[test]
    fn split_point_keeps_whole_turns() {
        let messages = vec![
            Message::system("sys"),
            Message::user(big(4_000)),
            Message::assistant(None, vec![call("a")]),
            Message::tool("a", big(40_000)),
            Message::user("next"),
            Message::assistant(None, vec![call("b")]),
            Message::tool("b", big(400)),
            Message::assistant(Some("done".into()), vec![]),
        ];
        // The last turn fits in 200 tokens: it starts at its user message.
        assert_eq!(split_point(&messages, 200), Some(4));
        // The last turn does not fit: nothing is kept, rather than half a turn.
        assert_eq!(split_point(&messages, 50), Some(8));
        // Everything fits: only the last turn is kept.
        assert_eq!(split_point(&messages, 1_000_000), Some(4));
        assert_eq!(split_point(&messages[..1], 100), None);
    }

    #[test]
    fn previous_checkpoint_is_summarized_again() {
        let messages = vec![
            Message::system("sys"),
            checkpoint_message("## Objective\n- x"),
            Message::user("next"),
            Message::assistant(Some("ok".into()), vec![]),
        ];
        assert!(is_checkpoint(&messages[1]));
        assert_eq!(first_compactable(&messages), 2);
        assert_eq!(split_point(&messages, 1_000_000), Some(4));
    }

    #[test]
    fn summary_preamble_is_removed() {
        assert_eq!(clean_summary("Sure!\n## Objective\n- x\n").as_deref(), Some("## Objective\n- x"));
        assert_eq!(clean_summary("## Objective\n- x").as_deref(), Some("## Objective\n- x"));
        assert_eq!(clean_summary("I will read the file first."), None);
    }

    #[test]
    fn overflow_errors_are_recognized() {
        let overflow = anyhow!("HTTP 400 Bad Request: This model's maximum context length is 8192 tokens");
        assert!(is_overflow(&overflow));
        assert!(is_overflow(&anyhow!("HTTP 413 Payload Too Large: ")));
        assert!(!is_overflow(&anyhow!("HTTP 401 Unauthorized: invalid key")));
        assert!(!is_overflow(&anyhow!("cannot reach http://localhost:11434/v1")));
    }
}
