//! Everything we know about the agent's state: the current turn, the session
//! totals, the provider info. Pure state, no display (see `ui::status_view`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::config::Backend;
use crate::llm::{ModelInfo, OllamaLoadedModel, OpenRouterAccount, ResponseMeta, Usage};

/// Where the current reply stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Ready,
    /// Request sent, nothing received yet.
    Waiting,
    Thinking,
    Writing,
    /// A tool is running (see `Status::current_tool`).
    Tool,
    /// The conversation is being summarized (the agent waits for it).
    Compacting,
    Done,
    Interrupted,
    Error,
}

/// The summary written in the background (see `compaction::Background`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryState {
    None,
    Writing,
    Ready,
}

/// Totals over the whole session.
#[derive(Debug, Default)]
pub struct SessionTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cost: f64,
}

pub struct Status {
    pub backend: Backend,
    pub configured_model: String,
    /// Reasoning effort chosen with /effort (None = model default).
    pub effort: Option<String>,

    // ----- Current turn / last turn -----
    pub phase: Phase,
    /// Number of the LLM call within the agent loop (1, 2, 3...).
    pub step: usize,
    pub current_tool: Option<String>,
    pub tool_started: Option<Instant>,
    pub turn_started: Option<Instant>,
    pub time_to_first_token: Option<Duration>,
    pub turn_duration: Option<Duration>,
    /// Characters received during the stream (to estimate the live speed).
    pub live_content_chars: usize,
    pub live_reasoning_chars: usize,
    pub last: ResponseMeta,

    /// Tokens taken by the conversation in the context window.
    pub context_used: Option<u64>,
    pub summary: SummaryState,

    pub session: SessionTotals,

    // ----- Provider info (fetched in the background) -----
    pub openrouter_models: HashMap<String, ModelInfo>,
    pub openrouter_account: Option<OpenRouterAccount>,
    pub ollama_model: Option<OllamaLoadedModel>,
}

impl Status {
    pub fn new(backend: Backend, configured_model: &str) -> Self {
        Self {
            backend,
            configured_model: configured_model.to_string(),
            effort: None,
            phase: Phase::Ready,
            step: 0,
            current_tool: None,
            tool_started: None,
            turn_started: None,
            time_to_first_token: None,
            turn_duration: None,
            live_content_chars: 0,
            live_reasoning_chars: 0,
            last: ResponseMeta::default(),
            context_used: None,
            summary: SummaryState::None,
            session: SessionTotals::default(),
            openrouter_models: HashMap::new(),
            openrouter_account: None,
            ollama_model: None,
        }
    }

    /// Start of an LLM call (`step` = its number within the agent loop).
    pub fn begin_turn(&mut self, step: usize) {
        self.step = step;
        self.current_tool = None;
        self.phase = Phase::Waiting;
        self.turn_started = Some(Instant::now());
        self.time_to_first_token = None;
        self.turn_duration = None;
        self.live_content_chars = 0;
        self.live_reasoning_chars = 0;
        self.last = ResponseMeta::default();
    }

    pub fn on_reasoning(&mut self, chars: usize) {
        self.mark_first_token();
        self.phase = Phase::Thinking;
        self.live_reasoning_chars += chars;
    }

    pub fn on_content(&mut self, chars: usize) {
        self.mark_first_token();
        self.phase = Phase::Writing;
        self.live_content_chars += chars;
    }

    pub fn begin_tool(&mut self, name: &str) {
        self.phase = Phase::Tool;
        self.current_tool = Some(name.to_string());
        self.tool_started = Some(Instant::now());
    }

    /// The agent waits for a summary.
    pub fn begin_compaction(&mut self) {
        self.phase = Phase::Compacting;
        self.current_tool = None;
        self.turn_started = Some(Instant::now());
        self.time_to_first_token = None;
        self.turn_duration = None;
    }

    pub fn end_compaction(&mut self, phase: Phase) {
        self.phase = phase;
        self.turn_duration = self.turn_started.map(|t| t.elapsed());
    }

    /// Adds a request to the session totals (also used for summaries, which do
    /// not change the context of the agent).
    pub fn add_usage(&mut self, usage: &Usage) {
        self.session.requests += 1;
        self.session.prompt_tokens += usage.prompt();
        self.session.completion_tokens += usage.completion();
        self.session.cached_tokens += usage.cached();
        self.session.cost += usage.cost.unwrap_or(0.0);
    }

    fn mark_first_token(&mut self) {
        if self.time_to_first_token.is_none() {
            self.time_to_first_token = self.turn_started.map(|t| t.elapsed());
        }
    }

    /// End of the turn. `meta` is only available if the stream completed.
    pub fn end_turn(&mut self, phase: Phase, meta: Option<ResponseMeta>) {
        self.phase = phase;
        self.turn_duration = self.turn_started.map(|t| t.elapsed());

        let Some(meta) = meta else { return };
        if let Some(usage) = &meta.usage {
            self.add_usage(usage);

            // Reasoning is dropped once the user sends the next message, so it is
            // not counted as part of the context.
            let kept = usage.completion().saturating_sub(usage.reasoning());
            self.context_used = Some(usage.prompt() + kept);
        }
        self.last = meta;
    }

    /// Another model was selected with /model: forget what belonged to the old one.
    /// `context_used` is kept: the conversation is the same (the count is only
    /// approximate until the next reply, tokenizers differ).
    pub fn switch_model(&mut self, backend: Backend, model: &str) {
        self.backend = backend;
        self.configured_model = model.to_string();
        self.effort = None;
        self.last = ResponseMeta::default();
        self.openrouter_account = None;
        self.ollama_model = None;
    }

    pub fn clear_context(&mut self) {
        self.context_used = None;
    }

    /// Turn duration: frozen if finished, otherwise still running.
    pub fn elapsed(&self) -> Option<Duration> {
        self.turn_duration.or_else(|| self.turn_started.map(|t| t.elapsed()))
    }

    /// Model actually used (or the configured one, before the first reply).
    pub fn model(&self) -> &str {
        self.last.model.as_deref().unwrap_or(&self.configured_model)
    }

    /// Maximum context size, if known.
    pub fn context_limit(&self) -> Option<u64> {
        match self.backend {
            Backend::Ollama => self.ollama_model.as_ref()?.context_length,
            _ => {
                let limits = self
                    .openrouter_models
                    .get(self.model())
                    .or_else(|| self.openrouter_models.get(&self.configured_model))?;
                limits.context_length
            }
        }
    }

    /// Generation speed in tokens/s, and `true` if it is an estimate.
    pub fn tokens_per_second(&self) -> Option<(f64, bool)> {
        let generating = self.elapsed()?.checked_sub(self.time_to_first_token?)?;
        let seconds = generating.as_secs_f64();
        if seconds < 0.05 {
            return None;
        }
        match &self.last.usage {
            Some(usage) => Some((usage.completion() as f64 / seconds, false)),
            None => {
                // Live: ~4 characters per token, the usual approximation.
                let chars = self.live_content_chars + self.live_reasoning_chars;
                Some((chars as f64 / 4.0 / seconds, true))
            }
        }
    }
}
