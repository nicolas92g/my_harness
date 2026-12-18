//! The agent: read input -> loop (LLM -> tools -> LLM -> ...) -> repeat.
//!
//! The agent loop, for one user message:
//!
//!   loop {
//!       call the LLM (with the list of tools)
//!       add its reply to the conversation
//!       if it asked for no tool -> done
//!       run each tool, add each result (`tool` message)
//!   }
//!
//! Before each LLM call, the conversation is compacted if it nears the context
//! window (see `compaction`).

use std::time::Duration;

use serde_json::Value;

use crate::compaction::{self, Background, CompactionSettings, Job};
use crate::config::Backend;
use crate::conversation::Conversation;
use crate::effort::EffortOptions;
use crate::input::InputReader;
use crate::session::{self, SavedSession};
use crate::settings::{ModelChoice, Settings};
use crate::llm::{LlmClient, Message, StreamEvent, StreamResult, ToolCall};
use crate::status::{Phase, SummaryState};
use crate::tools::{self, ToolRegistry};
use crate::ui::{self, StatusBar};

/// During a reply, the bar is redrawn regularly (the timer keeps moving).
const STATUS_TICK: Duration = Duration::from_millis(250);
/// Number of sessions offered by /resume and /delete.
const SESSION_LIST_LEN: usize = 10;
const INTERRUPTED: &str = "Interrupted by the user.";

#[derive(Clone, Copy)]
enum Command {
    Quit,
    Help,
    Clear,
    Resume,
    Delete,
    Rename,
    Effort,
    Model,
    Compact,
}

/// Every command, with its names.
const COMMANDS: &[(&[&str], Command)] = &[
    (&["quit", "exit", "q"], Command::Quit),
    (&["help", "h"], Command::Help),
    (&["clear", "cls"], Command::Clear),
    (&["resume", "res", "r"], Command::Resume),
    (&["delete", "del", "d"], Command::Delete),
    (&["rename", "ren", "rn"], Command::Rename),
    (&["effort", "eff"], Command::Effort),
    (&["model", "models", "mod", "m"], Command::Model),
    (&["compact", "cmp"], Command::Compact),
];

/// How a compaction ended.
enum Compacted {
    Applied,
    /// Nothing to compact, or the summary failed: the conversation is unchanged.
    Skipped,
    Interrupted,
}

/// How an LLM call ended.
enum StepOutcome {
    Completed(StreamResult),
    Interrupted,
    Failed(anyhow::Error),
}

pub struct Agent {
    client: LlmClient,
    conversation: Conversation,
    input: InputReader,
    status: StatusBar,
    tools: ToolRegistry,
    /// Tool descriptions sent with every request (computed once).
    tool_definitions: Vec<Value>,
    /// Reasoning effort chosen with /effort (None = model default).
    effort: Option<String>,
    compaction: CompactionSettings,
    /// The summary being written in the background, if any.
    background: Option<Background>,
    /// Failed background summaries since the last compaction.
    background_failures: u32,
    /// The context size the API reported last, and the number of messages it covers.
    measured: Option<(u64, usize)>,
}

impl Agent {
    pub fn new(
        client: LlmClient,
        conversation: Conversation,
        input: InputReader,
        status: StatusBar,
        tools: ToolRegistry,
        compaction: CompactionSettings,
    ) -> Self {
        let tool_definitions = tools.definitions();
        Self {
            client,
            conversation,
            input,
            status,
            tools,
            tool_definitions,
            effort: None,
            compaction,
            background: None,
            background_failures: 0,
            measured: None,
        }
    }


    pub async fn run(&mut self) -> anyhow::Result<()> {
        ui::banner(self.client.model(), self.client.base_url());
        self.refresh_provider_info(true);

        loop {
            // Show the prompt and wait for a line.
            let Some(line) = self.input.next_line().await else { break }; // Ctrl+C / Ctrl+D

            // Only commands are case-insensitive: the message itself is sent as typed.
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((command, arg)) = parse_command(line) {
                match command {
                    Command::Quit => break,
                    Command::Help => ui::help(),
                    Command::Clear => self.clear_command(),
                    Command::Resume => self.resume_command(arg),
                    Command::Delete => self.delete_command(arg),
                    Command::Rename => self.rename_command(arg),
                    Command::Effort => self.effort_command(arg).await,
                    Command::Model => self.model_command(arg).await,
                    Command::Compact => self.compact_command(arg).await,
                }
                continue;
            }

            // Every known command was handled above.
            if let Some(name) = unknown_command(line) {
                ui::info(&format!("[unknown command: {name}] (/help for the list)"));
                continue;
            }

            self.conversation.push(Message::user(line));
            self.respond().await;
        }

        ui::goodbye();
        Ok(())
    }

    /// `/clear`: clears the context.
    fn clear_command(&mut self) {
        self.conversation.clear();
        self.forget_context();
        self.status.update(|s| s.clear_context());
        ui::info("[context cleared]");
    }

    /// `/rename <name>`: renames the current session.
    fn rename_command(&mut self, title: &str) {
        if title.is_empty() {
            ui::info("[usage: /rename <name>]");
        } else if let Err(err) = self.conversation.rename(title) {
            ui::error(&err);
        } else {
            ui::info(&format!("[session renamed: {title}]"));
        }
    }

    /// The sessions offered by /resume and /delete (without the current one),
    /// numbered from 1 in the order of this vector.
    fn listed_sessions(&self) -> Vec<SavedSession> {
        let current = self.conversation.log_path();
        session::list()
            .into_iter()
            .filter(|s| Some(s.path.as_path()) != current)
            .take(SESSION_LIST_LEN)
            .collect()
    }

    /// Picks a session: without an argument, shows the list and returns `None`.
    fn pick_session(&self, command: &str, arg: &str) -> Option<SavedSession> {
        let sessions = self.listed_sessions();
        if arg.is_empty() {
            if sessions.is_empty() {
                ui::info("[no saved sessions]");
                return None;
            }
            let lines: Vec<String> = sessions
                .iter()
                .enumerate()
                .map(|(i, s)| format!("  {}. {}  ({} messages)", i + 1, s.label(), s.messages.len()))
                .collect();
            ui::info(&format!("{}\n\n[{command} <number>]", lines.join("\n")));
            return None;
        }
        let picked = arg.parse::<usize>().ok().and_then(|n| sessions.into_iter().nth(n.wrapping_sub(1)));
        if picked.is_none() {
            ui::info(&format!("[invalid number: {command} for the list]"));
        }
        picked
    }

    /// `/resume` lists the saved sessions, `/resume N` resumes the Nth one.
    fn resume_command(&mut self, arg: &str) {
        let Some(saved) = self.pick_session("/resume", arg) else { return };
        let label = saved.label();
        match self.conversation.resume(saved) {
            Ok(()) => {
                // Files may have changed since that session: they must be read again.
                // The token count will be known after the next reply.
                self.forget_context();
                let count = self.conversation.messages().len() - 1;
                ui::info(&format!("[session resumed: {label} ({count} messages)]"));
            }
            Err(err) => ui::error(&err),
        }
    }

    /// `/delete` lists the sessions, `/delete N` deletes the Nth one.
    /// The current session is never offered.
    fn delete_command(&self, arg: &str) {
        let Some(saved) = self.pick_session("/delete", arg) else { return };
        match std::fs::remove_file(&saved.path) {
            Ok(()) => ui::info(&format!("[session deleted: {}]", saved.label())),
            Err(err) => ui::error(&err.into()),
        }
    }

    /// The agent loop: calls the LLM, runs the tools it asks for, and starts again
    /// until it answers without a tool (or Ctrl+C, or an error). No step limit:
    /// Ctrl+C is the way to stop an agent that goes on too long.
    async fn respond(&mut self) {
        let ticker = self.spawn_status_ticker();
        // One compaction per step at most when the provider says the request is too long.
        let mut overflow_retried = false;

        for step in 1.. {
            if let Compacted::Interrupted = self.compact_if_needed().await {
                ui::interrupted();
                break;
            }
            let (reply, outcome) = self.call_llm(step).await;
            // Text reply (possibly partial): empty => None.
            let text = (!reply.is_empty()).then_some(reply);

            match outcome {
                StepOutcome::Completed(StreamResult { tool_calls, meta, reasoning, reasoning_details }) => {
                    let finish_reason = meta.finish_reason.clone().unwrap_or_else(|| "none".into());
                    // Reasoning is not counted: it is dropped at the next user message.
                    let context = meta.usage.as_ref().map(|u| u.prompt() + u.completion().saturating_sub(u.reasoning()));
                    self.status.update(|s| s.end_turn(Phase::Done, Some(meta)));
                    let finished = tool_calls.is_empty();
                    if finished && text.is_none() {
                        // The last characters of the reasoning often say why.
                        let skip = reasoning.chars().count().saturating_sub(600);
                        let tail: String = reasoning.chars().skip(skip).collect();
                        ui::info(&format!(
                            "[empty reply from the model (finish: {finish_reason}). End of its reasoning: {tail}]"
                        ));
                    }
                    self.conversation.push(
                        Message::assistant(text, tool_calls.clone()).with_reasoning(reasoning, reasoning_details),
                    );
                    self.measured = context.map(|tokens| (tokens, self.conversation.messages().len()));
                    overflow_retried = false;
                    // The provider just cached this conversation: a summary started now reads it.
                    self.maybe_start_background();

                    if finished {
                        break; // final answer: the loop stops
                    }
                    if !self.run_tool_calls(&tool_calls).await {
                        break; // Ctrl+C during a tool
                    }
                }
                StepOutcome::Interrupted => {
                    ui::interrupted();
                    self.status.update(|s| s.end_turn(Phase::Interrupted, None));
                    // Keep the text already received in the context.
                    if text.is_some() {
                        self.conversation.push(Message::assistant(text, vec![]));
                    }
                    break;
                }
                StepOutcome::Failed(err)
                    if text.is_none() && !overflow_retried && compaction::is_overflow(&err) =>
                {
                    overflow_retried = true;
                    ui::info("[the request is too long for the model: compacting]");
                    match self.compact(None).await {
                        Compacted::Applied => continue,
                        Compacted::Interrupted => {
                            ui::interrupted();
                            break;
                        }
                        Compacted::Skipped => {
                            ui::error(&err);
                            self.status.update(|s| s.end_turn(Phase::Error, None));
                            break;
                        }
                    }
                }
                StepOutcome::Failed(err) => {
                    ui::error(&err);
                    self.status.update(|s| s.end_turn(Phase::Error, None));
                    if text.is_some() {
                        self.conversation.push(Message::assistant(text, vec![]));
                    } else {
                        // Nothing received on the first step: remove the question so the
                        // user can ask it again (no effect if tools have run).
                        self.conversation.pop_last_user();
                    }
                    break;
                }
            }
        }

        ticker.abort();
        self.refresh_provider_info(false);
        ui::end_of_turn();
    }

    /// One LLM call: sends the whole conversation + the tools, shows the text as it
    /// streams. Returns the text received (even if interrupted) and the outcome.
    async fn call_llm(&self, step: usize) -> (String, StepOutcome) {
        self.status.update(|s| s.begin_turn(step));

        // `reply` and `view` live outside the streaming future: even if it is
        // interrupted, we keep the text already received and can finish the display.
        let mut view = ui::ReplyView::new();
        let mut reply = String::new();

        let outcome = {
            let streaming = stream_reply(
                &self.client,
                self.conversation.messages(),
                &self.tool_definitions,
                self.effort.as_deref(),
                &mut reply,
                &mut view,
                &self.status,
            );

            // Race between the reply and Ctrl+C: the first to finish wins.
            // The loser is dropped => if it is the stream, the HTTP connection is closed.
            tokio::select! {
                result = streaming => match result {
                    Ok(result) => StepOutcome::Completed(result),
                    Err(err) => StepOutcome::Failed(err),
                },
                _ = tokio::signal::ctrl_c() => StepOutcome::Interrupted,
            }
        };

        view.finish();
        (reply, outcome)
    }

    /// Runs the requested tools, one by one, and adds each result to the
    /// conversation. Returns `false` if the user interrupted.
    async fn run_tool_calls(&mut self, calls: &[ToolCall]) -> bool {
        for call in calls {
            let name = &call.function.name;
            let is_todo = name == tools::TODO_WRITE;
            // The list is shown in full once updated: its JSON arguments would only be noise.
            ui::tool_call(name, if is_todo { "" } else { &call.function.arguments });
            self.status.update(|s| s.begin_tool(name));

            let output = tokio::select! {
                output = self.tools.call(name, &call.function.arguments) => Some(output),
                _ = tokio::signal::ctrl_c() => None,
            };

            match output {
                Some(output) => {
                    if is_todo && !output.starts_with("Error") {
                        ui::todo_list(&output);
                    } else {
                        ui::tool_result_preview(&output);
                    }
                    self.conversation.push(Message::tool(&call.id, output));
                }
                None => {
                    ui::interrupted();
                    // The remaining calls still need a reply.
                    self.conversation.answer_pending_tool_calls(INTERRUPTED);
                    self.status.update(|s| s.phase = Phase::Interrupted);
                    return false;
                }
            }
        }
        true
    }

    // ---------- Compaction ----------

    /// `/compact [focus]`: summarizes the conversation now. What is typed after the
    /// command tells the summary what to focus on.
    async fn compact_command(&mut self, arg: &str) {
        let ticker = self.spawn_status_ticker();
        let instructions = (!arg.is_empty()).then_some(arg);
        if let Compacted::Interrupted = self.compact(instructions).await {
            ui::interrupted();
        }
        ticker.abort();
    }

    /// After /clear or /resume: what was known about the previous context is wrong.
    fn forget_context(&mut self) {
        self.tools.forget_reads();
        self.tools.todos().restore(self.conversation.messages());
        self.background = None;
        self.background_failures = 0;
        self.measured = None;
        self.status.update(|s| {
            s.clear_context();
            s.summary = SummaryState::None;
        });
    }

    /// Estimated size of the next request: the size the API reported last, plus
    /// the messages added since (everything, if nothing was reported).
    fn context_estimate(&self) -> u64 {
        let messages = self.conversation.messages();
        match self.measured {
            Some((tokens, len)) if len <= messages.len() => tokens + compaction::estimate(&messages[len..]),
            _ => {
                let tools: usize = self.tool_definitions.iter().map(|t| t.to_string().len()).sum();
                compaction::estimate(messages) + tools as u64 / 4
            }
        }
    }

    /// The context size from which compaction runs, if the window is known.
    fn threshold(&self) -> Option<u64> {
        let window = self.status.read(|s| s.context_limit())?;
        Some(self.compaction.threshold(window))
    }

    /// A summary of the conversation as it is now, as the agent would send it.
    fn job(&self, instructions: Option<&str>) -> Job {
        let window = self.status.read(|s| s.context_limit());
        Job {
            client: self.client.clone(),
            messages: self.conversation.messages().to_vec(),
            tools: self.tool_definitions.clone(),
            effort: self.effort.clone(),
            instructions: instructions.map(str::to_string),
            budget: window.map(|w| w.saturating_sub(compaction::SUMMARY_ROOM)),
        }
    }

    /// Before an LLM call: compacts if the context reached the threshold.
    async fn compact_if_needed(&mut self) -> Compacted {
        if !self.compaction.auto {
            return Compacted::Skipped;
        }
        let Some(threshold) = self.threshold() else { return Compacted::Skipped };
        if self.context_estimate() < threshold {
            return Compacted::Skipped;
        }
        ui::info("[context nearly full: compacting]");
        self.compact(None).await
    }

    /// After an LLM call: starts a background summary once the context is within
    /// `lead` of the threshold. Not on Ollama: it runs one request at a time.
    fn maybe_start_background(&mut self) {
        let enabled = self.compaction.auto && self.compaction.background && self.client.backend() != Backend::Ollama;
        if let Some(background) = &self.background {
            if !background.has_failed() {
                return; // still writing, or ready
            }
            self.background = None;
            self.background_failures += 1;
        }
        if !enabled || self.background_failures >= compaction::MAX_BACKGROUND_FAILURES {
            return;
        }
        let Some(threshold) = self.threshold() else { return };
        let used = self.context_estimate();
        // Past the threshold, the next step compacts and waits anyway.
        if used + compaction::lead(threshold) < threshold || used >= threshold {
            return;
        }
        // Called before the tools run: the calls of the last reply have no results
        // yet, and the API rejects that. Stopping before that reply also sends the
        // exact request the provider just cached. The reply is kept beside the summary.
        let messages = self.conversation.messages();
        let covered = match messages.last() {
            Some(Message::Assistant { tool_calls, .. }) if !tool_calls.is_empty() => messages.len() - 1,
            _ => messages.len(),
        };
        let Some(keep_from) = compaction::split_point(&messages[..covered], self.compaction.keep_tokens) else {
            return;
        };
        let mut job = self.job(None);
        job.messages.truncate(covered);

        let status = self.status.clone();
        let on_done = move |result: &anyhow::Result<compaction::Summary>| {
            status.update(|s| match result {
                Ok(summary) => {
                    summary.usage.iter().for_each(|usage| s.add_usage(usage));
                    s.summary = SummaryState::Ready;
                }
                Err(_) => s.summary = SummaryState::None,
            });
        };
        let generation = self.conversation.generation();
        self.background = Some(Background::spawn(job, keep_from, generation, on_done));
        self.status.update(|s| s.summary = SummaryState::Writing);
    }

    /// True if the background summary still describes this conversation, and the
    /// messages to keep beside it are not too big.
    fn background_usable(&self, background: &Background) -> bool {
        let messages = self.conversation.messages();
        background.generation == self.conversation.generation()
            && background.covered <= messages.len()
            && self.threshold().is_none_or(|threshold| {
                !compaction::is_stale(compaction::estimate(&messages[background.keep_from..]), threshold)
            })
    }

    /// Compacts now: with the background summary when it can be used (waiting for
    /// it if it is still being written), otherwise by asking for one. Ctrl+C stops
    /// the wait.
    async fn compact(&mut self, instructions: Option<&str>) -> Compacted {
        let before = self.context_estimate();
        self.status.update(|s| s.begin_compaction());

        // A background summary was written without these instructions: not used.
        let mut ready = None;
        if let Some(mut background) = self.background.take()
            && instructions.is_none()
            && self.background_usable(&background)
        {
            let waited = tokio::select! {
                result = background.wait() => Some(result),
                _ = tokio::signal::ctrl_c() => None,
            };
            match waited {
                None => {
                    self.background = Some(background); // keeps writing
                    self.status.update(|s| s.end_compaction(Phase::Interrupted));
                    return Compacted::Interrupted;
                }
                Some(Ok(summary)) => ready = Some((summary, background.keep_from)),
                Some(Err(err)) => {
                    self.background_failures += 1;
                    ui::info(&format!("[background summary failed: {err:#}]"));
                }
            }
        }
        self.status.update(|s| s.summary = SummaryState::None);

        let (summary, keep_from) = match ready {
            Some(ready) => ready,
            None => {
                let Some(keep_from) = compaction::split_point(self.conversation.messages(), self.compaction.keep_tokens)
                else {
                    self.status.update(|s| s.end_compaction(Phase::Ready));
                    ui::info("[nothing to compact]");
                    return Compacted::Skipped;
                };
                let job = self.job(instructions);
                let result = tokio::select! {
                    result = job.run() => Some(result),
                    _ = tokio::signal::ctrl_c() => None,
                };
                match result {
                    None => {
                        self.status.update(|s| s.end_compaction(Phase::Interrupted));
                        return Compacted::Interrupted;
                    }
                    Some(Err(err)) => {
                        self.status.update(|s| s.end_compaction(Phase::Error));
                        ui::error(&err.context("compaction failed"));
                        return Compacted::Skipped;
                    }
                    Some(Ok(summary)) => {
                        self.status.update(|s| summary.usage.iter().for_each(|usage| s.add_usage(usage)));
                        (summary, keep_from)
                    }
                }
            }
        };

        // The todo_write calls are summarized away: the current list goes with the summary.
        let text = match self.tools.todos().section() {
            Some(todos) => format!("{}\n\n{todos}", summary.text),
            None => summary.text,
        };
        self.conversation.apply_checkpoint(&text, keep_from);
        self.background_failures = 0;
        // The file contents read so far are gone from the context: read them again
        // before editing.
        self.tools.forget_reads();
        self.measured = None;
        let after = self.context_estimate();
        self.status.update(|s| {
            s.context_used = Some(after);
            s.end_compaction(Phase::Done);
        });
        ui::compacted(before, after);
        Compacted::Applied
    }

    /// `/effort`: shows the level and the possible levels.
    /// `/effort <level>`: changes it. `/effort default`: back to the model default.
    async fn effort_command(&mut self, arg: &str) {
        // Levels are lowercase ("high"), but "/effort HIGH" should work too.
        let arg = arg.to_ascii_lowercase();
        let level = (!arg.is_empty()).then_some(arg.as_str());
        let options = self.effort_options().await;

        match level {
            None => {}
            Some("default") => self.effort = None,
            Some(level) => match options.validate(level) {
                Ok(()) => self.effort = Some(level.to_string()),
                Err(reason) => {
                    ui::info(&format!("[{reason}]"));
                    return;
                }
            },
        }

        let effort = self.effort.clone();
        self.status.update(|s| s.effort = effort);
        ui::effort_info(self.effort.as_deref(), &options);
    }

    /// What the provider says about the reasoning levels of the configured model.
    async fn effort_options(&self) -> EffortOptions {
        match self.client.backend() {
            Backend::OpenRouter => {
                // The model list is normally already loaded (at startup).
                if self.status.read(|s| s.openrouter_models.is_empty())
                    && let Ok(models) = self.client.openrouter_models().await
                {
                    self.status.update(|s| s.openrouter_models = models);
                }
                let model = self.client.model();
                let info = self.status.read(|s| s.openrouter_models.get(model).cloned());
                EffortOptions::from_openrouter(info.as_ref(), model)
            }
            Backend::Ollama => match self.client.ollama_capabilities().await {
                Ok(capabilities) => EffortOptions::from_ollama(&capabilities),
                Err(_) => EffortOptions::unknown(),
            },
            Backend::Other => EffortOptions::unknown(),
        }
    }


    /// Redraws the bar at a regular interval, even when no token arrives
    /// (e.g. while waiting for the first token).
    fn spawn_status_ticker(&self) -> tokio::task::JoinHandle<()> {
        let status = self.status.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(STATUS_TICK).await;
                status.update(|_| {});
            }
        })
    }

    /// `/model` lists the models of `settings.json`, `/model N` (or `/model <name>`)
    /// switches to one. The file is read again every time: it may have been edited.
    async fn model_command(&mut self, arg: &str) {
        let settings = match Settings::load() {
            Ok(settings) => settings,
            Err(err) => return ui::error(&err),
        };
        self.compaction = settings.compaction.clone();
        let current = settings
            .models
            .iter()
            .position(|m| m.base_url == self.client.base_url() && m.model == self.client.model());

        if arg.is_empty() {
            let details = self.model_details(&settings.models).await;
            return ui::model_list(&settings.models, &details, current);
        }
        let picked = match arg.parse::<usize>() {
            Ok(n) => settings.models.get(n.wrapping_sub(1)),
            Err(_) => settings.models.iter().find(|m| m.model.eq_ignore_ascii_case(arg)),
        };
        match picked {
            Some(choice) => self.switch_model(choice),
            None => ui::info("[unknown model: /model for the list]"),
        }
    }

    /// Price and context size of each OpenRouter model: one list for all models,
    /// fetched once and kept in the status (even when the current model is not an
    /// OpenRouter one). Other providers get no details.
    async fn model_details(&self, models: &[ModelChoice]) -> Vec<ui::ModelDetails> {
        let is_openrouter = |m: &&ModelChoice| Backend::detect(&m.base_url) == Backend::OpenRouter;
        if let Some(choice) = models.iter().find(is_openrouter)
            && self.status.read(|s| s.openrouter_models.is_empty())
            && let Ok(list) = LlmClient::new(choice).openrouter_models().await
        {
            self.status.update(|s| s.openrouter_models = list);
        }

        self.status.read(|s| {
            models
                .iter()
                .map(|choice| match is_openrouter(&choice) {
                    true => {
                        let info = s.openrouter_models.get(&choice.model);
                        ui::ModelDetails {
                            pricing: info.and_then(|i| i.pricing),
                            context: info.and_then(|i| i.context_length),
                        }
                    }
                    false => ui::ModelDetails::default(),
                })
                .collect()
        })
    }

    fn switch_model(&mut self, choice: &ModelChoice) {
        self.client.switch_model(choice);
        // Effort levels depend on the model: back to its default.
        self.effort = None;
        let (backend, model) = (self.client.backend(), choice.model.clone());
        self.status.update(|s| s.switch_model(backend, &model));
        self.refresh_provider_info(true);
        ui::info(&format!("[model: {} ({})]", choice.model, choice.provider));
    }

    /// Fetches the provider info in the background (credits, loaded model...), so
    /// the user never waits. Errors are ignored: the bar will just show less info.
    fn refresh_provider_info(&self, with_model_list: bool) {
        let client = self.client.clone();
        let status = self.status.clone();

        tokio::spawn(async move {
            match client.backend() {
                Backend::OpenRouter => {
                    if with_model_list && let Ok(models) = client.openrouter_models().await {
                        status.update(|s| s.openrouter_models = models);
                    }
                    if let Ok(account) = client.openrouter_account().await {
                        status.update(|s| s.openrouter_account = Some(account));
                    }
                }
                Backend::Ollama => {
                    // None = model not loaded (yet): keep the last known info.
                    if let Ok(Some(model)) = client.ollama_loaded_model().await {
                        status.update(|s| s.ollama_model = Some(model));
                    }
                }
                Backend::Other => {}
            }
        });
    }
}

/// The typed command and its argument, or `None` if `line` is not a known one.
fn parse_command(line: &str) -> Option<(Command, &str)> {
    COMMANDS.iter().find_map(|&(names, command)| Some((command, command_arg(line, names)?)))
}

/// `command_arg("/delete 2", &["delete"])` returns `Some("2")`.
/// The name must match exactly, ignoring case: `/rename` does not match the `r`
/// alias, but `/Resume` matches `resume`. The argument keeps its case.
fn command_arg<'a>(line: &'a str, commands: &[&str]) -> Option<&'a str> {
    let command = line.strip_prefix('/')?;
    let (name, arg) = command.split_once(char::is_whitespace).unwrap_or((command, ""));
    commands.iter().any(|c| c.eq_ignore_ascii_case(name)).then(|| arg.trim())
}

/// The name of what looks like a mistyped command (`/fo bar` -> `/fo`).
/// A path such as `/etc/hosts what is this?` is a message, not a command.
fn unknown_command(line: &str) -> Option<&str> {
    let first = line.split_whitespace().next()?;
    let name = first.strip_prefix('/')?;
    (!name.is_empty() && !name.contains('/')).then_some(first)
}

/// Reads the stream event by event, shows the text and accumulates it in `reply`.
async fn stream_reply(
    client: &LlmClient,
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
    reply: &mut String,
    view: &mut ui::ReplyView,
    status: &StatusBar,
) -> anyhow::Result<StreamResult> {
    let mut stream = client.stream_chat(messages, tools, effort).await?;

    while let Some(event) = stream.next_event().await? {
        match event {
            StreamEvent::Reasoning(text) => {
                view.push_reasoning(&text);
                let chars = text.chars().count();
                status.update_throttled(|s| s.on_reasoning(chars));
            }
            StreamEvent::Content(text) => {
                view.push(&text);
                reply.push_str(&text);
                let chars = text.chars().count();
                status.update_throttled(|s| s.on_content(chars));
            }
            StreamEvent::ToolCallStarted => {
                view.end_thinking();
                status.update_throttled(|s| s.on_content(0));
            }
        }
    }
    Ok(stream.finish())
}


#[cfg(test)]
mod tests {
    use super::{command_arg, unknown_command};

    #[test]
    fn command_names_are_matched_exactly() {
        let resume = ["resume", "res", "r"];
        assert_eq!(command_arg("/r 2", &resume), Some("2"));
        assert_eq!(command_arg("/resume", &resume), Some(""));
        assert_eq!(command_arg("/rename title", &resume), None);
        assert_eq!(command_arg("resume", &resume), None);
    }

    #[test]
    fn commands_ignore_case_but_arguments_keep_it() {
        assert_eq!(command_arg("/Rename My Title", &["rename"]), Some("My Title"));
        assert_eq!(command_arg("/resume\t2", &["resume"]), Some("2"));
    }

    #[test]
    fn paths_are_not_unknown_commands() {
        assert_eq!(unknown_command("/fo bar"), Some("/fo"));
        assert_eq!(unknown_command("/etc/hosts what is this?"), None);
        assert_eq!(unknown_command("/"), None);
        assert_eq!(unknown_command("hello /fo"), None);
    }
}
