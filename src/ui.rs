//! All terminal output lives here (ANSI colors, no dependency).

mod ansi;
mod markdown;
mod status_view;
mod statusbar;
mod thinking;

use std::io::Write;

use ansi::{BOLD, CYAN, DIM, GREEN, MAGENTA, RED, RESET, YELLOW};
use markdown::MarkdownRenderer;
use thinking::ThinkingView;

use crate::effort::{EffortOptions, Levels};
pub use statusbar::StatusBar;

fn flush() {
    let _ = std::io::stdout().flush();
}

pub fn banner(model: &str, base_url: &str) {
    println!();
    println!("  {BOLD}{CYAN}my_harness{RESET} {DIM}— {model} @ {base_url}{RESET}");
    println!("  {DIM}/help for the list of commands{RESET}");
    println!();
}

/// Reply to `/help`.
pub fn help() {
    const COMMANDS: &[(&str, &str)] = &[
        ("/help", "show this help"),
        ("/clear", "clear the context (new session)"),
        ("/model [number]", "list the models of settings.json, or switch"),
        ("/effort [level]", "show or set the reasoning effort"),
        ("/compact [focus]", "summarize the conversation to free the context"),
        ("/resume [number]", "list the sessions, or resume one"),
        ("/rename <name>", "name the current session"),
        ("/delete [number]", "list the sessions, or delete one"),
        ("/quit, Ctrl+D", "quit"),
        ("Ctrl+C", "interrupt a reply"),
    ];
    for (command, description) in COMMANDS {
        println!("  {BOLD}{command:<18}{RESET} {DIM}{description}{RESET}");
    }
}

/// Reply to `/effort`: current level and possible levels for the model.
pub fn effort_info(current: Option<&str>, options: &EffortOptions) {
    let default = options.default.as_deref();
    match (current, default) {
        (Some(level), Some(d)) => {
            println!("Reasoning: {BOLD}{MAGENTA}{level}{RESET}{DIM} (model default: {d}){RESET}")
        }
        (Some(level), None) => println!("Reasoning: {BOLD}{MAGENTA}{level}{RESET}"),
        (None, Some(d)) => println!("Reasoning: {BOLD}model default{RESET}{DIM} ({d}){RESET}"),
        (None, None) => println!("Reasoning: {BOLD}model default{RESET}"),
    }
    match &options.levels {
        Levels::Announced(levels) => {
            println!("Levels announced for this model: {}", levels.join(", "));
        }
        Levels::Standard(levels) => {
            println!("Standard levels (not specified by the provider): {}", levels.join(", "));
        }
        Levels::Unsupported => println!("{YELLOW}This model does not support a reasoning setting.{RESET}"),
    }
    if let Some(note) = &options.note {
        println!("{DIM}{note}{RESET}");
    }
    if options.levels != Levels::Unsupported {
        println!("{DIM}Change: /effort <level> | back to default: /effort default{RESET}");
    }
    println!();
}

/// Reply to `/model`: the models of `settings.json`, grouped by provider.
/// What `/model` shows next to a model, when the provider tells it.
#[derive(Default)]
pub struct ModelDetails {
    pub pricing: Option<crate::llm::Pricing>,
    pub context: Option<u64>,
}

/// `details[i]` describes `models[i]`.
pub fn model_list(models: &[crate::settings::ModelChoice], details: &[ModelDetails], current: Option<usize>) {
    if models.is_empty() {
        return info("[settings.json lists no models]");
    }
    let mut provider = "";
    for (i, choice) in models.iter().enumerate() {
        if choice.provider != provider {
            provider = &choice.provider;
            println!("  {DIM}{provider}{RESET}");
        }
        let marker = if Some(i) == current { format!("{GREEN}●{RESET}") } else { " ".to_string() };
        let detail = details.get(i);
        let context = match detail.and_then(|d| d.context) {
            Some(tokens) => format!("  {DIM}{} ctx{RESET}", status_view::fmt_tokens(tokens)),
            None => String::new(),
        };
        let price = match detail.and_then(|d| d.pricing) {
            Some(p) if p.is_free() => format!("  {GREEN}free{RESET}"),
            Some(p) => format!(
                "  {DIM}{} in · {} out /1M tokens{RESET}",
                fmt_price(p.prompt * 1e6),
                fmt_price(p.completion * 1e6)
            ),
            None => String::new(),
        };
        println!("  {marker} {:>2}. {}{context}{price}", i + 1, choice.model);
    }
    println!("{DIM}/model <number> or /model <name> to switch{RESET}\n");
}

/// `$0.15`, `$12`, `$0.0375`: enough digits to tell cheap models apart.
fn fmt_price(dollars: f64) -> String {
    if dollars == 0.0 {
        return "$0".to_string();
    }
    let text = if dollars >= 1.0 { format!("{dollars:.2}") } else { format!("{dollars:.4}") };
    let text = text.trim_end_matches('0').trim_end_matches('.');
    format!("${text}")
}

/// A tool call: its name and arguments.
pub fn tool_call(name: &str, arguments: &str) {
    println!("{MAGENTA}⚙ {name}{RESET} {DIM}{arguments}{RESET}");
}

/// The prompt without colors, and its displayed version (same width).
pub const PROMPT: &str = "you › ";

pub fn styled_prompt() -> String {
    format!("{BOLD}{GREEN}you ›{RESET} ")
}

/// Display of an LLM reply while it streams, rendered as Markdown.
///
/// The `agent ›` prefix is only shown on the first text received: an agent loop
/// step that only calls tools shows nothing.
///
/// Until then, the reasoning is previewed live, and erased when the answer (or a
/// tool call) starts.
pub struct ReplyView {
    markdown: MarkdownRenderer,
    thinking: ThinkingView,
    started: bool,
    ends_with_newline: bool,
}

impl ReplyView {
    pub fn new() -> Self {
        Self {
            markdown: MarkdownRenderer::new(),
            thinking: ThinkingView::new(),
            started: false,
            ends_with_newline: false,
        }
    }

    /// Shows reasoning while the answer has not started yet.
    pub fn push_reasoning(&mut self, delta: &str) {
        if !self.started {
            self.thinking.push(delta);
        }
    }

    /// Erases the reasoning preview (e.g. the model starts a tool call).
    pub fn end_thinking(&mut self) {
        self.thinking.clear();
    }

    /// Shows a piece of the reply as soon as it arrives (that is the "stream" effect).
    pub fn push(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if !self.started {
            self.thinking.clear();
            self.started = true;
            print!("{BOLD}{CYAN}agent ›{RESET} ");
        }
        print!("{}", self.markdown.push(delta));
        flush();
        self.ends_with_newline = delta.ends_with('\n');
    }

    /// End of the reply (complete or interrupted): flushes the renderer and ends the line.
    pub fn finish(mut self) {
        self.thinking.clear();
        if !self.started {
            return;
        }
        print!("{}", self.markdown.finish());
        if !self.ends_with_newline {
            println!();
        }
        flush();
    }
}

/// Preview of a tool result during the agent loop: the first lines only
/// (the LLM gets everything).
pub fn tool_result_preview(output: &str) {
    const PREVIEW_LINES: usize = 3;
    const PREVIEW_WIDTH: usize = 110;

    let lines: Vec<&str> = output.lines().filter(|l| !l.trim().is_empty()).collect();
    for line in lines.iter().take(PREVIEW_LINES) {
        let short: String = line.chars().take(PREVIEW_WIDTH).collect();
        let ellipsis = if line.chars().count() > PREVIEW_WIDTH { "…" } else { "" };
        println!("{DIM}│ {short}{ellipsis}{RESET}");
    }
    let hidden = lines.len().saturating_sub(PREVIEW_LINES);
    let more = if hidden > 0 { format!("+{hidden} lines · ") } else { String::new() };
    let chars = output.chars().count();
    println!("{DIM}└ {more}{chars} characters ≈ {} tokens{RESET}", chars.div_ceil(4));
}

/// The task list after a todo_write call, in full.
pub fn todo_list(list: &str) {
    for line in list.lines() {
        let line = match line.split_at_checked(3) {
            Some(("[x]", rest)) => format!("{DIM}✔{rest}{RESET}"),
            Some(("[>]", rest)) => format!("{BOLD}▶{rest}{RESET}"),
            Some(("[ ]", rest)) => format!("○{rest}"),
            _ => format!("{DIM}{line}{RESET}"),
        };
        println!("  {line}");
    }
}

pub fn interrupted() {
    println!("{YELLOW}[reply interrupted]{RESET}");
}

/// Blank line between two exchanges.
pub fn end_of_turn() {
    println!();
}

pub fn info(text: &str) {
    println!("{DIM}{text}{RESET}\n");
}

/// After a compaction: the context size before and after.
pub fn compacted(before: u64, after: u64) {
    info(&format!(
        "[context compacted: ~{} → ~{} tokens]",
        status_view::fmt_tokens(before),
        status_view::fmt_tokens(after)
    ));
}

pub fn error(err: &anyhow::Error) {
    println!("{RED}Error: {err:#}{RESET}\n");
}

pub fn goodbye() {
    println!("\n{DIM}Bye!{RESET}");
}

#[cfg(test)]
mod tests {
    use super::fmt_price;

    #[test]
    fn prices() {
        assert_eq!(fmt_price(0.0), "$0");
        assert_eq!(fmt_price(0.15), "$0.15");
        assert_eq!(fmt_price(0.0375), "$0.0375");
        assert_eq!(fmt_price(10.0), "$10");
        assert_eq!(fmt_price(2.5), "$2.5");
    }
}
