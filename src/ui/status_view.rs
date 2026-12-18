//! Status bar formatting: turns a `Status` into lines of text.
//! Pure functions, nothing is written to the terminal (see `statusbar` for that).

use std::time::Duration;

use super::ansi::{BOLD, CYAN, DIM, GREEN, MAGENTA, RED, RESET, YELLOW};
use crate::config::Backend;
use crate::status::{Phase, Status, SummaryState};

/// Number of lines taken by the bar.
pub const HEIGHT: u16 = 3;
const GAUGE_WIDTH: u64 = 10;

pub fn render(s: &Status, width: usize) -> Vec<String> {
    vec![
        format!("{DIM}{}{RESET}", "─".repeat(width)),
        turn_line(s).render(width),
        session_line(s).render(width),
    ]
}

/// Line 1: the current turn (or the last one).
fn turn_line(s: &Status) -> Line {
    let mut l = Line::default();

    let (label, color) = match s.phase {
        Phase::Ready => ("● ready".to_string(), DIM),
        Phase::Waiting => ("◌ waiting".to_string(), YELLOW),
        Phase::Thinking => ("◐ thinking".to_string(), MAGENTA),
        Phase::Writing => ("◉ writing".to_string(), CYAN),
        Phase::Tool => {
            let tool = s.current_tool.as_deref().unwrap_or("tool");
            (format!("⚙ {tool}"), MAGENTA)
        }
        Phase::Compacting => ("⟳ compacting".to_string(), YELLOW),
        Phase::Done => ("✓ done".to_string(), GREEN),
        Phase::Interrupted => ("■ interrupted".to_string(), YELLOW),
        Phase::Error => ("✗ error".to_string(), RED),
    };
    l.add(format!(" {label}"), color);

    // During a tool, time the tool; otherwise the LLM call.
    let elapsed = match s.phase {
        Phase::Tool => s.tool_started.map(|t| t.elapsed()),
        _ => s.elapsed(),
    };
    if let Some(elapsed) = elapsed {
        l.add(format!(" {}", fmt_duration(elapsed)), DIM);
    }
    if s.step > 1 {
        l.add(format!(" · step {}", s.step), DIM);
    }

    l.sep();
    l.add(s.model(), BOLD);
    if let Some(provider) = &s.last.provider {
        l.add(format!(" via {provider}"), DIM);
    }
    if let Some(effort) = &s.effort {
        l.add(" · effort ", DIM);
        l.add(effort.as_str(), MAGENTA);
    }

    // Context usage
    l.sep();
    l.add("ctx ", DIM);
    match (s.context_used, s.context_limit()) {
        (Some(used), Some(limit)) => {
            let ratio = used as f64 / limit.max(1) as f64;
            let color = match ratio {
                r if r < 0.5 => GREEN,
                r if r < 0.8 => YELLOW,
                _ => RED,
            };
            l.add(format!("{}/{} ", fmt_tokens(used), fmt_tokens(limit)), "");
            l.add(gauge(used, limit), color);
            l.add(format!(" {:.0}%", ratio * 100.0), color);
        }
        (Some(used), None) => l.add(fmt_tokens(used), ""),
        (None, Some(limit)) => l.add(format!("0/{}", fmt_tokens(limit)), ""),
        (None, None) => l.add("?", DIM),
    }

    // Tokens of the last turn
    if let Some(u) = &s.last.usage {
        l.sep();
        l.add("in ", DIM);
        l.add(fmt_tokens(u.prompt()), "");
        l.add(" out ", DIM);
        l.add(fmt_tokens(u.completion()), "");
        if u.reasoning() > 0 {
            l.add(format!(" (incl. {} reasoning)", fmt_tokens(u.reasoning())), DIM);
        }
    } else if s.live_content_chars + s.live_reasoning_chars > 0 {
        let estimated = (s.live_content_chars + s.live_reasoning_chars) / 4;
        l.sep();
        l.add(format!("~{} tokens", fmt_tokens(estimated as u64)), DIM);
    }

    if let Some((tps, estimated)) = s.tokens_per_second() {
        l.sep();
        let approx = if estimated { "~" } else { "" };
        l.add(format!("{approx}{tps:.0} tok/s"), "");
    }

    if let Some(u) = &s.last.usage {
        l.sep();
        l.add("cache ", DIM);
        l.add(format!("{} read", fmt_tokens(u.cached())), "");
        if u.cache_write() > 0 {
            l.add(format!(" · {} written", fmt_tokens(u.cache_write())), "");
        }
        if let Some(cost) = u.cost {
            l.sep();
            l.add(fmt_cost(cost), GREEN);
        }
    }

    if let Some(ttft) = s.time_to_first_token {
        l.sep();
        l.add("1st token ", DIM);
        l.add(fmt_duration(ttft), "");
    }

    if let Some(reason) = &s.last.finish_reason {
        l.sep();
        l.add("finish ", DIM);
        // "length" = reply cut by the token limit
        l.add(reason.as_str(), if reason == "stop" { "" } else { YELLOW });
    }

    l
}

/// Line 2: session totals and provider info.
fn session_line(s: &Status) -> Line {
    let mut l = Line::default();
    let t = &s.session;

    l.add(" Σ session ", DIM);
    l.add(format!("{} req", t.requests), "");
    l.add(" · in ", DIM);
    l.add(fmt_tokens(t.prompt_tokens), "");
    l.add(" · out ", DIM);
    l.add(fmt_tokens(t.completion_tokens), "");
    l.add(" · cache ", DIM);
    l.add(fmt_tokens(t.cached_tokens), "");
    if s.backend == Backend::OpenRouter {
        l.add(" · ", DIM);
        l.add(fmt_cost(t.cost), GREEN);
    }
    match s.summary {
        SummaryState::None => {}
        SummaryState::Writing => {
            l.sep();
            l.add("summary writing…", DIM);
        }
        SummaryState::Ready => {
            l.sep();
            l.add("summary ready", GREEN);
        }
    }

    match s.backend {
        Backend::OpenRouter => {
            if let Some(a) = &s.openrouter_account {
                l.sep();
                match (a.limit_remaining, a.limit) {
                    (Some(remaining), Some(limit)) => {
                        l.add("credits ", DIM);
                        l.add(format!("${remaining:.2}/${limit:.2}"), "");
                    }
                    _ => {
                        l.add("spent ", DIM);
                        l.add(format!("${:.2}", a.usage.unwrap_or(0.0)), "");
                    }
                }
                if let Some(today) = a.usage_daily.filter(|&d| d > 0.0) {
                    l.add(format!(" (today ${today:.2})"), DIM);
                }
                if let (Some(used), Some(limit)) = (a.free_requests_used, a.free_requests_limit) {
                    let color = if used * 10 >= limit * 9 { RED } else { "" };
                    l.add(" · free ", DIM);
                    l.add(format!("{used}/{limit}"), color);
                    l.add(" today", DIM);
                }
            }
        }
        Backend::Ollama => {
            l.sep();
            match &s.ollama_model {
                Some(m) => {
                    let params = m.parameter_size.as_deref().unwrap_or("?");
                    let quant = m.quantization.as_deref().unwrap_or("?");
                    l.add(format!("{params} {quant}"), "");
                    l.add(" · ", DIM);
                    l.add(placement(m.size, m.size_vram), "");
                    l.add(format!(" · {}", fmt_bytes(m.size)), "");
                }
                None => l.add("model not loaded yet", DIM),
            }
        }
        Backend::Other => {}
    }

    l
}

// ---------------------------------------------------------------------------
// A line = a sequence of parts (text, style), truncated to the terminal width.
// Truncating is essential: a line that is too long would wrap and break the bar.

#[derive(Default)]
struct Line {
    parts: Vec<(String, &'static str)>,
}

impl Line {
    fn add(&mut self, text: impl Into<String>, style: &'static str) {
        self.parts.push((text.into(), style));
    }

    fn sep(&mut self) {
        self.add(" │ ", DIM);
    }

    fn render(&self, width: usize) -> String {
        let mut out = String::new();
        let mut used = 0;
        for (text, style) in &self.parts {
            if used >= width {
                break;
            }
            let visible: String = text.chars().take(width - used).collect();
            used += visible.chars().count();
            out.push_str(style);
            out.push_str(&visible);
            out.push_str(RESET);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Number formatting

pub(super) fn fmt_tokens(n: u64) -> String {
    let short = |value: f64, unit: &str| {
        let s = format!("{value:.1}");
        format!("{}{unit}", s.trim_end_matches(".0"))
    };
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => short(n as f64 / 1e3, "k"),
        _ => short(n as f64 / 1e6, "M"),
    }
}

fn fmt_duration(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if secs < 1.0 {
        format!("{}ms", d.as_millis())
    } else if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        format!("{}m{:02}s", d.as_secs() / 60, d.as_secs() % 60)
    }
}

fn fmt_cost(dollars: f64) -> String {
    if dollars == 0.0 {
        "$0".to_string()
    } else if dollars < 0.01 {
        format!("${dollars:.5}")
    } else {
        format!("${dollars:.3}")
    }
}

fn fmt_bytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn gauge(used: u64, limit: u64) -> String {
    let filled = (used * GAUGE_WIDTH).div_ceil(limit.max(1)).min(GAUGE_WIDTH);
    format!(
        "{}{}",
        "█".repeat(filled as usize),
        "░".repeat((GAUGE_WIDTH - filled) as usize)
    )
}

/// Where the Ollama model runs: CPU, GPU or both.
fn placement(size: u64, size_vram: u64) -> String {
    if size_vram == 0 {
        "CPU".to_string()
    } else if size_vram >= size {
        "GPU".to_string()
    } else {
        format!("{}% GPU", size_vram * 100 / size.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(fmt_tokens(238), "238");
        assert_eq!(fmt_tokens(1_200), "1.2k");
        assert_eq!(fmt_tokens(4_000), "4k");
        assert_eq!(fmt_tokens(1_048_576), "1M");
        assert_eq!(fmt_duration(Duration::from_millis(820)), "820ms");
        assert_eq!(fmt_duration(Duration::from_secs(75)), "1m15s");
        assert_eq!(gauge(0, 100), "░░░░░░░░░░");
        assert_eq!(gauge(31, 100), "████░░░░░░");
        assert_eq!(placement(100, 0), "CPU");
        assert_eq!(placement(100, 50), "50% GPU");
    }

    #[test]
    fn line_is_truncated_to_width() {
        let mut l = Line::default();
        l.add("abcdef", BOLD);
        l.add("ghij", "");
        let out = l.render(8);
        assert_eq!(out, format!("{BOLD}abcdef{RESET}gh{RESET}"));
    }
}
