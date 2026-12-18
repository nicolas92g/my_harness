//! `fetch_url`: reads a web page as Markdown through Jina Reader.
//!
//! Jina Reader is used by prefixing the URL: `https://r.jina.ai/<url>`.
//! It downloads the page, strips navigation/ads and returns Markdown: no HTML
//! conversion code to write on our side.
//!
//! Saving tokens:
//!   - `X-Md-Link-Style: discarded`: keeps the link text, not the URLs
//!     (−60% on a Wikipedia page, URLs are very expensive);
//!   - `X-Retain-Images: none`: no images;
//!   - the page is split into chunks: the LLM reads the beginning, and asks for
//!     the rest (`offset`) only if it needs it.

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, ToolFuture, truncate_chars};

const READER_URL: &str = "https://r.jina.ai/";
/// Chunk size: ~8000 characters ≈ 2000 tokens.
const PAGE_CHARS: usize = 8_000;

pub struct FetchUrl {
    http: reqwest::Client,
    api_key: Option<String>,
}

impl FetchUrl {
    pub fn new(http: reqwest::Client, api_key: Option<String>) -> Self {
        Self { http, api_key }
    }
}

#[derive(Deserialize)]
struct Args {
    url: String,
    offset: Option<usize>,
}

impl Tool for FetchUrl {
    fn name(&self) -> &'static str {
        "fetch_url"
    }

    fn description(&self) -> &'static str {
        "Read a web page and return its content as Markdown. Long pages are split into \
         chunks: the response then gives the offset to use to read the next one."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the page (http:// or https://)."
                },
                "offset": {
                    "type": "integer",
                    "description": "Character position to resume reading from. Defaults to 0."
                }
            },
            "required": ["url"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("invalid arguments")?;
            if !args.url.starts_with("http://") && !args.url.starts_with("https://") {
                bail!("the URL must start with http:// or https://");
            }

            let mut request = self
                .http
                .get(format!("{READER_URL}{}", args.url))
                .header("X-Md-Link-Style", "discarded")
                .header("X-Retain-Images", "none");
            if let Some(key) = &self.api_key {
                request = request.bearer_auth(key);
            }

            let response = request.send().await.context("Jina Reader is unreachable")?;
            let status = response.status();
            let body = response.text().await?;
            if !status.is_success() {
                bail!("cannot read the page (HTTP {status}): {}", truncate_chars(&body, 300));
            }

            let page = compact(&body);
            Ok(paginate(&page, args.offset.unwrap_or(0), PAGE_CHARS))
        })
    }
}

/// Jina returns a header:
///   Title: ...
///   URL Source: ...
///   Published Time: ...
///   Markdown Content:
///   <content>
/// We keep the title and the content (the LLM already knows the URL it asked for).
fn compact(body: &str) -> String {
    let Some((header, content)) = body.split_once("Markdown Content:") else {
        return body.trim().to_string();
    };
    let content = content.trim();
    match header.lines().find_map(|l| l.strip_prefix("Title:")).map(str::trim) {
        Some(title) if !title.is_empty() => format!("# {title}\n\n{content}"),
        _ => content.to_string(),
    }
}

/// Returns the `[offset, offset + size)` slice of the text, cut at a line end when
/// possible, with a note that says how to read the rest.
fn paginate(text: &str, offset: usize, size: usize) -> String {
    let total = text.chars().count();
    if offset >= total {
        return format!("[End of page: it is {total} characters long.]");
    }

    let mut chunk: String = text.chars().skip(offset).take(size).collect();
    let mut end = offset + chunk.chars().count();

    if end < total {
        // Cut at the last line end, if it is not too far back.
        if let Some(newline) = chunk.rfind('\n').filter(|&i| i > chunk.len() / 2) {
            chunk.truncate(newline);
            end = offset + chunk.chars().count() + 1; // +1: skip the '\n'
        }
        chunk.push_str(&format!(
            "\n\n[… Page truncated: characters {offset}–{end} of {total}. \
             To read on: fetch_url with offset={end}]"
        ));
    } else if offset > 0 {
        chunk.push_str(&format!("\n\n[End of page: characters {offset}–{end} of {total}.]"));
    }
    chunk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_keeps_title_and_content() {
        let body = "Title: Tokio\n\nURL Source: https://tokio.rs\n\nMarkdown Content:\nTokio is a runtime.";
        assert_eq!(compact(body), "# Tokio\n\nTokio is a runtime.");
        assert_eq!(compact("plain text"), "plain text");
    }

    #[test]
    fn short_page_is_untouched() {
        assert_eq!(paginate("short", 0, 100), "short");
    }

    #[test]
    fn long_page_is_split_and_resumable() {
        let text = "line one\nline two\nline three\nline four";
        let first = paginate(text, 0, 25);
        assert!(first.starts_with("line one\nline two\n"));
        assert!(first.contains("offset=18"), "{first}");

        // Resuming at the given offset neither loses nor repeats anything
        let second = paginate(text, 18, 100);
        assert!(second.starts_with("line three\nline four"), "{second}");
        assert!(second.contains("End of page"));
    }

    #[test]
    fn offset_past_the_end() {
        assert!(paginate("abc", 10, 5).starts_with("[End of page"));
    }
}
