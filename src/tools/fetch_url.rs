//! `fetch_url` : lit une page web en Markdown via Jina Reader.
//!
//! Jina Reader s'utilise en préfixant l'url : `https://r.jina.ai/<url>`.
//! Il télécharge la page, retire la navigation/pubs et renvoie du Markdown :
//! aucun code de conversion HTML à écrire de notre côté.
//!
//! Économie de tokens :
//!   - `X-Md-Link-Style: discarded` : garde le texte des liens, pas leurs urls
//!     (−60 % sur une page Wikipedia, les urls coûtent très cher) ;
//!   - `X-Retain-Images: none` : pas d'images ;
//!   - la page est découpée en morceaux : le LLM lit le début, et demande la
//!     suite (`offset`) seulement s'il en a besoin.

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, ToolFuture, truncate_chars};

const READER_URL: &str = "https://r.jina.ai/";
/// Taille d'un morceau : ~8000 caractères ≈ 2000 tokens.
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
        "Lit une page web et renvoie son contenu en Markdown. Les pages longues sont \
         découpées : la réponse indique alors l'offset à utiliser pour lire la suite."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "L'url complète de la page (http:// ou https://)"
                },
                "offset": {
                    "type": "integer",
                    "description": "Position (en caractères) où reprendre la lecture, 0 par défaut"
                }
            },
            "required": ["url"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("arguments invalides")?;
            if !args.url.starts_with("http://") && !args.url.starts_with("https://") {
                bail!("l'url doit commencer par http:// ou https://");
            }

            let mut request = self
                .http
                .get(format!("{READER_URL}{}", args.url))
                .header("X-Md-Link-Style", "discarded")
                .header("X-Retain-Images", "none");
            if let Some(key) = &self.api_key {
                request = request.bearer_auth(key);
            }

            let response = request.send().await.context("Jina Reader injoignable")?;
            let status = response.status();
            let body = response.text().await?;
            if !status.is_success() {
                bail!("lecture impossible (HTTP {status}) : {}", truncate_chars(&body, 300));
            }

            let page = compact(&body);
            Ok(paginate(&page, args.offset.unwrap_or(0), PAGE_CHARS))
        })
    }
}

/// Jina renvoie un en-tête :
///   Title: ...
///   URL Source: ...
///   Published Time: ...
///   Markdown Content:
///   <contenu>
/// On garde le titre et le contenu (le LLM connaît déjà l'url qu'il a demandée).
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

/// Renvoie le morceau `[offset, offset + size)` du texte, coupé de préférence
/// à une fin de ligne, avec une note qui dit comment lire la suite.
fn paginate(text: &str, offset: usize, size: usize) -> String {
    let total = text.chars().count();
    if offset >= total {
        return format!("[Fin de la page : elle fait {total} caractères.]");
    }

    let mut chunk: String = text.chars().skip(offset).take(size).collect();
    let mut end = offset + chunk.chars().count();

    if end < total {
        // Couper à la dernière fin de ligne, si elle n'est pas trop loin en arrière.
        if let Some(newline) = chunk.rfind('\n').filter(|&i| i > chunk.len() / 2) {
            chunk.truncate(newline);
            end = offset + chunk.chars().count() + 1; // +1 : on saute le '\n'
        }
        chunk.push_str(&format!(
            "\n\n[… Page tronquée : caractères {offset}–{end} sur {total}. \
             Pour la suite : fetch_url avec offset={end}]"
        ));
    } else if offset > 0 {
        chunk.push_str(&format!("\n\n[Fin de la page : caractères {offset}–{end} sur {total}.]"));
    }
    chunk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_keeps_title_and_content() {
        let body = "Title: Tokio\n\nURL Source: https://tokio.rs\n\nMarkdown Content:\nTokio est un runtime.";
        assert_eq!(compact(body), "# Tokio\n\nTokio est un runtime.");
        assert_eq!(compact("texte brut"), "texte brut");
    }

    #[test]
    fn short_page_is_untouched() {
        assert_eq!(paginate("court", 0, 100), "court");
    }

    #[test]
    fn long_page_is_split_and_resumable() {
        let text = "ligne un\nligne deux\nligne trois\nligne quatre";
        let first = paginate(text, 0, 25);
        assert!(first.starts_with("ligne un\nligne deux\n"));
        assert!(first.contains("offset=20"), "{first}");

        // Reprendre à l'offset donné ne perd ni ne répète rien
        let second = paginate(text, 20, 100);
        assert!(second.starts_with("ligne trois\nligne quatre"), "{second}");
        assert!(second.contains("Fin de la page"));
    }

    #[test]
    fn offset_past_the_end() {
        assert!(paginate("abc", 10, 5).starts_with("[Fin de la page"));
    }
}
