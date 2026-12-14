//! `web_search` : recherche via Jina Search (`https://s.jina.ai/?q=...`).
//!
//! Nécessite une clé gratuite (`JINA_API_KEY`, la même que pour `fetch_url`).
//!
//! Économie de tokens : avec `X-Respond-With: no-content`, Jina ne renvoie que
//! titre, url, description et date de chaque résultat, sans le contenu des
//! pages. Le LLM choisit ensuite quelle page lire avec `fetch_url`.
//!
//! Historique : DuckDuckGo Lite puis Bing (HTML) ont été essayés, mais l'un
//! était injoignable et l'autre dégradait les résultats des requêtes automatiques.

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, ToolFuture, truncate_chars};

const SEARCH_URL: &str = "https://s.jina.ai/";
const DEFAULT_RESULTS: usize = 5;
const MAX_RESULTS: usize = 10;
/// Un extrait plus long coûte des tokens sans aider beaucoup à choisir la page.
const MAX_SNIPPET_CHARS: usize = 200;

pub struct WebSearch {
    http: reqwest::Client,
    api_key: Option<String>,
}

impl WebSearch {
    pub fn new(http: reqwest::Client, api_key: Option<String>) -> Self {
        Self { http, api_key }
    }
}

#[derive(Deserialize)]
struct Args {
    query: String,
    max_results: Option<usize>,
}

/// Réponse JSON de Jina Search : `{"code": 200, "data": [{title, url, description, date}, ...]}`
#[derive(Deserialize)]
struct Response {
    #[serde(default)]
    data: Option<Vec<SearchResult>>,
}

#[derive(Deserialize, Debug, PartialEq)]
struct SearchResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    description: String,
    date: Option<String>,
}

impl Tool for WebSearch {
    fn name(&self) -> &'static str {
        "web_search"
    }

    fn description(&self) -> &'static str {
        "Recherche sur le web. Renvoie le titre, l'URL et un court extrait des meilleurs \
         résultats. Pour lire une page en entier, utilise ensuite fetch_url."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "La recherche, en quelques mots-clés"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Nombre de résultats, de 1 à 10 (5 par défaut)"
                }
            },
            "required": ["query"]
        })
    }

    fn run(&self, args: Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let args: Args = serde_json::from_value(args).context("arguments invalides")?;
            let max = args.max_results.unwrap_or(DEFAULT_RESULTS).clamp(1, MAX_RESULTS);
            let Some(key) = &self.api_key else {
                bail!("recherche indisponible : JINA_API_KEY manque dans le .env");
            };

            let response = self
                .http
                .get(SEARCH_URL)
                .query(&[("q", args.query.as_str())])
                .bearer_auth(key)
                .header("Accept", "application/json")
                .header("X-Respond-With", "no-content")
                .send()
                .await
                .context("Jina Search injoignable")?;

            let status = response.status();
            let body = response.text().await?;
            if !status.is_success() {
                bail!("recherche impossible (HTTP {status}) : {}", truncate_chars(&body, 300));
            }

            let results = serde_json::from_str::<Response>(&body)
                .context("réponse de Jina Search illisible")?
                .data
                .unwrap_or_default();
            if results.is_empty() {
                return Ok(format!("Aucun résultat pour « {} ».", args.query));
            }

            Ok(format_results(&results[..results.len().min(max)]))
        })
    }
}

/// Format compact, pensé pour économiser les tokens :
///   1. Titre (date) — https://url
///      Extrait…
fn format_results(results: &[SearchResult]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let date = r.date.as_deref().map(|d| format!(" ({d})")).unwrap_or_default();
            let mut entry = format!("{}. {}{date} — {}", i + 1, r.title.trim(), r.url);
            let snippet = r.description.split_whitespace().collect::<Vec<_>>().join(" ");
            if !snippet.is_empty() {
                entry.push_str("\n   ");
                entry.push_str(&truncate_chars(&snippet, MAX_SNIPPET_CHARS));
            }
            entry
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_formats_jina_response() {
        let body = r#"{"code":200,"status":20000,"data":[
            {"title":"Tokio vs Smol","url":"https://rust-trends.com/x","description":"Tokio  outpulls\n smol","date":"Sep 4, 2026","content":""},
            {"title":"tokio - crates.io","url":"https://crates.io/crates/tokio","description":""}
        ],"meta":{"usage":{"tokens":10000}}}"#;
        let results = serde_json::from_str::<Response>(body).unwrap().data.unwrap();
        assert_eq!(
            format_results(&results),
            "1. Tokio vs Smol (Sep 4, 2026) — https://rust-trends.com/x\n   Tokio outpulls smol\n\
             2. tokio - crates.io — https://crates.io/crates/tokio"
        );
    }

    #[test]
    fn long_snippets_are_truncated() {
        let long = "mot ".repeat(100);
        let results = [SearchResult {
            title: "T".into(),
            url: "u".into(),
            description: long,
            date: None,
        }];
        let snippet_line = format_results(&results).lines().nth(1).unwrap().trim().to_string();
        assert_eq!(snippet_line.chars().count(), MAX_SNIPPET_CHARS);
    }

    #[tokio::test]
    async fn missing_key_is_a_clear_error() {
        let tool = WebSearch::new(reqwest::Client::new(), None);
        let err = tool.run(json!({"query": "x"})).await.unwrap_err();
        assert!(err.to_string().contains("JINA_API_KEY"));
    }
}
