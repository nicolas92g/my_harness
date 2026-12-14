//! Les outils que l'agent peut appeler.
//!
//! Un outil = un nom + une description + un JSON Schema de ses paramètres
//! (c'est ce que lit le LLM pour décider de l'appeler), et une fonction `run`.
//!
//! Le LLM n'exécute rien : il demande "appelle web_search avec {query: ...}",
//! c'est le harness qui exécute et lui renvoie le texte du résultat.

mod fetch_url;
mod web_search;

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use serde_json::{Value, json};

use fetch_url::FetchUrl;
use web_search::WebSearch;

/// Au-delà, un outil réseau abandonne (sinon l'agent pourrait rester bloqué).
const HTTP_TIMEOUT: Duration = Duration::from_secs(20);
/// Certains sites (dont DuckDuckGo) refusent les clients qui ne ressemblent pas à un navigateur.
const BROWSER_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";

/// Le future renvoyé par `Tool::run`.
///
/// Pourquoi pas un simple `async fn run` ? Une `async fn` dans un trait empêche
/// de l'utiliser en `dyn Tool` (chaque implémentation renverrait un type de
/// future différent). On "boxe" donc le future pour qu'il ait un type commun.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>>;

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    /// Lue par le LLM : c'est elle qui lui fait comprendre quand utiliser l'outil.
    fn description(&self) -> &'static str;
    /// JSON Schema des arguments.
    fn parameters(&self) -> Value;
    fn run(&self, args: Value) -> ToolFuture<'_>;
}

pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new(jina_api_key: Option<String>) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .user_agent(BROWSER_USER_AGENT)
            .build()?;

        Ok(Self {
            tools: vec![
                Box::new(WebSearch::new(http.clone(), jina_api_key.clone())),
                Box::new(FetchUrl::new(http, jina_api_key)),
            ],
        })
    }

    /// Les outils au format attendu par l'API, pour le champ `tools` de la requête :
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

    /// Exécute un outil. `arguments` est la chaîne JSON telle que l'API la donne.
    ///
    /// Ne renvoie jamais d'erreur Rust : une erreur devient un texte "Erreur : ...",
    /// que le LLM lira et pourra corriger (autre url, autre recherche...).
    pub async fn call(&self, name: &str, arguments: &str) -> String {
        let Some(tool) = self.tools.iter().find(|t| t.name() == name) else {
            return format!("Erreur : outil inconnu « {name} »");
        };
        let args: Value = match serde_json::from_str(arguments) {
            Ok(args) => args,
            Err(err) => return format!("Erreur : arguments JSON invalides ({err})"),
        };
        match tool.run(args).await {
            Ok(output) => output,
            Err(err) => format!("Erreur : {err:#}"),
        }
    }
}

/// Coupe un texte à `max` caractères (pas octets : on ne coupe pas un 'é' en deux).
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
        assert_eq!(truncate_chars("héllo monde", 6), "héllo…");
    }

    #[tokio::test]
    async fn errors_are_returned_as_text() {
        let tools = ToolRegistry::new(None).unwrap();
        assert!(tools.call("inconnu", "{}").await.starts_with("Erreur : outil inconnu"));
        assert!(tools.call("web_search", "pas du json").await.contains("JSON invalides"));
        assert!(tools.call("fetch_url", r#"{"url": "ftp://x"}"#).await.starts_with("Erreur"));
    }

    #[test]
    fn definitions_have_the_api_format() {
        let tools = ToolRegistry::new(None).unwrap();
        let defs = tools.definitions();
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0]["type"], "function");
        assert_eq!(defs[0]["function"]["name"], "web_search");
        assert_eq!(defs[0]["function"]["parameters"]["required"][0], "query");
    }
}
