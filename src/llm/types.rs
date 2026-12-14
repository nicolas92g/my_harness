//! Structures JSON échangées avec l'API `/chat/completions`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------- Messages ----------
//
// La conversation est une liste plate de messages. Une boucle d'agent donne :
//
//   user       "Quelle est la dernière version de Tokio ?"
//   assistant  tool_calls: [web_search {...}]        <- demande une action
//   tool       tool_call_id: "call_1", "1. ..."       <- résultat, relié par l'id
//   assistant  tool_calls: [fetch_url {...}]
//   tool       tool_call_id: "call_2", "# Releases..."
//   assistant  "La dernière version est..."           <- réponse finale

/// `#[serde(tag = "role")]` : le champ JSON "role" choisit la variante, et chaque
/// variante n'a que les champs qui la concernent. Impossible, par exemple, de
/// créer un message `tool` sans `tool_call_id`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        /// Absent (null) quand le modèle ne fait qu'appeler des outils.
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: String,
    },
}

/// Une demande d'appel d'outil faite par le modèle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    /// Toujours "function" (le seul type d'outil de l'API).
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// Les arguments sont une *chaîne* contenant du JSON, pas un objet.
    pub arguments: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self::System { content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::User { content: content.into() }
    }

    pub fn assistant(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self::Assistant { content, tool_calls }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::Tool { tool_call_id: tool_call_id.into(), content: content.into() }
    }
}

// ---------- Requête ----------

/// Utilise des références : pas besoin de cloner l'historique à chaque appel.
#[derive(Serialize)]
pub struct ChatRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [Message],
    /// Les outils disponibles (voir `ToolRegistry::definitions`). Omis si vide.
    #[serde(skip_serializing_if = "is_empty")]
    pub tools: &'a [Value],
    /// Degré de réflexion, format OpenRouter : `{"effort": "high"}`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    /// Degré de réflexion, format OpenAI (Ollama, autres) : `"high"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<&'a str>,
    pub stream: bool,
    pub stream_options: StreamOptions,
}

fn is_empty(tools: &&[Value]) -> bool {
    tools.is_empty()
}

#[derive(Serialize)]
pub struct StreamOptions {
    /// Demande au serveur d'envoyer un dernier chunk contenant `usage` (les tokens consommés).
    pub include_usage: bool,
}

// ---------- Réponse en streaming ----------
// Chaque ligne `data: {...}` du flux SSE contient un "chunk" comme :
// {"model":"...","choices":[{"delta":{"content":"Bon"}}]}
// Le dernier chunk contient en plus `usage` (et souvent `choices: []`).
//
// Tous les champs sont optionnels : chaque fournisseur envoie un sous-ensemble différent.

#[derive(Deserialize)]
pub struct StreamChunk {
    /// Modèle réellement utilisé (avec `openrouter/free`, c'est OpenRouter qui choisit).
    pub model: Option<String>,
    /// Fournisseur réel derrière OpenRouter (ex: "Nvidia").
    pub provider: Option<String>,
    #[serde(default)]
    pub choices: Vec<StreamChoice>,
    pub usage: Option<Usage>,
}

#[derive(Deserialize)]
pub struct StreamChoice {
    #[serde(default)]
    pub delta: Delta,
    /// "stop" (fini normalement), "length" (limite de tokens atteinte), "tool_calls"...
    pub finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
pub struct Delta {
    pub content: Option<String>,
    /// Réflexion des modèles "thinking" (OpenRouter, Ollama).
    pub reasoning: Option<String>,
    /// Même chose, nom utilisé par d'autres fournisseurs (DeepSeek, vLLM...).
    pub reasoning_content: Option<String>,
    /// Morceaux d'appels d'outils, à recoller (voir `stream.rs`).
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// Un morceau d'appel d'outil. Le premier porte `id` et `name`, les suivants
/// ajoutent des bouts de `arguments`. `index` dit à quel appel il appartient.
#[derive(Deserialize)]
pub struct ToolCallDelta {
    pub index: Option<usize>,
    pub id: Option<String>,
    pub function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
pub struct FunctionDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Consommation de tokens, envoyée dans le dernier chunk.
#[derive(Deserialize, Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// Coût en dollars (OpenRouter uniquement).
    pub cost: Option<f64>,
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct PromptTokensDetails {
    /// Tokens du prompt relus depuis le cache (moins chers, plus rapides).
    pub cached_tokens: Option<u64>,
    /// Tokens écrits dans le cache pour les prochains appels.
    pub cache_write_tokens: Option<u64>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct CompletionTokensDetails {
    /// Tokens de réflexion (inclus dans `completion_tokens`).
    pub reasoning_tokens: Option<u64>,
}

impl Usage {
    pub fn prompt(&self) -> u64 {
        self.prompt_tokens.unwrap_or(0)
    }
    pub fn completion(&self) -> u64 {
        self.completion_tokens.unwrap_or(0)
    }
    pub fn cached(&self) -> u64 {
        self.prompt_tokens_details.as_ref().and_then(|d| d.cached_tokens).unwrap_or(0)
    }
    pub fn cache_write(&self) -> u64 {
        self.prompt_tokens_details.as_ref().and_then(|d| d.cache_write_tokens).unwrap_or(0)
    }
    pub fn reasoning(&self) -> u64 {
        self.completion_tokens_details.as_ref().and_then(|d| d.reasoning_tokens).unwrap_or(0)
    }
}

/// Tout ce qu'on a appris sur une réponse, en plus de son texte.
#[derive(Debug, Clone, Default)]
pub struct ResponseMeta {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn messages_serialize_to_the_api_format() {
        let call = ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: FunctionCall { name: "web_search".into(), arguments: r#"{"query":"x"}"#.into() },
        };
        let messages = [
            Message::user("salut"),
            Message::assistant(None, vec![call]),
            Message::tool("call_1", "résultat"),
            Message::assistant(Some("fini".into()), vec![]),
        ];
        assert_eq!(
            serde_json::to_value(messages).unwrap(),
            json!([
                { "role": "user", "content": "salut" },
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "call_1", "type": "function",
                      "function": { "name": "web_search", "arguments": "{\"query\":\"x\"}" } }
                ]},
                { "role": "tool", "tool_call_id": "call_1", "content": "résultat" },
                { "role": "assistant", "content": "fini" }
            ])
        );
    }

    #[test]
    fn tools_are_omitted_when_empty() {
        let request = ChatRequest {
            model: "m",
            messages: &[],
            tools: &[],
            reasoning: None,
            reasoning_effort: None,
            stream: true,
            stream_options: StreamOptions { include_usage: true },
        };
        assert!(serde_json::to_value(&request).unwrap().get("tools").is_none());
    }
}
