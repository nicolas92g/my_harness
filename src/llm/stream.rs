//! Décodage du flux SSE (Server-Sent Events) renvoyé quand `stream: true`.
//!
//! Le serveur envoie des lignes de texte, au fil de l'eau :
//!
//!   data: {"choices":[{"delta":{"content":"Bon"}}]}
//!   data: {"choices":[{"delta":{"content":"jour"}}]}
//!   data: {"choices":[],"usage":{"prompt_tokens":12,...}}
//!   data: [DONE]
//!
//! Attention : un paquet réseau peut contenir plusieurs lignes, ou couper une
//! ligne en deux. On accumule donc les octets dans un buffer et on ne traite
//! que les lignes complètes (terminées par '\n').
//!
//! Les appels d'outils arrivent eux aussi en morceaux, à recoller par `index` :
//!
//!   {"tool_calls":[{"index":0,"id":"call_1","function":{"name":"web_search","arguments":""}}]}
//!   {"tool_calls":[{"index":0,"function":{"arguments":"{\"que"}}]}
//!   {"tool_calls":[{"index":0,"function":{"arguments":"ry\":\"tokio\"}"}}]}

use std::collections::VecDeque;

use anyhow::Context;

use super::types::{FunctionCall, ResponseMeta, StreamChunk, ToolCall, ToolCallDelta};

/// Un morceau de réponse.
pub enum StreamEvent {
    /// Réflexion du modèle (pas destinée à l'utilisateur, ni gardée dans le contexte).
    Reasoning(String),
    /// Texte de la réponse.
    Content(String),
    /// Le modèle commence à écrire un appel d'outil.
    ToolCallStarted,
}

/// Tout ce que le flux a produit, en plus du texte.
pub struct StreamResult {
    pub tool_calls: Vec<ToolCall>,
    pub meta: ResponseMeta,
}

/// Le flux HTTP + son décodeur.
pub struct ChatStream {
    response: reqwest::Response,
    parser: SseParser,
}

impl ChatStream {
    pub(super) fn new(response: reqwest::Response) -> Self {
        Self { response, parser: SseParser::default() }
    }

    /// Renvoie le prochain événement, ou `None` quand la réponse est terminée.
    ///
    /// Si ce future est abandonné (ex: Ctrl+C), et que le `ChatStream` est droppé,
    /// la connexion HTTP est fermée et le serveur arrête de générer.
    pub async fn next_event(&mut self) -> anyhow::Result<Option<StreamEvent>> {
        loop {
            if let Some(event) = self.parser.pending.pop_front() {
                return Ok(Some(event));
            }
            if self.parser.done {
                return Ok(None);
            }

            match self.response.chunk().await.context("flux interrompu")? {
                Some(bytes) => self.parser.feed(&bytes)?,
                None => self.parser.done = true, // le serveur a fermé la connexion
            }
        }
    }

    /// À appeler une fois le flux terminé : appels d'outils, modèle, tokens...
    pub fn finish(self) -> StreamResult {
        self.parser.finish()
    }
}

/// Décodeur pur, sans réseau : on lui donne des octets, il produit des événements.
/// (Séparé de `ChatStream` pour pouvoir le tester sans serveur.)
#[derive(Default)]
struct SseParser {
    /// Octets reçus mais pas encore traités (ligne incomplète).
    buffer: Vec<u8>,
    /// Événements décodés, prêts à être rendus.
    pending: VecDeque<StreamEvent>,
    /// Appels d'outils en cours de reconstruction (position = `index`).
    tool_calls: Vec<ToolCall>,
    /// Métadonnées collectées au fil des chunks (modèle, usage...).
    meta: ResponseMeta,
    done: bool,
}

impl SseParser {
    fn feed(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.buffer.extend_from_slice(bytes);
        while let Some(pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.buffer.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&raw).trim().to_string();
            self.process_line(&line)?;
        }
        Ok(())
    }

    fn finish(mut self) -> StreamResult {
        // Certains fournisseurs n'envoient pas d'id : on en invente un, l'API en
        // a besoin pour relier le résultat (message `tool`) à l'appel.
        for (i, call) in self.tool_calls.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{i}");
            }
        }
        self.tool_calls.retain(|call| !call.function.name.is_empty());
        StreamResult { tool_calls: self.tool_calls, meta: self.meta }
    }

    fn process_line(&mut self, line: &str) -> anyhow::Result<()> {
        // On ignore les lignes vides et les commentaires SSE (": OPENROUTER PROCESSING"...)
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();

        if data == "[DONE]" {
            self.done = true;
            return Ok(());
        }

        let chunk: StreamChunk = serde_json::from_str(data)
            .with_context(|| format!("chunk JSON invalide : {data}"))?;

        if chunk.model.is_some() {
            self.meta.model = chunk.model;
        }
        if chunk.provider.is_some() {
            self.meta.provider = chunk.provider;
        }
        if chunk.usage.is_some() {
            self.meta.usage = chunk.usage;
        }

        for choice in chunk.choices {
            let delta = choice.delta;
            if let Some(text) = delta.reasoning.or(delta.reasoning_content).filter(|t| !t.is_empty()) {
                self.pending.push_back(StreamEvent::Reasoning(text));
            }
            if let Some(text) = delta.content.filter(|t| !t.is_empty()) {
                self.pending.push_back(StreamEvent::Content(text));
            }
            for fragment in delta.tool_calls.unwrap_or_default() {
                self.merge_tool_call(fragment);
            }
            if choice.finish_reason.is_some() {
                self.meta.finish_reason = choice.finish_reason;
            }
        }
        Ok(())
    }

    /// Ajoute un morceau d'appel d'outil à l'appel auquel il appartient.
    fn merge_tool_call(&mut self, fragment: ToolCallDelta) {
        let id = fragment.id.filter(|id| !id.is_empty());

        // Normalement, `index` désigne l'appel. Sans index : un id nouveau = nouvel
        // appel, sinon c'est la suite du dernier.
        let mut index = fragment.index.unwrap_or(match id {
            Some(_) => self.tool_calls.len(),
            None => self.tool_calls.len().saturating_sub(1),
        });
        // Certains serveurs envoient plusieurs appels complets avec le même index :
        // un id différent de celui déjà connu signale alors un nouvel appel.
        if let (Some(id), Some(existing)) = (&id, self.tool_calls.get(index))
            && !existing.id.is_empty()
            && existing.id != *id
        {
            index = self.tool_calls.len();
        }

        while self.tool_calls.len() <= index {
            self.tool_calls.push(ToolCall {
                id: String::new(),
                kind: "function".to_string(),
                function: FunctionCall::default(),
            });
        }
        let call = &mut self.tool_calls[index];

        if let Some(id) = id {
            call.id = id;
        }
        if let Some(function) = fragment.function {
            if let Some(name) = function.name.filter(|n| !n.is_empty())
                && call.function.name.is_empty()
            {
                call.function.name = name;
                self.pending.push_back(StreamEvent::ToolCallStarted);
            }
            if let Some(arguments) = function.arguments {
                call.function.arguments.push_str(&arguments);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(lines: &[&str]) -> StreamResult {
        let mut parser = SseParser::default();
        for line in lines {
            parser.feed(format!("data: {line}\n").as_bytes()).unwrap();
        }
        parser.finish()
    }

    #[test]
    fn reassembles_streamed_tool_call() {
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"web_search","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"que"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ry\":\"tokio\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].id, "call_1");
        assert_eq!(result.tool_calls[0].function.name, "web_search");
        assert_eq!(result.tool_calls[0].function.arguments, r#"{"query":"tokio"}"#);
        assert_eq!(result.meta.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn parallel_calls_by_index() {
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"fetch_url","arguments":"{\"url\":"}},{"index":1,"id":"b","function":{"name":"fetch_url","arguments":"{\"url\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"https://b\"}"}},{"index":0,"function":{"arguments":"\"https://a\"}"}}]}}]}"#,
        ]);
        let args: Vec<_> = result.tool_calls.iter().map(|c| c.function.arguments.as_str()).collect();
        assert_eq!(args, [r#"{"url":"https://a"}"#, r#"{"url":"https://b"}"#]);
    }

    #[test]
    fn complete_calls_with_same_index() {
        // Variante rencontrée chez certains serveurs : appels complets, même index.
        let result = parse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"web_search","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"y","function":{"name":"fetch_url","arguments":"{}"}}]}}]}"#,
        ]);
        let names: Vec<_> = result.tool_calls.iter().map(|c| c.function.name.as_str()).collect();
        assert_eq!(names, ["web_search", "fetch_url"]);

        let without_id = parse(&[r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"web_search","arguments":"{}"}}]}}]}"#]);
        assert_eq!(without_id.tool_calls[0].id, "call_0");
    }

    #[test]
    fn line_split_across_network_packets() {
        let mut parser = SseParser::default();
        parser.feed(br#"data: {"choices":[{"delta":{"content":"Bon"#).unwrap();
        assert!(parser.pending.is_empty());
        parser.feed(b"jour\"}}]}\n").unwrap();
        assert!(matches!(parser.pending.pop_front(), Some(StreamEvent::Content(t)) if t == "Bonjour"));
    }
}
