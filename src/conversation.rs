//! Historique de la conversation : c'est LE contexte envoyé au LLM à chaque tour.
//! L'API est sans état : tout ce que le modèle "se rappelle" est ici.

use std::collections::HashSet;

use crate::llm::Message;

pub struct Conversation {
    messages: Vec<Message>,
}

impl Conversation {
    pub fn new(system_prompt: &str) -> Self {
        Self {
            messages: vec![Message::system(system_prompt)],
        }
    }

    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Vide l'historique en gardant le prompt système.
    pub fn clear(&mut self) {
        self.messages.truncate(1);
    }

    /// Retire le dernier message s'il vient de l'utilisateur (utile si l'appel a échoué).
    pub fn pop_last_user(&mut self) {
        if matches!(self.messages.last(), Some(Message::User { .. })) {
            self.messages.pop();
        }
    }

    /// Règle de l'API : chaque `tool_call` d'un message assistant doit avoir sa
    /// réponse `tool`, sinon la requête suivante est refusée (erreur 400).
    /// Si on s'est arrêté en route (Ctrl+C, erreur), on complète avec `reason`.
    pub fn answer_pending_tool_calls(&mut self, reason: &str) {
        let Some(pos) = self
            .messages
            .iter()
            .rposition(|m| matches!(m, Message::Assistant { .. }))
        else {
            return;
        };

        let missing: Vec<String> = {
            let Message::Assistant { tool_calls, .. } = &self.messages[pos] else {
                return;
            };
            let answered: HashSet<&str> = self.messages[pos + 1..]
                .iter()
                .filter_map(|m| match m {
                    Message::Tool { tool_call_id, .. } => Some(tool_call_id.as_str()),
                    _ => None,
                })
                .collect();
            tool_calls
                .iter()
                .filter(|call| !answered.contains(call.id.as_str()))
                .map(|call| call.id.clone())
                .collect()
        };

        for id in missing {
            self.messages.push(Message::tool(id, reason));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCall;

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: Default::default(),
        }
    }

    #[test]
    fn completes_unanswered_tool_calls() {
        let mut conv = Conversation::new("système");
        conv.push(Message::user("question"));
        conv.push(Message::assistant(None, vec![call("a"), call("b"), call("c")]));
        conv.push(Message::tool("a", "ok"));

        conv.answer_pending_tool_calls("Interrompu");

        let tail: Vec<_> = conv.messages()[4..]
            .iter()
            .map(|m| match m {
                Message::Tool { tool_call_id, content } => format!("{tool_call_id}:{content}"),
                _ => panic!("attendu un message tool"),
            })
            .collect();
        assert_eq!(tail, ["b:Interrompu", "c:Interrompu"]);

        // Déjà complet : ne rajoute rien
        conv.answer_pending_tool_calls("Interrompu");
        assert_eq!(conv.len(), 6);
    }

    #[test]
    fn pop_last_user_only_pops_user_messages() {
        let mut conv = Conversation::new("système");
        conv.push(Message::user("question"));
        conv.push(Message::tool("a", "résultat"));
        conv.pop_last_user();
        assert_eq!(conv.len(), 3);
    }
}
