//! Tout ce qu'on sait sur l'état de l'agent : le tour en cours, le cumul de la
//! session, les infos du fournisseur. Pur état, sans affichage (voir `ui::status_view`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::config::Backend;
use crate::llm::{ModelInfo, OllamaLoadedModel, OpenRouterAccount, ResponseMeta};

/// Où en est la réponse en cours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Ready,
    /// Requête envoyée, rien reçu encore.
    Waiting,
    Thinking,
    Writing,
    /// Un outil est en cours d'exécution (voir `Status::current_tool`).
    Tool,
    Done,
    Interrupted,
    Error,
}

/// Cumul sur toute la session.
#[derive(Debug, Default)]
pub struct SessionTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cost: f64,
}

pub struct Status {
    pub backend: Backend,
    pub configured_model: String,
    /// Nombre de messages dans la conversation.
    pub messages: usize,
    /// Degré de réflexion choisi avec /effort (None = défaut du modèle).
    pub effort: Option<String>,

    // ----- Tour en cours / dernier tour -----
    pub phase: Phase,
    /// Numéro de l'appel au LLM dans la boucle d'agent (1, 2, 3...).
    pub step: usize,
    pub current_tool: Option<String>,
    pub tool_started: Option<Instant>,
    pub turn_started: Option<Instant>,
    pub time_to_first_token: Option<Duration>,
    pub turn_duration: Option<Duration>,
    /// Caractères reçus pendant le stream (pour estimer la vitesse en direct).
    pub live_content_chars: usize,
    pub live_reasoning_chars: usize,
    pub last: ResponseMeta,

    /// Tokens occupés par la conversation dans la fenêtre de contexte.
    pub context_used: Option<u64>,

    pub session: SessionTotals,

    // ----- Infos fournisseur (récupérées en arrière-plan) -----
    pub openrouter_models: HashMap<String, ModelInfo>,
    pub openrouter_account: Option<OpenRouterAccount>,
    pub ollama_model: Option<OllamaLoadedModel>,
}

impl Status {
    pub fn new(backend: Backend, configured_model: &str, messages: usize) -> Self {
        Self {
            backend,
            configured_model: configured_model.to_string(),
            messages,
            effort: None,
            phase: Phase::Ready,
            step: 0,
            current_tool: None,
            tool_started: None,
            turn_started: None,
            time_to_first_token: None,
            turn_duration: None,
            live_content_chars: 0,
            live_reasoning_chars: 0,
            last: ResponseMeta::default(),
            context_used: None,
            session: SessionTotals::default(),
            openrouter_models: HashMap::new(),
            openrouter_account: None,
            ollama_model: None,
        }
    }

    /// Début d'un appel au LLM (`step` = son numéro dans la boucle d'agent).
    pub fn begin_turn(&mut self, step: usize) {
        self.step = step;
        self.current_tool = None;
        self.phase = Phase::Waiting;
        self.turn_started = Some(Instant::now());
        self.time_to_first_token = None;
        self.turn_duration = None;
        self.live_content_chars = 0;
        self.live_reasoning_chars = 0;
        self.last = ResponseMeta::default();
    }

    pub fn on_reasoning(&mut self, chars: usize) {
        self.mark_first_token();
        self.phase = Phase::Thinking;
        self.live_reasoning_chars += chars;
    }

    pub fn on_content(&mut self, chars: usize) {
        self.mark_first_token();
        self.phase = Phase::Writing;
        self.live_content_chars += chars;
    }

    pub fn begin_tool(&mut self, name: &str) {
        self.phase = Phase::Tool;
        self.current_tool = Some(name.to_string());
        self.tool_started = Some(Instant::now());
    }

    fn mark_first_token(&mut self) {
        if self.time_to_first_token.is_none() {
            self.time_to_first_token = self.turn_started.map(|t| t.elapsed());
        }
    }

    /// Fin du tour. `meta` n'est disponible que si le flux est allé au bout.
    pub fn end_turn(&mut self, phase: Phase, meta: Option<ResponseMeta>) {
        self.phase = phase;
        self.turn_duration = self.turn_started.map(|t| t.elapsed());

        let Some(meta) = meta else { return };
        if let Some(usage) = &meta.usage {
            self.session.requests += 1;
            self.session.prompt_tokens += usage.prompt();
            self.session.completion_tokens += usage.completion();
            self.session.cached_tokens += usage.cached();
            self.session.cost += usage.cost.unwrap_or(0.0);

            // La réflexion n'est pas renvoyée au modèle au tour suivant :
            // elle n'occupe donc pas le contexte.
            let kept = usage.completion().saturating_sub(usage.reasoning());
            self.context_used = Some(usage.prompt() + kept);
        }
        self.last = meta;
    }

    pub fn clear_context(&mut self, messages: usize) {
        self.context_used = None;
        self.messages = messages;
    }

    /// Durée du tour : figée s'il est fini, sinon en cours.
    pub fn elapsed(&self) -> Option<Duration> {
        self.turn_duration.or_else(|| self.turn_started.map(|t| t.elapsed()))
    }

    /// Modèle effectivement utilisé (ou celui configuré, avant la 1re réponse).
    pub fn model(&self) -> &str {
        self.last.model.as_deref().unwrap_or(&self.configured_model)
    }

    /// Taille maximale du contexte, si on la connaît.
    pub fn context_limit(&self) -> Option<u64> {
        match self.backend {
            Backend::Ollama => self.ollama_model.as_ref()?.context_length,
            _ => {
                let limits = self
                    .openrouter_models
                    .get(self.model())
                    .or_else(|| self.openrouter_models.get(&self.configured_model))?;
                limits.context_length
            }
        }
    }

    /// Vitesse de génération en tokens/s, et `true` si c'est une estimation.
    pub fn tokens_per_second(&self) -> Option<(f64, bool)> {
        let generating = self.elapsed()?.checked_sub(self.time_to_first_token?)?;
        let seconds = generating.as_secs_f64();
        if seconds < 0.05 {
            return None;
        }
        match &self.last.usage {
            Some(usage) => Some((usage.completion() as f64 / seconds, false)),
            None => {
                // En direct : ~4 caractères par token, approximation classique.
                let chars = self.live_content_chars + self.live_reasoning_chars;
                Some((chars as f64 / 4.0 / seconds, true))
            }
        }
    }
}
