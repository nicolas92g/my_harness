//! L'agent : lire l'entrée -> boucle (LLM -> outils -> LLM -> ...) -> recommencer.
//!
//! La boucle d'agent, pour un message de l'utilisateur :
//!
//!   loop {
//!       appeler le LLM (avec la liste des outils)
//!       ajouter sa réponse à la conversation
//!       s'il n'a demandé aucun outil -> fini
//!       exécuter chaque outil, ajouter chaque résultat (message `tool`)
//!   }

use std::time::Duration;

use serde_json::{Value, json};

use crate::config::Backend;
use crate::conversation::Conversation;
use crate::effort::EffortOptions;
use crate::input::InputReader;
use crate::llm::{LlmClient, Message, StreamEvent, StreamResult, ToolCall};
use crate::status::Phase;
use crate::tools::ToolRegistry;
use crate::ui::{self, StatusBar};

/// Pendant une réponse, la barre est redessinée régulièrement (chrono qui avance).
const STATUS_TICK: Duration = Duration::from_millis(250);
/// Garde-fou : nombre maximum d'appels au LLM pour un seul message utilisateur.
const MAX_STEPS: usize = 20;
const INTERRUPTED: &str = "Interrompu par l'utilisateur.";

/// Comment s'est terminé un appel au LLM.
enum StepOutcome {
    Completed(StreamResult),
    Interrupted,
    Failed(anyhow::Error),
}

pub struct Agent {
    client: LlmClient,
    conversation: Conversation,
    input: InputReader,
    status: StatusBar,
    tools: ToolRegistry,
    /// Description des outils envoyée à chaque requête (calculée une fois).
    tool_definitions: Vec<Value>,
    /// Degré de réflexion choisi avec /effort (None = défaut du modèle).
    effort: Option<String>,
}

impl Agent {
    pub fn new(
        client: LlmClient,
        conversation: Conversation,
        input: InputReader,
        status: StatusBar,
        tools: ToolRegistry,
    ) -> Self {
        let tool_definitions = tools.definitions();
        Self { client, conversation, input, status, tools, tool_definitions, effort: None }
    }

    pub async fn run(&mut self) -> anyhow::Result<()> {
        ui::banner(self.client.model(), self.client.base_url());
        self.refresh_provider_info(true);

        loop {
            ui::prompt();

            // On attend une ligne OU un Ctrl+C (qui quitte quand on est au prompt).
            let line = tokio::select! {
                line = self.input.next_line() => line,
                _ = tokio::signal::ctrl_c() => None,
            };
            let Some(line) = line else { break }; // Ctrl+C / Ctrl+D

            let line = line.trim();
            match line {
                "" => continue,
                "/quit" | "/exit" => break,
                "/clear" => {
                    self.conversation.clear();
                    let messages = self.conversation.len();
                    self.status.update(|s| s.clear_context(messages));
                    ui::info("[contexte vidé]");
                    continue;
                }
                _ => {}
            }

            if line == "/effort" || line.starts_with("/effort ") {
                let level = line["/effort".len()..].trim();
                self.effort_command((!level.is_empty()).then_some(level)).await;
                continue;
            }

            // Commandes de test des outils (le LLM ne voit pas ces appels).
            if let Some(query) = line.strip_prefix("/search ") {
                self.run_tool("web_search", json!({ "query": query.trim() })).await;
                continue;
            }
            if let Some(rest) = line.strip_prefix("/fetch ") {
                let mut parts = rest.split_whitespace();
                let url = parts.next().unwrap_or_default();
                let mut args = json!({ "url": url });
                if let Some(offset) = parts.next().and_then(|o| o.parse::<u64>().ok()) {
                    args["offset"] = json!(offset);
                }
                self.run_tool("fetch_url", args).await;
                continue;
            }

            self.conversation.push(Message::user(line));
            self.respond().await;
        }

        ui::goodbye();
        Ok(())
    }

    /// La boucle d'agent : appelle le LLM, exécute les outils qu'il demande, et
    /// recommence jusqu'à ce qu'il réponde sans outil (ou Ctrl+C, erreur, limite).
    async fn respond(&mut self) {
        let ticker = self.spawn_status_ticker();

        for step in 1..=MAX_STEPS {
            let (reply, outcome) = self.call_llm(step).await;
            // Réponse texte (éventuellement partielle) : vide => None.
            let text = (!reply.is_empty()).then_some(reply);

            match outcome {
                StepOutcome::Completed(StreamResult { tool_calls, meta }) => {
                    self.status.update(|s| s.end_turn(Phase::Done, Some(meta)));
                    let finished = tool_calls.is_empty();
                    self.conversation.push(Message::assistant(text, tool_calls.clone()));

                    if finished {
                        break; // réponse finale : la boucle s'arrête
                    }
                    if !self.run_tool_calls(&tool_calls).await {
                        break; // Ctrl+C pendant un outil
                    }
                    if step == MAX_STEPS {
                        ui::step_limit_reached(MAX_STEPS);
                    }
                }
                StepOutcome::Interrupted => {
                    ui::interrupted();
                    self.status.update(|s| s.end_turn(Phase::Interrupted, None));
                    // On garde le texte déjà reçu dans le contexte.
                    if text.is_some() {
                        self.conversation.push(Message::assistant(text, vec![]));
                    }
                    break;
                }
                StepOutcome::Failed(err) => {
                    ui::error(&err);
                    self.status.update(|s| s.end_turn(Phase::Error, None));
                    if text.is_some() {
                        self.conversation.push(Message::assistant(text, vec![]));
                    } else {
                        // Rien reçu dès la 1re étape : on retire la question pour que
                        // l'utilisateur puisse la reposer (sans effet si des outils ont tourné).
                        self.conversation.pop_last_user();
                    }
                    break;
                }
            }
        }

        ticker.abort();
        let messages = self.conversation.len();
        self.status.update(|s| s.messages = messages);
        self.refresh_provider_info(false);
        ui::end_of_turn();
    }

    /// Un appel au LLM : envoie toute la conversation + les outils, affiche le
    /// texte en streaming. Renvoie le texte reçu (même si interrompu) et l'issue.
    async fn call_llm(&self, step: usize) -> (String, StepOutcome) {
        let messages = self.conversation.len();
        self.status.update(|s| {
            s.messages = messages;
            s.begin_turn(step);
        });

        // `reply` et `view` vivent en dehors du future de streaming : même si on
        // l'interrompt, on garde le texte déjà reçu et on peut terminer l'affichage.
        let mut view = ui::ReplyView::new();
        let mut reply = String::new();

        let outcome = {
            let streaming = stream_reply(
                &self.client,
                self.conversation.messages(),
                &self.tool_definitions,
                self.effort.as_deref(),
                &mut reply,
                &mut view,
                &self.status,
            );

            // Course entre la réponse et Ctrl+C : le premier qui finit gagne.
            // Le perdant est droppé => si c'est le stream, la connexion HTTP est fermée.
            tokio::select! {
                result = streaming => match result {
                    Ok(result) => StepOutcome::Completed(result),
                    Err(err) => StepOutcome::Failed(err),
                },
                _ = tokio::signal::ctrl_c() => StepOutcome::Interrupted,
            }
        };

        view.finish();
        (reply, outcome)
    }

    /// Exécute les outils demandés, un par un, et ajoute chaque résultat à la
    /// conversation. Renvoie `false` si l'utilisateur a interrompu.
    async fn run_tool_calls(&mut self, calls: &[ToolCall]) -> bool {
        for call in calls {
            let name = &call.function.name;
            ui::tool_call(name, &call.function.arguments);
            self.status.update(|s| s.begin_tool(name));

            let output = tokio::select! {
                output = self.tools.call(name, &call.function.arguments) => Some(output),
                _ = tokio::signal::ctrl_c() => None,
            };

            match output {
                Some(output) => {
                    ui::tool_result_preview(&output);
                    self.conversation.push(Message::tool(&call.id, output));
                }
                None => {
                    ui::interrupted();
                    // Les appels restants doivent quand même avoir une réponse.
                    self.conversation.answer_pending_tool_calls(INTERRUPTED);
                    self.status.update(|s| s.phase = Phase::Interrupted);
                    return false;
                }
            }
        }
        true
    }

    /// `/effort` : affiche le niveau et les niveaux possibles.
    /// `/effort <niveau>` : le change. `/effort default` : revient au défaut du modèle.
    async fn effort_command(&mut self, level: Option<&str>) {
        let options = self.effort_options().await;

        match level {
            None => {}
            Some("default" | "défaut" | "defaut") => self.effort = None,
            Some(level) => match options.validate(level) {
                Ok(()) => self.effort = Some(level.to_string()),
                Err(reason) => {
                    ui::info(&format!("[{reason}]"));
                    return;
                }
            },
        }

        let effort = self.effort.clone();
        self.status.update(|s| s.effort = effort);
        ui::effort_info(self.effort.as_deref(), &options);
    }

    /// Ce que le fournisseur dit des niveaux de réflexion du modèle configuré.
    async fn effort_options(&self) -> EffortOptions {
        match self.client.backend() {
            Backend::OpenRouter => {
                // La liste des modèles est normalement déjà chargée (au démarrage).
                if self.status.read(|s| s.openrouter_models.is_empty())
                    && let Ok(models) = self.client.openrouter_models().await
                {
                    self.status.update(|s| s.openrouter_models = models);
                }
                let model = self.client.model();
                let info = self.status.read(|s| s.openrouter_models.get(model).cloned());
                EffortOptions::from_openrouter(info.as_ref(), model)
            }
            Backend::Ollama => match self.client.ollama_capabilities().await {
                Ok(capabilities) => EffortOptions::from_ollama(&capabilities),
                Err(_) => EffortOptions::unknown(),
            },
            Backend::Other => EffortOptions::unknown(),
        }
    }

    /// Exécute un outil à la main et affiche ce que le LLM recevrait.
    async fn run_tool(&self, name: &str, args: serde_json::Value) {
        let arguments = args.to_string(); // l'API transmet les arguments en chaîne JSON
        ui::tool_call(name, &arguments);

        tokio::select! {
            output = self.tools.call(name, &arguments) => ui::tool_result(&output),
            _ = tokio::signal::ctrl_c() => ui::interrupted(),
        }
    }

    /// Redessine la barre à intervalle régulier, même quand aucun token n'arrive
    /// (ex: pendant l'attente du premier token).
    fn spawn_status_ticker(&self) -> tokio::task::JoinHandle<()> {
        let status = self.status.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(STATUS_TICK).await;
                status.update(|_| {});
            }
        })
    }

    /// Récupère en arrière-plan les infos du fournisseur (crédits, modèle chargé...),
    /// pour ne jamais faire attendre l'utilisateur. Les erreurs sont ignorées :
    /// la barre affichera simplement moins d'infos.
    fn refresh_provider_info(&self, with_model_list: bool) {
        let client = self.client.clone();
        let status = self.status.clone();

        tokio::spawn(async move {
            match client.backend() {
                Backend::OpenRouter => {
                    if with_model_list && let Ok(models) = client.openrouter_models().await {
                        status.update(|s| s.openrouter_models = models);
                    }
                    if let Ok(account) = client.openrouter_account().await {
                        status.update(|s| s.openrouter_account = Some(account));
                    }
                }
                Backend::Ollama => {
                    // None = modèle pas (encore) chargé : on garde la dernière info connue.
                    if let Ok(Some(model)) = client.ollama_loaded_model().await {
                        status.update(|s| s.ollama_model = Some(model));
                    }
                }
                Backend::Other => {}
            }
        });
    }
}

/// Lit le flux événement par événement, affiche le texte et l'accumule dans `reply`.
async fn stream_reply(
    client: &LlmClient,
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
    reply: &mut String,
    view: &mut ui::ReplyView,
    status: &StatusBar,
) -> anyhow::Result<StreamResult> {
    let mut stream = client.stream_chat(messages, tools, effort).await?;

    while let Some(event) = stream.next_event().await? {
        match event {
            StreamEvent::Reasoning(text) => {
                let chars = text.chars().count();
                status.update_throttled(|s| s.on_reasoning(chars));
            }
            StreamEvent::Content(text) => {
                view.push(&text);
                reply.push_str(&text);
                let chars = text.chars().count();
                status.update_throttled(|s| s.on_content(chars));
            }
            StreamEvent::ToolCallStarted => {
                status.update_throttled(|s| s.on_content(0));
            }
        }
    }
    Ok(stream.finish())
}
