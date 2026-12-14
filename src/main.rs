//! Point d'entrée : assemble les briques et lance la boucle de l'agent.

mod agent;
mod config;
mod conversation;
mod effort;
mod input;
mod llm;
mod status;
mod tools;
mod ui;

use agent::Agent;
use config::Config;
use conversation::Conversation;
use input::InputReader;
use llm::LlmClient;
use status::Status;
use tools::ToolRegistry;
use ui::StatusBar;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
   
    dotenvy::dotenv().ok();

    let config = Config::from_env();
    let client = LlmClient::new(&config);
    let conversation = Conversation::new(&config.system_prompt);
    let input = InputReader::spawn();
    let tools = ToolRegistry::new(config.jina_api_key.clone())?;

    // `_terminal_guard` restaure le terminal à la fin de main (même en cas d'erreur).
    let status = Status::new(config.backend(), &config.model, conversation.len());
    let (status_bar, _terminal_guard) = StatusBar::install(status);

    let mut agent = Agent::new(client, conversation, input, status_bar, tools);
    agent.run().await
}
