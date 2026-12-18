//! Entry point: wires the pieces together and starts the agent loop.

mod agent;
mod clock;
mod compaction;
mod config;
mod conversation;
mod effort;
mod environment;
mod input;
mod llm;
mod session;
mod settings;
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

    let config = Config::load()?;
    let client = LlmClient::new(&config.model);
    let conversation = Conversation::new(&config.system_prompt).with_log();
    let input = InputReader::spawn();
    let tools = ToolRegistry::new(config.jina_api_key.clone(), config.workspace.clone())?;

    // `_terminal_guard` restores the terminal when main ends (even on error).
    let status = Status::new(client.backend(), client.model());
    let (status_bar, _terminal_guard) = StatusBar::install(status);

    let mut agent = Agent::new(client, conversation, input, status_bar, tools, config.compaction);
    agent.run().await
}
