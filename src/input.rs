//! Lecture du terminal dans un thread dédié.
//!
//! Pourquoi un thread ? Lire stdin est bloquant. En le faisant dans un thread
//! qui envoie chaque ligne dans un channel, la boucle async peut attendre
//! une ligne ET Ctrl+C en même temps (avec `tokio::select!`).

use std::io::BufRead;
use tokio::sync::mpsc;

pub struct InputReader {
    rx: mpsc::UnboundedReceiver<String>,
}

impl InputReader {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();

        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break; // le récepteur a été fermé : on arrête
                }
            }
            // Fin du thread => `tx` est droppé => `recv()` renverra None (EOF / Ctrl+D)
        });

        Self { rx }
    }

    /// Prochaine ligne tapée, ou `None` si stdin est fermé.
    pub async fn next_line(&mut self) -> Option<String> {
        self.rx.recv().await
    }
}
