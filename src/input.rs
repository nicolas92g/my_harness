//! Terminal input on a dedicated thread, with `rustyline`: left/right arrows to
//! move the cursor, up/down for history, Emacs shortcuts (Ctrl+A/E/W...).
//!
//! Why a thread? Reading stdin blocks: the async loop waits for the result on
//! a channel without blocking the other tasks.
//!
//! The thread only reads on request (`next_line`). While typing, the terminal is
//! in raw mode and Ctrl+C is read as a key; the rest of the time it is in normal
//! mode, and Ctrl+C sends the signal that interrupts the current reply.

use rustyline::error::ReadlineError;
use rustyline::{DefaultEditor, Prompt};
use tokio::sync::mpsc;

use crate::ui;

/// `rustyline` needs the prompt to redraw the line. The uncolored version is
/// used to compute where to put the cursor.
struct UserPrompt {
    styled: String,
}

impl Prompt for UserPrompt {
    fn raw(&self) -> &str {
        ui::PROMPT
    }

    fn styled(&self) -> &str {
        &self.styled
    }
}

pub struct InputReader {
    requests: std::sync::mpsc::Sender<()>,
    lines: mpsc::UnboundedReceiver<Option<String>>,
}

impl InputReader {
    pub fn spawn() -> Self {
        let (requests, wanted) = std::sync::mpsc::channel();
        let (tx, lines) = mpsc::unbounded_channel();

        std::thread::spawn(move || {
            let mut editor = match DefaultEditor::new() {
                Ok(editor) => editor,
                Err(err) => return ui::error(&err.into()),
            };
            // Without a helper, rustyline prints the prompt without colors. `()` is the
            // empty helper: it just prints the `styled` version.
            editor.set_helper(Some(()));
            let prompt = UserPrompt { styled: ui::styled_prompt() };

            // One request = one line to read.
            for () in wanted {
                let line = match editor.readline(&prompt) {
                    Ok(line) => {
                        if !line.trim().is_empty() {
                            let _ = editor.add_history_entry(line.as_str());
                        }
                        Some(line)
                    }
                    Err(ReadlineError::Eof | ReadlineError::Interrupted) => None,
                    Err(err) => {
                        ui::error(&err.into());
                        None
                    }
                };
                if tx.send(line).is_err() {
                    break; // the receiver was closed: stop
                }
            }
        });

        Self { requests, lines }
    }

    /// Shows the prompt and waits for a line. `None`: Ctrl+C, Ctrl+D or stdin closed.
    pub async fn next_line(&mut self) -> Option<String> {
        self.requests.send(()).ok()?;
        self.lines.recv().await.flatten()
    }
}
