//! Sessions saved as JSONL: one file per session, one JSON line per message,
//! appended as it comes (append-only). A crash loses nothing.
//!
//!   {"ts":1765720212,"role":"user","content":"hi"}
//!   {"ts":1765720214,"role":"assistant","content":"Hello!"}
//!   {"ts":1765720230,"title":"Discovery"}      <- /rename (the last one wins)
//!   {"ts":1765720290,"checkpoint":true}        <- compaction: the context restarts
//!   {"ts":1765720290,"role":"user","content":"<conversation-checkpoint>…"}
//!   {"ts":1765720290,"role":"assistant",…}     <- the messages kept, written again
//!
//! The file keeps the whole history; reading it back starts from the last
//! checkpoint, which gives the context as it was.
//!
//! Files go to `.sessions/` at the project root, whatever directory the
//! harness is started from.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Context;
use serde::Serialize;
use serde_json::Value;

use crate::clock;
use crate::llm::Message;

/// Path fixed at compile time: the directory that contains `Cargo.toml`.
const SESSIONS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.sessions");

/// One line of the file: the message, plus the time it was added.
#[derive(Serialize)]
struct Entry<'a> {
    ts: u64,
    #[serde(flatten)]
    message: &'a Message,
}

/// A metadata line: the name given with /rename.
#[derive(Serialize)]
struct TitleEntry<'a> {
    ts: u64,
    title: &'a str,
}

/// A compaction line: the next lines are the new context.
#[derive(Serialize)]
struct CheckpointEntry {
    ts: u64,
    checkpoint: bool,
}

/// The content of a session file read back.
pub struct SavedSession {
    pub path: PathBuf,
    pub title: Option<String>,
    /// The context: the messages since the last checkpoint.
    pub messages: Vec<Message>,
    /// The first question of the session, even if it was compacted away.
    first_question: Option<String>,
}

impl SavedSession {
    /// The name to display: the title, otherwise the start of the first question.
    pub fn label(&self) -> String {
        if let Some(title) = &self.title {
            return title.clone();
        }
        match self.first_question.as_deref() {
            Some(text) if text.chars().count() > 60 => format!("{}…", text.chars().take(60).collect::<String>()),
            Some(text) => text.to_string(),
            None => "(empty)".to_string(),
        }
    }

    /// Reads a file back. Unreadable lines (e.g. an interrupted write) are ignored.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut session = Self { path: path.to_path_buf(), title: None, messages: vec![], first_question: None };
        for line in BufReader::new(file).lines() {
            let Ok(value) = serde_json::from_str::<Value>(&line?) else { continue };
            if let Some(title) = value.get("title").and_then(Value::as_str) {
                session.title = Some(title.to_string());
            } else if value.get("checkpoint").is_some() {
                session.messages.clear();
            } else if let Ok(message) = serde_json::from_value::<Message>(value) {
                // `ts` is ignored: serde does not reject unknown fields.
                if let Message::User { content } = &message
                    && session.first_question.is_none()
                {
                    session.first_question = Some(content.clone());
                }
                session.messages.push(message);
            }
        }
        Ok(session)
    }
}

/// The saved sessions, most recently modified first.
pub fn list() -> Vec<SavedSession> {
    let Ok(entries) = fs::read_dir(SESSIONS_DIR) else { return vec![] };
    let mut found: Vec<(SystemTime, SavedSession)> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .filter_map(|path| {
            let modified = fs::metadata(&path).and_then(|m| m.modified()).ok()?;
            Some((modified, SavedSession::load(&path).ok()?))
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, session)| session).collect()
}

pub struct SessionLog {
    path: PathBuf,
    /// Opened on the first message written: a session with no exchange leaves no file.
    file: Option<File>,
}

impl SessionLog {
    /// Prepares a new session (the file is not created yet).
    pub fn new() -> Self {
        let name = format!("{}.jsonl", clock::utc_timestamp(clock::now()));
        Self { path: PathBuf::from(SESSIONS_DIR).join(name), file: None }
    }

    /// Resumes an existing file: the next messages will be appended to it.
    pub fn reopen(path: &Path) -> anyhow::Result<Self> {
        let file = OpenOptions::new().append(true).open(path)?;
        Ok(Self { path: path.to_path_buf(), file: Some(file) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// True if the file has already been created.
    pub fn started(&self) -> bool {
        self.file.is_some()
    }

    /// Appends a message to the end of the file.
    pub fn append(&mut self, message: &Message) -> anyhow::Result<()> {
        self.write_line(&Entry { ts: clock::now(), message })
    }

    /// Marks a compaction: the messages written next replace the context.
    pub fn mark_checkpoint(&mut self) -> anyhow::Result<()> {
        self.write_line(&CheckpointEntry { ts: clock::now(), checkpoint: true })
    }

    /// Records a new title (a line is appended, the file is never rewritten).
    pub fn set_title(&mut self, title: &str) -> anyhow::Result<()> {
        self.write_line(&TitleEntry { ts: clock::now(), title })
    }

    fn write_line(&mut self, entry: &impl Serialize) -> anyhow::Result<()> {
        let file = match &mut self.file {
            Some(file) => file,
            None => {
                fs::create_dir_all(SESSIONS_DIR)?;
                let file = OpenOptions::new().create(true).append(true).open(&self.path)?;
                self.file.insert(file)
            }
        };
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        // One write per line: no half-written line if we are cut off.
        file.write_all(line.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_session_round_trip() {
        let dir = std::env::temp_dir().join(format!("my_harness_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        let lines = [
            r#"{"ts":1,"role":"system","content":"sys"}"#,
            r#"{"ts":2,"role":"user","content":"hi"}"#,
            r#"{"ts":3,"title":"First"}"#,
            r#"{"ts":4,"role":"assistant","content":"Hello"}"#,
            r#"{"ts":5,"title":"Second"}"#,
            r#"{"ts":6,"role":"assis"#, // line cut by a crash
        ];
        fs::write(&path, lines.join("\n")).unwrap();

        let mut session = SavedSession::load(&path).unwrap();
        assert_eq!(session.messages.len(), 3);
        assert_eq!(session.title.as_deref(), Some("Second"));
        assert_eq!(session.label(), "Second");

        // After a checkpoint, the context restarts; the label stays the first question.
        let more = [r#"{"ts":7,"checkpoint":true}"#, r#"{"ts":7,"role":"user","content":"summary"}"#];
        fs::write(&path, format!("{}\n{}", lines[..4].join("\n"), more.join("\n"))).unwrap();
        session = SavedSession::load(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(session.messages.len(), 1);
        session.title = None;
        assert_eq!(session.label(), "hi");
    }

    #[test]
    fn entry_is_the_message_plus_a_timestamp() {
        let message = Message::user("hi");
        let json = serde_json::to_value(Entry { ts: 42, message: &message }).unwrap();
        assert_eq!(json, serde_json::json!({ "ts": 42, "role": "user", "content": "hi" }));
    }
}
