//! Status bar pinned to the bottom of the terminal.
//!
//! How it works: the ANSI sequence `ESC[1;Nr` (DECSTBM) limits scrolling to
//! lines 1 to N. Everything written normally (prompt, replies) scrolls in that
//! region, and the lines below stay fixed: the bar is drawn there by moving the
//! cursor, which is then put back where it was.

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::status_view::{self, HEIGHT};
use crate::status::Status;

/// While streaming, redraw at most 10 times per second.
const MIN_REDRAW_INTERVAL: Duration = Duration::from_millis(100);

// ANSI sequences used here
const SAVE_CURSOR: &str = "\x1b7";
const RESTORE_CURSOR: &str = "\x1b8";
const RESET_SCROLL_REGION: &str = "\x1b[r";
const CLEAR_LINE: &str = "\x1b[2K";
const CLEAR_TO_END: &str = "\x1b[J";

#[derive(Clone)]
pub struct StatusBar {
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    status: Status,
    /// False if the output is not a terminal (e.g. redirected to a file).
    enabled: bool,
    width: u16,
    height: u16,
    last_draw: Option<Instant>,
}

/// Restores the terminal to its normal state when dropped (end of program,
/// error or panic): otherwise the scroll region would stay shrunk.
pub struct TerminalGuard {
    bar: StatusBar,
}

impl StatusBar {
    pub fn install(status: Status) -> (Self, TerminalGuard) {
        let size = terminal_size();
        let enabled = std::io::stdout().is_terminal() && size.is_some_and(|(_, h)| h > HEIGHT + 5);
        let (width, height) = size.unwrap_or((80, 24));

        let bar = Self {
            inner: Arc::new(Mutex::new(Inner {
                status,
                enabled,
                width,
                height,
                last_draw: None,
            })),
        };

        if enabled {
            let mut inner = bar.lock();
            // First make room at the bottom (if the cursor is there, the bar would
            // cover text), then reserve the bottom lines.
            let mut out = "\n".repeat(HEIGHT as usize);
            out.push_str(&format!("\x1b[{HEIGHT}A"));
            out.push_str(&set_scroll_region(height));
            inner.draw_into(&mut out);
            write_out(&out);
            drop(inner);
            bar.listen_for_resize();
        }

        (bar.clone(), TerminalGuard { bar })
    }

    /// Changes the state and redraws the bar.
    pub fn update(&self, change: impl FnOnce(&mut Status)) {
        let mut inner = self.lock();
        change(&mut inner.status);
        inner.redraw();
    }

    /// Like `update`, but only redraws if the last draw is old enough.
    /// For very frequent updates (every token received).
    pub fn update_throttled(&self, change: impl FnOnce(&mut Status)) {
        let mut inner = self.lock();
        change(&mut inner.status);
        if inner.last_draw.is_none_or(|t| t.elapsed() >= MIN_REDRAW_INTERVAL) {
            inner.redraw();
        }
    }

    /// Reads the state without changing it or redrawing.
    pub fn read<R>(&self, read: impl FnOnce(&Status) -> R) -> R {
        read(&self.lock().status)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // If a thread panicked while holding the lock, the state stays usable.
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// When the window is resized, the terminal sends the SIGWINCH signal:
    /// recompute the scroll region and redraw.
    fn listen_for_resize(&self) {
        use tokio::signal::unix::{SignalKind, signal};

        let bar = self.clone();
        tokio::spawn(async move {
            let Ok(mut resized) = signal(SignalKind::window_change()) else {
                return;
            };
            while resized.recv().await.is_some() {
                bar.on_resize();
            }
        });
    }

    fn on_resize(&self) {
        let mut inner = self.lock();
        let Some((width, height)) = terminal_size() else { return };
        if !inner.enabled || height <= HEIGHT + 5 {
            return;
        }
        let mut out = format!("{SAVE_CURSOR}{RESET_SCROLL_REGION}{RESTORE_CURSOR}");
        inner.width = width;
        inner.height = height;
        out.push_str(&set_scroll_region(height));
        inner.draw_into(&mut out);
        write_out(&out);
    }
}

impl Inner {
    fn redraw(&mut self) {
        if self.enabled {
            let mut out = String::new();
            self.draw_into(&mut out);
            write_out(&out);
        }
    }

    fn draw_into(&mut self, out: &mut String) {
        let top = self.height - HEIGHT + 1;
        let lines = status_view::render(&self.status, self.width as usize);

        out.push_str(SAVE_CURSOR);
        for (i, line) in lines.iter().enumerate() {
            // ESC[row;columnH: moves the cursor
            out.push_str(&format!("\x1b[{};1H{CLEAR_LINE}{line}", top + i as u16));
        }
        out.push_str(RESTORE_CURSOR);
        self.last_draw = Some(Instant::now());
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let mut inner = self.bar.lock();
        if inner.enabled {
            inner.enabled = false;
            let top = inner.height - HEIGHT + 1;
            write_out(&format!(
                "{SAVE_CURSOR}{RESET_SCROLL_REGION}\x1b[{top};1H{CLEAR_TO_END}{RESTORE_CURSOR}"
            ));
        }
    }
}

/// Reserves the last `HEIGHT` lines. DECSTBM moves the cursor to the top of the
/// screen: save it before and restore it after.
fn set_scroll_region(height: u16) -> String {
    format!("{SAVE_CURSOR}\x1b[1;{}r{RESTORE_CURSOR}", height - HEIGHT)
}

fn terminal_size() -> Option<(u16, u16)> {
    terminal_size::terminal_size().map(|(w, h)| (w.0, h.0))
}

/// A single write per draw: the sequences cannot be split by a `print!`
/// coming from elsewhere.
fn write_out(s: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(s.as_bytes());
    let _ = stdout.flush();
}
