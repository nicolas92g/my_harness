//! Barre de statut fixée en bas du terminal.
//!
//! Principe : la séquence ANSI `ESC[1;Nr` (DECSTBM) limite le défilement aux
//! lignes 1 à N. Tout ce qu'on écrit normalement (prompt, réponses) défile dans
//! cette zone, et les lignes en dessous restent fixes : on y dessine la barre en
//! déplaçant le curseur, puis on le remet où il était.
//!
//!   ┌──────────────────────────┐
//!   │ vous › ...               │  lignes 1..N : zone qui défile
//!   │ ia   › ...               │
//!   ├──────────────────────────┤
//!   │ ◉ écriture │ ctx ...     │  lignes N+1..fin : barre fixe
//!   └──────────────────────────┘
//!
//! `StatusBar` est clonable : l'agent et les tâches en arrière-plan (infos du
//! fournisseur, redimensionnement) partagent le même état via `Arc<Mutex<_>>`.

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::status_view::{self, HEIGHT};
use crate::status::Status;

/// Pendant le streaming, on ne redessine pas plus de 10 fois par seconde.
const MIN_REDRAW_INTERVAL: Duration = Duration::from_millis(100);

// Séquences ANSI utilisées ici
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
    /// Faux si la sortie n'est pas un terminal (ex: redirigée vers un fichier).
    enabled: bool,
    width: u16,
    height: u16,
    last_draw: Option<Instant>,
}

/// Remet le terminal dans son état normal quand il est droppé (fin du programme,
/// erreur ou panic) : sinon la zone de défilement resterait réduite.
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
            // On fait d'abord de la place en bas (si le curseur y est, la barre
            // recouvrirait du texte), puis on réserve les lignes du bas.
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

    /// Modifie l'état et redessine la barre.
    pub fn update(&self, change: impl FnOnce(&mut Status)) {
        let mut inner = self.lock();
        change(&mut inner.status);
        inner.redraw();
    }

    /// Comme `update`, mais ne redessine que si le dernier dessin est assez ancien.
    /// Pour les mises à jour très fréquentes (chaque token reçu).
    pub fn update_throttled(&self, change: impl FnOnce(&mut Status)) {
        let mut inner = self.lock();
        change(&mut inner.status);
        if inner.last_draw.is_none_or(|t| t.elapsed() >= MIN_REDRAW_INTERVAL) {
            inner.redraw();
        }
    }

    /// Lit l'état sans le modifier ni redessiner.
    pub fn read<R>(&self, read: impl FnOnce(&Status) -> R) -> R {
        read(&self.lock().status)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // Si un thread a paniqué en tenant le verrou, l'état reste utilisable.
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Quand la fenêtre change de taille, le terminal envoie le signal SIGWINCH :
    /// on recalcule la zone de défilement et on redessine.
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
            // ESC[ligne;colonneH : déplace le curseur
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

/// Réserve les `HEIGHT` dernières lignes. DECSTBM ramène le curseur en haut
/// de l'écran : on le sauvegarde avant et on le restaure après.
fn set_scroll_region(height: u16) -> String {
    format!("{SAVE_CURSOR}\x1b[1;{}r{RESTORE_CURSOR}", height - HEIGHT)
}

fn terminal_size() -> Option<(u16, u16)> {
    terminal_size::terminal_size().map(|(w, h)| (w.0, h.0))
}

/// Une seule écriture par dessin : les séquences ne peuvent pas être coupées
/// par un `print!` venant d'ailleurs.
fn write_out(s: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(s.as_bytes());
    let _ = stdout.flush();
}
