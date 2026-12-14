//! Tout l'affichage terminal est centralisé ici (couleurs ANSI, sans dépendance).

mod ansi;
mod markdown;
mod status_view;
mod statusbar;

use std::io::Write;

use ansi::{BOLD, CYAN, DIM, GREEN, MAGENTA, RED, RESET, YELLOW};
use markdown::MarkdownRenderer;

use crate::effort::{EffortOptions, Levels};
pub use statusbar::StatusBar;

fn flush() {
    let _ = std::io::stdout().flush();
}

pub fn banner(model: &str, base_url: &str) {
    println!("{BOLD}{CYAN}my_harness{RESET} {DIM}— modèle: {model} @ {base_url}{RESET}");
    println!("{DIM}Ctrl+C pendant une réponse : l'interrompre | /clear : vider le contexte | /quit ou Ctrl+D : quitter{RESET}");
    println!("{DIM}Tester les outils : /search <recherche> | /fetch <url> [offset] | Réflexion : /effort [niveau]{RESET}");
    println!();
}

/// Réponse à `/effort` : niveau actuel et niveaux possibles pour le modèle.
pub fn effort_info(current: Option<&str>, options: &EffortOptions) {
    let default = options.default.as_deref();
    match (current, default) {
        (Some(level), Some(d)) => {
            println!("Réflexion : {BOLD}{MAGENTA}{level}{RESET}{DIM} (défaut du modèle : {d}){RESET}")
        }
        (Some(level), None) => println!("Réflexion : {BOLD}{MAGENTA}{level}{RESET}"),
        (None, Some(d)) => println!("Réflexion : {BOLD}défaut du modèle{RESET}{DIM} ({d}){RESET}"),
        (None, None) => println!("Réflexion : {BOLD}défaut du modèle{RESET}"),
    }
    match &options.levels {
        Levels::Announced(levels) => {
            println!("Niveaux annoncés pour ce modèle : {}", levels.join(", "));
        }
        Levels::Standard(levels) => {
            println!("Niveaux standards (non précisés par le fournisseur) : {}", levels.join(", "));
        }
        Levels::Unsupported => println!("{YELLOW}Ce modèle ne gère pas de réglage de réflexion.{RESET}"),
    }
    if let Some(note) = &options.note {
        println!("{DIM}{note}{RESET}");
    }
    if options.levels != Levels::Unsupported {
        println!("{DIM}Changer : /effort <niveau> | revenir au défaut : /effort default{RESET}");
    }
    println!();
}

/// Un appel d'outil : son nom et ses arguments.
pub fn tool_call(name: &str, arguments: &str) {
    println!("{MAGENTA}⚙ {name}{RESET} {DIM}{arguments}{RESET}");
}

/// Le résultat d'un outil, tel que le LLM le recevra, avec sa taille.
pub fn tool_result(output: &str) {
    for line in output.lines() {
        println!("{DIM}│{RESET} {line}");
    }
    let chars = output.chars().count();
    println!("{DIM}└ {chars} caractères ≈ {} tokens{RESET}\n", chars.div_ceil(4));
}

pub fn prompt() {
    print!("{BOLD}{GREEN}vous  ›{RESET} ");
    flush();
}

/// Affichage d'une réponse du LLM en cours de streaming, rendue en Markdown.
///
/// Le préfixe `ia ›` n'est affiché qu'au premier texte reçu : une étape de la
/// boucle d'agent qui ne fait qu'appeler des outils n'affiche rien.
pub struct ReplyView {
    markdown: MarkdownRenderer,
    started: bool,
    ends_with_newline: bool,
}

impl ReplyView {
    pub fn new() -> Self {
        Self {
            markdown: MarkdownRenderer::new(),
            started: false,
            ends_with_newline: false,
        }
    }

    /// Affiche un morceau de réponse dès qu'il arrive (c'est ce qui donne l'effet "stream").
    pub fn push(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if !self.started {
            self.started = true;
            print!("{BOLD}{CYAN}agent ›{RESET} ");
        }
        print!("{}", self.markdown.push(delta));
        flush();
        self.ends_with_newline = delta.ends_with('\n');
    }

    /// Fin de la réponse (complète ou interrompue) : vide le rendu et revient à la ligne.
    pub fn finish(mut self) {
        if !self.started {
            return;
        }
        print!("{}", self.markdown.finish());
        if !self.ends_with_newline {
            println!();
        }
        flush();
    }
}

/// Aperçu du résultat d'un outil pendant la boucle d'agent : les premières
/// lignes seulement (le LLM, lui, reçoit tout).
pub fn tool_result_preview(output: &str) {
    const PREVIEW_LINES: usize = 3;
    const PREVIEW_WIDTH: usize = 110;

    let lines: Vec<&str> = output.lines().filter(|l| !l.trim().is_empty()).collect();
    for line in lines.iter().take(PREVIEW_LINES) {
        let short: String = line.chars().take(PREVIEW_WIDTH).collect();
        let ellipsis = if line.chars().count() > PREVIEW_WIDTH { "…" } else { "" };
        println!("{DIM}│ {short}{ellipsis}{RESET}");
    }
    let hidden = lines.len().saturating_sub(PREVIEW_LINES);
    let more = if hidden > 0 { format!("+{hidden} lignes · ") } else { String::new() };
    let chars = output.chars().count();
    println!("{DIM}└ {more}{chars} caractères ≈ {} tokens{RESET}", chars.div_ceil(4));
}

pub fn step_limit_reached(max_steps: usize) {
    println!("{YELLOW}[limite de {max_steps} étapes atteinte : envoie un message pour continuer]{RESET}");
}

pub fn interrupted() {
    println!("{YELLOW}[réponse interrompue]{RESET}");
}

/// Ligne vide entre deux échanges.
pub fn end_of_turn() {
    println!();
}

pub fn info(text: &str) {
    println!("{DIM}{text}{RESET}\n");
}

pub fn error(err: &anyhow::Error) {
    println!("{RED}Erreur : {err:#}{RESET}\n");
}

pub fn goodbye() {
    println!("\n{DIM}À bientôt !{RESET}");
}
