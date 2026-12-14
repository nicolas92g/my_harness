//! Rendu Markdown -> terminal, en streaming.
//!
//! La difficulté : le texte arrive par petits morceaux, et un marqueur peut être
//! coupé en deux (`*` dans un chunk, `*gras**` dans le suivant). On ne peut pas
//! attendre la réponse complète sans perdre l'effet "stream".
//!
//! Solution : une machine à états qui lit caractère par caractère et ne retient
//! que le strict minimum :
//!   - en début de ligne, les quelques caractères qui décident du type de ligne
//!     (`## `, `- `, `1. `, ``` ``` ```, `> `...) ;
//!   - dans la ligne, un `*` ou `~` en attente, pour savoir s'il est simple ou double ;
//!   - un lien `[texte](url)` en cours, affiché d'un coup une fois complet.
//!
//! Supporté : titres, **gras**, *italique*, ~~barré~~, `code`, blocs de code,
//! listes, citations, séparateurs `---`, liens.
//!
//! Un titre, un bloc de code ou un séparateur en tout début de réponse commence
//! sur sa propre ligne (la réponse est affichée juste après le préfixe `ia ›`).

use super::ansi::{BLUE, BOLD, CYAN, DIM, ITALIC, RESET, STRIKE, UNDERLINE, YELLOW};

const CODE: &str = YELLOW;
const RULE_WIDTH: usize = 40;
/// Au-delà, un `[` sans `]` est considéré comme du texte normal (évite de bloquer l'affichage).
const MAX_LINK_TEXT: usize = 200;

/// Lecture d'un lien `[texte](url)`, étape par étape.
#[derive(Default)]
enum Link {
    #[default]
    None,
    /// Après `[` : on lit le texte.
    Text(String),
    /// Après `]` : on attend `(`.
    AfterText(String),
    /// Après `(` : on lit l'url.
    Url(String, String),
}

#[derive(Default)]
pub struct MarkdownRenderer {
    /// Vrai tant qu'aucun '\n' n'a été rencontré.
    first_line: bool,
    /// Vrai tant qu'on n'a pas encore décidé du type de la ligne courante.
    at_line_start: bool,
    /// Début de ligne retenu en attendant de pouvoir décider.
    line_prefix: String,

    /// On est sur une ligne ``` (ouverture ou fermeture de bloc de code).
    in_fence_line: bool,
    /// Ce qui suit ``` (le langage, ex: "rust").
    fence_info: String,
    in_code_block: bool,

    /// Style appliqué à toute la ligne (titre, citation).
    line_style: &'static str,
    bold: bool,
    italic: bool,
    strike: bool,
    code: bool,
    /// Marqueur `*`, `**`, `~` ou `~~` vu mais pas encore interprété.
    pending: String,
    link: Link,
}

impl MarkdownRenderer {
    pub fn new() -> Self {
        Self {
            first_line: true,
            at_line_start: true,
            ..Default::default()
        }
    }

    /// Consomme un morceau de texte, renvoie ce qu'il faut afficher (avec codes ANSI).
    pub fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for c in text.chars() {
            self.feed(c, &mut out);
        }
        out
    }

    /// Fin du flux : vide ce qui était retenu et remet le terminal dans son style normal.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        let link_open = !matches!(self.link, Link::None);
        if self.in_fence_line || link_open || !self.line_prefix.is_empty() || !self.pending.is_empty()
        {
            self.flush_line(&mut out);
        }
        out.push_str(RESET);
        *self = Self::new();
        out
    }

    // ------------------------------------------------------------------

    fn feed(&mut self, c: char, out: &mut String) {
        if c == '\r' {
            return;
        }
        if c == '\n' {
            self.end_line(out);
        } else if self.in_fence_line {
            self.fence_info.push(c);
        } else if self.at_line_start {
            self.line_prefix.push(c);
            self.resolve_line_start(out);
        } else if self.in_code_block {
            out.push(c); // dans un bloc de code : texte brut
        } else {
            self.inline(c, out);
        }
    }

    /// Essaie de déterminer le type de ligne à partir du début retenu.
    /// Chaque `return` sans `end_prefix()` signifie : "pas encore assez d'info, on attend".
    fn resolve_line_start(&mut self, out: &mut String) {
        let p = self.line_prefix.clone();
        let t = p.trim_start();
        let indent = &p[..p.len() - t.len()];
        let Some(first) = t.chars().next() else {
            return; // que des espaces pour l'instant
        };

        // Bloc de code ``` (ouverture ou fermeture)
        if t.len() < 3 && "```".starts_with(t) {
            return;
        }
        if t.starts_with("```") {
            self.end_prefix();
            self.in_fence_line = true;
            return;
        }
        if self.in_code_block {
            self.end_prefix();
            out.push_str(&format!("{DIM}│{RESET} {CODE}{p}"));
            return;
        }

        // Titres : "# ", "## ", ...
        let hashes = t.chars().take_while(|&c| c == '#').count();
        if hashes == t.len() && hashes <= 6 {
            return;
        }
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            self.end_prefix();
            self.block_break(out);
            self.line_style = header_style(hashes);
            out.push_str(&self.style());
            return;
        }

        // Listes à puces "- ", "* ", "+ " et séparateurs "---"
        if matches!(first, '-' | '*' | '+' | '_') {
            if t.len() == 1 {
                return;
            }
            if first != '_' && t[1..].starts_with(' ') {
                self.end_prefix();
                out.push_str(&format!("{indent}{CYAN}•{RESET} "));
                return;
            }
            if first != '+' && t.chars().all(|c| c == first) {
                return; // peut-être un séparateur "---" : on attend la fin de ligne
            }
        }

        // Listes numérotées "1. "
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits > 0 {
            let rest = &t[digits..];
            if rest.is_empty() || rest == "." || rest == ")" {
                return;
            }
            if rest == ". " || rest == ") " {
                self.end_prefix();
                out.push_str(&format!("{indent}{CYAN}{}{RESET} ", t.trim_end()));
                return;
            }
        }

        // Citations "> "
        if first == '>' {
            if t.len() == 1 {
                return;
            }
            self.end_prefix();
            out.push_str(&format!("{indent}{DIM}│{RESET} "));
            self.line_style = ITALIC;
            out.push_str(&self.style());
            for c in t[1..].trim_start().chars() {
                self.inline(c, out);
            }
            return;
        }

        // Ligne de texte normale
        self.end_prefix();
        for c in p.chars() {
            self.inline(c, out);
        }
    }

    fn end_prefix(&mut self) {
        self.at_line_start = false;
        self.line_prefix.clear();
    }

    /// Un élément de bloc en tout début de réponse passe à la ligne
    /// (sinon il s'afficherait collé au préfixe `ia ›`).
    fn block_break(&self, out: &mut String) {
        if self.first_line {
            out.push('\n');
        }
    }

    /// Mise en forme à l'intérieur d'une ligne : gras, italique, code, liens...
    fn inline(&mut self, c: char, out: &mut String) {
        if self.code {
            if c == '`' {
                self.code = false;
                out.push_str(&self.style());
            } else {
                out.push(c);
            }
            return;
        }

        if !matches!(self.link, Link::None) {
            self.link_char(c, out);
            return;
        }

        if let Some(marker) = self.pending.chars().next() {
            if c == marker && self.pending.len() == 1 {
                self.pending.push(c); // "*" devient "**"
                return;
            }
            self.resolve_pending(Some(c), out);
        }

        match c {
            '`' => {
                self.code = true;
                out.push_str(&self.style());
            }
            '[' => self.link = Link::Text(String::new()),
            '*' | '~' => self.pending.push(c),
            _ => out.push(c),
        }
    }

    /// Avance dans la lecture d'un lien `[texte](url)`.
    fn link_char(&mut self, c: char, out: &mut String) {
        match std::mem::take(&mut self.link) {
            Link::None => unreachable!(),

            Link::Text(text) if c == ']' => self.link = Link::AfterText(text),
            Link::Text(text) if text.len() >= MAX_LINK_TEXT => {
                out.push('[');
                out.push_str(&text);
                self.inline(c, out);
            }
            Link::Text(mut text) => {
                text.push(c);
                self.link = Link::Text(text);
            }

            Link::AfterText(text) if c == '(' => self.link = Link::Url(text, String::new()),
            Link::AfterText(text) => {
                // "[1]" ou "[ ]" : pas un lien finalement
                out.push_str(&format!("[{text}]"));
                self.inline(c, out);
            }

            Link::Url(text, url) if c == ')' => {
                let style = self.style();
                out.push_str(&format!("{UNDERLINE}{BLUE}{text}{style}"));
                if url != text {
                    out.push_str(&format!(" {DIM}({url}){style}"));
                }
            }
            Link::Url(text, url) if c.is_whitespace() => {
                // Une url ne contient pas d'espace : pas un lien finalement
                out.push_str(&format!("[{text}]({url}"));
                self.inline(c, out);
            }
            Link::Url(text, mut url) => {
                url.push(c);
                self.link = Link::Url(text, url);
            }
        }
    }

    /// Lien incomplet en fin de ligne : on l'affiche tel quel.
    fn flush_link(&mut self, out: &mut String) {
        match std::mem::take(&mut self.link) {
            Link::None => {}
            Link::Text(text) => out.push_str(&format!("[{text}")),
            Link::AfterText(text) => out.push_str(&format!("[{text}]")),
            Link::Url(text, url) => out.push_str(&format!("[{text}]({url}")),
        }
    }

    /// Décide si le marqueur en attente ouvre/ferme un style ou est du texte normal.
    fn resolve_pending(&mut self, next: Option<char>, out: &mut String) {
        let marker = std::mem::take(&mut self.pending);
        // Un marqueur suivi d'un espace n'ouvre rien : "2 * 3" reste tel quel.
        let next_is_space = next.is_none_or(|c| c.is_whitespace());

        let flag = match marker.as_str() {
            "**" => &mut self.bold,
            "*" => &mut self.italic,
            "~~" => &mut self.strike,
            _ => {
                out.push_str(&marker); // "~" seul : texte normal
                return;
            }
        };

        if *flag || !next_is_space {
            *flag = !*flag;
            out.push_str(&self.style());
        } else {
            out.push_str(&marker);
        }
    }

    fn end_line(&mut self, out: &mut String) {
        self.flush_line(out);
        out.push_str(RESET);
        out.push('\n');
        self.at_line_start = true;
        self.first_line = false;
    }

    /// Termine la ligne courante (sans écrire le '\n').
    fn flush_line(&mut self, out: &mut String) {
        if self.in_fence_line {
            self.in_fence_line = false;
            let lang = std::mem::take(&mut self.fence_info);
            if self.in_code_block {
                out.push_str(&format!("{DIM}└─{RESET}"));
            } else {
                self.block_break(out);
                out.push_str(&format!("{DIM}┌─ {}{RESET}", lang.trim()));
            }
            self.in_code_block = !self.in_code_block;
        } else if self.at_line_start {
            // Ligne jamais "décidée" : vide, "---", "#", "-"...
            let p = std::mem::take(&mut self.line_prefix);
            if self.in_code_block {
                out.push_str(&format!("{DIM}│{RESET} {CODE}{p}"));
            } else if is_rule(&p) {
                self.block_break(out);
                out.push_str(&format!("{DIM}{}{RESET}", "─".repeat(RULE_WIDTH)));
            } else {
                for c in p.chars() {
                    self.inline(c, out);
                }
            }
        }

        self.flush_link(out);
        if !self.pending.is_empty() {
            self.resolve_pending(None, out);
        }

        // Les styles inline ne débordent jamais sur la ligne suivante.
        self.line_style = "";
        self.bold = false;
        self.italic = false;
        self.strike = false;
        self.code = false;
    }

    /// Séquence ANSI correspondant à l'état courant (on repart toujours de RESET).
    fn style(&self) -> String {
        let mut s = String::from(RESET);
        s.push_str(self.line_style);
        if self.bold {
            s.push_str(BOLD);
        }
        if self.italic {
            s.push_str(ITALIC);
        }
        if self.strike {
            s.push_str(STRIKE);
        }
        if self.code {
            s.push_str(CODE);
        }
        s
    }
}

fn header_style(level: usize) -> &'static str {
    match level {
        1 => "\x1b[1m\x1b[4m\x1b[35m", // gras + souligné + magenta
        2 => "\x1b[1m\x1b[36m",        // gras + cyan
        _ => "\x1b[1m",                // gras
    }
}

fn is_rule(line: &str) -> bool {
    let t: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    t.len() >= 3 && ['-', '*', '_'].iter().any(|&m| t.chars().all(|c| c == m))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(chunks: &[&str]) -> String {
        let mut md = MarkdownRenderer::new();
        let mut out: String = chunks.iter().map(|c| md.push(c)).collect();
        out.push_str(&md.finish());
        out
    }

    /// Retire les codes ANSI pour comparer le texte visible.
    fn visible(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn bold_and_italic() {
        let out = render(&["du **gras** et de l'*italique*"]);
        assert!(out.contains(&format!("{BOLD}gras")));
        assert!(out.contains(&format!("{ITALIC}italique")));
        assert_eq!(visible(&out), "du gras et de l'italique");
    }

    #[test]
    fn marker_split_across_chunks() {
        let out = render(&["du *", "*gr", "as*", "* !"]);
        assert!(out.contains(&format!("{BOLD}gr")));
        assert_eq!(visible(&out), "du gras !");
    }

    #[test]
    fn same_output_whatever_the_chunking() {
        let text = "# Titre\n- **a** et *b* `c`\n1. un [lien](https://a.b)\n> cité\n---\n```rust\nlet x = 1;\n```\nfin [1]\n";
        let one_char_chunks: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = one_char_chunks.iter().map(String::as_str).collect();
        assert_eq!(render(&[text]), render(&refs));
    }

    #[test]
    fn lone_star_is_kept() {
        assert_eq!(visible(&render(&["2 * 3 = 6"])), "2 * 3 = 6");
    }

    #[test]
    fn snake_case_is_untouched() {
        assert_eq!(visible(&render(&["mon_fichier_test.rs"])), "mon_fichier_test.rs");
    }

    #[test]
    fn block_elements() {
        let out = visible(&render(&["## Titre\n- item\n3. trois\n> cité\n---\n"]));
        let rule = "─".repeat(RULE_WIDTH);
        assert_eq!(out, format!("\nTitre\n• item\n3. trois\n│ cité\n{rule}\n"));
    }

    #[test]
    fn code_block_is_raw() {
        let out = visible(&render(&["```rust\nlet **x** = 1;\n```\n"]));
        assert_eq!(out, "\n┌─ rust\n│ let **x** = 1;\n└─\n");
    }

    #[test]
    fn leading_block_goes_to_new_line_only_at_start() {
        assert_eq!(visible(&render(&["# Titre\n# Autre\n"])), "\nTitre\nAutre\n");
        assert_eq!(visible(&render(&["Intro\n## Titre\n"])), "Intro\nTitre\n");
    }

    #[test]
    fn links() {
        let out = render(&["voir [la doc](https://doc.rs) ici"]);
        assert!(out.contains(&format!("{UNDERLINE}{BLUE}la doc")));
        assert_eq!(visible(&out), "voir la doc (https://doc.rs) ici");

        // texte == url : on ne répète pas l'url
        assert_eq!(visible(&render(&["[https://a.b](https://a.b)"])), "https://a.b");
    }

    #[test]
    fn brackets_that_are_not_links() {
        assert_eq!(visible(&render(&["note [1] et [a](b c"])), "note [1] et [a](b c");
        assert_eq!(visible(&render(&["- [ ] tâche"])), "• [ ] tâche");
        assert_eq!(visible(&render(&["[non fermé"])), "[non fermé");
    }
}
