//! English and German.
//!
//! * [`detect`]: which language a turn is in (cheap word test, no model).
//! * [`german_to_grammar`]: rewrites common German commands into the English
//!   phrasing the Stage 0 grammar already understands, so German commands
//!   take the same instant, offline path ("öffne Notizen" -> "open Notizen").
//! * [`say`]: the agent's own fixed phrases in the turn's language.

use regex::Regex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    En,
    De,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::De => "de",
        }
    }

    /// `voice.language`: "auto" (detect each turn), "en" or "de".
    pub fn for_turn(setting: &str, text: &str) -> Lang {
        match setting.trim().to_lowercase().as_str() {
            "de" | "german" | "deutsch" => Lang::De,
            "en" | "english" => Lang::En,
            _ => detect(text),
        }
    }
}

/// German or English? Umlauts/ß, or German function and command words, win.
pub fn detect(text: &str) -> Lang {
    let lower = text.to_lowercase();
    if lower.contains(['ä', 'ö', 'ü', 'ß']) {
        return Lang::De;
    }
    const DE: &[&str] = &[
        "der", "die", "das", "und", "ist", "nicht", "ich", "mir", "mich", "bitte", "ein", "eine", "einen", "auf", "für", "mit", "zu",
        "öffne", "oeffne", "schließe", "schliesse", "drücke", "druecke", "tippe", "schreibe", "klicke", "suche", "zeige", "lies",
        "wechsle", "starte", "mach", "mache", "ja", "nein", "stopp", "hilfe", "wiederhole", "lauter", "leiser", "was", "wie", "wo",
        "dann", "danach", "neue", "neuen", "datei", "fenster", "beleg", "betrag", "speichern", "rückgängig", "kopieren", "einfügen",
    ];
    const EN: &[&str] = &[
        "the", "and", "is", "not", "i", "me", "my", "please", "a", "an", "on", "for", "with", "to", "open", "close", "type", "press",
        "click", "search", "show", "read", "switch", "start", "what", "how", "where", "then", "new", "file", "window", "yes", "no",
    ];
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let de = words.iter().filter(|w| DE.contains(w)).count();
    let en = words.iter().filter(|w| EN.contains(w)).count();
    if de > en {
        Lang::De
    } else {
        Lang::En
    }
}

fn rules() -> &'static [(Regex, &'static str)] {
    static R: std::sync::OnceLock<Vec<(Regex, &'static str)>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let table: &[(&str, &str)] = &[
            // Clause joiners
            (r"\s*,?\s+(?:und dann|und danach|danach|dann|und)\s+", " and then "),
            // Conversation control
            (r"^(?:stopp|halt|stop|aufhören|hör auf|sei still|ruhe|abbrechen)$", "stop"),
            (r"^(?:wiederhole(?: das)?|nochmal|noch einmal|wie bitte|was hast du gesagt)$", "repeat"),
            (r"^(?:hilfe|was kannst du|was kann ich sagen)$", "help"),
            (r"^(?:sprich|rede) langsamer$", "speak slower"),
            (r"^(?:sprich|rede) schneller$", "speak faster"),
            (r"^(?:fasse dich kurz|kürzer|kurz bitte)$", "be brief"),
            // The baby cam
            (r"^(?:hör auf,? (?:das baby|die babys|die zwillinge|die kinder) zu beobachten|(?:schließe|schliesse|beende) (?:die )?(?:babykamera|babycam|babyphone)|(?:babykamera|babycam|babyphone) (?:aus|beenden|schließen))$", "stop watching the baby"),
            (r"^(?:wie geht(?:'s| es) (?:dem baby|den babys|den zwillingen|den kindern|der kleinen|dem kleinen)|ist (?:mit )?(?:dem |das )?baby (?:ok|okay|in ordnung|sicher|alles gut)|ist alles (?:ok|okay|in ordnung) mit (?:dem baby|den babys|den kindern)|was mach(?:t|en) (?:das baby|die babys|die zwillinge|die kinder)|schau(?: mal)? nach (?:dem baby|den babys|den kindern|den zwillingen))$", "how is the baby"),
            (r"^(?:(?:öffne|oeffne|zeig(?:e)?(?: mir)?|starte) (?:die |das )?(?:babykamera|babycam|babyphone|kinderzimmer-?kamera|babymonitor)|(?:beobachte|überwache) (?:das baby|die babys|die zwillinge|die kinder|das kinderzimmer))$", "open the baby cam"),
            // Where am I
            (r"^(?:wo bin ich|welches (?:programm|fenster|app) ist (?:offen|vorne|aktiv))$", "where am i"),
            (r"^(?:welche (?:programme|apps|fenster) sind (?:offen|geöffnet)|liste (?:die )?(?:offenen )?(?:programme|apps|fenster))$", "list apps"),
            (r"^(?:was kann ich (?:hier )?(?:klicken|anklicken|drücken|tun)|lies die (?:knöpfe|schaltflächen|optionen) vor)$", "what can i click"),
            (r"^(?:beschreibe (?:den |meinen )?bildschirm|was ist auf (?:dem |meinem )?bildschirm|was siehst du)$", "describe the screen"),
            (r"^(?:lies (?:das|dies|den markierten text|die auswahl)(?: vor)?|was steht da)$", "read this"),
            // Apps
            (r"^(?:öffne|oeffne|starte|öffnen|starten)\s+", "open "),
            (r"^(?:schließe|schliesse|beende|schließen|beenden)\s+", "quit "),
            (r"^(?:wechsle zu|wechsel zu|geh zu|gehe zu|zeige mir)\s+", "switch to "),
            // Typing and keys
            (r"^(?:tippe|schreibe|tipp|schreib|diktiere)\s+", "type "),
            (r"^(?:drücke|druecke|drück|drueck)\s+", "press "),
            (r"^(?:klicke auf|klick auf|klicke|klick|tippe auf|wähle|waehle)\s+", "click "),
            (r"^(?:scrolle|scroll) (?:nach )?unten$", "scroll down"),
            (r"^(?:scrolle|scroll) (?:nach )?oben$", "scroll up"),
            (r"^(?:speichern|speichere(?: das| es)?|sichern)$", "save"),
            (r"^(?:rückgängig|rueckgaengig|mach das rückgängig)$", "undo"),
            (r"^(?:kopieren|kopiere(?: das| es)?)$", "copy"),
            (r"^(?:einfügen|einfuegen|füge (?:das |es )?ein)$", "paste"),
            (r"^(?:alles auswählen|alles markieren)$", "select all"),
            (r"^(?:neuer tab|neuen tab öffnen)$", "new tab"),
            (r"^(?:neu laden|aktualisieren)$", "refresh"),
            // Web
            (r"^(?:suche nach|suche im (?:internet|web) nach|google|such nach|suche)\s+", "search for "),
            (r"^(?:geh auf|gehe auf|öffne die (?:seite|webseite))\s+", "open "),
            // System
            (r"^(?:lauter|mach lauter|ton lauter)$", "volume up"),
            (r"^(?:leiser|mach leiser|ton leiser)$", "volume down"),
            (r"^(?:ton aus|stumm(?:schalten)?)$", "mute"),
            (r"^(?:ton an|stummschaltung aus)$", "unmute"),
            (r"^(?:bildschirm sperren|sperre den bildschirm|computer sperren)$", "lock the screen"),
            (r"^(?:mach (?:einen )?screenshot|bildschirmfoto)$", "take a screenshot"),
            (r"^(?:dunkelmodus an|dunklen modus an)$", "turn on dark mode"),
            (r"^(?:dunkelmodus aus|dunklen modus aus)$", "turn off dark mode"),
            // The expense demo
            (r"^(?:trag|trage|reiche|reich)(?: bitte)? (?:den|diesen|meinen|die) (?:beleg|quittung|rechnung)(?:.*)?(?: ein)?$", "file this receipt"),
            (r"^(?:lege|leg) (?:den|diesen|meinen) (?:beleg|quittung)(?: ab)?(?:.*)$", "file this receipt"),
            (r"^(?:mach|mache) (?:meine )?spesen(?:abrechnung)?$", "file this receipt"),
            // Memory
            (r"^(?:merke dir|merk dir|vergiss nicht)(?:,? dass)?\s+", "remember "),
            // Explaining
            (r"^(?:erkläre mir|erklär mir|erkläre|erklär)\s+", "explain "),
            (r"^(?:was ist das|erkläre das|erklär das)$", "what is this"),
            // Files
            (r"^(?:finde|suche) (?:die )?datei(?:en)?\s+", "find files named "),
        ];
        table.iter().map(|(p, r)| (Regex::new(&format!("(?i){p}")).expect(p), *r)).collect()
    })
}

/// German command -> the English phrasing the grammar parses. Returns `None`
/// when no rule applied (the planner handles it, in German).
pub fn german_to_grammar(text: &str) -> Option<String> {
    let mut t = text.trim().trim_end_matches(['.', '!', '?']).trim().to_string();
    for lead in ["bitte ", "kannst du ", "könntest du ", "hey ", "ok ", "okay ", "jetzt "] {
        if t.to_lowercase().starts_with(lead) {
            t = t[lead.len()..].to_string();
        }
    }
    t = t.trim_end_matches(" bitte").to_string();
    let mut changed = false;
    // Joiners first, then each clause on its own.
    let (join, rest) = rules().split_first().unwrap();
    let joined = join.0.replace_all(&t, join.1).to_string();
    changed |= joined != t;
    let clauses: Vec<String> = joined
        .split(" and then ")
        .map(|c| {
            for (re, rep) in rest {
                if re.is_match(c) {
                    changed = true;
                    return re.replace(c, *rep).to_string();
                }
            }
            c.to_string()
        })
        .collect();
    changed.then(|| clauses.join(" and then "))
}

/// The agent's own phrases.
pub enum Phrase<'a> {
    ConfirmKey(&'a str),
    ConfirmVoice(&'a str),
    Cancelled,
    AutoOn(&'a str),
    AutoOffer(&'a str),
    AutoNotOn,
    AutoOff,
    AutoEnded,
    AutoNeedsTask,
}

pub fn say(lang: Lang, p: Phrase) -> String {
    match (lang, p) {
        (Lang::En, Phrase::ConfirmKey(w)) => format!("I'm about to {w}. Press Enter or click Confirm to go ahead, or say cancel."),
        (Lang::De, Phrase::ConfirmKey(w)) => format!("Ich würde jetzt: {w}. Drücke Enter oder klicke auf Bestätigen, oder sag abbrechen."),
        (Lang::En, Phrase::ConfirmVoice(w)) => format!("I'm about to {w}. Say yes or press Enter to go ahead, or say cancel."),
        (Lang::De, Phrase::ConfirmVoice(w)) => format!("Ich würde jetzt: {w}. Sag ja oder drücke Enter, oder sag abbrechen."),
        (Lang::En, Phrase::Cancelled) => "Cancelled.".into(),
        (Lang::De, Phrase::Cancelled) => "Abgebrochen.".into(),
        (Lang::En, Phrase::AutoOn(how)) => {
            format!("Auto mode on {how}. I'll still ask before anything involving money, passwords or permanent changes.")
        }
        (Lang::De, Phrase::AutoOn(how)) => {
            format!("Auto-Modus an {}. Bei Geld, Passwörtern oder endgültigen Änderungen frage ich trotzdem.", german_how(how))
        }
        (Lang::En, Phrase::AutoOffer(how)) => format!("Auto mode {how}. Press Enter or say confirm auto mode."),
        (Lang::De, Phrase::AutoOffer(how)) => format!("Auto-Modus {}. Drücke Enter oder sag: Auto-Modus bestätigen.", german_how(how)),
        (Lang::En, Phrase::AutoNotOn) => "Auto mode stays off.".into(),
        (Lang::De, Phrase::AutoNotOn) => "Der Auto-Modus bleibt aus.".into(),
        (Lang::En, Phrase::AutoOff) => "Auto mode off.".into(),
        (Lang::De, Phrase::AutoOff) => "Auto-Modus aus.".into(),
        (Lang::En, Phrase::AutoEnded) => "Auto mode ended.".into(),
        (Lang::De, Phrase::AutoEnded) => "Auto-Modus beendet.".into(),
        (Lang::En, Phrase::AutoNeedsTask) => {
            "Auto mode for this task works while I'm doing one. Say it when I ask you to confirm, or say auto mode for 10 minutes.".into()
        }
        (Lang::De, Phrase::AutoNeedsTask) => {
            "Auto-Modus für diese Aufgabe geht nur, während ich etwas tue. Sag es, wenn ich nach Bestätigung frage, oder sag Auto-Modus für 10 Minuten.".into()
        }
    }
}

/// "for this task, at most 15 minutes" / "for 10 minutes", in German.
fn german_how(how: &str) -> String {
    let n: String = how.chars().filter(|c| c.is_ascii_digit()).collect();
    if how.contains("task") {
        format!("für diese Aufgabe, höchstens {n} Minuten")
    } else {
        format!("für {n} Minuten")
    }
}

/// Translate the kernel's English announcements for a German turn.
pub fn kernel_announcement(lang: Lang, text: &str) -> String {
    if lang == Lang::En {
        return text.to_string();
    }
    if let Some(rest) = text.strip_prefix("Auto mode ").filter(|r| r.ends_with("say confirm auto mode.")) {
        let how = rest.split(". Press").next().unwrap_or("");
        return say(lang, Phrase::AutoOffer(how));
    }
    if text.starts_with("Auto mode on ") {
        let how = text.trim_start_matches("Auto mode on ").split('.').next().unwrap_or("");
        return say(lang, Phrase::AutoOn(how));
    }
    match text {
        "Auto mode off." => say(lang, Phrase::AutoOff),
        "Auto mode ended." => say(lang, Phrase::AutoEnded),
        _ => text.to_string(),
    }
}

/// German read-back for the actions people confirm most.
pub fn readback(lang: Lang, tool: &str, args: &serde_json::Value, english: String) -> String {
    if lang == Lang::En {
        return english;
    }
    let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    match tool {
        "quit_app" => format!("{} schließen", s("name")),
        "click_element" => format!("auf \"{}\" klicken", s("name")),
        "press_keys" => format!("{} drücken", s("keys")),
        "type_text" => format!("\"{}\" tippen", s("text")),
        "open_url" => format!("{} öffnen", s("url")),
        "compose_email" => format!("einen E-Mail-Entwurf an {} öffnen", s("to")),
        "browser_fill" => format!("{} in das Feld {} eintragen", s("text"), s("name")),
        "set_field" => match args.get("value") {
            Some(serde_json::Value::Bool(true)) => format!("{} ankreuzen", s("name")),
            Some(serde_json::Value::Bool(false)) => format!("das Häkchen bei {} entfernen", s("name")),
            _ => format!("{} in das Feld {} eintragen", s("value"), s("name")),
        },
        "browser_select" => format!("{} für {} wählen", s("option"), s("name")),
        "browser_check" => format!("{} ankreuzen", s("name")),
        "file_document" => format!("{} ablegen", s("path")),
        "file_receipt" => "den Beleg in das Spesenformular eintragen".into(),
        "browser_click" => format!("auf \"{}\" klicken", s("name")),
        "append_csv" => format!("eine Zeile an {} anhängen", s("file")),
        _ => english,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_language() {
        assert_eq!(detect("öffne Notizen"), Lang::De);
        assert_eq!(detect("Schließe Safari bitte"), Lang::De);
        assert_eq!(detect("trag den Beleg in das Formular ein"), Lang::De);
        assert_eq!(detect("open notes and type hello"), Lang::En);
        assert_eq!(detect("file this receipt in my expense form"), Lang::En);
        assert_eq!(detect("ja"), Lang::De);
        assert_eq!(detect("yes"), Lang::En);
    }

    #[test]
    fn german_commands_become_grammar() {
        assert_eq!(german_to_grammar("Öffne Notizen").as_deref(), Some("open Notizen"));
        assert_eq!(german_to_grammar("öffne Notizen und tippe Hallo Welt").as_deref(), Some("open Notizen and then type Hallo Welt"));
        assert_eq!(german_to_grammar("Bitte drücke Enter.").as_deref(), Some("press Enter"));
        assert_eq!(german_to_grammar("klicke auf Speichern").as_deref(), Some("click Speichern"));
        assert_eq!(german_to_grammar("suche nach Wetter Berlin").as_deref(), Some("search for Wetter Berlin"));
        assert_eq!(german_to_grammar("lauter").as_deref(), Some("volume up"));
        assert_eq!(german_to_grammar("Stopp!").as_deref(), Some("stop"));
        assert_eq!(german_to_grammar("was kann ich klicken").as_deref(), Some("what can i click"));
        assert_eq!(german_to_grammar("trag den Beleg in mein Spesenformular ein").as_deref(), Some("file this receipt"));
        assert_eq!(german_to_grammar("Öffne die Babykamera").as_deref(), Some("open the baby cam"));
        assert_eq!(german_to_grammar("Wie geht es dem Baby?").as_deref(), Some("how is the baby"));
        assert_eq!(german_to_grammar("was machen die Zwillinge").as_deref(), Some("how is the baby"));
        assert_eq!(german_to_grammar("hör auf, das Baby zu beobachten").as_deref(), Some("stop watching the baby"));
    }

    #[test]
    fn german_commands_parse_with_the_grammar() {
        let aliases = crate::config::default_aliases(hands::Os::Windows);
        let g = crate::grammar::Grammar { aliases: &aliases };
        let steps = g.parse(&german_to_grammar("öffne Notizen und tippe Hallo").unwrap()).unwrap();
        assert_eq!(steps[0].tool, "open_app");
        // The spoken name is kept; the alias table maps it to the real app.
        assert_eq!(steps[0].args["name"], "Notizen");
        assert_eq!(aliases.get("notizen").map(String::as_str), Some("Notepad"));
        assert_eq!(steps[1].tool, "type_text");
        assert_eq!(steps[1].args["text"], "Hallo");
        assert_eq!(g.parse(&german_to_grammar("schließe Rechner").unwrap()).unwrap()[0].tool, "quit_app");
    }
}
