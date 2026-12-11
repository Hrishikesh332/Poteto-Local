//! Key combinations and portable shortcuts.
//!
//! People say "command s" on a Mac and "control s" on Windows. The agent
//! accepts either: `cmd` means Control on Windows, so the same voice macro
//! works on both systems.

use anyhow::{bail, Result};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Combo {
    pub cmd: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub key: String,
}

const NAMED: &[&str] = &[
    "enter", "tab", "space", "backspace", "delete", "escape", "left", "right", "up", "down", "home", "end",
    "pageup", "pagedown", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
];

fn normalize_key(k: &str) -> Option<String> {
    let k = k.trim().to_lowercase();
    let mapped = match k.as_str() {
        "return" => "enter",
        "esc" => "escape",
        "del" | "forward delete" => "delete",
        "back space" | "back" => "backspace",
        "page up" | "pgup" => "pageup",
        "page down" | "pgdn" => "pagedown",
        "spacebar" => "space",
        "plus" => "=",
        "minus" | "dash" => "-",
        "comma" => ",",
        "period" | "dot" => ".",
        "slash" => "/",
        other => other,
    };
    if NAMED.contains(&mapped) || (mapped.chars().count() == 1 && !mapped.chars().next()?.is_control()) {
        Some(mapped.to_string())
    } else {
        None
    }
}

/// Parse "cmd+shift+s", "control c", "Enter", "alt f4".
pub fn parse(spec: &str) -> Result<Combo> {
    let spec = spec.to_lowercase().replace(['+', ','], " ");
    let words: Vec<&str> = spec.split_whitespace().collect();
    if words.is_empty() {
        bail!("no key given");
    }
    let mut c = Combo::default();
    let mut rest = Vec::new();
    for w in &words {
        match *w {
            "cmd" | "command" | "super" | "meta" | "win" | "windows" => c.cmd = true,
            "ctrl" | "control" => c.ctrl = true,
            "alt" | "option" | "opt" => c.alt = true,
            "shift" => c.shift = true,
            other => rest.push(other),
        }
    }
    let joined = rest.join(" ");
    c.key = normalize_key(&joined)
        .or_else(|| rest.last().and_then(|k| normalize_key(k)))
        .ok_or_else(|| anyhow::anyhow!("unknown key: {joined:?}"))?;
    Ok(c)
}

fn mac_key_code(key: &str) -> Option<u16> {
    Some(match key {
        "enter" => 36,
        "tab" => 48,
        "space" => 49,
        "backspace" => 51,
        "escape" => 53,
        "delete" => 117,
        "left" => 123,
        "right" => 124,
        "down" => 125,
        "up" => 126,
        "home" => 115,
        "end" => 119,
        "pageup" => 116,
        "pagedown" => 121,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        _ => return None,
    })
}

/// AppleScript for System Events. The key itself goes in `argv` item 1.
pub fn to_applescript(c: &Combo) -> (String, Vec<String>) {
    let mut mods = Vec::new();
    if c.cmd {
        mods.push("command down");
    }
    if c.ctrl {
        mods.push("control down");
    }
    if c.alt {
        mods.push("option down");
    }
    if c.shift {
        mods.push("shift down");
    }
    let using = if mods.is_empty() { String::new() } else { format!(" using {{{}}}", mods.join(", ")) };
    match mac_key_code(&c.key) {
        Some(code) => (
            format!("on run argv\ntell application \"System Events\" to key code {code}{using}\nend run"),
            vec![],
        ),
        None => (
            format!("on run argv\ntell application \"System Events\" to keystroke (item 1 of argv){using}\nend run"),
            vec![c.key.clone()],
        ),
    }
}

/// WScript.Shell SendKeys syntax. `cmd` maps to Control on Windows.
pub fn to_sendkeys(c: &Combo) -> String {
    let mut s = String::new();
    if c.cmd || c.ctrl {
        s.push('^');
    }
    if c.alt {
        s.push('%');
    }
    if c.shift {
        s.push('+');
    }
    let k = match c.key.as_str() {
        "enter" => "{ENTER}".to_string(),
        "tab" => "{TAB}".into(),
        "space" => " ".into(),
        "backspace" => "{BACKSPACE}".into(),
        "delete" => "{DELETE}".into(),
        "escape" => "{ESC}".into(),
        "left" => "{LEFT}".into(),
        "right" => "{RIGHT}".into(),
        "up" => "{UP}".into(),
        "down" => "{DOWN}".into(),
        "home" => "{HOME}".into(),
        "end" => "{END}".into(),
        "pageup" => "{PGUP}".into(),
        "pagedown" => "{PGDN}".into(),
        f if f.starts_with('f') && f.len() > 1 && f[1..].chars().all(|d| d.is_ascii_digit()) => format!("{{{}}}", f.to_uppercase()),
        other => sendkeys_escape(other),
    };
    s.push_str(&k);
    s
}

/// Escape literal text for SendKeys: `+^%~(){}[]` must be wrapped in braces.
pub fn sendkeys_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '+' | '^' | '%' | '~' | '(' | ')' | '{' | '}' | '[' | ']' => {
                out.push('{');
                out.push(ch);
                out.push('}');
            }
            '\n' => out.push_str("{ENTER}"),
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out
}

/// Named, portable shortcuts. Returns the key combo for each OS.
pub fn shortcut(action: &str, windows: bool) -> Option<&'static str> {
    let (mac, win) = match action {
        "save" => ("cmd+s", "ctrl+s"),
        "copy" => ("cmd+c", "ctrl+c"),
        "paste" => ("cmd+v", "ctrl+v"),
        "cut" => ("cmd+x", "ctrl+x"),
        "undo" => ("cmd+z", "ctrl+z"),
        "redo" => ("cmd+shift+z", "ctrl+y"),
        "select_all" => ("cmd+a", "ctrl+a"),
        "find" => ("cmd+f", "ctrl+f"),
        "new" => ("cmd+n", "ctrl+n"),
        "new_tab" => ("cmd+t", "ctrl+t"),
        "close_tab" => ("cmd+w", "ctrl+w"),
        "close_window" => ("cmd+w", "alt+f4"),
        "print" => ("cmd+p", "ctrl+p"),
        "zoom_in" => ("cmd+=", "ctrl+="),
        "zoom_out" => ("cmd+-", "ctrl+-"),
        "refresh" => ("cmd+r", "f5"),
        "back" => ("cmd+[", "alt+left"),
        "forward" => ("cmd+]", "alt+right"),
        "switch_app" => ("cmd+tab", "alt+tab"),
        "search" => ("cmd+space", "ctrl+escape"),
        "bold" => ("cmd+b", "ctrl+b"),
        "italic" => ("cmd+i", "ctrl+i"),
        "underline" => ("cmd+u", "ctrl+u"),
        "scroll_down" => ("pagedown", "pagedown"),
        "scroll_up" => ("pageup", "pageup"),
        "top" => ("cmd+up", "ctrl+home"),
        "bottom" => ("cmd+down", "ctrl+end"),
        _ => return None,
    };
    Some(if windows { win } else { mac })
}

pub const SHORTCUTS: &[&str] = &[
    "save", "copy", "paste", "cut", "undo", "redo", "select_all", "find", "new", "new_tab", "close_tab",
    "close_window", "print", "zoom_in", "zoom_out", "refresh", "back", "forward", "switch_app", "search",
    "bold", "italic", "underline", "scroll_down", "scroll_up", "top", "bottom",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spoken_combos() {
        let c = parse("command shift s").unwrap();
        assert!(c.cmd && c.shift && c.key == "s");
        assert_eq!(parse("Enter").unwrap().key, "enter");
        assert_eq!(parse("alt+f4").unwrap().key, "f4");
        assert_eq!(parse("page down").unwrap().key, "pagedown");
        assert!(parse("ctrl+banana").is_err());
    }

    #[test]
    fn cmd_maps_to_ctrl_on_windows() {
        assert_eq!(to_sendkeys(&parse("cmd+s").unwrap()), "^s");
        assert_eq!(to_sendkeys(&parse("alt+f4").unwrap()), "%{F4}");
        assert_eq!(to_sendkeys(&parse("ctrl+=").unwrap()), "^=");
    }

    #[test]
    fn applescript_uses_key_codes_for_named_keys() {
        let (src, args) = to_applescript(&parse("cmd+enter").unwrap());
        assert!(src.contains("key code 36 using {command down}"));
        assert!(args.is_empty());
        let (src, args) = to_applescript(&parse("cmd+s").unwrap());
        assert!(src.contains("keystroke (item 1 of argv) using {command down}"));
        assert_eq!(args, vec!["s"]);
    }

    #[test]
    fn sendkeys_escapes_specials() {
        assert_eq!(sendkeys_escape("1+1 (a)"), "1{+}1 {(}a{)}");
        assert_eq!(sendkeys_escape("a\nb"), "a{ENTER}b");
    }

    #[test]
    fn every_shortcut_parses_on_both_systems() {
        for s in SHORTCUTS {
            for win in [false, true] {
                let spec = shortcut(s, win).unwrap();
                parse(spec).unwrap_or_else(|e| panic!("{s} {win}: {e}"));
            }
        }
    }
}
