//! The agent's own tools (drawing pad, screen description, memory, voice
//! settings) and the safety policy that applies to every tool call.

use hands::{catalog, ToolSpec, Tier};
use serde_json::{json, Value};

use crate::config::Config;

pub fn agent_tools() -> Vec<ToolSpec> {
    use Tier::*;
    let none = json!({"type": "object", "properties": {}, "additionalProperties": false});
    vec![
        ToolSpec {
            name: "pad_open",
            description: "Open the drawing pad: a whiteboard where the user can sketch and the assistant draws diagrams",
            domain: "pad",
            tier: T1,
            params: none.clone(),
            examples: &["open the drawing pad", "open a whiteboard", "show the board"],
        },
        ToolSpec {
            name: "pad_explain",
            description: "Teach a topic visually: draw a step-by-step diagram on the drawing pad and narrate it aloud",
            domain: "pad",
            tier: T0,
            params: json!({"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"], "additionalProperties": false}),
            examples: &["draw how photosynthesis works", "explain the water cycle on the board", "diagram a computer network"],
        },
        ToolSpec {
            name: "explain_this",
            description: "Explain what the user is looking at: their drawing on the pad, the selected text, or the screen",
            domain: "pad",
            tier: T0,
            params: json!({"type": "object", "properties": {"question": {"type": "string"}}, "additionalProperties": false}),
            examples: &["explain this", "what is this", "explain my drawing", "what does this chart mean"],
        },
        ToolSpec {
            name: "describe_screen",
            description: "Describe the screen out loud for someone who cannot see it: the app, main content, buttons and any message",
            domain: "screen",
            tier: T0,
            params: none.clone(),
            examples: &["what's on my screen", "describe the screen", "what am I looking at"],
        },
        ToolSpec {
            name: "babycam_open",
            description: "Open the baby cam (baby monitor, nursery camera) as a live video and start watching it with the vision model, flagging risks like climbing out of the crib",
            domain: "babycam",
            tier: T0,
            params: none.clone(),
            examples: &["open the baby cam", "show me the baby monitor", "watch the nursery camera", "open the babycam"],
        },
        ToolSpec {
            name: "babycam_check",
            description: "Look at the baby cam now and say what the baby or children are doing and whether anything is risky (opens the baby cam if it is closed)",
            domain: "babycam",
            tier: T0,
            params: none.clone(),
            examples: &["how is the baby", "is the baby okay", "what are the twins doing", "check on the baby", "is the baby safe"],
        },
        ToolSpec {
            name: "babycam_stop",
            description: "Stop watching the baby cam with the vision model",
            domain: "babycam",
            tier: T1,
            params: none.clone(),
            examples: &["stop watching the baby", "turn off the baby monitor", "close the baby cam"],
        },
        ToolSpec {
            name: "remember",
            description: "Save something the user wants remembered, like a contact's email or a routine",
            domain: "memory",
            tier: T1,
            params: json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": false}),
            examples: &["remember that my teacher's email is sam@school.edu", "remember I take medicine at 9"],
        },
        ToolSpec {
            name: "recall",
            description: "Look up something the user asked to remember",
            domain: "memory",
            tier: T0,
            params: json!({"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": false}),
            examples: &["what's my teacher's email", "when do I take my medicine"],
        },
        ToolSpec {
            name: "set_voice",
            description: "Change how the assistant talks: slower, faster or normal speed; brief, normal or detailed replies",
            domain: "settings",
            tier: T1,
            params: json!({"type": "object", "properties": {
                "speed": {"type": "string", "enum": ["slower", "faster", "normal"]},
                "verbosity": {"type": "string", "enum": ["brief", "normal", "detailed"]}
            }, "additionalProperties": false}),
            examples: &["speak slower", "talk faster", "be brief"],
        },
        // Browser lane (CDP): structured, verified, no screenshots.
        ToolSpec {
            name: "browser_open",
            description: "Open a web page or local page in the assistant's browser (Edge or Chrome)",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"], "additionalProperties": false}),
            examples: &["open the expense form", "go to the expense page", "öffne das Formular"],
        },
        ToolSpec {
            name: "browser_look",
            description: "Look at the page in the browser: its fields, buttons and links, each with a number to use in other browser tools",
            domain: "browser",
            tier: T0,
            params: none.clone(),
            examples: &["what's on this page", "what fields are there", "look at the form"],
        },
        ToolSpec {
            name: "browser_fill_form",
            description: "Fill several fields of the page in one go. Each entry names a field by its number from browser_look (or its label) and gives the value: text for text fields, the option's text for drop-downs, true or false for check boxes. Every value is read back to check it. Does not submit.",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"fields": {"type": "array", "items": {"type": "object", "properties": {
                "field": {"type": "string", "description": "the field's number from browser_look, or its label"},
                "value": {"type": ["string", "boolean"]}
            }, "required": ["field", "value"], "additionalProperties": false}}}, "required": ["fields"], "additionalProperties": false}),
            examples: &["fill in the form", "enter the receipt into the expense form", "trag den Beleg in das Formular ein"],
        },
        ToolSpec {
            name: "browser_fill",
            description: "Type text into one field of the page (by its number from browser_look, or its label); the value is read back to check it",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"field": {"type": "string"}, "text": {"type": "string"}}, "required": ["field", "text"], "additionalProperties": false}),
            examples: &["type 42.50 into amount", "put Acme in the merchant field"],
        },
        ToolSpec {
            name: "browser_select",
            description: "Choose an option in a drop-down on the page",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"field": {"type": "string"}, "option": {"type": "string"}}, "required": ["field", "option"], "additionalProperties": false}),
            examples: &["choose meals as the category", "select travel"],
        },
        ToolSpec {
            name: "browser_check",
            description: "Tick or untick a check box on the page",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"field": {"type": "string"}, "checked": {"type": "boolean"}}, "required": ["field", "checked"], "additionalProperties": false}),
            examples: &["tick billable", "untick the newsletter box"],
        },
        ToolSpec {
            name: "browser_click",
            description: "Click a button or link on the page (by its number from browser_look, or its label). Buttons that save, send or submit need the user's approval; payment buttons are never pressed.",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"], "additionalProperties": false}),
            examples: &["click save", "press the save expense button", "klicke auf Speichern"],
        },
        ToolSpec {
            name: "browser_press",
            description: "Press a key in the browser page, like Tab, Escape or Enter",
            domain: "browser",
            tier: T1,
            params: json!({"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"], "additionalProperties": false}),
            examples: &["press tab", "press escape in the page"],
        },
        ToolSpec {
            name: "browser_read",
            description: "Read the text of the page in the browser",
            domain: "browser",
            tier: T0,
            params: none.clone(),
            examples: &["read the page", "what does the page say"],
        },
        ToolSpec {
            name: "file_receipt",
            description: "File a receipt end to end: read it from the inbox, fill the expense form, save it, log the row in expenses.csv, and file the receipt. Every step is checked and the risky ones ask first.",
            domain: "files",
            tier: T1,
            params: json!({"type": "object", "properties": {"path": {"type": "string", "description": "the receipt, e.g. inbox/receipt.txt; empty for the newest in the inbox"}}, "additionalProperties": false}),
            examples: &["file this receipt in my expense form", "submit my dinner receipt as an expense", "trag den Beleg in mein Spesenformular ein"],
        },
        // Workspace lane: typed file operations inside one folder, no shell.
        ToolSpec {
            name: "workspace_list",
            description: "List the files in the workspace folder or one of its folders (inbox, filed)",
            domain: "files",
            tier: T0,
            params: json!({"type": "object", "properties": {"folder": {"type": "string"}}, "additionalProperties": false}),
            examples: &["what's in my inbox", "list the receipts", "welche Belege habe ich"],
        },
        ToolSpec {
            name: "read_file",
            description: "Read a text file from the workspace folder, such as a receipt in inbox/",
            domain: "files",
            tier: T0,
            params: json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": false}),
            examples: &["read the receipt", "what does the receipt say", "lies den Beleg"],
        },
        ToolSpec {
            name: "append_csv",
            description: "Add one row to a CSV file in the workspace (expenses.csv has columns date, merchant, amount, currency, category, purpose, billable). Give the row as column: value.",
            domain: "files",
            tier: T1,
            params: json!({"type": "object", "properties": {"file": {"type": "string"}, "row": {"type": "object"}}, "required": ["file", "row"], "additionalProperties": false}),
            examples: &["log the expense in expenses.csv", "add a row to the spreadsheet"],
        },
        ToolSpec {
            name: "file_document",
            description: "File a document: move it from the workspace inbox/ to filed/",
            domain: "files",
            tier: T1,
            params: json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": false}),
            examples: &["file the receipt", "move the receipt to filed", "lege den Beleg ab"],
        },
    ]
}

/// Tools only the grammar produces (not offered to the planner).
pub const META_TOOLS: &[&str] = &["stop", "repeat", "help", "explain", "pad_clear", "open_panel", "run_macro"];

pub fn all_tools() -> Vec<ToolSpec> {
    let mut v = catalog();
    v.extend(agent_tools());
    v.extend(robot::tools());
    v
}

pub fn find(name: &str) -> Option<ToolSpec> {
    all_tools().into_iter().find(|t| t.name == name)
}

fn s<'a>(args: &'a Value, k: &str) -> &'a str {
    args.get(k).and_then(|v| v.as_str()).unwrap_or("")
}

const PAYMENT_WORDS: &[&str] = &[
    "pay", "payment", "purchase", "buy now", "buy", "place order", "place your order", "checkout", "check out",
    "transfer", "send money", "donate", "subscribe",
];
const IRREVERSIBLE_WORDS: &[&str] =
    &["send", "submit", "post", "publish", "delete", "remove", "discard", "erase", "empty trash", "format", "uninstall"];

/// A reason this call must never be automated, if it is one.
pub fn refusal(tool: &str, args: &Value) -> Option<String> {
    match tool {
        "type_text" | "write_clipboard" => {
            let t = s(args, "text");
            if looks_like_card_number(t) {
                return Some("For your safety I never type card numbers. Please type it yourself.".into());
            }
            if t.to_lowercase().contains("password") && t.split_whitespace().count() <= 6 {
                return Some("For your safety I never type passwords. Please type it yourself, or use your password manager.".into());
            }
            None
        }
        "browser_fill" => refusal("type_text", &json!({"text": s(args, "text")})),
        "set_field" => refusal("type_text", &json!({"text": s(args, "value")})),
        "click_element" | "browser_click" => {
            let n = s(args, "name").to_lowercase();
            if PAYMENT_WORDS.iter().any(|w| contains_word(&n, w)) {
                return Some(format!(
                    "I don't press payment buttons like \"{}\". Please check the details and press it yourself.",
                    s(args, "name")
                ));
            }
            None
        }
        _ => None,
    }
}

fn contains_word(hay: &str, needle: &str) -> bool {
    hay.split(|c: char| !c.is_alphanumeric())
        .collect::<Vec<_>>()
        .windows(needle.split(' ').count())
        .any(|w| w.join(" ") == needle)
}

fn looks_like_card_number(t: &str) -> bool {
    let digits: Vec<u32> = t.chars().filter(|c| c.is_ascii_digit()).filter_map(|c| c.to_digit(10)).collect();
    let others = t.chars().filter(|c| !c.is_ascii_digit() && *c != ' ' && *c != '-').count();
    if !(13..=19).contains(&digits.len()) || others > 0 {
        return false;
    }
    // Luhn check
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| if i % 2 == 1 { let x = d * 2; if x > 9 { x - 9 } else { x } } else { d })
        .sum();
    sum.is_multiple_of(10)
}

/// The tier that applies to this call: the user's override, else the
/// catalogue's, raised for arguments that make it riskier.
pub fn tier_for(tool: &str, args: &Value, cfg: &Config) -> Tier {
    if let Some(t) = cfg.policy.tiers.get(tool).and_then(|t| Tier::parse(t)) {
        return t;
    }
    let base = find(tool).map(|t| t.tier).unwrap_or(if META_TOOLS.contains(&tool) { Tier::T0 } else { Tier::T2 });
    let raised = match tool {
        "click_element" => {
            let n = s(args, "name").to_lowercase();
            if IRREVERSIBLE_WORDS.iter().any(|w| contains_word(&n, w)) {
                Some(Tier::T3)
            } else {
                None
            }
        }
        "press_keys" => {
            let k = s(args, "keys").to_lowercase().replace(' ', "");
            if ["cmd+q", "command+q", "alt+f4", "cmd+delete", "shift+delete"].iter().any(|x| k == *x) {
                Some(Tier::T2)
            } else {
                None
            }
        }
        "shortcut" if s(args, "action") == "close_window" => Some(Tier::T2),
        // Enter in a form submits it.
        "browser_press" if s(args, "key").eq_ignore_ascii_case("enter") || s(args, "key").eq_ignore_ascii_case("return") => Some(Tier::T2),
        "open_url" => {
            let u = s(args, "url").to_lowercase();
            if u.starts_with("http://") { Some(Tier::T2) } else { None }
        }
        // Heat sources, the front door, medication: read back first.
        t if robot::is_tool(t) => robot::raise(t, args),
        _ => None,
    };
    raised.map_or(base, |r| r.max(base))
}

/// What will happen, in words, for the spoken read-back.
pub fn readback(tool: &str, args: &Value) -> String {
    match tool {
        "quit_app" => format!("close {}", s(args, "name")),
        "click_element" => format!("click \"{}\"", s(args, "name")),
        "press_keys" => format!("press {}", s(args, "keys")),
        "shortcut" => s(args, "action").replace('_', " "),
        "compose_email" => format!("open an email draft to {}", s(args, "to")),
        "open_url" => format!("open {}", s(args, "url")),
        "type_text" => format!("type \"{}\"", s(args, "text")),
        "set_field" => match args.get("value") {
            Some(Value::Bool(true)) => format!("tick {}", s(args, "name")),
            Some(Value::Bool(false)) => format!("untick {}", s(args, "name")),
            _ => format!("put {} into {}", s(args, "value"), s(args, "name")),
        },
        "browser_fill" => format!("type {} into {}", s(args, "text"), s(args, "name")),
        "browser_select" => format!("choose {} for {}", s(args, "option"), s(args, "name")),
        "browser_check" => format!("{} {}", if args.get("checked").and_then(Value::as_bool) == Some(false) { "untick" } else { "tick" }, s(args, "name")),
        "browser_click" => format!("click \"{}\"", s(args, "name")),
        "browser_press" => format!("press {} in the page", s(args, "key")),
        "browser_open" => format!("open {}", s(args, "url")),
        "append_csv" => format!("add a row to {}", s(args, "file")),
        "file_document" => format!("file {}", s(args, "path")),
        "file_receipt" => "file the receipt in the expense form".into(),
        t if robot::is_tool(t) => robot::readback(t, args),
        _ => {
            let a = if args.as_object().is_some_and(|o| !o.is_empty()) { format!(" with {args}") } else { String::new() };
            format!("run {}{a}", tool.replace('_', " "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers() {
        let cfg = Config::default();
        assert_eq!(tier_for("open_app", &json!({"name": "Notes"}), &cfg), Tier::T1);
        assert_eq!(tier_for("quit_app", &json!({"name": "Notes"}), &cfg), Tier::T2);
        assert_eq!(tier_for("click_element", &json!({"name": "Send"}), &cfg), Tier::T3);
        assert_eq!(tier_for("click_element", &json!({"name": "Sender settings"}), &cfg), Tier::T1);
        assert_eq!(tier_for("press_keys", &json!({"keys": "cmd + q"}), &cfg), Tier::T2);
        let mut cfg2 = Config::default();
        cfg2.policy.tiers.insert("quit_app".into(), "T1".into());
        assert_eq!(tier_for("quit_app", &json!({}), &cfg2), Tier::T1);
    }

    #[test]
    fn never_automated() {
        assert!(refusal("type_text", &json!({"text": "4111 1111 1111 1111"})).is_some());
        assert!(refusal("type_text", &json!({"text": "call me at 020 7946 0958"})).is_none());
        assert!(refusal("type_text", &json!({"text": "my password is hunter2"})).is_some());
        assert!(refusal("click_element", &json!({"name": "Place order"})).is_some());
        assert!(refusal("click_element", &json!({"name": "Payroll report"})).is_none());
    }

    #[test]
    fn every_tool_has_a_unique_name() {
        let mut names: Vec<&str> = all_tools().iter().map(|t| t.name).collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n);
    }
}
