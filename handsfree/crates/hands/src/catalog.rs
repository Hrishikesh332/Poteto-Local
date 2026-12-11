//! The tool catalogue: every action the hands can take, with its risk tier.
//!
//! Tiers are owned here, by the host, never by the model:
//! * T0 read-only: runs silently.
//! * T1 reversible, low impact: runs and is announced.
//! * T2 consequential but recoverable: spoken read-back, then "confirm".
//! * T3 irreversible or affects other people: confirmation plus a non-voice
//!   factor (a key press or click), unless the user opts out in settings.

use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, serde::Deserialize, Hash)]
pub enum Tier {
    T0,
    T1,
    T2,
    T3,
}

impl Tier {
    pub fn parse(s: &str) -> Option<Tier> {
        match s.trim().to_uppercase().as_str() {
            "T0" => Some(Tier::T0),
            "T1" => Some(Tier::T1),
            "T2" => Some(Tier::T2),
            "T3" => Some(Tier::T3),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub domain: &'static str,
    pub tier: Tier,
    pub params: Value,
    /// Example phrasings, embedded for tool retrieval.
    pub examples: &'static [&'static str],
}

impl ToolSpec {
    /// OpenAI `tools` entry.
    pub fn openai(&self) -> Value {
        json!({"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.params}})
    }
    /// Text used to embed this tool for retrieval.
    pub fn retrieval_text(&self) -> String {
        format!("{}: {}. Examples: {}", self.name.replace('_', " "), self.description, self.examples.join("; "))
    }
}

fn obj(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn none() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn catalog() -> Vec<ToolSpec> {
    use Tier::*;
    let name = json!({"type": "string", "description": "Application name as the user says it, e.g. Notes, Calculator, Paint, Chrome"});
    vec![
        ToolSpec {
            name: "open_app",
            description: "Open (launch) an application by name",
            domain: "apps",
            tier: T1,
            params: obj(json!({"name": name}), &["name"]),
            examples: &["open calculator", "launch notes", "start paint", "open the browser"],
        },
        ToolSpec {
            name: "switch_to_app",
            description: "Bring an already open application to the front",
            domain: "apps",
            tier: T1,
            params: obj(json!({"name": name}), &["name"]),
            examples: &["switch to mail", "go to chrome", "show me notes"],
        },
        ToolSpec {
            name: "quit_app",
            description: "Quit (close) an application. It may ask to save unsaved work.",
            domain: "apps",
            tier: T2,
            params: obj(json!({"name": name}), &["name"]),
            examples: &["close spotify", "quit word", "exit calculator"],
        },
        ToolSpec {
            name: "active_window",
            description: "Tell which application and window are in front",
            domain: "screen",
            tier: T0,
            params: none(),
            examples: &["what app am I in", "which window is this", "where am I"],
        },
        ToolSpec {
            name: "list_apps",
            description: "List the applications that are open",
            domain: "apps",
            tier: T0,
            params: none(),
            examples: &["what apps are open", "list my windows"],
        },
        ToolSpec {
            name: "type_text",
            description: "Type text into the focused field, as if typed on the keyboard",
            domain: "input",
            tier: T1,
            params: obj(json!({"text": {"type": "string", "description": "Exact text to type"}}), &["text"]),
            examples: &["type hello world", "write dear sir", "dictate my address"],
        },
        ToolSpec {
            name: "press_keys",
            description: "Press a key or key combination such as enter, escape, cmd+s, ctrl+shift+t, alt+f4",
            domain: "input",
            tier: T1,
            params: obj(json!({"keys": {"type": "string", "description": "e.g. enter, tab, cmd+s, alt+f4"}}), &["keys"]),
            examples: &["press enter", "hit escape", "press command s"],
        },
        ToolSpec {
            name: "shortcut",
            description: "Run a common action with the right shortcut for this computer",
            domain: "input",
            tier: T1,
            params: obj(
                json!({"action": {"type": "string", "enum": crate::keys::SHORTCUTS}}),
                &["action"],
            ),
            examples: &["save this", "undo that", "copy", "paste", "zoom in", "scroll down", "new tab", "go back"],
        },
        ToolSpec {
            name: "click_element",
            description: "Click a button, link, checkbox or menu item by its visible name in the front window",
            domain: "ui",
            tier: T1,
            params: obj(
                json!({
                    "name": {"type": "string", "description": "Visible label, e.g. Save, OK, Sign in"},
                    "app": {"type": "string", "description": "Optional application to bring to the front first"}
                }),
                &["name"],
            ),
            examples: &["click save", "press the OK button", "click sign in", "tick remember me"],
        },
        ToolSpec {
            name: "list_elements",
            description: "List the buttons, links and fields the user can act on in the front window",
            domain: "ui",
            tier: T0,
            params: none(),
            examples: &["what can I click", "read the buttons", "what's on this window"],
        },
        ToolSpec {
            name: "list_fields",
            description: "List the fillable fields in the front window (text boxes, drop-down menus, checkboxes, option buttons). \
                Each field has a number, its label, its type, its current value, and whether it can be changed. \
                Returns {snapshot, fields: [{index, name, type, kind, value, enabled, read_only}]}; \
                pass the snapshot to set_field so nothing is written if the window has changed",
            domain: "ui",
            tier: T0,
            params: none(),
            examples: &[
                "what fields are on this form",
                "which fields can I fill in",
                "read me the form",
                "welche Felder gibt es hier",
                "lies mir das Formular vor",
            ],
        },
        ToolSpec {
            name: "set_field",
            description: "Fill one field in the front window, chosen by its number from list_fields or by its label: \
                put text in a text box, choose a drop-down item by its visible text, or tick or untick a checkbox \
                (value true or false). The field is read back afterwards; the result is {expected, actual, ok}, \
                and ok is false when the field does not hold what was asked. Use the snapshot from list_fields",
            domain: "ui",
            tier: T1,
            params: obj(
                json!({
                    "field": {"type": ["integer", "string"], "description": "Field number from list_fields (e.g. 3) or its label (e.g. Amount)"},
                    "value": {"type": ["string", "boolean"], "description": "Text to enter or item to choose, exactly as it should appear (e.g. 42,50); true or false for a checkbox"},
                    "snapshot": {"type": "string", "description": "The snapshot id from list_fields. If the window changed since, nothing is written"}
                }),
                &["field", "value"],
            ),
            examples: &[
                "put 42.50 in the amount field",
                "set the date to 12 March",
                "choose Germany in the country list",
                "tick the I agree box",
                "trag 42,50 in das Feld Betrag ein",
                "wähle Deutschland im Feld Land",
                "setz das Häkchen bei AGB akzeptieren",
            ],
        },
        ToolSpec {
            name: "read_field",
            description: "Read the current value of one field in the front window, by its number from list_fields or its label. \
                Returns {field, value, snapshot}",
            domain: "ui",
            tier: T0,
            params: obj(
                json!({
                    "field": {"type": ["integer", "string"], "description": "Field number from list_fields (e.g. 3) or its label (e.g. Amount)"},
                    "snapshot": {"type": "string", "description": "Optional snapshot id from list_fields; if the window changed since, nothing is read"}
                }),
                &["field"],
            ),
            examples: &["what's in the amount field", "read back the email field", "is the newsletter box ticked", "was steht im Feld Betrag"],
        },
        ToolSpec {
            name: "click_menu",
            description: "Choose a menu bar item, e.g. File > Export (macOS menu bar)",
            domain: "ui",
            tier: T1,
            params: obj(
                json!({"path": {"type": "array", "items": {"type": "string"}, "description": "Menu then item, e.g. [\"File\", \"Export\"]"}}),
                &["path"],
            ),
            examples: &["open the file menu and choose export", "view menu, enter full screen"],
        },
        ToolSpec {
            name: "volume",
            description: "Change the sound volume: up, down, mute, unmute, or set a level from 0 to 100",
            domain: "system",
            tier: T1,
            params: obj(
                json!({
                    "action": {"type": "string", "enum": ["up", "down", "mute", "unmute", "set"]},
                    "level": {"type": "integer", "minimum": 0, "maximum": 100}
                }),
                &["action"],
            ),
            examples: &["volume up", "make it quieter", "mute", "set volume to 30"],
        },
        ToolSpec {
            name: "open_url",
            description: "Open a web address in the default browser",
            domain: "web",
            tier: T1,
            params: obj(json!({"url": {"type": "string"}}), &["url"]),
            examples: &["go to wikipedia.org", "open youtube"],
        },
        ToolSpec {
            name: "web_search",
            description: "Search the web in the default browser",
            domain: "web",
            tier: T1,
            params: obj(json!({"query": {"type": "string"}}), &["query"]),
            examples: &["search for weather in pune", "look up photosynthesis"],
        },
        ToolSpec {
            name: "find_files",
            description: "Find files by name in the user's folders",
            domain: "files",
            tier: T0,
            params: obj(
                json!({"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 50}}),
                &["query"],
            ),
            examples: &["find my resume", "where is the budget spreadsheet"],
        },
        ToolSpec {
            name: "open_file",
            description: "Open a file with its default application",
            domain: "files",
            tier: T1,
            params: obj(json!({"path": {"type": "string"}}), &["path"]),
            examples: &["open that file", "open the first result"],
        },
        ToolSpec {
            name: "read_clipboard",
            description: "Read the text on the clipboard",
            domain: "input",
            tier: T0,
            params: none(),
            examples: &["what did I copy", "read the clipboard"],
        },
        ToolSpec {
            name: "write_clipboard",
            description: "Put text on the clipboard",
            domain: "input",
            tier: T1,
            params: obj(json!({"text": {"type": "string"}}), &["text"]),
            examples: &["copy this phone number", "put that on the clipboard"],
        },
        ToolSpec {
            name: "read_selection",
            description: "Read the text currently selected in the front app",
            domain: "screen",
            tier: T0,
            params: none(),
            examples: &["read this", "read the selected text", "what does this say"],
        },
        ToolSpec {
            name: "screenshot",
            description: "Take a screenshot of the screen and save it to a file",
            domain: "screen",
            tier: T0,
            params: none(),
            examples: &["take a screenshot", "capture the screen"],
        },
        ToolSpec {
            name: "new_note",
            description: "Create a new note with a title and text",
            domain: "notes",
            tier: T1,
            params: obj(json!({"title": {"type": "string"}, "body": {"type": "string"}}), &["title", "body"]),
            examples: &["make a note called groceries", "write down milk eggs bread"],
        },
        ToolSpec {
            name: "compose_email",
            description: "Open a new email draft in the default mail app. It never sends.",
            domain: "mail",
            tier: T2,
            params: obj(
                json!({"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}),
                &["to"],
            ),
            examples: &["email my teacher", "write an email to sam about the meeting"],
        },
        ToolSpec {
            name: "dark_mode",
            description: "Turn dark mode on or off",
            domain: "system",
            tier: T1,
            params: obj(json!({"on": {"type": "boolean"}}), &["on"]),
            examples: &["turn on dark mode", "switch to light mode"],
        },
        ToolSpec {
            name: "notify",
            description: "Show a notification on screen",
            domain: "system",
            tier: T0,
            params: obj(json!({"title": {"type": "string"}, "text": {"type": "string"}}), &["text"]),
            examples: &["remind me on screen", "show a notification"],
        },
        ToolSpec {
            name: "lock_screen",
            description: "Lock the computer screen",
            domain: "system",
            tier: T1,
            params: none(),
            examples: &["lock my computer", "lock the screen"],
        },
    ]
}

pub fn find(name: &str) -> Option<ToolSpec> {
    catalog().into_iter().find(|t| t.name == name)
}
