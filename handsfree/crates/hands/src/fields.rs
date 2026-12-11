//! Native form fields: list them with indexes, write one, read it back.
//!
//! The OS scripts ([`crate::windows`] / [`crate::macos`]) only enumerate the
//! front window's editable controls in tree order and write one control by
//! its position. Everything else is plain Rust here, so it is tested on any
//! machine: field kinds, the snapshot id, resolving "3" or "Amount" to a
//! field, parsing the requested value, and checking the read-back.
//!
//! ## Flow of `set_field`
//!
//! 1. Run the list script; build a [`Snapshot`] (window handle + fields).
//! 2. If the caller passed a `snapshot` id and it differs, fail closed.
//! 3. Resolve the field by index or label; refuse disabled, read-only and
//!    password fields before anything is written.
//! 4. Run the write script with a [`FieldWrite`]. It re-enumerates the same
//!    window and refuses (`stale`) unless the field count and the target's
//!    label and type still match, then writes and reads the value back.
//! 5. Return `{expected, actual, ok}`; `ok` is what the agent feeds to the
//!    kernel as `verified: Some(ok)`.
//!
//! User text (the value, and labels read from the screen) reaches the
//! scripts only as data: argv for AppleScript, base64 JSON for PowerShell.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{ActionOutput, Hands, Os};

/// Longest value `set_field` will write.
pub const MAX_WRITE_CHARS: usize = 10_000;
/// Values longer than this are cut in `list_fields` output.
pub const LIST_VALUE_CHARS: usize = 1_000;
/// Values longer than this are cut in `read_field` output and read-backs.
pub const READ_VALUE_CHARS: usize = 20_000;

/// What a control holds and how it is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Free text: ValuePattern.SetValue / AXValue.
    Text,
    /// A check box: Toggle / click until it reaches the requested state.
    Toggle,
    /// An option button: can be selected, not cleared.
    Radio,
    /// A drop-down: pick an item by its visible text.
    Choice,
}

impl Kind {
    /// The kind for a UI Automation control type or an AX role.
    pub fn of(control_type: &str) -> Option<Kind> {
        Some(match control_type {
            "Edit" | "Document" | "AXTextField" | "AXTextArea" | "AXComboBox" => Kind::Text,
            "CheckBox" | "AXCheckBox" => Kind::Toggle,
            "RadioButton" | "AXRadioButton" => Kind::Radio,
            "ComboBox" | "AXPopUpButton" => Kind::Choice,
            _ => return None,
        })
    }

    fn op(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::Toggle => "toggle",
            Kind::Radio => "radio",
            Kind::Choice => "choice",
        }
    }

    fn spoken(self) -> &'static str {
        match self {
            Kind::Text => "text field",
            Kind::Toggle => "checkbox",
            Kind::Radio => "option",
            Kind::Choice => "menu",
        }
    }
}

/// One editable control in the front window.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Field {
    /// 1-based position in this snapshot.
    pub index: usize,
    /// The label: UIA Name, else LabeledBy's name, else HelpText (macOS:
    /// title, title element, description, help). May be empty.
    pub name: String,
    /// UIA control type (`Edit`, `ComboBox`, ...) or AX role (`AXTextField`, ...).
    #[serde(rename = "type")]
    pub control_type: String,
    pub kind: Kind,
    /// Text for text fields and menus, a bool for checkboxes and options,
    /// null when unknown (password fields, mixed checkboxes).
    pub value: Value,
    pub enabled: bool,
    pub read_only: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub password: bool,
    /// The value was cut to fit; read_field gives more.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
}

impl Field {
    fn label(&self) -> String {
        if self.name.is_empty() {
            format!("{} (unnamed {})", self.index, self.kind.spoken())
        } else {
            format!("{} {}", self.index, self.name)
        }
    }

    /// "1 Amount (text field, 42.50)" for speech.
    fn spoken(&self) -> String {
        let mut bits = vec![self.kind.spoken().to_string()];
        if self.password {
            bits.push("password".into());
        } else {
            bits.push(spoken_value(&self.value, 40));
        }
        if !self.enabled {
            bits.push("disabled".into());
        } else if self.read_only {
            bits.push("read-only".into());
        }
        let name = if self.name.is_empty() { format!("{} unnamed", self.index) } else { format!("{} {}", self.index, self.name) };
        format!("{name} ({})", bits.join(", "))
    }
}

fn spoken_value(v: &Value, max: usize) -> String {
    match v {
        Value::Bool(true) => "on".into(),
        Value::Bool(false) => "off".into(),
        Value::String(s) if s.trim().is_empty() => "empty".into(),
        Value::String(s) => {
            let one_line = s.split_whitespace().collect::<Vec<_>>().join(" ");
            if one_line.chars().count() > max {
                format!("\"{}…\"", one_line.chars().take(max).collect::<String>())
            } else {
                format!("\"{one_line}\"")
            }
        }
        _ => "unknown".into(),
    }
}

/// The fields of one window at one moment.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Snapshot {
    /// Window handle (Windows HWND) or process id (macOS front window).
    pub window: i64,
    pub title: String,
    pub fields: Vec<Field>,
    /// [`snapshot_id`] of `window` and `fields`; serialized as `snapshot`,
    /// the name `set_field` and `read_field` take it back under.
    #[serde(rename = "snapshot")]
    pub id: String,
}

impl Snapshot {
    pub fn new(window: i64, title: String, fields: Vec<Field>) -> Self {
        let id = snapshot_id(window, &fields);
        Snapshot { window, title, fields, id }
    }

    /// Fail closed if the caller's snapshot id is not this one.
    pub fn check(&self, expected: Option<&str>) -> Result<()> {
        match expected.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) if id != self.id => {
                bail!("the window changed since I looked; look again (list the fields) before changing anything")
            }
            _ => Ok(()),
        }
    }
}

/// A hash of the window handle and the ordered (index, name, type) list.
///
/// Values are left out on purpose: filling a field must not make the next
/// `set_field` in the same form stale. FNV-1a 64 with length-prefixed parts,
/// so it is the same in every process and `("ab","c")` != `("a","bc")`.
pub fn snapshot_id(window: i64, fields: &[Field]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for part in [&(bytes.len() as u64).to_le_bytes()[..], bytes] {
            for b in part {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    };
    eat(b"hf-fields-v1");
    eat(&window.to_le_bytes());
    for f in fields {
        eat(&(f.index as u64).to_le_bytes());
        eat(f.name.as_bytes());
        eat(f.control_type.as_bytes());
    }
    format!("{h:016x}")
}

/// Labels compare without case, surrounding space, or a trailing `:` / `*`
/// ("Amount:" and "Amount *" are both "amount").
fn norm(s: &str) -> String {
    let s = s.trim().trim_end_matches(|c: char| c == ':' || c == '*' || c.is_whitespace());
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Find a field by number (`3`, `"3"`, `"#3"`) or label: case-insensitive
/// exact match, then a unique prefix. Several matches is an error that names
/// them; so is no match.
pub fn resolve<'a>(fields: &'a [Field], selector: &Value) -> Result<&'a Field> {
    if fields.is_empty() {
        bail!("this window has no fields I can fill");
    }
    let by_index = |i: u64| -> Result<&'a Field> {
        fields.iter().find(|f| f.index as u64 == i).ok_or_else(|| {
            anyhow!("there is no field {i}; this window has {} field{} (1 to {})", fields.len(), plural(fields.len()), fields.len())
        })
    };
    let query = match selector {
        Value::Number(n) => return by_index(n.as_u64().ok_or_else(|| anyhow!("field number must be 1 or more, not {n}"))?),
        Value::String(s) if !s.trim().is_empty() => s.trim(),
        Value::Null => bail!("missing argument `field`"),
        Value::String(_) => bail!("missing argument `field`"),
        other => bail!("`field` must be a field number or a label, not {other}"),
    };
    let q = norm(query);
    let exact: Vec<&Field> = fields.iter().filter(|f| !f.name.is_empty() && norm(&f.name) == q).collect();
    match exact.len() {
        1 => return Ok(exact[0]),
        0 => {}
        _ => bail!("\"{query}\" matches several fields: {}. Say the number.", list(&exact)),
    }
    if let Ok(i) = query.trim_start_matches('#').parse::<u64>() {
        return by_index(i);
    }
    let prefix: Vec<&Field> = fields.iter().filter(|f| !f.name.is_empty() && norm(&f.name).starts_with(&q)).collect();
    match prefix.len() {
        1 => Ok(prefix[0]),
        0 => {
            let all: Vec<&Field> = fields.iter().collect();
            bail!("I couldn't find a field called \"{query}\". The fields here are: {}.", list(&all))
        }
        _ => bail!("\"{query}\" matches several fields: {}. Say the number or the full name.", list(&prefix)),
    }
}

fn list(fields: &[&Field]) -> String {
    let mut s: Vec<String> = fields.iter().take(12).map(|f| f.label()).collect();
    if fields.len() > 12 {
        s.push(format!("and {} more", fields.len() - 12));
    }
    s.join(", ")
}

fn plural(n: usize) -> &'static str {
    if n == 1 {
        ""
    } else {
        "s"
    }
}

/// The value the caller asked for, checked against the field's kind.
#[derive(Debug, Clone, PartialEq)]
pub enum Desired {
    Text(String),
    On(bool),
}

impl Desired {
    fn json(&self) -> Value {
        match self {
            Desired::Text(s) => json!(s),
            Desired::On(b) => json!(b),
        }
    }
}

pub fn desired(kind: Kind, v: &Value) -> Result<Desired> {
    match kind {
        Kind::Text | Kind::Choice => {
            let s = match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(_) => bail!("that's a {}; say the text to put in it", kind.spoken()),
                Value::Null => bail!("missing argument `value`"),
                _ => bail!("`value` must be text"),
            };
            if s.chars().count() > MAX_WRITE_CHARS {
                bail!("that's too much text for one field");
            }
            if kind == Kind::Choice && s.trim().is_empty() {
                bail!("say which item to choose");
            }
            Ok(Desired::Text(if kind == Kind::Choice { s.trim().to_string() } else { s }))
        }
        Kind::Toggle | Kind::Radio => {
            let on = match v {
                Value::Bool(b) => *b,
                Value::Number(n) if n.as_u64() == Some(1) => true,
                Value::Number(n) if n.as_u64() == Some(0) => false,
                Value::String(s) => match s.trim().to_lowercase().as_str() {
                    "true" | "yes" | "on" | "1" | "checked" | "check" | "tick" | "ticked" | "selected" | "select" | "ja" | "an"
                    | "ein" | "aktiviert" | "aktivieren" | "angehakt" => true,
                    "false" | "no" | "off" | "0" | "unchecked" | "uncheck" | "untick" | "unticked" | "cleared" | "clear"
                    | "nein" | "aus" | "deaktiviert" | "deaktivieren" => false,
                    other => bail!("a {} is on or off; I don't know what \"{other}\" means", kind.spoken()),
                },
                Value::Null => bail!("missing argument `value`"),
                _ => bail!("a {} is on or off", kind.spoken()),
            };
            if kind == Kind::Radio && !on {
                bail!("an option button can't be turned off; choose a different option instead");
            }
            Ok(Desired::On(on))
        }
    }
}

/// Does the read-back match? Text compares exactly (CRLF = LF, since multi-
/// line edits report `\r\n`); a menu compares without case or outer space;
/// a checkbox compares its state.
pub fn matches(kind: Kind, expected: &Value, actual: &Value) -> bool {
    match (kind, expected, actual) {
        (Kind::Text, Value::String(e), Value::String(a)) => e.replace("\r\n", "\n") == a.replace("\r\n", "\n"),
        (Kind::Choice, Value::String(e), Value::String(a)) => e.trim().to_lowercase() == a.trim().to_lowercase(),
        (Kind::Toggle | Kind::Radio, Value::Bool(e), Value::Bool(a)) => e == a,
        _ => false,
    }
}

/// Everything the write script needs, sent as data (never as source).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FieldWrite {
    /// HWND (Windows) or pid (macOS) from the snapshot.
    pub window: i64,
    /// 1-based index of the target.
    pub index: usize,
    /// How many fields the snapshot had; a different count means stale.
    pub count: usize,
    /// The target's label and type in the snapshot; must still match.
    pub name: String,
    #[serde(rename = "type")]
    pub control_type: String,
    /// `text`, `toggle`, `radio` or `choice`.
    pub op: &'static str,
    /// Text to write or item to choose (empty for toggles).
    pub text: String,
    /// Requested state for toggles and options.
    pub on: bool,
    /// Cut the read-back to this many characters.
    pub max: usize,
}

impl FieldWrite {
    pub fn new(snap: &Snapshot, field: &Field, want: &Desired) -> Self {
        let (text, on) = match want {
            Desired::Text(s) => (s.clone(), false),
            Desired::On(b) => (String::new(), *b),
        };
        FieldWrite {
            window: snap.window,
            index: field.index,
            count: snap.fields.len(),
            name: field.name.clone(),
            control_type: field.control_type.clone(),
            op: field.kind.op(),
            text,
            on,
            max: READ_VALUE_CHARS,
        }
    }
}

// ---- parsing script output --------------------------------------------------

/// A raw field as the scripts report it (both systems use this shape).
#[derive(Debug, Deserialize)]
struct RawField {
    #[serde(default)]
    name: String,
    #[serde(rename = "type")]
    control_type: String,
    #[serde(default)]
    value: Option<String>,
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(default, rename = "readOnly")]
    read_only: bool,
    #[serde(default)]
    password: bool,
    #[serde(default)]
    truncated: bool,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct RawList {
    window: i64,
    #[serde(default)]
    title: String,
    #[serde(default)]
    fields: Vec<RawField>,
}

/// Checkbox states come back as on/off/indeterminate (Windows) or 1/0/2
/// (macOS); text comes back as text.
fn typed_value(kind: Kind, raw: Option<String>) -> Value {
    let Some(s) = raw else { return Value::Null };
    match kind {
        Kind::Text | Kind::Choice => Value::String(s),
        Kind::Toggle | Kind::Radio => match s.trim().to_lowercase().as_str() {
            "on" | "1" | "true" => Value::Bool(true),
            "off" | "0" | "false" => Value::Bool(false),
            _ => Value::Null,
        },
    }
}

/// Every entry is kept, in order, so index N here is element N in the write
/// script's enumeration. An entry of an unknown type (the script reports
/// `Unavailable` for a control that vanished while it was read) is kept as a
/// disabled, read-only placeholder. Labels are kept exactly as the script
/// produced them, since the write script compares them byte for byte.
fn build(raw: RawList) -> Snapshot {
    let fields = raw
        .fields
        .into_iter()
        .enumerate()
        .map(|(i, f)| {
            let known = Kind::of(&f.control_type);
            let kind = known.unwrap_or(Kind::Text);
            Field {
                index: i + 1,
                name: f.name,
                kind,
                value: if f.password || known.is_none() { Value::Null } else { typed_value(kind, f.value) },
                enabled: f.enabled && known.is_some(),
                read_only: f.read_only || known.is_none(),
                password: f.password,
                truncated: f.truncated,
                control_type: f.control_type,
            }
        })
        .collect();
    Snapshot::new(raw.window, raw.title, fields)
}

/// Record separator and unit separator in the macOS scripts' output.
pub const RS: char = '\u{1e}';
pub const US: char = '\u{1f}';
/// First unit of every macOS reply.
const MAC_MAGIC: &str = "HF1";

/// The list script's output: one line of JSON (Windows) or the
/// RS/US-separated form (macOS, see [`crate::macos::list_fields`]).
/// `NO_WINDOW` means nothing is in front.
pub fn parse_list(out: &str) -> Result<Snapshot> {
    let out = out.trim();
    if out == "NO_WINDOW" {
        bail!("the front app has no window");
    }
    let raw = if let Some(rest) = out.strip_prefix(MAC_MAGIC).and_then(|r| r.strip_prefix(US)) {
        parse_mac_list(rest)?
    } else {
        serde_json::from_str(out)
            .or_else(|_| serde_json::from_str(last_line(out)))
            .with_context(|| format!("unexpected field list: {}", head(out)))?
    };
    Ok(build(raw))
}

/// The JSON is one line; if something else was printed before it, it is ignored.
fn last_line(out: &str) -> &str {
    out.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("")
}

/// `pid US title (RS name US role US [=value] US enabled US readOnly US password US truncated)*`.
/// A value starts with `=`; an empty unit means no value.
fn parse_mac_list(rest: &str) -> Result<RawList> {
    let mut records = rest.split(RS);
    let head_rec = records.next().unwrap_or("");
    let (pid, title) = head_rec.split_once(US).unwrap_or((head_rec, ""));
    let window = pid.trim().parse().with_context(|| format!("bad process id in field list: {pid:?}"))?;
    let flag = |s: &str| s.trim() == "true";
    let fields = records
        .map(|r| {
            let u: Vec<&str> = r.split(US).collect();
            if u.len() != 7 {
                bail!("bad field record in field list ({} parts)", u.len());
            }
            Ok(RawField {
                name: u[0].to_string(),
                control_type: u[1].to_string(),
                value: u[2].strip_prefix('=').map(String::from),
                enabled: u[3].trim() != "false",
                read_only: flag(u[4]),
                password: flag(u[5]),
                truncated: flag(u[6]),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RawList { window, title: title.to_string(), fields })
}

/// What the write script reports.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WriteReply {
    pub status: String,
    #[serde(default)]
    pub actual: Option<String>,
    /// For menus: the item that was picked (its exact text).
    #[serde(default)]
    pub chosen: Option<String>,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub why: Option<String>,
}

/// The write script's reply: JSON (Windows) or
/// `HF1 US status US [=actual] US [=chosen] US why US option RS option ...` (macOS).
pub fn parse_write(out: &str) -> Result<WriteReply> {
    let out = out.trim();
    if let Some(rest) = out.strip_prefix(MAC_MAGIC).and_then(|r| r.strip_prefix(US)) {
        let u: Vec<&str> = rest.splitn(5, US).collect();
        if u.len() != 5 {
            bail!("unexpected reply from the field script ({} parts)", u.len());
        }
        let some = |s: &str| s.strip_prefix('=').map(String::from);
        return Ok(WriteReply {
            status: u[0].to_string(),
            actual: some(u[1]),
            chosen: some(u[2]),
            why: Some(u[3].to_string()).filter(|w| !w.is_empty()),
            options: u[4].split(RS).filter(|o| !o.is_empty()).map(String::from).collect(),
        });
    }
    serde_json::from_str(out)
        .or_else(|_| serde_json::from_str(last_line(out)))
        .with_context(|| format!("unexpected reply from the field script: {}", head(out)))
}

fn head(s: &str) -> String {
    s.chars().take(200).collect()
}

/// Turn a write reply into `{expected, actual, ok}` or a clear error.
pub fn outcome(field: &Field, want: &Desired, reply: WriteReply) -> Result<(Value, Value, bool)> {
    let name = if field.name.is_empty() { format!("field {}", field.index) } else { field.name.clone() };
    match reply.status.as_str() {
        "ok" => {}
        "stale" => bail!("the window changed since I looked; look again (list the fields) before changing anything"),
        "disabled" => bail!("{name} is disabled, so I can't change it"),
        "readonly" => bail!("{name} is read-only, so I can't change it"),
        "no_option" => {
            let wanted = match want {
                Desired::Text(s) => s.as_str(),
                Desired::On(_) => "",
            };
            if reply.options.is_empty() {
                bail!("{name} has no item called \"{wanted}\"");
            }
            bail!("{name} has no single item matching \"{wanted}\". The items are: {}.", reply.options.join(", "))
        }
        "unsupported" => bail!("I can't change {name} this way{}", reply.why.map(|w| format!(": {w}")).unwrap_or_default()),
        other => bail!("the field script failed on {name}: {other}"),
    }
    let expected = match (field.kind, want) {
        (Kind::Choice, Desired::Text(s)) => json!(reply.chosen.clone().unwrap_or_else(|| s.clone())),
        _ => want.json(),
    };
    let actual = typed_value(field.kind, reply.actual);
    let ok = matches(field.kind, &expected, &actual);
    Ok((expected, actual, ok))
}

// ---- the actions ------------------------------------------------------------

impl Hands {
    fn field_list_script(&self, max: usize) -> Result<crate::Script> {
        self.pick(|| crate::macos::list_fields(max), || crate::windows::list_fields(max))
    }

    async fn snapshot(&self, max: usize) -> Result<Snapshot> {
        let out = self.run(self.field_list_script(max)?, 30).await?;
        parse_list(&out)
    }

    pub(crate) async fn list_fields(&self) -> Result<ActionOutput> {
        if self.dry_run {
            let s = self.field_list_script(LIST_VALUE_CHARS)?;
            return Ok(ActionOutput::say(format!("DRY_RUN\t{}", s.describe())));
        }
        let snap = self.snapshot(LIST_VALUE_CHARS).await?;
        let text = if snap.fields.is_empty() {
            "I can't see any fields to fill in this window.".to_string()
        } else {
            let shown: Vec<String> = snap.fields.iter().take(25).map(Field::spoken).collect();
            let more = snap.fields.len().saturating_sub(25);
            format!(
                "{} field{}: {}{}.",
                snap.fields.len(),
                plural(snap.fields.len()),
                shown.join("; "),
                if more > 0 { format!("; and {more} more") } else { String::new() }
            )
        };
        Ok(ActionOutput { text, data: Some(serde_json::to_value(&snap)?), image: None })
    }

    pub(crate) async fn read_field(&self, args: &Value) -> Result<ActionOutput> {
        let selector = args.get("field").cloned().unwrap_or(Value::Null);
        let expected = args.get("snapshot").and_then(Value::as_str);
        if self.dry_run {
            let s = self.field_list_script(READ_VALUE_CHARS)?;
            return Ok(ActionOutput::say(format!("DRY_RUN\t{}", s.describe())));
        }
        let snap = self.snapshot(READ_VALUE_CHARS).await?;
        snap.check(expected)?;
        let f = resolve(&snap.fields, &selector)?;
        let name = if f.name.is_empty() { format!("Field {}", f.index) } else { f.name.clone() };
        let text = if f.password {
            format!("{name} is a password field; I don't read those.")
        } else {
            match &f.value {
                Value::String(s) if s.is_empty() => format!("{name} is empty."),
                Value::String(s) => format!("{name} says: {s}"),
                Value::Bool(b) => format!("{name} is {}.", if *b { "on" } else { "off" }),
                _ => format!("I can't tell what {name} is set to."),
            }
        };
        let data = json!({"field": f, "value": f.value, "snapshot": snap.id});
        Ok(ActionOutput { text, data: Some(data), image: None })
    }

    pub(crate) async fn set_field(&self, args: &Value) -> Result<ActionOutput> {
        let selector = args.get("field").cloned().unwrap_or(Value::Null);
        let value = args.get("value").cloned().unwrap_or(Value::Null);
        let expected_snapshot = args.get("snapshot").and_then(Value::as_str);
        if matches!(selector, Value::Null) {
            bail!("missing argument `field`");
        }
        if matches!(value, Value::Null) {
            bail!("missing argument `value`");
        }
        if self.dry_run {
            // Plan both scripts against a placeholder field so dry runs
            // still exercise the builders.
            let kind = if value.is_boolean() { Kind::Toggle } else { Kind::Text };
            let want = desired(kind, &value)?;
            let ty = if self.os == Os::MacOs { "AXTextField" } else { "Edit" };
            let ty = if kind == Kind::Toggle { if self.os == Os::MacOs { "AXCheckBox" } else { "CheckBox" } } else { ty };
            let f = Field {
                index: 1,
                name: selector.as_str().unwrap_or("field").into(),
                control_type: ty.into(),
                kind,
                value: Value::Null,
                enabled: true,
                read_only: false,
                password: false,
                truncated: false,
            };
            let snap = Snapshot::new(0, String::new(), vec![f.clone()]);
            let w = FieldWrite::new(&snap, &f, &want);
            let list = self.field_list_script(LIST_VALUE_CHARS)?;
            let write = self.pick(|| crate::macos::write_field(&w), || crate::windows::write_field(&w))?;
            return Ok(ActionOutput::say(format!("DRY_RUN\t{}\nDRY_RUN\t{}", list.describe(), write.describe())));
        }
        let snap = self.snapshot(LIST_VALUE_CHARS).await?;
        snap.check(expected_snapshot)?;
        let f = resolve(&snap.fields, &selector)?;
        let name = if f.name.is_empty() { format!("field {}", f.index) } else { f.name.clone() };
        if !f.enabled {
            bail!("{name} is disabled, so I can't change it");
        }
        if f.read_only {
            bail!("{name} is read-only, so I can't change it");
        }
        if f.password {
            bail!("{name} is a password field; please type it yourself");
        }
        let want = desired(f.kind, &value)?;
        let w = FieldWrite::new(&snap, f, &want);
        let script = self.pick(|| crate::macos::write_field(&w), || crate::windows::write_field(&w))?;
        let out = self.run(script, 30).await?;
        let (expected, actual, ok) = outcome(f, &want, parse_write(&out)?)?;
        let text = if ok {
            format!("Set {name} to {}, and it reads back correctly.", spoken_value(&expected, 60))
        } else {
            format!(
                "I set {name}, but it now reads {} instead of {}.",
                spoken_value(&actual, 60),
                spoken_value(&expected, 60)
            )
        };
        let data = json!({
            "field": {"index": f.index, "name": f.name, "type": f.control_type, "kind": f.kind},
            "expected": expected,
            "actual": actual,
            "ok": ok,
            "snapshot": snap.id,
        });
        Ok(ActionOutput { text, data: Some(data), image: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(index: usize, name: &str, ty: &str) -> Field {
        Field {
            index,
            name: name.into(),
            control_type: ty.into(),
            kind: Kind::of(ty).unwrap(),
            value: json!(""),
            enabled: true,
            read_only: false,
            password: false,
            truncated: false,
        }
    }

    fn form() -> Vec<Field> {
        vec![
            f(1, "Amount", "Edit"),
            f(2, "Amount due:", "Edit"),
            f(3, "Currency", "ComboBox"),
            f(4, "Paid", "CheckBox"),
            f(5, "Notes", "Document"),
            f(6, "", "Edit"),
            f(7, "Betrag", "Edit"),
            f(8, "Größe *", "Edit"),
            f(9, "Name", "Edit"),
            f(10, "name", "Edit"),
        ]
    }

    #[test]
    fn resolve_by_index() {
        let fs = form();
        assert_eq!(resolve(&fs, &json!(3)).unwrap().name, "Currency");
        assert_eq!(resolve(&fs, &json!("4")).unwrap().name, "Paid");
        assert_eq!(resolve(&fs, &json!("#5")).unwrap().name, "Notes");
        let e = resolve(&fs, &json!(11)).unwrap_err().to_string();
        assert!(e.contains("no field 11") && e.contains("1 to 10"), "{e}");
        assert!(resolve(&fs, &json!(0)).is_err());
        assert!(resolve(&fs, &json!(-1)).is_err());
        assert!(resolve(&fs, &json!(1.5)).is_err());
        assert!(resolve(&[], &json!(1)).unwrap_err().to_string().contains("no fields"));
    }

    #[test]
    fn resolve_exact_beats_prefix() {
        let fs = form();
        // "amount" is exact for 1 and a prefix of 2: exact wins.
        assert_eq!(resolve(&fs, &json!("amount")).unwrap().index, 1);
        assert_eq!(resolve(&fs, &json!("  AMOUNT ")).unwrap().index, 1);
        // Trailing colon / asterisk on the label don't matter.
        assert_eq!(resolve(&fs, &json!("amount due")).unwrap().index, 2);
        assert_eq!(resolve(&fs, &json!("Amount due:")).unwrap().index, 2);
        assert_eq!(resolve(&fs, &json!("größe")).unwrap().index, 8);
        assert_eq!(resolve(&fs, &json!("GRÖSSE")).map(|f| f.index).ok(), None);
        assert_eq!(resolve(&fs, &json!("betrag")).unwrap().index, 7);
    }

    #[test]
    fn resolve_unique_prefix() {
        let fs = form();
        assert_eq!(resolve(&fs, &json!("cur")).unwrap().index, 3);
        assert_eq!(resolve(&fs, &json!("Pa")).unwrap().index, 4);
        assert_eq!(resolve(&fs, &json!("amount d")).unwrap().index, 2);
    }

    #[test]
    fn resolve_ambiguous_lists_candidates() {
        let fs = form();
        let e = resolve(&fs, &json!("am")).unwrap_err().to_string();
        assert!(e.contains("several") && e.contains("1 Amount") && e.contains("2 Amount due:"), "{e}");
        // Two fields with the same label (in different case) are ambiguous too.
        let e = resolve(&fs, &json!("name")).unwrap_err().to_string();
        assert!(e.contains("9 Name") && e.contains("10 name"), "{e}");
        let e = resolve(&fs, &json!("n")).unwrap_err().to_string();
        assert!(e.contains("5 Notes") && e.contains("9 Name"), "{e}");
    }

    #[test]
    fn resolve_missing() {
        let fs = form();
        let e = resolve(&fs, &json!("Steuer")).unwrap_err().to_string();
        assert!(e.contains("couldn't find a field called \"Steuer\"") && e.contains("3 Currency") && e.contains("6 (unnamed text field)"), "{e}");
        assert!(resolve(&fs, &json!("")).is_err());
        assert!(resolve(&fs, &Value::Null).is_err());
        assert!(resolve(&fs, &json!(true)).is_err());
        // Unnamed fields are reachable by number only.
        assert_eq!(resolve(&fs, &json!(6)).unwrap().name, "");
    }

    #[test]
    fn a_label_that_is_a_number_wins_over_the_index() {
        let fs = vec![f(1, "2", "Edit"), f(2, "Other", "Edit")];
        assert_eq!(resolve(&fs, &json!("2")).unwrap().index, 1);
        assert_eq!(resolve(&fs, &json!(2)).unwrap().index, 2);
    }

    #[test]
    fn snapshot_id_is_stable_and_sensitive() {
        let a = Snapshot::new(0x1234, "Expense".into(), form());
        let b = Snapshot::new(0x1234, "Other title".into(), form());
        assert_eq!(a.id, b.id, "title is not part of the id");
        assert_eq!(a.id.len(), 16);
        // Fixed across runs and processes (FNV-1a, not RandomState).
        assert_eq!(a.id, snapshot_id(0x1234, &form()));
        assert_eq!(snapshot_id(1, &[]), snapshot_id(1, &[]));

        // Values, enabled and read-only state don't change it.
        let mut v = form();
        v[0].value = json!("42,50");
        v[3].value = json!(true);
        v[1].enabled = false;
        v[2].read_only = true;
        assert_eq!(Snapshot::new(0x1234, String::new(), v).id, a.id);

        // Window, order, names, types and count do.
        assert_ne!(Snapshot::new(0x1235, String::new(), form()).id, a.id);
        let mut swapped = form();
        swapped.swap(0, 1);
        assert_ne!(snapshot_id(0x1234, &swapped), a.id);
        let mut renamed = form();
        renamed[0].name = "Amount2".into();
        assert_ne!(snapshot_id(0x1234, &renamed), a.id);
        let mut retyped = form();
        retyped[0].control_type = "Document".into();
        assert_ne!(snapshot_id(0x1234, &retyped), a.id);
        let mut fewer = form();
        fewer.pop();
        assert_ne!(snapshot_id(0x1234, &fewer), a.id);
        // Length prefixes: moving a character between name and type changes it.
        assert_ne!(snapshot_id(1, &[f(1, "ab", "Edit")]), snapshot_id(1, &[Field { name: "a".into(), control_type: "bEdit".into(), ..f(1, "x", "Edit") }]));
    }

    #[test]
    fn stale_snapshot_fails_closed() {
        let s = Snapshot::new(7, String::new(), form());
        assert!(s.check(None).is_ok());
        assert!(s.check(Some("")).is_ok());
        assert!(s.check(Some(&s.id)).is_ok());
        let e = s.check(Some("0000000000000000")).unwrap_err().to_string();
        assert!(e.contains("window changed since I looked; look again"), "{e}");
    }

    #[test]
    fn desired_values() {
        assert_eq!(desired(Kind::Text, &json!("42,50")).unwrap(), Desired::Text("42,50".into()));
        assert_eq!(desired(Kind::Text, &json!(42.5)).unwrap(), Desired::Text("42.5".into()));
        assert_eq!(desired(Kind::Text, &json!("")).unwrap(), Desired::Text(String::new()));
        assert_eq!(desired(Kind::Text, &json!("  keep spaces ")).unwrap(), Desired::Text("  keep spaces ".into()));
        assert!(desired(Kind::Text, &json!(true)).is_err());
        assert!(desired(Kind::Text, &json!("x".repeat(MAX_WRITE_CHARS + 1))).is_err());
        assert_eq!(desired(Kind::Choice, &json!(" Euro ")).unwrap(), Desired::Text("Euro".into()));
        assert!(desired(Kind::Choice, &json!(" ")).is_err());
        for (v, on) in [(json!(true), true), (json!(false), false), (json!("Yes"), true), (json!("ja"), true), (json!("aus"), false), (json!(0), false)] {
            assert_eq!(desired(Kind::Toggle, &v).unwrap(), Desired::On(on), "{v}");
        }
        assert!(desired(Kind::Toggle, &json!("maybe")).is_err());
        assert_eq!(desired(Kind::Radio, &json!(true)).unwrap(), Desired::On(true));
        assert!(desired(Kind::Radio, &json!(false)).unwrap_err().to_string().contains("can't be turned off"));
    }

    #[test]
    fn read_back_comparison() {
        assert!(matches(Kind::Text, &json!("a\nb"), &json!("a\r\nb")));
        assert!(!matches(Kind::Text, &json!("42,50"), &json!("42.50")));
        assert!(!matches(Kind::Text, &json!("Abc"), &json!("abc")));
        assert!(matches(Kind::Choice, &json!("Germany"), &json!(" germany")));
        assert!(matches(Kind::Toggle, &json!(true), &json!(true)));
        assert!(!matches(Kind::Toggle, &json!(true), &Value::Null));
        assert!(!matches(Kind::Text, &json!("x"), &Value::Null));
    }

    #[test]
    fn parse_windows_list() {
        // The shape windows::list_fields prints (non-ASCII escaped as \uXXXX).
        let out = r#"{"window":132456,"title":"Spesen ä","fields":[
            {"name":"Betrag","type":"Edit","value":"42,50","enabled":true,"readOnly":false,"password":false,"truncated":false},
            {"name":"Währung","type":"ComboBox","value":"EUR","enabled":true,"readOnly":false},
            {"name":"Bezahlt","type":"CheckBox","value":"on","enabled":true,"readOnly":false},
            {"name":"Mixed","type":"CheckBox","value":"indeterminate","enabled":false,"readOnly":false},
            {"name":"PIN","type":"Edit","value":null,"enabled":true,"readOnly":false,"password":true},
            {"name":"","type":"Unavailable","value":null,"enabled":false,"readOnly":true},
            {"name":"Option A ","type":"RadioButton","value":"off","enabled":true,"readOnly":false}
        ]}"#;
        let s = parse_list(out).unwrap();
        assert_eq!(s.window, 132456);
        assert_eq!(s.title, "Spesen ä");
        let names: Vec<&str> = s.fields.iter().map(|f| f.name.as_str()).collect();
        // Labels are kept exactly (the write script compares them exactly).
        assert_eq!(names, ["Betrag", "Währung", "Bezahlt", "Mixed", "PIN", "", "Option A "]);
        assert_eq!(s.fields.iter().map(|f| f.index).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6, 7]);
        // A vanished control keeps its slot but can't be written.
        assert!(!s.fields[5].enabled && s.fields[5].read_only && s.fields[5].value.is_null());
        assert_eq!(s.fields[0].value, json!("42,50"));
        assert_eq!(s.fields[1].kind, Kind::Choice);
        assert_eq!(s.fields[2].value, json!(true));
        assert_eq!(s.fields[3].value, Value::Null);
        assert!(!s.fields[3].enabled);
        assert!(s.fields[4].password && s.fields[4].value.is_null());
        assert_eq!(s.fields[6].value, json!(false));
        assert_eq!(s.fields[6].kind, Kind::Radio);
        assert_eq!(s.id, snapshot_id(132456, &s.fields));
        let data = serde_json::to_value(&s).unwrap();
        assert_eq!(data["fields"][0]["type"], "Edit");
        assert_eq!(data["fields"][0]["kind"], "text");
        assert_eq!(data["snapshot"], s.id);
        assert!(parse_list("NO_WINDOW").unwrap_err().to_string().contains("no window"));
        assert!(parse_list("garbage").is_err());
        // An empty window is fine.
        assert!(parse_list(r#"{"window":1,"title":"","fields":[]}"#).unwrap().fields.is_empty());
    }

    #[test]
    fn parse_macos_list() {
        let rec = |parts: &[&str]| parts.join(&US.to_string());
        let out = [
            rec(&["HF1", "4242", "Expense — Edited"]),
            rec(&["Amount", "AXTextField", "=42,50\nline 2", "true", "false", "false", "false"]),
            rec(&["Paid", "AXCheckBox", "=on", "true", "false", "false", "false"]),
            rec(&["Password", "AXTextField", "", "true", "false", "true", "false"]),
            rec(&["Country", "AXPopUpButton", "=Germany", "missing value", "false", "false", "false"]),
            rec(&["", "AXTextArea", "=", "false", "true", "false", "true"]),
        ]
        .join(&RS.to_string());
        let s = parse_list(&out).unwrap();
        assert_eq!((s.window, s.title.as_str()), (4242, "Expense — Edited"));
        assert_eq!(s.fields.len(), 5);
        assert_eq!(s.fields[0].value, json!("42,50\nline 2"));
        assert_eq!(s.fields[1].value, json!(true));
        assert!(s.fields[2].password && s.fields[2].value.is_null());
        assert_eq!(s.fields[3].kind, Kind::Choice);
        assert!(s.fields[3].enabled, "missing value counts as enabled");
        assert_eq!(s.fields[4].value, json!(""));
        assert!(!s.fields[4].enabled && s.fields[4].read_only && s.fields[4].truncated);
        // A window without fields.
        assert!(parse_list(&rec(&["HF1", "1", ""])).unwrap().fields.is_empty());
        assert!(parse_list(&rec(&["HF1", "x", ""])).is_err());
        assert!(parse_list(&format!("{}{RS}{}", rec(&["HF1", "1", ""]), rec(&["a", "AXTextField"]))).is_err());
    }

    #[test]
    fn parse_macos_write() {
        let r = |parts: &[&str]| parts.join(&US.to_string());
        let ok = parse_write(&r(&["HF1", "ok", "=42,50", "", "", ""])).unwrap();
        assert_eq!((ok.status.as_str(), ok.actual.as_deref(), ok.chosen), ("ok", Some("42,50"), None));
        let empty = parse_write(&r(&["HF1", "ok", "=", "", "", ""])).unwrap();
        assert_eq!(empty.actual.as_deref(), Some(""));
        let none = parse_write(&r(&["HF1", "no_option", "", "", "", &["USD", "EUR"].join(&RS.to_string())])).unwrap();
        assert_eq!(none.options, ["USD", "EUR"]);
        let picked = parse_write(&r(&["HF1", "ok", "=Germany", "=Germany", "", ""])).unwrap();
        assert_eq!(picked.chosen.as_deref(), Some("Germany"));
        let why = parse_write(&r(&["HF1", "unsupported", "", "", "it is a password field", ""])).unwrap();
        assert_eq!(why.why.as_deref(), Some("it is a password field"));
        assert!(parse_write(&r(&["HF1", "ok"])).is_err());
        // Windows JSON after stray output lines.
        let w = parse_write("noise\n{\"status\":\"ok\",\"actual\":\"x\",\"chosen\":null}").unwrap();
        assert_eq!(w.actual.as_deref(), Some("x"));
    }

    #[test]
    fn write_outcomes() {
        let amount = f(1, "Amount", "Edit");
        let want = Desired::Text("42,50".into());
        let ok = parse_write(r#"{"status":"ok","actual":"42,50"}"#).unwrap();
        assert_eq!(outcome(&amount, &want, ok).unwrap(), (json!("42,50"), json!("42,50"), true));
        let reformatted = parse_write(r#"{"status":"ok","actual":"42.50"}"#).unwrap();
        assert_eq!(outcome(&amount, &want, reformatted).unwrap(), (json!("42,50"), json!("42.50"), false));
        let stale = parse_write(r#"{"status":"stale"}"#).unwrap();
        assert!(outcome(&amount, &want, stale).unwrap_err().to_string().contains("look again"));
        let ro = parse_write(r#"{"status":"readonly"}"#).unwrap();
        assert!(outcome(&amount, &want, ro).unwrap_err().to_string().contains("read-only"));
        let dis = parse_write(r#"{"status":"disabled"}"#).unwrap();
        assert!(outcome(&amount, &want, dis).unwrap_err().to_string().contains("disabled"));

        let cur = f(3, "Currency", "ComboBox");
        let want = Desired::Text("eur".into());
        let picked = parse_write(r#"{"status":"ok","actual":"EUR","chosen":"EUR"}"#).unwrap();
        assert_eq!(outcome(&cur, &want, picked).unwrap(), (json!("EUR"), json!("EUR"), true));
        let none = parse_write(r#"{"status":"no_option","options":["USD","GBP"]}"#).unwrap();
        let e = outcome(&cur, &want, none).unwrap_err().to_string();
        assert!(e.contains("USD, GBP"), "{e}");

        let paid = f(4, "Paid", "CheckBox");
        let r = parse_write(r#"{"status":"ok","actual":"on"}"#).unwrap();
        assert_eq!(outcome(&paid, &Desired::On(true), r).unwrap(), (json!(true), json!(true), true));
        let r = parse_write(r#"{"status":"ok","actual":"1"}"#).unwrap();
        assert_eq!(outcome(&f(1, "Paid", "AXCheckBox"), &Desired::On(false), r).unwrap(), (json!(false), json!(true), false));
        assert!(parse_write("not json").is_err());
    }

    #[test]
    fn write_params_carry_the_snapshot() {
        let s = Snapshot::new(99, String::new(), form());
        let target = &s.fields[3];
        let w = FieldWrite::new(&s, target, &Desired::On(true));
        assert_eq!((w.window, w.index, w.count, w.op, w.on), (99, 4, 10, "toggle", true));
        assert_eq!((w.name.as_str(), w.control_type.as_str()), ("Paid", "CheckBox"));
        let v = serde_json::to_value(&w).unwrap();
        assert_eq!(v["type"], "CheckBox");
        assert_eq!(v["max"], READ_VALUE_CHARS);
    }
}
