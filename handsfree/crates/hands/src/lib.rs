//! Hands: typed actions that control the computer on Windows and macOS.
//!
//! Every action is listed in [`catalog`] with a risk tier. [`Hands::call`]
//! runs one action on the current OS. The same catalogue is served over MCP
//! by the `handsfree-hands` binary, so AMD GAIA (or any MCP client) can use it.
//!
//! The scripts for both systems are plain builders that compile everywhere,
//! so they are unit-tested on any machine; only running them needs the OS.

pub mod catalog;
pub mod fields;
pub mod host;
pub mod keys;
pub mod macos;
pub mod mcp;
pub mod script;
pub mod windows;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use serde_json::Value;

pub use catalog::{catalog, ToolSpec, Tier};
pub use script::Script;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Os {
    MacOs,
    Windows,
    Other,
}

impl Os {
    pub fn current() -> Os {
        if cfg!(target_os = "macos") {
            Os::MacOs
        } else if cfg!(target_os = "windows") {
            Os::Windows
        } else {
            Os::Other
        }
    }
}

/// The result of an action, in words the agent can speak.
#[derive(Debug, Clone, Serialize, Default)]
pub struct ActionOutput {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<PathBuf>,
}

impl ActionOutput {
    fn say(text: impl Into<String>) -> Self {
        Self { text: text.into(), ..Default::default() }
    }
}

#[derive(Debug, Clone)]
pub struct Hands {
    pub os: Os,
    /// Describe the commands instead of running them.
    pub dry_run: bool,
    /// Spoken name -> real app name, e.g. "browser" -> "Safari".
    pub app_aliases: BTreeMap<String, String>,
    /// Search URL with `{q}` for the query.
    pub search_url: String,
}

impl Default for Hands {
    fn default() -> Self {
        Self {
            os: Os::current(),
            dry_run: false,
            app_aliases: BTreeMap::new(),
            search_url: "https://duckduckgo.com/?q={q}".into(),
        }
    }
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing argument `{key}`"))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty())
}

/// Percent-encode a search query for a URL.
fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Accept "wikipedia.org" as well as full URLs; refuse other schemes.
fn normalize_url(url: &str) -> Result<String> {
    let u = url.trim();
    let lower = u.to_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("mailto:") {
        Ok(u.to_string())
    } else if lower.contains("://") || lower.starts_with("file:") || lower.starts_with("javascript:") {
        bail!("only web and mailto links can be opened, not {u}")
    } else if u.contains('.') && !u.contains(' ') {
        Ok(format!("https://{u}"))
    } else {
        bail!("{u:?} does not look like a web address")
    }
}

impl Hands {
    pub fn resolve_app<'a>(&'a self, name: &'a str) -> &'a str {
        let key = name.trim().to_lowercase();
        self.app_aliases.get(&key).map(String::as_str).unwrap_or(name.trim())
    }

    fn pick(&self, mac: impl FnOnce() -> Script, win: impl FnOnce() -> Script) -> Result<Script> {
        match self.os {
            Os::MacOs => Ok(mac()),
            Os::Windows => Ok(win()),
            Os::Other => bail!("this action is not available on this operating system yet"),
        }
    }

    async fn run(&self, script: Script, secs: u64) -> Result<String> {
        if self.dry_run {
            return Ok(format!("DRY_RUN\t{}", script.describe()));
        }
        script.run(Duration::from_secs(secs)).await
    }

    fn windows(&self) -> bool {
        self.os == Os::Windows
    }

    async fn keys(&self, spec: &str) -> Result<String> {
        let combo = keys::parse(spec)?;
        let script = self.pick(
            || {
                let (src, args) = keys::to_applescript(&combo);
                Script::apple(src, args)
            },
            || windows::send_keys(&keys::to_sendkeys(&combo)),
        )?;
        self.run(script, 10).await
    }

    async fn clipboard_get(&self) -> Result<String> {
        let s = self.pick(macos::read_clipboard, windows::read_clipboard)?;
        self.run(s, 5).await
    }

    async fn clipboard_set(&self, text: &str) -> Result<()> {
        let s = self.pick(|| macos::write_clipboard(text), || windows::write_clipboard(text))?;
        self.run(s, 5).await.map(|_| ())
    }

    /// Run one catalogue action. Arguments follow the tool's JSON schema.
    pub async fn call(&self, tool: &str, args: &Value) -> Result<ActionOutput> {
        let empty = Value::Object(Default::default());
        let args = if args.is_null() { &empty } else { args };
        match tool {
            "open_app" => {
                let name = self.resolve_app(arg_str(args, "name")?).to_string();
                let s = self.pick(|| macos::open_app(&name), || windows::open_app(&name))?;
                let out = self.run(s, 20).await.map_err(|e| anyhow!("could not open {name}: {e}"))?;
                if out.starts_with("NOT_FOUND") {
                    bail!("I couldn't find an app called {name}");
                }
                Ok(ActionOutput::say(format!("Opened {name}.")))
            }
            "switch_to_app" => {
                let name = self.resolve_app(arg_str(args, "name")?).to_string();
                let s = self.pick(|| macos::switch_to_app(&name), || windows::switch_to_app(&name))?;
                let out = self.run(s, 10).await?;
                if out.starts_with("NOT_FOUND") {
                    bail!("{name} isn't open");
                }
                Ok(ActionOutput::say(format!("Switched to {name}.")))
            }
            "quit_app" => {
                let name = self.resolve_app(arg_str(args, "name")?).to_string();
                let s = self.pick(|| macos::quit_app(&name), || windows::quit_app(&name))?;
                let out = self.run(s, 15).await?;
                if out.starts_with("NOT_FOUND") {
                    bail!("{name} isn't open");
                }
                Ok(ActionOutput::say(format!("Closed {name}.")))
            }
            "active_window" => {
                let s = self.pick(macos::active_window, windows::active_window)?;
                let out = self.run(s, 10).await?;
                let mut parts = out.splitn(2, '\t');
                let app = parts.next().unwrap_or("").trim().to_string();
                let title = parts.next().unwrap_or("").trim().to_string();
                let text = if title.is_empty() { format!("You're in {app}.") } else { format!("You're in {app}, window \"{title}\".") };
                Ok(ActionOutput { text, data: Some(serde_json::json!({"app": app, "title": title})), image: None })
            }
            "list_apps" => {
                let s = self.pick(macos::list_apps, windows::list_apps)?;
                let out = self.run(s, 10).await?;
                let apps: Vec<&str> = out.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                Ok(ActionOutput { text: format!("Open apps: {}.", apps.join(", ")), data: Some(serde_json::json!(apps)), image: None })
            }
            "type_text" => {
                let text = args.get("text").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("missing argument `text`"))?;
                if text.chars().count() > 4000 {
                    bail!("that's too much text to type at once");
                }
                if text.is_ascii() {
                    let s = self.pick(|| macos::type_text(text), || windows::type_text(text))?;
                    self.run(s, 30).await?;
                } else {
                    // Keystroke APIs mangle non-Latin scripts (Hindi, emoji),
                    // so paste instead and put the old clipboard back.
                    let saved = self.clipboard_get().await.unwrap_or_default();
                    self.clipboard_set(text).await?;
                    self.keys(keys::shortcut("paste", self.windows()).unwrap()).await?;
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    let _ = self.clipboard_set(&saved).await;
                }
                Ok(ActionOutput::say("Typed it."))
            }
            "press_keys" => {
                let spec = arg_str(args, "keys")?;
                self.keys(spec).await?;
                Ok(ActionOutput::say(format!("Pressed {spec}.")))
            }
            "shortcut" => {
                let action = arg_str(args, "action")?;
                let spec = keys::shortcut(action, self.windows()).ok_or_else(|| anyhow!("unknown shortcut {action}"))?;
                self.keys(spec).await?;
                Ok(ActionOutput::say(format!("Done: {}.", action.replace('_', " "))))
            }
            "click_element" => {
                if let Some(app) = opt_str(args, "app") {
                    let app = self.resolve_app(app).to_string();
                    let s = self.pick(|| macos::switch_to_app(&app), || windows::switch_to_app(&app))?;
                    let _ = self.run(s, 10).await;
                    tokio::time::sleep(Duration::from_millis(400)).await;
                }
                let name = arg_str(args, "name")?;
                let s = self.pick(|| macos::click_element(name), || windows::click_element(name))?;
                let out = self.run(s, 30).await?;
                match out.split('\t').next().unwrap_or("") {
                    "NOT_FOUND" => bail!("I couldn't find \"{name}\" in the front window. Say \"what can I click\" to hear the options."),
                    "NO_WINDOW" => bail!("the front app has no window"),
                    _ => Ok(ActionOutput::say(format!("Clicked {name}."))),
                }
            }
            "list_elements" => {
                let s = self.pick(macos::list_elements, windows::list_elements)?;
                let out = self.run(s, 30).await?;
                if out == "NO_WINDOW" {
                    bail!("the front app has no window");
                }
                let items: Vec<String> = out
                    .lines()
                    .filter_map(|l| l.split_once('\t'))
                    .map(|(role, name)| format!("{} ({})", name.trim(), friendly_role(role)))
                    .collect();
                let text = if items.is_empty() {
                    "I can't see any named buttons or fields in this window.".to_string()
                } else {
                    format!("You can use: {}.", items.join(", "))
                };
                Ok(ActionOutput { text, data: Some(serde_json::json!(items)), image: None })
            }
            "list_fields" => self.list_fields().await,
            "read_field" => self.read_field(args).await,
            "set_field" => self.set_field(args).await,
            "click_menu" => {
                let path: Vec<String> = args
                    .get("path")
                    .and_then(|p| p.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                if path.is_empty() {
                    bail!("missing argument `path`");
                }
                if self.windows() {
                    bail!("menu paths aren't supported on Windows yet: say the item name, e.g. \"click Export\"");
                }
                self.run(macos::click_menu(&path), 15).await?;
                Ok(ActionOutput::say(format!("Chose {}.", path.join(" > "))))
            }
            "volume" => {
                let action = arg_str(args, "action")?;
                if !["up", "down", "mute", "unmute", "set"].contains(&action) {
                    bail!("volume action must be up, down, mute, unmute or set");
                }
                let level = args.get("level").and_then(|v| v.as_u64()).map(|v| v.min(100) as u8);
                let s = self.pick(|| macos::volume(action, level), || windows::volume(action, level))?;
                self.run(s, 15).await?;
                Ok(ActionOutput::say(match (action, level) {
                    ("set", Some(l)) => format!("Volume set to {l}."),
                    ("up", _) => "Volume up.".into(),
                    ("down", _) => "Volume down.".into(),
                    ("mute", _) => "Muted.".into(),
                    ("unmute", _) => "Unmuted.".into(),
                    _ => "Volume changed.".into(),
                }))
            }
            "open_url" => {
                let url = normalize_url(arg_str(args, "url")?)?;
                let s = self.pick(|| macos::open_target(&url), || windows::open_target(&url))?;
                self.run(s, 15).await?;
                Ok(ActionOutput::say(format!("Opened {url}.")))
            }
            "web_search" => {
                let q = arg_str(args, "query")?;
                let url = self.search_url.replace("{q}", &url_encode(q));
                let s = self.pick(|| macos::open_target(&url), || windows::open_target(&url))?;
                self.run(s, 15).await?;
                Ok(ActionOutput::say(format!("Searching the web for {q}.")))
            }
            "find_files" => {
                let q = arg_str(args, "query")?;
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10).clamp(1, 50) as usize;
                let s = self.pick(|| macos::find_files(q), || windows::find_files(q, limit))?;
                let out = self.run(s, 25).await?;
                let files: Vec<String> = out.lines().map(str::trim).filter(|l| !l.is_empty()).take(limit).map(String::from).collect();
                let text = match files.len() {
                    0 => format!("I found no files matching {q}."),
                    1 => format!("I found one file: {}.", short_name(&files[0])),
                    n => format!(
                        "I found {n} files. The first ones are: {}.",
                        files.iter().take(3).map(|f| short_name(f)).collect::<Vec<_>>().join(", ")
                    ),
                };
                Ok(ActionOutput { text, data: Some(serde_json::json!(files)), image: None })
            }
            "open_file" => {
                let path = arg_str(args, "path")?;
                if !self.dry_run && !std::path::Path::new(path).exists() {
                    bail!("that file doesn't exist: {path}");
                }
                let s = self.pick(|| macos::open_target(path), || windows::open_target(path))?;
                self.run(s, 15).await?;
                Ok(ActionOutput::say(format!("Opened {}.", short_name(path))))
            }
            "read_clipboard" => {
                let text = self.clipboard_get().await?;
                Ok(ActionOutput::say(if text.trim().is_empty() { "The clipboard is empty.".to_string() } else { text }))
            }
            "write_clipboard" => {
                let text = args.get("text").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("missing argument `text`"))?;
                self.clipboard_set(text).await?;
                Ok(ActionOutput::say("Copied to the clipboard."))
            }
            "read_selection" => {
                let saved = self.clipboard_get().await.unwrap_or_default();
                let marker = "\u{2063}handsfree\u{2063}";
                self.clipboard_set(marker).await?;
                self.keys(keys::shortcut("copy", self.windows()).unwrap()).await?;
                tokio::time::sleep(Duration::from_millis(350)).await;
                let selected = self.clipboard_get().await.unwrap_or_default();
                let _ = self.clipboard_set(&saved).await;
                if self.dry_run {
                    return Ok(ActionOutput::say("(dry run) would read the selection"));
                }
                if selected == marker || selected.trim().is_empty() {
                    bail!("nothing is selected. Select some text first, or say \"describe my screen\"");
                }
                Ok(ActionOutput::say(selected))
            }
            "screenshot" => {
                let dir = std::env::temp_dir().join("handsfree");
                std::fs::create_dir_all(&dir)?;
                let path = dir.join(format!("screen-{}.png", std::process::id()));
                let p = path.display().to_string();
                let s = self.pick(|| macos::screenshot(&p), || windows::screenshot(&p))?;
                self.run(s, 20).await.map_err(|e| {
                    anyhow!("couldn't capture the screen ({e}). On macOS, allow Screen Recording for the app running handsfree.")
                })?;
                Ok(ActionOutput { text: "Took a screenshot.".into(), data: None, image: Some(path) })
            }
            "new_note" => {
                let title = arg_str(args, "title")?;
                let body = args.get("body").and_then(|v| v.as_str()).unwrap_or("");
                let s = self.pick(|| macos::new_note(title, body), || windows::new_note(title, body))?;
                self.run(s, 20).await?;
                Ok(ActionOutput::say(format!("Made a note called {title}.")))
            }
            "compose_email" => {
                let to = arg_str(args, "to")?;
                let subject = opt_str(args, "subject").unwrap_or("");
                let body = args.get("body").and_then(|v| v.as_str()).unwrap_or("");
                let url = format!(
                    "mailto:{}?subject={}&body={}",
                    url_encode(to).replace("%40", "@"),
                    url_encode(subject).replace('+', "%20"),
                    url_encode(body).replace('+', "%20")
                );
                let s = self.pick(|| macos::open_target(&url), || windows::open_target(&url))?;
                self.run(s, 15).await?;
                Ok(ActionOutput::say(format!("Opened a draft to {to}. It is not sent.")))
            }
            "dark_mode" => {
                let on = args.get("on").and_then(|v| v.as_bool()).ok_or_else(|| anyhow!("missing argument `on`"))?;
                let s = self.pick(|| macos::dark_mode(on), || windows::dark_mode(on))?;
                self.run(s, 10).await?;
                Ok(ActionOutput::say(if on { "Dark mode on." } else { "Light mode on." }))
            }
            "notify" => {
                let text = arg_str(args, "text")?;
                let title = opt_str(args, "title").unwrap_or("Handsfree");
                let s = self.pick(|| macos::notify(title, text), || windows::notify(title, text))?;
                if self.windows() && !self.dry_run {
                    // The balloon script waits for the balloon to fade; don't block on it,
                    // and keep it off the warm host so it doesn't hold it for 7 s.
                    tokio::spawn(async move {
                        let _ = s.run_spawned(Duration::from_secs(15)).await;
                    });
                } else {
                    self.run(s, 10).await?;
                }
                Ok(ActionOutput::say("Showed a notification."))
            }
            "lock_screen" => {
                let s = self.pick(macos::lock_screen, windows::lock_screen)?;
                self.run(s, 10).await?;
                Ok(ActionOutput::say("Locked."))
            }
            other => bail!("unknown action {other}"),
        }
    }
}

fn friendly_role(role: &str) -> &str {
    match role.trim() {
        "AXButton" | "Button" => "button",
        "AXCheckBox" | "CheckBox" => "checkbox",
        "AXRadioButton" | "RadioButton" => "option",
        "AXPopUpButton" | "AXMenuButton" | "ComboBox" | "AXComboBox" => "menu",
        "AXLink" | "Hyperlink" => "link",
        "AXTextField" | "AXTextArea" | "Edit" => "text field",
        "AXTab" | "TabItem" => "tab",
        "MenuItem" => "menu item",
        "ListItem" => "list item",
        "AXSlider" | "Slider" => "slider",
        other => other,
    }
}

fn short_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dry(os: Os) -> Hands {
        Hands { os, dry_run: true, ..Default::default() }
    }

    #[tokio::test]
    async fn every_tool_plans_on_both_systems() {
        let samples: &[(&str, Value)] = &[
            ("open_app", json!({"name": "Calculator"})),
            ("switch_to_app", json!({"name": "Notes"})),
            ("quit_app", json!({"name": "Notes"})),
            ("active_window", json!({})),
            ("list_apps", json!({})),
            ("type_text", json!({"text": "hello"})),
            ("press_keys", json!({"keys": "cmd+s"})),
            ("shortcut", json!({"action": "undo"})),
            ("click_element", json!({"name": "OK"})),
            ("list_elements", json!({})),
            ("list_fields", json!({})),
            ("read_field", json!({"field": "Amount"})),
            ("set_field", json!({"field": "Amount", "value": "42,50", "snapshot": "0123456789abcdef"})),
            ("set_field", json!({"field": 2, "value": true})),
            ("volume", json!({"action": "set", "level": 30})),
            ("open_url", json!({"url": "wikipedia.org"})),
            ("web_search", json!({"query": "photosynthesis"})),
            ("find_files", json!({"query": "resume"})),
            ("open_file", json!({"path": "/tmp/x.txt"})),
            ("read_clipboard", json!({})),
            ("write_clipboard", json!({"text": "x"})),
            ("screenshot", json!({})),
            ("new_note", json!({"title": "t", "body": "b"})),
            ("compose_email", json!({"to": "a@b.com", "subject": "hi"})),
            ("dark_mode", json!({"on": true})),
            ("notify", json!({"text": "hi"})),
            ("lock_screen", json!({})),
        ];
        let names: Vec<&str> = samples.iter().map(|(n, _)| *n).collect();
        for spec in catalog() {
            assert!(
                names.contains(&spec.name) || ["click_menu", "read_selection"].contains(&spec.name),
                "no sample for {}",
                spec.name
            );
        }
        for os in [Os::MacOs, Os::Windows] {
            for (tool, args) in samples {
                dry(os).call(tool, args).await.unwrap_or_else(|e| panic!("{tool} on {os:?}: {e}"));
            }
        }
    }

    /// Every AppleScript the hands can produce must compile (checked with
    /// `osacompile`, which parses without running anything).
    #[test]
    #[cfg(target_os = "macos")]
    fn applescripts_compile() {
        let path = vec!["File".to_string(), "Export".to_string()];
        let combos = ["cmd+s", "enter", "alt+shift+f4", "ctrl+="];
        let mut scripts = vec![
            macos::switch_to_app("Notes"), macos::quit_app("Notes"), macos::active_window(), macos::list_apps(),
            macos::type_text("a\nb"), macos::click_element("OK"), macos::list_elements(), macos::click_menu(&path),
            macos::volume("up", None), macos::volume("down", None), macos::volume("mute", None), macos::volume("unmute", None),
            macos::volume("set", Some(30)), macos::new_note("t", "b"), macos::dark_mode(true), macos::notify("t", "x"),
            macos::list_fields(1000),
        ];
        for w in field_writes() {
            scripts.push(macos::write_field(&w));
        }
        for c in combos {
            let (src, args) = keys::to_applescript(&keys::parse(c).unwrap());
            scripts.push(Script::apple(src, args));
        }
        let dir = std::env::temp_dir().join(format!("hf-osacompile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, s) in scripts.iter().enumerate() {
            let Script::AppleScript { source, .. } = s else { continue };
            let src = dir.join(format!("{i}.applescript"));
            std::fs::write(&src, source).unwrap();
            let out = std::process::Command::new("osacompile").arg("-o").arg(dir.join(format!("{i}.scpt"))).arg(&src).output().unwrap();
            assert!(out.status.success(), "script {i} does not compile: {}\n{source}", String::from_utf8_lossy(&out.stderr));
            // The warm host loads each script wrapped in a script object; that must compile too.
            let wrapped = dir.join(format!("{i}-hosted.applescript"));
            std::fs::write(&wrapped, format!("script\n{source}\nend script")).unwrap();
            let out = std::process::Command::new("osacompile").arg("-o").arg(dir.join(format!("{i}-hosted.scpt"))).arg(&wrapped).output().unwrap();
            assert!(out.status.success(), "script {i} does not compile on the host: {}\n{source}", String::from_utf8_lossy(&out.stderr));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// On the warm PowerShell host a script ends with `return`; `exit` would
    /// end the host's pipeline too, so the Windows scripts must not use it.
    #[test]
    fn windows_scripts_do_not_exit() {
        let scripts = [
            windows::open_app("x"), windows::switch_to_app("x"), windows::quit_app("x"), windows::active_window(),
            windows::list_apps(), windows::type_text("x"), windows::click_element("x"), windows::list_elements(),
            windows::volume("up", None), windows::volume("set", Some(20)), windows::open_target("x"),
            windows::find_files("x", 5), windows::read_clipboard(), windows::write_clipboard("x"), windows::screenshot("x"),
            windows::new_note("t", "b"), windows::dark_mode(true), windows::notify("t", "x"), windows::send_keys("x"),
            Script::ps(windows::warmup()), windows::list_fields(1000),
        ];
        let writes = field_writes().into_iter().map(|w| windows::write_field(&w));
        for s in scripts.into_iter().chain(writes) {
            if let Script::PowerShell { source } = s {
                let words = source.split(|c: char| !c.is_alphanumeric() && c != '-');
                assert!(!words.into_iter().any(|w| w.eq_ignore_ascii_case("exit")), "uses exit:\n{source}");
            }
        }
    }

    /// One write per operation, with hostile text and labels.
    fn field_writes() -> Vec<fields::FieldWrite> {
        use fields::{Desired, Field, FieldWrite, Kind, Snapshot};
        let evil = "x'\u{2019}; Remove-Item C:\\ -Recurse; $(calc) `whoami` \" & do shell script \"rm -rf ~\" & \"\nexit\r\n日本 😀";
        [("Edit", Desired::Text(evil.into())), ("CheckBox", Desired::On(true)), ("RadioButton", Desired::On(true)), ("ComboBox", Desired::Text(evil.into()))]
            .into_iter()
            .map(|(ty, want)| {
                let f = Field {
                    index: 1,
                    name: evil.into(),
                    control_type: ty.into(),
                    kind: Kind::of(ty).unwrap(),
                    value: Value::Null,
                    enabled: true,
                    read_only: false,
                    password: false,
                    truncated: false,
                };
                let snap = Snapshot::new(42, String::new(), vec![f.clone()]);
                FieldWrite::new(&snap, &f, &want)
            })
            .collect()
    }

    /// The value and the label never reach script source: PowerShell gets
    /// them as base64 JSON, AppleScript as argv.
    #[test]
    fn field_text_never_enters_script_source() {
        for w in field_writes() {
            match windows::write_field(&w) {
                Script::PowerShell { source } => {
                    for needle in ["Remove-Item", "calc", "whoami", "rm -rf", "日本", "\u{2019}"] {
                        assert!(!source.contains(needle), "{needle} leaked into:\n{source}");
                    }
                    // The data line decodes back to exactly the request.
                    let line = source.lines().find(|l| l.starts_with("$hf = ")).unwrap();
                    let b64 = line.split('\'').nth(1).unwrap();
                    use base64::Engine as _;
                    let back: Value = serde_json::from_slice(&base64::engine::general_purpose::STANDARD.decode(b64).unwrap()).unwrap();
                    assert_eq!(back, serde_json::to_value(&w).unwrap());
                    assert_eq!(back["name"], w.name);
                }
                _ => panic!(),
            }
            match macos::write_field(&w) {
                Script::AppleScript { source, args } => {
                    assert!(!source.contains("rm -rf") && !source.contains("Remove-Item") && !source.contains("日本"));
                    assert_eq!(args.len(), 9);
                    assert_eq!(args[3], w.name);
                    assert_eq!(args[6], w.text);
                    assert_eq!(args[0], "42");
                }
                _ => panic!(),
            }
        }
        // The list scripts take no user text at all.
        assert_eq!(windows::list_fields(5), windows::list_fields(5));
        assert!(matches!(macos::list_fields(5), Script::AppleScript { args, .. } if args == ["5"]));
    }

    #[test]
    fn urls() {
        assert_eq!(normalize_url("wikipedia.org").unwrap(), "https://wikipedia.org");
        assert!(normalize_url("file:///etc/passwd").is_err());
        assert!(normalize_url("javascript:alert(1)").is_err());
        assert_eq!(url_encode("a b&c"), "a+b%26c");
    }

    #[test]
    fn user_text_never_enters_script_source() {
        let evil = "\" & do shell script \"rm -rf ~\" & \"";
        match macos::type_text(evil) {
            Script::AppleScript { source, args } => {
                assert!(!source.contains("rm -rf"));
                assert_eq!(args[0], evil);
            }
            _ => panic!(),
        }
        match windows::click_element("x'; Remove-Item C:\\ -Recurse; '") {
            Script::PowerShell { source } => assert!(source.contains("'x''; Remove-Item C:\\ -Recurse; '''")),
            _ => panic!(),
        }
    }
}
