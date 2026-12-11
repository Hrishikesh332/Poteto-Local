//! Fast, structured browser control over the Chrome DevTools Protocol.
//!
//! Drives Microsoft Edge (preferred on Windows) or Google Chrome through a
//! single loopback websocket. Instead of screenshots and keystrokes, the agent
//! reads a compact list of interactive elements ([`Snapshot`]) and acts on them
//! by ref; every write is read back and reported as [`Verified`].
//!
//! ```no_run
//! # async fn demo() -> anyhow::Result<()> {
//! use browser::{Browser, LaunchOptions};
//! let b = Browser::launch_or_attach(LaunchOptions::default()).await?;
//! b.open("https://example.com").await?;
//! let snap = b.snapshot().await?;
//! println!("{}", snap.to_prompt());
//! if let Some(r) = snap.find("More information") {
//!     b.click(r).await?;
//! }
//! # Ok(()) }
//! ```

mod cdp;
mod launch;

use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub use launch::{
    browser_candidates, default_profile_dir, file_url, find_browser, LaunchOptions, BROWSER_ENV,
};

const AGENT_JS: &str = include_str!("agent.js");
const AGENT_KEY: &str = "__handsfree_v1";
/// Default cap on elements per snapshot (keeps the LLM prompt small).
pub const DEFAULT_SNAPSHOT_LIMIT: usize = 200;
/// Default cap on characters returned by [`Browser::read_text`].
pub const DEFAULT_TEXT_LIMIT: usize = 4000;

/// One interactive element on the page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Element {
    /// Stable handle for actions; stamped on the element as `data-hf-ref`.
    #[serde(rename = "ref")]
    pub r#ref: u32,
    /// ARIA role (explicit or implicit): `textbox`, `button`, `link`, `combobox`, ...
    pub role: String,
    /// Accessible name (aria-label(ledby), label, placeholder, text...), <= 80 chars.
    pub name: String,
    /// Current value (passwords are masked as `***`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Tag and type, e.g. `input:number`, `select`, `a`, `contenteditable`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
    /// First options of a `<select>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(default)]
    pub in_viewport: bool,
}

/// Interactive elements of the current page, viewport first.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub url: String,
    pub title: String,
    pub elements: Vec<Element>,
    /// Visible interactive elements before the cap was applied.
    #[serde(default)]
    pub total: usize,
    #[serde(default)]
    pub elapsed_ms: f64,
}

/// Result of a write that was read back from the page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verified<T = String> {
    pub expected: T,
    pub actual: T,
    pub ok: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickMethod {
    /// Trusted mouse press/release at the element centre (`Input.dispatchMouseEvent`).
    Mouse,
    /// `element.click()`: used when the element is covered or has no box.
    Js,
    /// Not clicked (missing or disabled).
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClickResult {
    pub found: bool,
    pub enabled: bool,
    pub clicked: bool,
    pub method: ClickMethod,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavResult {
    pub url: String,
    pub title: String,
    /// False if the load event did not arrive before the timeout.
    pub loaded: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageText {
    pub text: String,
    pub truncated: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyResult {
    pub key: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct PageSession {
    target_id: String,
    session_id: String,
}

/// A connection to an Edge/Chrome instance and one controlled tab.
pub struct Browser {
    cdp: cdp::Cdp,
    page: Mutex<PageSession>,
    child: Mutex<Option<std::process::Child>>,
    attached: bool,
    opts: LaunchOptions,
}

fn ms(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
}

impl Browser {
    /// Attach to the browser already running on `opts.profile_dir` (its
    /// `DevToolsActivePort` is live), or launch a new one on that profile.
    pub async fn launch_or_attach(opts: LaunchOptions) -> Result<Browser> {
        let (child, ws_url, attached) = match launch::try_existing(&opts.profile_dir).await {
            Some(url) => (None, url, true),
            None => {
                let (child, url) = launch::launch(&opts).await?;
                (Some(child), url, false)
            }
        };
        let cdp = match cdp::Cdp::connect(&ws_url).await {
            Ok(c) => c,
            Err(e) => {
                if let Some(mut c) = child {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                return Err(e);
            }
        };
        let page = attach_page(&cdp, opts.command_timeout).await?;
        tracing::debug!(
            attached,
            ws_url,
            target = page.target_id,
            "browser connected"
        );
        Ok(Browser {
            cdp,
            page: Mutex::new(page),
            child: Mutex::new(child),
            attached,
            opts,
        })
    }

    /// True if this connected to an already-running browser instead of launching.
    pub fn was_attached(&self) -> bool {
        self.attached
    }

    /// Options this browser was started with.
    pub fn options(&self) -> &LaunchOptions {
        &self.opts
    }

    /// Navigate the controlled tab and wait for the load event.
    pub async fn open(&self, url: &str) -> Result<NavResult> {
        let start = Instant::now();
        let mut events = self.cdp.subscribe();
        let res = self
            .page_call("Page.navigate", json!({ "url": url }))
            .await?;
        if let Some(err) = res.get("errorText").and_then(Value::as_str) {
            if !err.is_empty() {
                bail!("navigation to {url} failed: {err}");
            }
        }
        let session = self.session().session_id;
        let loader = res
            .get("loaderId")
            .and_then(Value::as_str)
            .map(str::to_string);
        let deadline = start + self.opts.nav_timeout;
        let mut loaded = loader.is_none(); // same-document navigation: nothing to wait for
        let mut next_poll = Instant::now() + Duration::from_millis(250);
        while !loaded && Instant::now() < deadline {
            let wait_until = next_poll.min(deadline);
            match tokio::time::timeout_at(wait_until.into(), events.recv()).await {
                Ok(Ok(ev)) => {
                    if ev.session_id.as_deref() != Some(session.as_str()) {
                        continue;
                    }
                    let is_load = match ev.method.as_str() {
                        "Page.lifecycleEvent" => {
                            ev.params.get("name").and_then(Value::as_str) == Some("load")
                                && ev.params.get("loaderId").and_then(Value::as_str)
                                    == loader.as_deref()
                        }
                        _ => false,
                    };
                    loaded = is_load;
                }
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => {}
                Ok(Err(_)) => bail!("DevTools connection closed during navigation"),
                Err(_) => {
                    // Backup path in case a lifecycle event was missed.
                    next_poll = Instant::now() + Duration::from_millis(250);
                    if let Ok(v) = self
                        .eval_value("[document.readyState, location.href]")
                        .await
                    {
                        let rs = v.get(0).and_then(Value::as_str);
                        let href = v.get(1).and_then(Value::as_str).unwrap_or("");
                        if rs == Some("complete") && href != "about:blank" {
                            loaded = true;
                        }
                    }
                }
            }
        }
        let info = self
            .eval_value("[location.href, document.title]")
            .await
            .unwrap_or(Value::Null);
        Ok(NavResult {
            url: info
                .get(0)
                .and_then(Value::as_str)
                .unwrap_or(url)
                .to_string(),
            title: info
                .get(1)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            loaded,
            elapsed_ms: ms(start),
        })
    }

    /// Poll until `document.readyState == "complete"` (e.g. after a click that
    /// navigates). Returns whether it completed before the timeout.
    pub async fn wait_for_load(&self, timeout: Duration) -> Result<bool> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(v) = self.eval_value("document.readyState").await {
                if v.as_str() == Some("complete") {
                    return Ok(true);
                }
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Interactive elements of the page (up to [`DEFAULT_SNAPSHOT_LIMIT`]).
    pub async fn snapshot(&self) -> Result<Snapshot> {
        self.snapshot_with_limit(DEFAULT_SNAPSHOT_LIMIT).await
    }

    pub async fn snapshot_with_limit(&self, limit: usize) -> Result<Snapshot> {
        let start = Instant::now();
        let v = self.agent("snapshot", json!([limit])).await?;
        let mut snap: Snapshot = serde_json::from_value(v).context("parsing snapshot")?;
        snap.elapsed_ms = ms(start);
        Ok(snap)
    }

    /// Take a fresh snapshot and return the ref best matching `name`
    /// (case-insensitive accessible-name match), for voice commands like
    /// "click Submit".
    pub async fn find(&self, name: &str) -> Result<Option<u32>> {
        Ok(self.snapshot().await?.find(name))
    }

    /// Click an element by ref: a real (trusted) mouse click at its centre, or
    /// `element.click()` if something covers it.
    pub async fn click(&self, r: u32) -> Result<ClickResult> {
        let start = Instant::now();
        let prep = self.agent("clickPrep", json!([r])).await?;
        let found = prep.get("found").and_then(Value::as_bool).unwrap_or(false);
        let enabled = prep
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !found || !enabled {
            return Ok(ClickResult {
                found,
                enabled,
                clicked: false,
                method: ClickMethod::None,
                elapsed_ms: ms(start),
            });
        }
        let hit = prep.get("hit").and_then(Value::as_bool).unwrap_or(false);
        let method = if hit {
            let x = prep.get("x").and_then(Value::as_f64).unwrap_or(0.0);
            let y = prep.get("y").and_then(Value::as_f64).unwrap_or(0.0);
            for kind in ["mousePressed", "mouseReleased"] {
                self.page_call(
                    "Input.dispatchMouseEvent",
                    json!({ "type": kind, "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1 }),
                )
                .await?;
            }
            ClickMethod::Mouse
        } else {
            let v = self.agent("jsClick", json!([r])).await?;
            if !v.get("found").and_then(Value::as_bool).unwrap_or(false) {
                return Ok(ClickResult {
                    found: false,
                    enabled,
                    clicked: false,
                    method: ClickMethod::None,
                    elapsed_ms: ms(start),
                });
            }
            ClickMethod::Js
        };
        Ok(ClickResult {
            found,
            enabled,
            clicked: true,
            method,
            elapsed_ms: ms(start),
        })
    }

    /// Set the value of an input/textarea/contenteditable the way frameworks
    /// notice (native setter + `input`/`change` events), then read it back.
    pub async fn fill(&self, r: u32, text: &str) -> Result<Verified> {
        let start = Instant::now();
        let v = self.agent("fill", json!([r, text])).await?;
        agent_error(&v, r)?;
        let actual = v
            .get("actual")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let expected = text.to_string();
        let ok = actual == expected || actual == expected.replace("\r\n", "\n");
        Ok(Verified {
            expected,
            actual,
            ok,
            elapsed_ms: ms(start),
        })
    }

    /// Choose a `<select>` option by visible text (exact, then value, prefix,
    /// substring; case-insensitive) and read back the selection.
    pub async fn select(&self, r: u32, option_text: &str) -> Result<Verified> {
        let start = Instant::now();
        let v = self.agent("select", json!([r, option_text])).await?;
        agent_error(&v, r)?;
        let expected = v
            .get("expected")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let actual = v
            .get("actual")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let ok = !expected.is_empty() && expected == actual;
        Ok(Verified {
            expected,
            actual,
            ok,
            elapsed_ms: ms(start),
        })
    }

    /// Set a checkbox/radio/`role=checkbox` to `checked` and read it back.
    pub async fn check(&self, r: u32, checked: bool) -> Result<Verified<bool>> {
        let start = Instant::now();
        let v = self.agent("check", json!([r, checked])).await?;
        agent_error(&v, r)?;
        let actual = v.get("actual").and_then(Value::as_bool).unwrap_or(!checked);
        Ok(Verified {
            expected: checked,
            actual,
            ok: actual == checked,
            elapsed_ms: ms(start),
        })
    }

    /// Press a key on the focused element: `Enter`, `Tab`, `Escape`,
    /// `Backspace`, arrows, `PageDown`, a single character, or a chord such
    /// as `Ctrl+A` / `Shift+Tab`.
    pub async fn press(&self, key: &str) -> Result<KeyResult> {
        let start = Instant::now();
        let k = parse_key(key)?;
        let down_type = if k.text.is_some() {
            "keyDown"
        } else {
            "rawKeyDown"
        };
        let mut down = json!({
            "type": down_type,
            "key": k.key,
            "code": k.code,
            "windowsVirtualKeyCode": k.vk,
            "nativeVirtualKeyCode": k.vk,
            "modifiers": k.modifiers,
        });
        if let Some(t) = &k.text {
            down["text"] = json!(t);
            down["unmodifiedText"] = json!(t);
        }
        self.page_call("Input.dispatchKeyEvent", down).await?;
        self.page_call(
            "Input.dispatchKeyEvent",
            json!({
                "type": "keyUp",
                "key": k.key,
                "code": k.code,
                "windowsVirtualKeyCode": k.vk,
                "nativeVirtualKeyCode": k.vk,
                "modifiers": k.modifiers,
            }),
        )
        .await?;
        Ok(KeyResult {
            key: key.to_string(),
            elapsed_ms: ms(start),
        })
    }

    /// Visible text of the page (`innerText`), up to [`DEFAULT_TEXT_LIMIT`] chars.
    pub async fn read_text(&self) -> Result<PageText> {
        self.read_text_with_limit(DEFAULT_TEXT_LIMIT).await
    }

    pub async fn read_text_with_limit(&self, max_chars: usize) -> Result<PageText> {
        let start = Instant::now();
        let v = self.agent("readText", json!([max_chars])).await?;
        Ok(PageText {
            text: v
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            truncated: v.get("truncated").and_then(Value::as_bool).unwrap_or(false),
            elapsed_ms: ms(start),
        })
    }

    /// Poll the page text until it contains `needle` (case-insensitive).
    pub async fn wait_for_text(&self, needle: &str, timeout: Duration) -> Result<bool> {
        let needle = needle.to_lowercase();
        let deadline = Instant::now() + timeout;
        loop {
            let t = self.read_text_with_limit(200_000).await?;
            if t.text.to_lowercase().contains(&needle) {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Close the browser (graceful `Browser.close`, then kill if it lingers).
    pub async fn close(self) -> Result<()> {
        let _ = self
            .cdp
            .call("Browser.close", json!({}), None, Duration::from_secs(3))
            .await;
        let child = self.child.lock().unwrap().take();
        if let Some(mut c) = child {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(Some(_)) = c.try_wait() {
                    break;
                }
                if Instant::now() >= deadline {
                    let _ = c.kill();
                    let _ = c.wait();
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        Ok(())
    }

    /// Drop the DevTools connection but leave the browser running.
    pub fn disconnect(self) {
        // A launched child keeps running; it is not killed on drop.
        drop(self);
    }

    // ---- internals -------------------------------------------------------

    fn session(&self) -> PageSession {
        self.page.lock().unwrap().clone()
    }

    /// Page-level command; re-attaches once if the tab went away.
    async fn page_call(&self, method: &str, params: Value) -> Result<Value> {
        let s = self.session();
        match self
            .cdp
            .call(
                method,
                params.clone(),
                Some(&s.session_id),
                self.opts.command_timeout,
            )
            .await
        {
            Ok(v) => Ok(v),
            Err(e) if is_session_gone(&e) => {
                tracing::debug!("page session gone ({e:#}); re-attaching");
                let fresh = attach_page(&self.cdp, self.opts.command_timeout).await?;
                *self.page.lock().unwrap() = fresh.clone();
                self.cdp
                    .call(
                        method,
                        params,
                        Some(&fresh.session_id),
                        self.opts.command_timeout,
                    )
                    .await
            }
            Err(e) => Err(e),
        }
    }

    /// `Runtime.evaluate` returning a JSON value.
    async fn eval_value(&self, expression: &str) -> Result<Value> {
        let res = self
            .page_call(
                "Runtime.evaluate",
                json!({ "expression": expression, "returnByValue": true, "awaitPromise": false }),
            )
            .await?;
        if let Some(ex) = res.get("exceptionDetails") {
            let msg = ex
                .pointer("/exception/description")
                .and_then(Value::as_str)
                .or_else(|| ex.get("text").and_then(Value::as_str))
                .unwrap_or("exception");
            bail!("page script error: {msg}");
        }
        Ok(res.pointer("/result/value").cloned().unwrap_or(Value::Null))
    }

    /// Call `op` on the injected page agent with JSON-encoded arguments,
    /// installing the agent first if this document does not have it yet.
    async fn agent(&self, op: &'static str, args: Value) -> Result<Value> {
        let expr = agent_call_expr(op, &args);
        let v = self.eval_value(&expr).await?;
        if v.get("__hfMissing").is_none() {
            return Ok(v);
        }
        self.eval_value(AGENT_JS)
            .await
            .context("installing page agent")?;
        let v = self.eval_value(&expr).await?;
        if v.get("__hfMissing").is_some() {
            bail!("page agent could not be installed");
        }
        Ok(v)
    }
}

/// `op` is a fixed identifier from this crate; `args` is a JSON array that
/// serde_json renders as a valid JS literal, so user text is data, never code.
fn agent_call_expr(op: &'static str, args: &Value) -> String {
    debug_assert!(op.chars().all(|c| c.is_ascii_alphanumeric()));
    debug_assert!(args.is_array());
    format!(
        "(globalThis.{AGENT_KEY} ? globalThis.{AGENT_KEY}.{op}(...{args}) : {{ \"__hfMissing\": true }})"
    )
}

fn agent_error(v: &Value, r: u32) -> Result<()> {
    let Some(code) = v.get("error").and_then(Value::as_str) else {
        return Ok(());
    };
    match code {
        "not_found" => bail!("no element with ref {r} (page changed?); take a new snapshot"),
        "no_option" => {
            let opts: Vec<&str> = v
                .get("options")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            bail!(
                "ref {r}: no matching option; options are: {}",
                opts.join(" | ")
            )
        }
        other => {
            let kind = v.get("kind").and_then(Value::as_str).unwrap_or("");
            bail!(
                "ref {r}: {other}{}{kind}",
                if kind.is_empty() { "" } else { " " }
            )
        }
    }
}

fn is_session_gone(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}");
    s.contains("No session with given id")
        || s.contains("Session with given id not found")
        || s.contains("No target with given id")
}

/// Pick the most recent page tab (or open one) and attach a flattened session.
async fn attach_page(cdp: &cdp::Cdp, timeout: Duration) -> Result<PageSession> {
    let targets = cdp
        .call("Target.getTargets", json!({}), None, timeout)
        .await?;
    let pages: Vec<&Value> = targets
        .get("targetInfos")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|t| t.get("type").and_then(Value::as_str) == Some("page"))
                .filter(|t| {
                    let url = t.get("url").and_then(Value::as_str).unwrap_or("");
                    !url.starts_with("devtools://") && !url.starts_with("chrome-extension://")
                })
                .collect()
        })
        .unwrap_or_default();
    // Chrome lists the most recently created/activated target first.
    let target_id = match pages
        .first()
        .and_then(|t| t.get("targetId"))
        .and_then(Value::as_str)
    {
        Some(id) => id.to_string(),
        None => cdp
            .call(
                "Target.createTarget",
                json!({ "url": "about:blank" }),
                None,
                timeout,
            )
            .await?
            .get("targetId")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Target.createTarget returned no targetId"))?
            .to_string(),
    };
    let session_id = cdp
        .call(
            "Target.attachToTarget",
            json!({ "targetId": target_id, "flatten": true }),
            None,
            timeout,
        )
        .await?
        .get("sessionId")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Target.attachToTarget returned no sessionId"))?
        .to_string();
    let s = Some(session_id.as_str());
    cdp.call("Page.enable", json!({}), s, timeout).await?;
    cdp.call(
        "Page.setLifecycleEventsEnabled",
        json!({ "enabled": true }),
        s,
        timeout,
    )
    .await?;
    let _ = cdp.call("Page.bringToFront", json!({}), s, timeout).await;
    Ok(PageSession {
        target_id,
        session_id,
    })
}

// ---- snapshot helpers ------------------------------------------------------

fn norm_words(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// How well an accessible name matches a spoken query (0 = no match).
fn match_score(name: &str, query: &str) -> u32 {
    let n = norm_words(name);
    let q = norm_words(query);
    if n.is_empty() || q.is_empty() {
        return 0;
    }
    if n == q {
        return 100;
    }
    let padded = format!(" {n} ");
    if n.starts_with(&format!("{q} ")) {
        return 85;
    }
    if padded.contains(&format!(" {q} ")) {
        return 75;
    }
    if n.starts_with(&q) {
        return 65;
    }
    if n.contains(&q) {
        return 55;
    }
    let qw: Vec<&str> = q.split(' ').collect();
    if qw.len() > 1 && qw.iter().all(|w| padded.contains(&format!(" {w} "))) {
        return 50;
    }
    if n.len() >= 3 && format!(" {q} ").contains(&padded) {
        return 40;
    }
    0
}

impl Snapshot {
    /// Best element for a spoken name; ties prefer enabled, in-viewport,
    /// earlier elements.
    pub fn find(&self, name: &str) -> Option<u32> {
        self.find_element(name).map(|e| e.r#ref)
    }

    pub fn find_element(&self, name: &str) -> Option<&Element> {
        self.elements
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let s = match_score(&e.name, name);
                (s > 0).then_some(((s, !e.disabled, e.in_viewport, std::cmp::Reverse(i)), e))
            })
            .max_by_key(|(k, _)| *k)
            .map(|(_, e)| e)
    }

    pub fn get(&self, r: u32) -> Option<&Element> {
        self.elements.iter().find(|e| e.r#ref == r)
    }

    /// Compact text for an LLM prompt, one element per line:
    /// `[3] textbox "Amount" = "12.50" (number)`.
    pub fn to_prompt(&self) -> String {
        let mut out = format!("Page: {} <{}>\n", self.title, clip(&self.url, 120));
        for e in &self.elements {
            out.push_str(&format!("[{}] {} \"{}\"", e.r#ref, e.role, e.name));
            if let Some(v) = &e.value {
                out.push_str(&format!(" = \"{v}\""));
            }
            if let Some(c) = e.checked {
                out.push_str(if c { " [x]" } else { " [ ]" });
            }
            if let Some(t) = e.kind.strip_prefix("input:") {
                if !matches!(
                    t,
                    "text" | "checkbox" | "radio" | "submit" | "button" | "search"
                ) {
                    out.push_str(&format!(" ({t})"));
                }
            }
            if !e.options.is_empty() {
                out.push_str(&format!(" options: {}", e.options.join(" | ")));
            }
            if e.disabled {
                out.push_str(" (disabled)");
            }
            out.push('\n');
        }
        if self.total > self.elements.len() {
            out.push_str(&format!(
                "... {} more not shown\n",
                self.total - self.elements.len()
            ));
        }
        out
    }
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(n.saturating_sub(1)).collect();
        t.push('\u{2026}');
        t
    }
}

// ---- keys --------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct KeySpec {
    key: String,
    code: String,
    vk: u32,
    text: Option<String>,
    modifiers: u32,
}

fn parse_key(spec: &str) -> Result<KeySpec> {
    let parts: Vec<&str> = spec.split('+').map(str::trim).collect();
    let (mods, last) = match parts.split_last() {
        Some((last, mods)) if !last.is_empty() => (mods, *last),
        _ if spec.trim() == "+" => (&[][..], "+"),
        _ => bail!("empty key"),
    };
    let mut modifiers = 0;
    for m in mods {
        modifiers |= match m.to_ascii_lowercase().as_str() {
            "alt" | "option" => 1,
            "ctrl" | "control" => 2,
            "meta" | "cmd" | "command" | "win" => 4,
            "shift" => 8,
            other => bail!("unknown modifier {other:?} in {spec:?}"),
        };
    }
    let named: Option<(&str, &str, u32, Option<&str>)> = match last.to_ascii_lowercase().as_str() {
        "enter" | "return" => Some(("Enter", "Enter", 13, Some("\r"))),
        "tab" => Some(("Tab", "Tab", 9, None)),
        "escape" | "esc" => Some(("Escape", "Escape", 27, None)),
        "backspace" => Some(("Backspace", "Backspace", 8, None)),
        "delete" | "del" => Some(("Delete", "Delete", 46, None)),
        "space" => Some((" ", "Space", 32, Some(" "))),
        "arrowup" | "up" => Some(("ArrowUp", "ArrowUp", 38, None)),
        "arrowdown" | "down" => Some(("ArrowDown", "ArrowDown", 40, None)),
        "arrowleft" | "left" => Some(("ArrowLeft", "ArrowLeft", 37, None)),
        "arrowright" | "right" => Some(("ArrowRight", "ArrowRight", 39, None)),
        "home" => Some(("Home", "Home", 36, None)),
        "end" => Some(("End", "End", 35, None)),
        "pageup" => Some(("PageUp", "PageUp", 33, None)),
        "pagedown" => Some(("PageDown", "PageDown", 34, None)),
        _ => None,
    };
    // Ctrl/Alt/Meta chords must not insert text.
    let text_allowed = modifiers & 0b111 == 0;
    if let Some((key, code, vk, text)) = named {
        return Ok(KeySpec {
            key: key.into(),
            code: code.into(),
            vk,
            text: text.filter(|_| text_allowed).map(str::to_string),
            modifiers,
        });
    }
    let mut chars = last.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        bail!("unknown key {last:?}");
    };
    let shifted = modifiers & 8 != 0;
    let ch = if shifted { c.to_ascii_uppercase() } else { c };
    let (code, vk) = if c.is_ascii_alphabetic() {
        (
            format!("Key{}", c.to_ascii_uppercase()),
            c.to_ascii_uppercase() as u32,
        )
    } else if c.is_ascii_digit() {
        (format!("Digit{c}"), c as u32)
    } else {
        (String::new(), 0)
    };
    Ok(KeySpec {
        key: ch.to_string(),
        code,
        vk,
        text: text_allowed.then(|| ch.to_string()),
        modifiers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn el(r: u32, role: &str, name: &str) -> Element {
        Element {
            r#ref: r,
            role: role.into(),
            name: name.into(),
            value: None,
            kind: "button".into(),
            checked: None,
            disabled: false,
            options: vec![],
            in_viewport: true,
        }
    }

    fn snap(elements: Vec<Element>) -> Snapshot {
        Snapshot {
            url: "about:blank".into(),
            title: "t".into(),
            total: elements.len(),
            elements,
            elapsed_ms: 0.0,
        }
    }

    #[test]
    fn find_prefers_exact_then_prefix() {
        let s = snap(vec![
            el(1, "button", "Submit feedback"),
            el(2, "button", "Submit"),
            el(3, "textbox", "Amount (USD)"),
            el(4, "link", "Resubmit"),
        ]);
        assert_eq!(s.find("submit"), Some(2));
        assert_eq!(s.find("SUBMIT."), Some(2));
        assert_eq!(s.find("amount"), Some(3));
        assert_eq!(s.find("submit feedback"), Some(1));
        assert_eq!(s.find("click the submit button please"), Some(2));
        assert_eq!(s.find("nothing like it"), None);
        assert_eq!(s.find(""), None);
    }

    #[test]
    fn find_prefers_enabled_and_visible() {
        let mut a = el(1, "button", "Save");
        a.disabled = true;
        let mut b = el(2, "button", "Save");
        b.in_viewport = false;
        let c = el(3, "button", "Save");
        assert_eq!(snap(vec![a.clone(), b.clone(), c]).find("save"), Some(3));
        assert_eq!(snap(vec![a, b]).find("save"), Some(2));
    }

    #[test]
    fn prompt_is_compact() {
        let mut amount = el(1, "spinbutton", "Amount");
        amount.kind = "input:number".into();
        amount.value = Some("12.5".into());
        let mut cat = el(2, "combobox", "Category");
        cat.kind = "select".into();
        cat.options = vec!["Meals".into(), "Travel".into()];
        let mut cb = el(3, "checkbox", "Billable");
        cb.kind = "input:checkbox".into();
        cb.checked = Some(true);
        let p = snap(vec![amount, cat, cb]).to_prompt();
        assert!(
            p.contains("[1] spinbutton \"Amount\" = \"12.5\" (number)"),
            "{p}"
        );
        assert!(
            p.contains("[2] combobox \"Category\" options: Meals | Travel"),
            "{p}"
        );
        assert!(p.contains("[3] checkbox \"Billable\" [x]\n"), "{p}");
    }

    #[test]
    fn snapshot_json_roundtrip() {
        let v = json!({"url":"u","title":"t","total":1,"elements":[
            {"ref":7,"role":"textbox","name":"Desc","kind":"input:text","in_viewport":true}
        ]});
        let s: Snapshot = serde_json::from_value(v).unwrap();
        assert_eq!(s.elements[0].r#ref, 7);
        let out = serde_json::to_value(&s.elements[0]).unwrap();
        assert_eq!(out["ref"], 7);
        assert!(out.get("value").is_none() && out.get("disabled").is_none());
    }

    #[test]
    fn agent_args_are_json_not_code() {
        let hostile = "\"); alert(1); (\"`${x}`</script>\u{2028}";
        let expr = agent_call_expr("fill", &json!([3, hostile]));
        // The user text appears only inside a JSON string literal.
        let encoded = serde_json::to_string(hostile).unwrap();
        assert!(expr.contains(&encoded));
        assert!(
            expr.starts_with("(globalThis.__handsfree_v1 ? globalThis.__handsfree_v1.fill(...[3,")
        );
    }

    #[test]
    fn keys() {
        let k = parse_key("Enter").unwrap();
        assert_eq!(
            (k.key.as_str(), k.vk, k.text.as_deref()),
            ("Enter", 13, Some("\r"))
        );
        let k = parse_key("ctrl+a").unwrap();
        assert_eq!(
            (k.key.as_str(), k.code.as_str(), k.modifiers, k.text),
            ("a", "KeyA", 2, None)
        );
        let k = parse_key("Shift+Tab").unwrap();
        assert_eq!((k.key.as_str(), k.modifiers), ("Tab", 8));
        let k = parse_key("Shift+b").unwrap();
        assert_eq!(k.text.as_deref(), Some("B"));
        assert_eq!(parse_key("+").unwrap().key, "+");
        assert!(parse_key("Hyper+x").is_err());
        assert!(parse_key("NotAKey").is_err());
    }
}
