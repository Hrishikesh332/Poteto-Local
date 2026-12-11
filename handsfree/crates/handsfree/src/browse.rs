//! The agent's browser lane: one Edge/Chrome session over CDP.
//!
//! Every look at the page is a snapshot with an id (a hash of the URL and the
//! elements' refs, roles and names; values are left out, so typing into a
//! field does not change it). Actions name a field by its number or label,
//! resolve it against the current snapshot into a [`kernel::Target`], and the
//! kernel refuses targets from an older snapshot. Writes are read back.

use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use browser::{Browser, LaunchOptions, Snapshot};
use kernel::Target;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;

pub struct Browse {
    opts: LaunchOptions,
    session: Mutex<Option<Browser>>,
    last: std::sync::Mutex<Option<(String, Snapshot)>>,
}

/// What a write did, for the transcript.
pub struct Written {
    pub text: String,
    pub verified: Option<bool>,
}

pub fn snapshot_id(s: &Snapshot) -> String {
    let mut h = Sha256::new();
    h.update(s.url.as_bytes());
    for e in &s.elements {
        h.update(format!("\n{}|{}|{}|{}", e.r#ref, e.role, e.name, e.kind).as_bytes());
    }
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

impl Browse {
    pub fn new(headless: bool) -> Self {
        let opts = LaunchOptions { headless, ..LaunchOptions::default() };
        Self { opts, session: Mutex::new(None), last: std::sync::Mutex::new(None) }
    }

    async fn browser(&self) -> Result<tokio::sync::MutexGuard<'_, Option<Browser>>> {
        let mut g = self.session.lock().await;
        if g.is_none() {
            let b = Browser::launch_or_attach(self.opts.clone())
                .await
                .map_err(|e| anyhow!("couldn't start the browser (Edge or Chrome): {e:#}"))?;
            *g = Some(b);
        }
        Ok(g)
    }

    /// Is a browser session open?
    pub async fn active(&self) -> bool {
        self.session.lock().await.is_some()
    }

    pub fn current(&self) -> Option<(String, Snapshot)> {
        self.last.lock().unwrap().clone()
    }

    /// The page probably changed (navigation, click, key): look again first.
    pub fn invalidate(&self) {
        self.last.lock().unwrap().take();
    }

    pub async fn open(&self, url: &str) -> Result<String> {
        let url = url.trim();
        let url = if url.contains("://") || url.starts_with("about:") { url.to_string() } else { format!("https://{url}") };
        let g = self.browser().await?;
        let b = g.as_ref().expect("launched");
        let nav = b.open(&url).await?;
        self.invalidate();
        Ok(format!("Opened {}.", if nav.title.is_empty() { nav.url } else { nav.title }))
    }

    /// Take a fresh snapshot. Returns (snapshot id, prompt text).
    pub async fn look(&self) -> Result<(String, String)> {
        let g = self.browser().await?;
        let b = g.as_ref().expect("launched");
        let s = b.snapshot().await?;
        let id = snapshot_id(&s);
        let text = s.to_prompt();
        *self.last.lock().unwrap() = Some((id.clone(), s));
        Ok((id, text))
    }

    /// Resolve a field (its number, or its label) in the current snapshot.
    pub fn resolve(&self, field: &Value) -> Result<Target> {
        let last = self.last.lock().unwrap();
        let (id, snap) = last.as_ref().ok_or_else(|| anyhow!("look at the page first"))?;
        let el = match field {
            Value::Number(n) => n.as_u64().and_then(|r| snap.get(r as u32)),
            Value::String(s) => {
                let t = s.trim().trim_start_matches('[').trim_end_matches(']');
                match t.parse::<u32>() {
                    Ok(r) => snap.get(r),
                    Err(_) => snap.find_element(t),
                }
            }
            _ => None,
        }
        .ok_or_else(|| anyhow!("there's no field or button \"{}\" on this page", field.as_str().map(str::to_string).unwrap_or(field.to_string())))?;
        Ok(Target { snapshot: id.clone(), elem: el.r#ref.to_string(), role: el.role.clone(), label: el.name.clone() })
    }

    fn elem(t: &Target) -> Result<u32> {
        t.elem.parse().map_err(|_| anyhow!("bad element ref {}", t.elem))
    }

    pub async fn fill(&self, t: &Target, text: &str) -> Result<Written> {
        let g = self.browser().await?;
        let v = g.as_ref().expect("launched").fill(Self::elem(t)?, text).await?;
        Ok(Written {
            text: if v.ok { format!("Typed {} into {}.", v.actual, t.label) } else { format!("Typed into {}, but it now shows \"{}\".", t.label, v.actual) },
            verified: Some(v.ok),
        })
    }

    pub async fn select(&self, t: &Target, option: &str) -> Result<Written> {
        let g = self.browser().await?;
        let v = g.as_ref().expect("launched").select(Self::elem(t)?, option).await?;
        Ok(Written { text: format!("Chose {} for {}.", v.actual, t.label), verified: Some(v.ok) })
    }

    pub async fn check(&self, t: &Target, on: bool) -> Result<Written> {
        let g = self.browser().await?;
        let v = g.as_ref().expect("launched").check(Self::elem(t)?, on).await?;
        Ok(Written { text: format!("{} {}.", if v.actual { "Ticked" } else { "Unticked" }, t.label), verified: Some(v.ok) })
    }

    pub async fn click(&self, t: &Target) -> Result<Written> {
        let g = self.browser().await?;
        let b = g.as_ref().expect("launched");
        let r = b.click(Self::elem(t)?).await?;
        self.invalidate();
        if !r.found {
            bail!("\"{}\" is no longer on the page", t.label);
        }
        if !r.enabled {
            bail!("\"{}\" is greyed out", t.label);
        }
        // Give the page a moment to react, then report any status line.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let status = b.read_text_with_limit(2000).await.ok().and_then(|p| status_line(&p.text));
        Ok(Written {
            text: match status {
                Some(s) => format!("Clicked {}. The page says: {s}", t.label),
                None => format!("Clicked {}.", t.label),
            },
            verified: Some(r.clicked),
        })
    }

    pub async fn press(&self, key: &str) -> Result<String> {
        let g = self.browser().await?;
        let r = g.as_ref().expect("launched").press(key).await?;
        self.invalidate();
        Ok(format!("Pressed {}.", r.key))
    }

    pub async fn read(&self) -> Result<String> {
        let g = self.browser().await?;
        let p = g.as_ref().expect("launched").read_text().await?;
        Ok(if p.truncated { format!("{}…", p.text) } else { p.text })
    }

    /// Close the browser if we launched it.
    pub async fn close(&self) {
        if let Some(b) = self.session.lock().await.take() {
            if b.was_attached() {
                b.disconnect();
            } else {
                let _ = b.close().await;
            }
        }
        self.invalidate();
    }
}

/// A line that looks like the page's response to an action.
fn status_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|l| {
            let l = l.to_lowercase();
            ["saved", "submitted", "thank", "error", "required", "success", "gespeichert", "fehler"].iter().any(|w| l.contains(w))
        })
        .map(|l| l.chars().take(200).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser::Element;

    fn el(r: u32, role: &str, name: &str) -> Element {
        Element {
            r#ref: r,
            role: role.into(),
            name: name.into(),
            value: None,
            kind: "input:text".into(),
            checked: None,
            disabled: false,
            options: vec![],
            in_viewport: true,
        }
    }

    fn snap(names: &[(&str, &str)]) -> Snapshot {
        Snapshot {
            url: "file:///x/expense.html".into(),
            title: "Expense".into(),
            elements: names.iter().enumerate().map(|(i, (r, n))| el(i as u32 + 1, r, n)).collect(),
            total: names.len(),
            elapsed_ms: 0.0,
        }
    }

    #[test]
    fn snapshot_ids_ignore_values_but_not_structure() {
        let a = snap(&[("spinbutton", "Amount (EUR)"), ("button", "Save expense")]);
        let mut b = a.clone();
        b.elements[0].value = Some("42.50".into());
        assert_eq!(snapshot_id(&a), snapshot_id(&b), "typing doesn't make the page stale");
        let c = snap(&[("spinbutton", "Amount (EUR)"), ("button", "Pay now")]);
        assert_ne!(snapshot_id(&a), snapshot_id(&c));
    }

    #[test]
    fn resolves_by_number_or_label() {
        let b = Browse::new(true);
        let s = snap(&[("spinbutton", "Amount (EUR)"), ("textbox", "Merchant"), ("button", "Save expense")]);
        let id = snapshot_id(&s);
        *b.last.lock().unwrap() = Some((id.clone(), s));
        let t = b.resolve(&serde_json::json!("merchant")).unwrap();
        assert_eq!((t.elem.as_str(), t.label.as_str(), t.snapshot.as_str()), ("2", "Merchant", id.as_str()));
        assert_eq!(b.resolve(&serde_json::json!(3)).unwrap().label, "Save expense");
        assert_eq!(b.resolve(&serde_json::json!("[1]")).unwrap().label, "Amount (EUR)");
        assert!(b.resolve(&serde_json::json!("Pay")).is_err());
        b.invalidate();
        assert!(b.resolve(&serde_json::json!(1)).is_err(), "no snapshot, no target");
    }

    #[test]
    fn finds_status_lines() {
        assert_eq!(status_line("New expense\nExpense saved: 42.50 EUR.").as_deref(), Some("Expense saved: 42.50 EUR."));
        assert_eq!(status_line("New expense\nAmount"), None);
    }
}
