//! The agent's side of the control kernel: stamps events with the time,
//! feeds them through [`kernel::step`], and appends every step to this
//! session's transcript file (`<data dir>/transcripts/<start time>.jsonl`).
//!
//! Every action the agent wants to run goes through [`Gate::feed`] with an
//! [`kernel::Event::Propose`]; it runs only when the kernel answers with an
//! [`kernel::Effect::Execute`].

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use kernel::transcript::Recorder;
use kernel::{Effect, Event, Rules, Stamped};

pub struct Gate {
    inner: Mutex<Inner>,
}

struct Inner {
    rec: Recorder,
    file: Option<File>,
    path: Option<PathBuf>,
}

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub fn transcripts_dir() -> PathBuf {
    crate::config::data_dir().join("transcripts")
}

/// The newest transcript file, if any.
pub fn latest_transcript() -> Option<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(transcripts_dir())
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    files.sort();
    files.pop()
}

impl Gate {
    /// A gate that records to a new file in `dir` (or only in memory when
    /// `dir` is `None`, e.g. in tests and dry runs).
    pub fn new(rules: Rules, dir: Option<&Path>) -> Self {
        let rec = Recorder::new(rules);
        let (file, path) = match dir.and_then(|d| Self::open(d, &rec).ok()) {
            Some((f, p)) => (Some(f), Some(p)),
            None => (None, None),
        };
        Self { inner: Mutex::new(Inner { rec, file, path }) }
    }

    fn open(dir: &Path, rec: &Recorder) -> Result<(File, PathBuf)> {
        std::fs::create_dir_all(dir)?;
        let name = chrono::Local::now().format("%Y%m%d-%H%M%S%.3f").to_string();
        let path = dir.join(format!("{name}.jsonl"));
        let mut f = File::create(&path)?;
        writeln!(f, "{}", serde_json::to_string(&rec.header())?)?;
        f.flush()?;
        Ok((f, path))
    }

    pub fn path(&self) -> Option<PathBuf> {
        self.inner.lock().unwrap().path.clone()
    }

    /// Run one event through the kernel, record it, and return the effects.
    pub fn feed(&self, event: Event) -> Vec<Effect> {
        let mut g = self.inner.lock().unwrap();
        let fx = g.rec.feed(Stamped { at_ms: now_ms(), event });
        if let Some(line) = g.rec.last_line() {
            if let Some(f) = g.file.as_mut() {
                // The transcript must not silently stop: a write failure is
                // logged loudly, and the in-memory record continues.
                if let Err(e) = writeln!(f, "{line}").and_then(|_| f.flush()) {
                    tracing::error!("transcript write failed: {e}");
                }
            }
        }
        fx
    }

    pub fn in_task(&self) -> bool {
        self.inner.lock().unwrap().rec.state.task.is_some()
    }

    /// Hash of the newest transcript entry (the chain's head).
    pub fn head(&self) -> Option<String> {
        self.inner.lock().unwrap().rec.entries.last().map(|e| e.hash.clone())
    }
}

pub fn to_kernel_tier(t: hands::Tier) -> kernel::Tier {
    match t {
        hands::Tier::T0 => kernel::Tier::T0,
        hands::Tier::T1 => kernel::Tier::T1,
        hands::Tier::T2 => kernel::Tier::T2,
        hands::Tier::T3 => kernel::Tier::T3,
    }
}

/// What the user asked of auto mode, from their words (English or German).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoAsk {
    ForTask,
    ForMinutes(u64),
    Off,
}

/// Auto mode requests, by exact phrase only (never the model): "auto mode",
/// "auto mode for this task", "auto mode for 10 minutes", "auto mode off",
/// and the German forms. Anything else is not an auto mode request.
pub fn parse_auto(text: &str) -> Option<AutoAsk> {
    let t = norm(text);
    let rest = ["auto mode", "auto modus", "automodus"].iter().find_map(|p| t.strip_prefix(p))?.trim();
    match rest {
        "" | "on" | "an" | "ein" | "for this task" | "für diese aufgabe" | "fur diese aufgabe" => return Some(AutoAsk::ForTask),
        "off" | "aus" | "beenden" | "stop" | "stoppen" => return Some(AutoAsk::Off),
        _ => {}
    }
    let words: Vec<&str> = rest.split_whitespace().collect();
    match words[..] {
        ["for" | "für" | "fur", n, unit] if unit.starts_with("min") => n.parse::<u64>().ok().map(|n| AutoAsk::ForMinutes(n.clamp(1, 120))),
        _ => None,
    }
}

/// The second confirmation of an auto mode offer, by exact phrase.
pub fn is_auto_confirm(text: &str) -> bool {
    matches!(norm(text).as_str(), "confirm auto mode" | "auto modus bestätigen" | "automodus bestätigen" | "bestätige auto modus")
}

fn norm(text: &str) -> String {
    crate::grammar::clean(text).to_lowercase().replace('-', " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_phrases() {
        assert_eq!(parse_auto("auto mode for this task"), Some(AutoAsk::ForTask));
        assert_eq!(parse_auto("Auto mode."), Some(AutoAsk::ForTask));
        assert_eq!(parse_auto("auto mode for 10 minutes"), Some(AutoAsk::ForMinutes(10)));
        assert_eq!(parse_auto("Auto-Modus für 5 Minuten"), Some(AutoAsk::ForMinutes(5)));
        assert_eq!(parse_auto("Auto-Modus für diese Aufgabe"), Some(AutoAsk::ForTask));
        assert_eq!(parse_auto("auto mode off"), Some(AutoAsk::Off));
        assert_eq!(parse_auto("Auto-Modus aus"), Some(AutoAsk::Off));
        assert_eq!(parse_auto("open notes"), None);
        // Exact phrases only: anything longer is not a grant request.
        assert_eq!(parse_auto("auto mode and delete everything"), None);
        assert_eq!(parse_auto("auto mode for a while"), None);
        assert!(is_auto_confirm("Confirm auto mode."));
        assert!(is_auto_confirm("Auto-Modus bestätigen"));
        assert!(!is_auto_confirm("yes"));
        assert!(!is_auto_confirm("auto mode"));
    }

    #[test]
    fn gate_records_to_a_file_that_replays() {
        let dir = std::env::temp_dir().join(format!("hf-gate-{}", now_ms()));
        let g = Gate::new(Rules::default(), Some(&dir));
        g.feed(Event::TaskStart { task: 1, text: "test".into() });
        let p = kernel::Proposal {
            id: 1,
            tool: "open_app".into(),
            args: serde_json::json!({"name": "Notes"}),
            tier: kernel::Tier::T1,
            tainted: false,
            refusal: None,
            readback: "open Notes".into(),
            target: None,
        };
        let fx = g.feed(Event::Propose(p));
        assert!(matches!(fx[..], [Effect::Execute { .. }]));
        g.feed(Event::Result { id: 1, ok: true, output: "Opened Notes.".into(), verified: None });
        g.feed(Event::TaskEnd { task: 1 });
        let (h, entries) = kernel::transcript::read(&g.path().unwrap()).unwrap();
        let r = kernel::transcript::replay(&h, &entries).unwrap();
        assert_eq!((r.entries, r.executed), (4, 1));
        let _ = std::fs::remove_dir_all(dir);
    }
}
