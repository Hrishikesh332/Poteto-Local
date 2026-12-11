//! The hash-chained transcript, and offline replay.
//!
//! Each entry records one event, the effects the kernel produced for it, and
//! a hash over the previous entry's hash, the event and the effects. Editing,
//! dropping or reordering any entry breaks the chain. [`replay`] re-runs the
//! kernel over the recorded events with no network and no model, and checks
//! that it produces exactly the recorded effects.

use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::{hex, step, Effect, Rules, Stamped, State};

const GENESIS: &str = "genesis";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub seq: u64,
    #[serde(flatten)]
    pub stamped: Stamped,
    pub effects: Vec<Effect>,
    pub prev: String,
    pub hash: String,
}

fn entry_hash(prev: &str, stamped: &Stamped, effects: &[Effect]) -> String {
    let body = serde_json::json!({"prev": prev, "event": stamped, "effects": effects});
    hex(&Sha256::digest(body.to_string().as_bytes()))
}

/// A running kernel that records every step.
#[derive(Debug, Clone)]
pub struct Recorder {
    pub state: State,
    pub entries: Vec<Entry>,
    /// The rules the first state was built with (stored in the file header).
    pub rules: Rules,
}

/// First line of a transcript file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub handsfree_transcript: u32,
    pub rules: Rules,
}

impl Recorder {
    pub fn new(rules: Rules) -> Self {
        Self { state: State::new(rules.clone()), entries: Vec::new(), rules }
    }

    /// Feed one event through the kernel, record it, and return the effects.
    pub fn feed(&mut self, stamped: Stamped) -> Vec<Effect> {
        let (next, effects) = step(&self.state, &stamped);
        self.state = next;
        let prev = self.entries.last().map(|e| e.hash.clone()).unwrap_or_else(|| GENESIS.into());
        let hash = entry_hash(&prev, &stamped, &effects);
        let seq = self.entries.len() as u64;
        self.entries.push(Entry { seq, stamped, effects: effects.clone(), prev, hash });
        effects
    }

    pub fn header(&self) -> Header {
        Header { handsfree_transcript: 1, rules: self.rules.clone() }
    }

    /// Write the whole transcript as JSON lines (header first).
    pub fn write_to(&self, mut w: impl Write) -> Result<()> {
        writeln!(w, "{}", serde_json::to_string(&self.header())?)?;
        for e in &self.entries {
            writeln!(w, "{}", serde_json::to_string(e)?)?;
        }
        Ok(())
    }

    /// The JSON line for the newest entry, to append to an open file.
    pub fn last_line(&self) -> Option<String> {
        self.entries.last().and_then(|e| serde_json::to_string(e).ok())
    }
}

/// Read a transcript file written by [`Recorder::write_to`] or by appending
/// the header then [`Recorder::last_line`] after each step.
pub fn read(path: &Path) -> Result<(Header, Vec<Entry>)> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    read_from(std::io::BufReader::new(f))
}

pub fn read_from(r: impl BufRead) -> Result<(Header, Vec<Entry>)> {
    let mut lines = r.lines();
    let first = lines.next().context("empty transcript")??;
    let header: Header = serde_json::from_str(&first).context("transcript header")?;
    let mut entries = Vec::new();
    for (i, line) in lines.enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        entries.push(serde_json::from_str(&line).with_context(|| format!("transcript line {}", i + 2))?);
    }
    Ok((header, entries))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    pub entries: usize,
    pub executed: usize,
    pub approvals_asked: usize,
    pub refused: usize,
    pub cancelled: usize,
    /// Head hash of the chain.
    pub head: String,
}

/// Check the hash chain and re-run the kernel over the events. Fails on the
/// first entry whose hash, link or effects differ from what was recorded.
pub fn replay(header: &Header, entries: &[Entry]) -> Result<Report> {
    let mut state = State::new(header.rules.clone());
    let mut prev = GENESIS.to_string();
    let mut report = Report { entries: entries.len(), executed: 0, approvals_asked: 0, refused: 0, cancelled: 0, head: prev.clone() };
    for (i, e) in entries.iter().enumerate() {
        if e.seq != i as u64 {
            bail!("entry {i}: sequence number is {}, expected {i} (entries dropped or reordered)", e.seq);
        }
        if e.prev != prev {
            bail!("entry {i}: does not link to the previous entry (chain broken)");
        }
        let hash = entry_hash(&e.prev, &e.stamped, &e.effects);
        if hash != e.hash {
            bail!("entry {i}: hash mismatch (the entry was edited)");
        }
        let (next, effects) = step(&state, &e.stamped);
        if effects != e.effects {
            bail!(
                "entry {i}: replay produced different effects\n  recorded: {}\n  replayed: {}",
                serde_json::to_string(&e.effects)?,
                serde_json::to_string(&effects)?
            );
        }
        for f in &effects {
            match f {
                Effect::Execute { .. } => report.executed += 1,
                Effect::AskApproval { .. } => report.approvals_asked += 1,
                Effect::Refuse { .. } => report.refused += 1,
                Effect::Cancelled { ids } => report.cancelled += ids.len(),
                _ => {}
            }
        }
        state = next;
        prev = e.hash.clone();
    }
    report.head = prev;
    Ok(report)
}

#[cfg(test)]
pub(crate) mod tests_support {
    use super::{entry_hash, Entry};

    /// Recompute an entry's hash after a test edits it on purpose.
    pub fn rehash(prev: &str, e: &Entry) -> String {
        entry_hash(prev, &e.stamped, &e.effects)
    }
}
