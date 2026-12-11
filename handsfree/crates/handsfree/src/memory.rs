//! Local memory in one SQLite file: an embedding cache, facts the user asked
//! to remember, command history and a tamper-evident audit log of every
//! action. Vector search is an in-process cosine scan, which is instant for
//! the few thousand items one person has; the `search_*` methods are the
//! seam where a Qdrant index could replace it.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{bail, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub struct Memory {
    conn: Mutex<Connection>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fact {
    pub id: i64,
    pub text: String,
    pub created: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditEntry {
    pub id: i64,
    pub ts: String,
    pub tool: String,
    pub args: String,
    pub tier: String,
    pub decision: String,
    pub result: String,
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn hash_text(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn now() -> String {
    chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

impl Memory {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        Self::init(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS embeddings (model TEXT NOT NULL, hash TEXT NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (model, hash));
             CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT NOT NULL, created TEXT NOT NULL, model TEXT, vec BLOB);
             CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, utterance TEXT NOT NULL, route TEXT NOT NULL, result TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL, tier TEXT NOT NULL,
                 decision TEXT NOT NULL, result TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL);",
        )?;
        Ok(Self { conn: Mutex::new(conn) })
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn cached_embedding(&self, model: &str, text: &str) -> Option<Vec<f32>> {
        self.db()
            .query_row("SELECT vec FROM embeddings WHERE model=?1 AND hash=?2", params![model, hash_text(text)], |r| {
                r.get::<_, Vec<u8>>(0)
            })
            .optional()
            .ok()
            .flatten()
            .map(|b| from_blob(&b))
    }

    pub fn store_embedding(&self, model: &str, text: &str, v: &[f32]) {
        let _ = self.db().execute(
            "INSERT OR REPLACE INTO embeddings (model, hash, vec) VALUES (?1, ?2, ?3)",
            params![model, hash_text(text), to_blob(v)],
        );
    }

    pub fn add_fact(&self, text: &str, model: Option<&str>, v: Option<&[f32]>) -> Result<i64> {
        let db = self.db();
        db.execute(
            "INSERT INTO facts (text, created, model, vec) VALUES (?1, ?2, ?3, ?4)",
            params![text, now(), model, v.map(to_blob)],
        )?;
        Ok(db.last_insert_rowid())
    }

    pub fn facts(&self) -> Vec<Fact> {
        let db = self.db();
        let Ok(mut st) = db.prepare("SELECT id, text, created FROM facts ORDER BY id DESC") else { return vec![] };
        st.query_map([], |r| Ok(Fact { id: r.get(0)?, text: r.get(1)?, created: r.get(2)? }))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    pub fn delete_fact(&self, id: i64) -> Result<bool> {
        Ok(self.db().execute("DELETE FROM facts WHERE id=?1", params![id])? > 0)
    }

    pub fn clear_facts(&self) -> Result<usize> {
        Ok(self.db().execute("DELETE FROM facts", [])?)
    }

    /// Facts by meaning when a query vector from the same model is given,
    /// otherwise by shared words.
    pub fn search_facts(&self, query: &str, model: Option<&str>, qv: Option<&[f32]>, k: usize) -> Vec<(f32, String)> {
        let db = self.db();
        let Ok(mut st) = db.prepare("SELECT text, model, vec FROM facts") else { return vec![] };
        let rows: Vec<(String, Option<String>, Option<Vec<u8>>)> = st
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default();
        let qwords: Vec<String> = words(query);
        let mut scored: Vec<(f32, String)> = rows
            .into_iter()
            .map(|(text, m, v)| {
                let semantic = match (qv, model, m.as_deref(), v) {
                    (Some(q), Some(want), Some(have), Some(blob)) if want == have => Some(cosine(q, &from_blob(&blob))),
                    _ => None,
                };
                let score = semantic.unwrap_or_else(|| {
                    let fw = words(&text);
                    let hits = qwords.iter().filter(|w| fw.contains(w)).count();
                    if qwords.is_empty() { 0.0 } else { hits as f32 / qwords.len() as f32 }
                });
                (score, text)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(k);
        scored
    }

    pub fn log_history(&self, utterance: &str, route: &str, result: &str) {
        let _ = self.db().execute(
            "INSERT INTO history (ts, utterance, route, result) VALUES (?1, ?2, ?3, ?4)",
            params![now(), utterance, route, result],
        );
    }

    pub fn recent_history(&self, n: usize) -> Vec<(String, String, String)> {
        let db = self.db();
        let Ok(mut st) = db.prepare("SELECT utterance, route, result FROM history ORDER BY id DESC LIMIT ?1") else { return vec![] };
        let mut v: Vec<(String, String, String)> = st
            .query_map(params![n as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default();
        v.reverse();
        v
    }

    /// Append to the audit log. Each entry's hash covers the previous hash,
    /// so editing or deleting an old entry breaks the chain.
    pub fn audit(&self, tool: &str, args: &str, tier: &str, decision: &str, result: &str) -> Result<String> {
        let db = self.db();
        let prev: String = db
            .query_row("SELECT hash FROM audit ORDER BY id DESC LIMIT 1", [], |r| r.get(0))
            .optional()?
            .unwrap_or_else(|| "genesis".into());
        let ts = now();
        let hash = chain_hash(&prev, &ts, tool, args, tier, decision, result);
        db.execute(
            "INSERT INTO audit (ts, tool, args, tier, decision, result, prev, hash) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![ts, tool, args, tier, decision, result, prev, hash],
        )?;
        Ok(hash)
    }

    pub fn recent_audit(&self, n: usize) -> Vec<AuditEntry> {
        let db = self.db();
        let Ok(mut st) =
            db.prepare("SELECT id, ts, tool, args, tier, decision, result FROM audit ORDER BY id DESC LIMIT ?1")
        else {
            return vec![];
        };
        st.query_map(params![n as i64], |r| {
            Ok(AuditEntry {
                id: r.get(0)?,
                ts: r.get(1)?,
                tool: r.get(2)?,
                args: r.get(3)?,
                tier: r.get(4)?,
                decision: r.get(5)?,
                result: r.get(6)?,
            })
        })
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
    }

    /// Check the whole chain; returns how many entries were verified.
    pub fn verify_audit(&self) -> Result<usize> {
        let db = self.db();
        let mut st = db.prepare("SELECT id, ts, tool, args, tier, decision, result, prev, hash FROM audit ORDER BY id")?;
        let mut rows = st.query([])?;
        let mut expected_prev = "genesis".to_string();
        let mut n = 0;
        while let Some(r) = rows.next()? {
            let id: i64 = r.get(0)?;
            let fields: Vec<String> = (1..9).map(|i| r.get::<_, String>(i)).collect::<rusqlite::Result<_>>()?;
            let (ts, tool, args, tier, decision, result, prev, hash) =
                (&fields[0], &fields[1], &fields[2], &fields[3], &fields[4], &fields[5], &fields[6], &fields[7]);
            if *prev != expected_prev || *hash != chain_hash(prev, ts, tool, args, tier, decision, result) {
                bail!("audit log entry {id} was changed or an entry before it was removed");
            }
            expected_prev = hash.clone();
            n += 1;
        }
        Ok(n)
    }
}

fn chain_hash(prev: &str, ts: &str, tool: &str, args: &str, tier: &str, decision: &str, result: &str) -> String {
    let mut h = Sha256::new();
    for part in [prev, ts, tool, args, tier, decision, result] {
        h.update(part.as_bytes());
        h.update([0u8]);
    }
    hex::encode(h.finalize())
}

fn words(s: &str) -> Vec<String> {
    const STOP: &[&str] = &["the", "a", "an", "my", "is", "what", "whats", "of", "to", "and", "i", "me", "do", "you", "remember"];
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.')
        .map(|w| w.trim_matches('.').to_string())
        .filter(|w| w.len() > 1 && !STOP.contains(&w.as_str()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_chain_detects_tampering() {
        let m = Memory::in_memory().unwrap();
        m.audit("open_app", "{}", "T1", "allowed", "Opened Notes.").unwrap();
        m.audit("quit_app", "{}", "T2", "confirmed", "Closed Notes.").unwrap();
        assert_eq!(m.verify_audit().unwrap(), 2);
        m.db().execute("UPDATE audit SET result='nothing' WHERE id=1", []).unwrap();
        assert!(m.verify_audit().is_err());
    }

    #[test]
    fn facts_by_vector_and_words() {
        let m = Memory::in_memory().unwrap();
        m.add_fact("My teacher's email is sam@school.edu", Some("e"), Some(&[1.0, 0.0])).unwrap();
        m.add_fact("I take my medicine at 9pm", Some("e"), Some(&[0.0, 1.0])).unwrap();
        let hits = m.search_facts("teacher email", Some("e"), Some(&[0.9, 0.1]), 1);
        assert!(hits[0].1.contains("sam@school.edu"));
        let hits = m.search_facts("when is my medicine", None, None, 1);
        assert!(hits[0].1.contains("9pm"));
    }

    #[test]
    fn embedding_cache_round_trips() {
        let m = Memory::in_memory().unwrap();
        m.store_embedding("e", "hello", &[0.5, -1.25]);
        assert_eq!(m.cached_embedding("e", "hello").unwrap(), vec![0.5, -1.25]);
        assert!(m.cached_embedding("other", "hello").is_none());
    }
}
