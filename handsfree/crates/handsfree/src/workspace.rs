//! The workspace: the one folder the agent may read and write files in.
//!
//! This is the "shell lane", done as a strict allowlist of typed operations
//! instead of a shell: list, read a text file, append a CSV row, file a
//! document from `inbox/` into `filed/`. Paths are relative to the workspace
//! root; absolute paths, `..`, and anything that resolves outside the root
//! (symlinks included) are refused. No command line is ever built from user
//! or model text.
//!
//! The demo lives here too (`handsfree demo`): the expense form, a receipt in
//! `inbox/`, and `expenses.csv`. [`Workspace::reset_demo`] puts all of it back
//! to the fixture state, so a replay can re-run the session and compare
//! [`Workspace::hashes`].

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const CSV: &str = "expenses.csv";
pub const CSV_HEADER: &str = "date,merchant,amount,currency,category,purpose,billable";
const DEMO_PAGE: &str = include_str!("../demo/expense.html");
const DEMO_RECEIPT: (&str, &str) = ("receipt-trattoria.txt", include_str!("../demo/receipt-trattoria.txt"));
const MAX_READ: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// `<data dir>/workspace`.
    pub fn default_root() -> PathBuf {
        crate::config::data_dir().join("workspace")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Put the demo back to its fixture state: the form, one receipt in
    /// `inbox/`, an empty `filed/`, and `expenses.csv` with only its header.
    pub fn reset_demo(&self) -> Result<()> {
        for d in ["inbox", "filed", "demo"] {
            let p = self.root.join(d);
            if p.exists() {
                std::fs::remove_dir_all(&p).with_context(|| format!("clearing {}", p.display()))?;
            }
            std::fs::create_dir_all(&p)?;
        }
        std::fs::write(self.root.join("demo").join("expense.html"), DEMO_PAGE)?;
        std::fs::write(self.root.join("inbox").join(DEMO_RECEIPT.0), DEMO_RECEIPT.1)?;
        std::fs::write(self.root.join(CSV), format!("{CSV_HEADER}\n"))?;
        Ok(())
    }

    pub fn demo_page(&self) -> PathBuf {
        self.root.join("demo").join("expense.html")
    }

    pub fn demo_url(&self) -> String {
        browser::file_url(&self.demo_page())
    }

    /// Resolve a workspace-relative path, refusing anything outside the root.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf> {
        // Models often write "/inbox/x": treat a leading slash as the workspace root.
        let rel = rel.trim().trim_start_matches("./").trim_start_matches(['/', '\\']);
        let p = Path::new(rel);
        if rel.is_empty() {
            return Ok(self.root.clone());
        }
        if p.is_absolute() || p.components().any(|c| !matches!(c, Component::Normal(_) | Component::CurDir)) {
            bail!("I can only use files inside the workspace folder (no absolute paths or ..): {rel}");
        }
        let full = self.root.join(p);
        // Resolve symlinks: the real path must still be inside the root.
        let root = self.root.canonicalize().with_context(|| format!("the workspace {} doesn't exist; run `handsfree demo`", self.root.display()))?;
        let check = if full.exists() { full.canonicalize()? } else { full.parent().map(|d| d.canonicalize()).transpose()?.unwrap_or(root.clone()) };
        if !check.starts_with(&root) {
            bail!("that path leads outside the workspace folder: {rel}");
        }
        Ok(full)
    }

    /// Files in a workspace folder, one per line.
    pub fn list(&self, dir: &str) -> Result<String> {
        let d = self.resolve(dir)?;
        let mut names: Vec<String> = std::fs::read_dir(&d)
            .with_context(|| format!("no folder {dir} in the workspace"))?
            .filter_map(|e| e.ok())
            .map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                if e.path().is_dir() { format!("{n}/") } else { n }
            })
            .collect();
        names.sort();
        let shown = if dir.trim().is_empty() { "workspace".to_string() } else { dir.trim_end_matches('/').to_string() };
        Ok(if names.is_empty() { format!("{shown} is empty.") } else { format!("{shown}: {}", names.join(", ")) })
    }

    /// A text file's contents (UTF-8, at most 64 KB).
    pub fn read(&self, rel: &str) -> Result<String> {
        let p = self.resolve(rel)?;
        let bytes = std::fs::read(&p).with_context(|| format!("can't read {rel}"))?;
        if bytes.len() > MAX_READ {
            bail!("{rel} is too large to read aloud ({} KB)", bytes.len() / 1024);
        }
        String::from_utf8(bytes).map_err(|_| anyhow!("{rel} isn't a text file"))
    }

    /// Append one row to a CSV that already has a header. `values` is an
    /// object keyed by column name (case-insensitive; missing columns stay
    /// empty, unknown ones are an error) or an array in column order.
    pub fn append_csv(&self, rel: &str, values: &Value) -> Result<String> {
        if !rel.to_lowercase().ends_with(".csv") {
            bail!("I only append rows to .csv files");
        }
        let p = self.resolve(rel)?;
        let text = std::fs::read_to_string(&p).with_context(|| format!("can't read {rel}"))?;
        let header: Vec<String> = text.lines().next().unwrap_or("").split(',').map(|h| h.trim().to_string()).collect();
        if header.iter().all(|h| h.is_empty()) {
            bail!("{rel} has no header row");
        }
        let cell = |v: &Value| match v {
            Value::String(s) => s.trim().to_string(),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        // Models sometimes send the row as a string of JSON (or Python) text.
        let parsed;
        let values = match values {
            Value::String(t) => {
                parsed = serde_json::from_str::<Value>(t)
                    .or_else(|_| serde_json::from_str::<Value>(&t.replace('\'', "\"").replace(": True", ": true").replace(": False", ": false")))
                    .map_err(|_| anyhow!("give the row as an object of column: value"))?;
                &parsed
            }
            v => v,
        };
        let row: Vec<String> = match values {
            Value::Object(m) => {
                let mut row = vec![String::new(); header.len()];
                for (k, v) in m {
                    let i = header
                        .iter()
                        .position(|h| h.eq_ignore_ascii_case(k.trim()))
                        .ok_or_else(|| anyhow!("{rel} has no column \"{k}\"; its columns are {}", header.join(", ")))?;
                    row[i] = cell(v);
                }
                row
            }
            Value::Array(a) if a.len() == header.len() => a.iter().map(cell).collect(),
            Value::Array(a) => bail!("{rel} has {} columns ({}), got {} values", header.len(), header.join(", "), a.len()),
            _ => bail!("give the row as an object of column: value"),
        };
        if row.iter().all(|c| c.is_empty()) {
            bail!("that row is empty");
        }
        let line = row.iter().map(|c| csv_field(c)).collect::<Vec<_>>().join(",");
        let mut out = text;
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&line);
        out.push('\n');
        std::fs::write(&p, out)?;
        let summary: Vec<&str> = row.iter().filter(|c| !c.is_empty()).map(String::as_str).collect();
        Ok(format!("Added a row to {rel}: {}.", summary.join(", ")))
    }

    /// Move a document from `inbox/` to `filed/` (same name).
    pub fn file_doc(&self, rel: &str) -> Result<String> {
        let rel = rel.trim();
        let name = Path::new(rel).file_name().ok_or_else(|| anyhow!("which file?"))?.to_string_lossy().to_string();
        let from = self.resolve(&format!("inbox/{name}"))?;
        if !from.is_file() {
            bail!("there's no {name} in the inbox");
        }
        let to = self.resolve(&format!("filed/{name}"))?;
        if to.exists() {
            bail!("{name} is already filed");
        }
        std::fs::create_dir_all(to.parent().expect("filed/ has a parent"))?;
        std::fs::rename(&from, &to)?;
        Ok(format!("Filed {name}."))
    }

    /// SHA-256 of every artifact (the CSV and everything in inbox/ and filed/),
    /// keyed by workspace-relative path with `/` separators.
    pub fn hashes(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let mut add = |rel: String, p: &Path| {
            if let Ok(b) = std::fs::read(p) {
                out.insert(rel, Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect());
            }
        };
        add(CSV.to_string(), &self.root.join(CSV));
        for d in ["inbox", "filed"] {
            if let Ok(rd) = std::fs::read_dir(self.root.join(d)) {
                let mut files: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_file()).collect();
                files.sort();
                for f in files {
                    add(format!("{d}/{}", f.file_name().unwrap().to_string_lossy()), &f);
                }
            }
        }
        out
    }
}

/// Quote a CSV field when needed, and defuse spreadsheet formulas.
fn csv_field(s: &str) -> String {
    let mut v = s.replace(['\r', '\n'], " ");
    let risky = v.starts_with(['=', '+', '@', '\t']) || (v.starts_with('-') && !v[1..].starts_with(|c: char| c.is_ascii_digit()));
    if risky {
        v.insert(0, '\'');
    }
    if v.contains([',', '"']) || v.starts_with(' ') || v.ends_with(' ') {
        format!("\"{}\"", v.replace('"', "\"\""))
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ws() -> Workspace {
        let d = std::env::temp_dir().join(format!("hf-ws-{}-{}", std::process::id(), rand_suffix()));
        std::fs::create_dir_all(&d).unwrap();
        let w = Workspace::new(d);
        w.reset_demo().unwrap();
        w
    }

    fn rand_suffix() -> u128 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    }

    #[test]
    fn stays_inside_the_root() {
        let w = ws();
        assert!(w.resolve("expenses.csv").is_ok());
        assert!(w.resolve("inbox/receipt-trattoria.txt").is_ok());
        assert_eq!(w.resolve("/inbox/receipt-trattoria.txt").unwrap(), w.root().join("inbox/receipt-trattoria.txt"));
        for bad in ["../x", "inbox/../../x", "/../etc/passwd"] {
            assert!(w.resolve(bad).is_err(), "{bad} must be refused");
        }
        assert!(w.resolve("/etc/passwd").map(|p| p.starts_with(w.root())).unwrap_or(true), "a leading slash stays inside the root");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", w.root().join("inbox").join("escape")).unwrap();
            assert!(w.resolve("inbox/escape/hosts").is_err(), "symlinks out of the root are refused");
        }
    }

    #[test]
    fn appends_rows_by_column_name() {
        let w = ws();
        let r = w
            .append_csv(
                "expenses.csv",
                &json!({"date": "2024-01-15", "Merchant": "Trattoria da Luca", "amount": "42.50", "currency": "EUR",
                         "category": "Meals", "purpose": "client dinner, Acme GmbH", "billable": true}),
            )
            .unwrap();
        assert!(r.contains("42.50"));
        let text = std::fs::read_to_string(w.root().join(CSV)).unwrap();
        assert_eq!(text.lines().nth(1).unwrap(), "2024-01-15,Trattoria da Luca,42.50,EUR,Meals,\"client dinner, Acme GmbH\",true");
        assert!(w.append_csv("expenses.csv", &json!({"tip": "5"})).is_err(), "unknown column");
        w.append_csv("/expenses.csv", &json!("{'merchant': 'Cafe', 'amount': 3.5, 'billable': False}")).unwrap();
        assert!(std::fs::read_to_string(w.root().join(CSV)).unwrap().ends_with(",Cafe,3.5,,,,false\n"));
        assert!(w.append_csv("inbox/receipt-trattoria.txt", &json!({"a": 1})).is_err(), "only .csv");
    }

    #[test]
    fn defuses_formulas() {
        assert_eq!(csv_field("=HYPERLINK(\"x\")"), "\"'=HYPERLINK(\"\"x\"\")\"");
        assert_eq!(csv_field("-42.50"), "-42.50");
        assert_eq!(csv_field("@SUM(A1)"), "'@SUM(A1)");
    }

    #[test]
    fn files_documents_and_hashes_change() {
        let w = ws();
        let before = w.hashes();
        assert!(before.contains_key("inbox/receipt-trattoria.txt"));
        w.file_doc("inbox/receipt-trattoria.txt").unwrap();
        let after = w.hashes();
        assert!(after.contains_key("filed/receipt-trattoria.txt") && !after.contains_key("inbox/receipt-trattoria.txt"));
        assert!(w.file_doc("receipt-trattoria.txt").is_err(), "already filed");
        w.reset_demo().unwrap();
        assert_eq!(w.hashes(), before, "reset restores the fixture exactly");
    }
}
