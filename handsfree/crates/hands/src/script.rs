//! OS commands the hands run: AppleScript, PowerShell or a plain program.
//!
//! User text never goes inside a script's source. AppleScript gets it through
//! `on run argv`; PowerShell gets it as single-quoted literals inside a
//! script sent with `-EncodedCommand` (or the same base64 to the warm
//! PowerShell host), so no shell ever parses it.

use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, Clone, PartialEq)]
pub enum Script {
    /// `osascript - <args>` with the source on stdin; read args with `on run argv`.
    AppleScript { source: String, args: Vec<String> },
    /// `powershell -NoProfile -NonInteractive -EncodedCommand <utf16le base64>`.
    PowerShell { source: String },
    /// A program with arguments and optional stdin.
    Exec { program: String, args: Vec<String>, stdin: Option<String> },
}

impl Script {
    pub fn apple(source: impl Into<String>, args: Vec<String>) -> Self {
        Script::AppleScript { source: source.into(), args }
    }
    pub fn ps(source: impl Into<String>) -> Self {
        Script::PowerShell { source: source.into() }
    }
    pub fn exec(program: &str, args: &[&str]) -> Self {
        Script::Exec { program: program.into(), args: args.iter().map(|s| s.to_string()).collect(), stdin: None }
    }

    /// One line describing what would run, for dry runs and the audit log.
    pub fn describe(&self) -> String {
        match self {
            Script::AppleScript { source, args } => {
                let first = source.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("on run")).unwrap_or("");
                format!("osascript: {} {:?}", first, args)
            }
            Script::PowerShell { source } => {
                let line: String = source.split_whitespace().collect::<Vec<_>>().join(" ");
                format!("powershell: {}", line.chars().take(160).collect::<String>())
            }
            Script::Exec { program, args, .. } => format!("{program} {}", args.join(" ")),
        }
    }

    /// Run the script and return its trimmed output.
    ///
    /// AppleScript and PowerShell go to the warm script host for this OS
    /// ([`crate::host`]) and fall back to [`Script::run_spawned`] when the
    /// host can't take the request (not started yet, busy, broken, or turned
    /// off with `HANDSFREE_SCRIPT_HOST=0`).
    pub async fn run(&self, timeout: Duration) -> Result<String> {
        let hosted = match self {
            Script::AppleScript { source, args } => crate::host::run_apple(source, args, timeout).await,
            Script::PowerShell { source } => crate::host::run_powershell(source, timeout).await,
            Script::Exec { .. } => None,
        };
        match hosted {
            Some(result) => result,
            None => self.run_spawned(timeout).await,
        }
    }

    /// Run the script in a new process of its own (`osascript`,
    /// `powershell.exe` or the program), bypassing the warm host.
    pub async fn run_spawned(&self, timeout: Duration) -> Result<String> {
        let (mut cmd, stdin) = match self {
            Script::AppleScript { source, args } => {
                let mut c = Command::new("osascript");
                c.arg("-").args(args);
                (c, Some(source.clone()))
            }
            Script::PowerShell { source } => {
                let mut c = Command::new("powershell.exe");
                c.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand"])
                    .arg(encode_powershell(source));
                (c, None)
            }
            Script::Exec { program, args, stdin } => {
                let mut c = Command::new(program);
                c.args(args);
                (c, stdin.clone())
            }
        };
        cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = cmd.spawn().with_context(|| format!("start {}", self.describe()))?;
        if let Some(input) = stdin {
            if let Some(mut pipe) = child.stdin.take() {
                pipe.write_all(input.as_bytes()).await?;
                drop(pipe);
            }
        }
        let out = tokio::time::timeout(timeout, child.wait_with_output())
            .await
            .with_context(|| format!("timed out after {timeout:?}"))??;
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("{}", friendly_error(&stderr, &stdout));
        }
        Ok(stdout)
    }
}

pub(crate) fn friendly_error(stderr: &str, stdout: &str) -> String {
    let msg = if stderr.is_empty() { stdout } else { stderr };
    if msg.contains("-1743") || msg.contains("not allowed assistive access") || msg.contains("-25211") {
        return "macOS blocked this. Allow the app running handsfree under System Settings > Privacy & Security > Accessibility (and Automation), then try again.".into();
    }
    if msg.contains("-1728") {
        return format!("not found: {msg}");
    }
    msg.chars().take(400).collect()
}

/// PowerShell's `-EncodedCommand` takes base64 of UTF-16LE.
pub fn encode_powershell(source: &str) -> String {
    let bytes: Vec<u8> = source.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// A single-quoted PowerShell string literal: `'it''s'`.
///
/// PowerShell also ends a single-quoted string at the typographic quotes
/// U+2018..U+201B, so those are doubled too (as PowerShell's own
/// `CodeGeneration.EscapeSingleQuotedStringContent` does); otherwise
/// `x\u{2019}; Remove-Item ...` would break out of the literal.
pub fn ps_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        if is_ps_single_quote(c) {
            out.push(c);
        }
        out.push(c);
    }
    out.push('\'');
    out
}

fn is_ps_single_quote(c: char) -> bool {
    matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}')
}

/// A PowerShell expression that yields `value` as an object, carried as
/// base64 of UTF-8 JSON: `([Text.Encoding]::UTF8.GetString(...) | ConvertFrom-Json)`.
///
/// The script source then holds only base64 characters from the data, so no
/// quoting rule (straight or typographic quotes, `$()`, backticks, newlines)
/// can matter.
pub fn ps_data<T: serde::Serialize + ?Sized>(value: &T) -> String {
    let json = serde_json::to_string(value).unwrap_or_else(|_| "null".into());
    format!(
        "([System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{}')) | ConvertFrom-Json)",
        base64::engine::general_purpose::STANDARD.encode(json)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        assert_eq!(ps_quote("it's"), "'it''s'");
        assert_eq!(ps_quote("a'; Remove-Item x; '"), "'a''; Remove-Item x; '''");
        // Typographic single quotes end a PowerShell literal too.
        assert_eq!(ps_quote("a\u{2019}; Remove-Item x; \u{2018}"), "'a\u{2019}\u{2019}; Remove-Item x; \u{2018}\u{2018}'");
        assert_eq!(ps_quote("\u{201A}\u{201B}"), "'\u{201A}\u{201A}\u{201B}\u{201B}'");
        // Double quotes are literal inside single quotes.
        assert_eq!(ps_quote("\u{201C}x\u{201D}\""), "'\u{201C}x\u{201D}\"'");
    }

    #[test]
    fn data_is_base64_json_only() {
        let evil = "'; Remove-Item C:\\ -Recurse; '\u{2019} $(calc) `whoami` \"\n\r\nÄ 日本 😀";
        let expr = ps_data(&serde_json::json!({"text": evil}));
        let b64 = expr.split('\'').nth(1).unwrap();
        assert!(b64.chars().all(|c| c.is_ascii_alphanumeric() || "+/=".contains(c)), "{b64}");
        assert_eq!(expr.matches('\'').count(), 2);
        let back: serde_json::Value = serde_json::from_slice(&base64::engine::general_purpose::STANDARD.decode(b64).unwrap()).unwrap();
        assert_eq!(back["text"], evil);
    }

    #[test]
    fn encoded_command_is_utf16le_base64() {
        // "hi" -> 68 00 69 00
        assert_eq!(encode_powershell("hi"), "aABpAA==");
    }
}
