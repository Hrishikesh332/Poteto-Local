//! Finding, launching and attaching to a Chromium-family browser
//! (Microsoft Edge first on Windows, Google Chrome first on macOS).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Environment variable that overrides browser discovery with an explicit executable.
pub const BROWSER_ENV: &str = "HANDSFREE_BROWSER";

/// Options for [`crate::Browser::launch_or_attach`].
#[derive(Debug, Clone)]
pub struct LaunchOptions {
    /// Dedicated profile (user data) directory. Never point this at the user's
    /// everyday browser profile: Chrome refuses remote debugging on the default
    /// profile, and the agent should not drive the user's logged-in sessions by
    /// accident. Default: [`default_profile_dir`].
    pub profile_dir: PathBuf,
    /// Browser executable. `None` = `HANDSFREE_BROWSER`, then [`find_browser`].
    pub executable: Option<PathBuf>,
    /// Launch with `--headless=new` (ignored when attaching).
    pub headless: bool,
    /// Extra command-line switches passed at launch.
    pub extra_args: Vec<String>,
    /// How long to wait for `DevToolsActivePort` after launch.
    pub launch_timeout: Duration,
    /// Default timeout for navigations / load waits.
    pub nav_timeout: Duration,
    /// Timeout for a single CDP command.
    pub command_timeout: Duration,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            profile_dir: default_profile_dir(),
            executable: None,
            headless: false,
            extra_args: Vec::new(),
            launch_timeout: Duration::from_secs(10),
            nav_timeout: Duration::from_secs(15),
            command_timeout: Duration::from_secs(15),
        }
    }
}

/// Per-user profile dir for the agent's browser:
/// Windows `%LOCALAPPDATA%\handsfree\browser-profile`,
/// macOS `~/Library/Application Support/handsfree/browser-profile`,
/// Linux `~/.local/share/handsfree/browser-profile`.
pub fn default_profile_dir() -> PathBuf {
    let base = dirs::data_local_dir()
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .unwrap_or_else(std::env::temp_dir);
    base.join("handsfree").join("browser-profile")
}

/// Candidate executables in preference order for this OS.
pub fn browser_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if cfg!(windows) {
        let pf86 = std::env::var_os("ProgramFiles(x86)")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
        let pf = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
        let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        let edge = ["Microsoft", "Edge", "Application", "msedge.exe"];
        let chrome = ["Google", "Chrome", "Application", "chrome.exe"];
        let brave = ["BraveSoftware", "Brave-Browser", "Application", "brave.exe"];
        let join =
            |base: &Path, parts: &[&str]| parts.iter().fold(base.to_path_buf(), |p, s| p.join(s));
        // Edge ships with every Windows install: prefer it.
        out.push(join(&pf86, &edge));
        out.push(join(&pf, &edge));
        if let Some(l) = &local {
            out.push(join(l, &edge));
        }
        out.push(join(&pf, &chrome));
        out.push(join(&pf86, &chrome));
        if let Some(l) = &local {
            out.push(join(l, &chrome));
        }
        out.push(join(&pf, &brave));
        if let Some(l) = &local {
            out.push(join(l, &brave));
        }
    } else if cfg!(target_os = "macos") {
        let apps = [
            "Google Chrome.app/Contents/MacOS/Google Chrome",
            "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "Chromium.app/Contents/MacOS/Chromium",
            "Brave Browser.app/Contents/MacOS/Brave Browser",
        ];
        let home_apps = dirs::home_dir().map(|h| h.join("Applications"));
        for a in apps {
            out.push(Path::new("/Applications").join(a));
            if let Some(h) = &home_apps {
                out.push(h.join(a));
            }
        }
    } else {
        for name in [
            "google-chrome",
            "google-chrome-stable",
            "microsoft-edge",
            "chromium",
            "chromium-browser",
            "brave-browser",
        ] {
            for dir in ["/usr/bin", "/usr/local/bin", "/snap/bin"] {
                out.push(Path::new(dir).join(name));
            }
        }
    }
    out
}

/// First installed browser (honours `HANDSFREE_BROWSER`).
pub fn find_browser() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(BROWSER_ENV).map(PathBuf::from) {
        if p.is_file() {
            return Some(p);
        }
    }
    browser_candidates().into_iter().find(|p| p.is_file())
}

/// Contents of `<profile>/DevToolsActivePort`: port on line 1, browser
/// websocket path on line 2.
pub(crate) fn parse_active_port(contents: &str) -> Option<(u16, Option<String>)> {
    let mut lines = contents.lines().map(str::trim);
    let port: u16 = lines.next()?.parse().ok()?;
    if port == 0 {
        return None;
    }
    let path = lines
        .next()
        .filter(|p| p.starts_with("/devtools/"))
        .map(str::to_string);
    Some((port, path))
}

pub(crate) fn active_port_file(profile_dir: &Path) -> PathBuf {
    profile_dir.join("DevToolsActivePort")
}

/// GET `http://127.0.0.1:<port><path>` and parse JSON. Tiny HTTP/1.0 client so
/// the crate needs no HTTP library; only ever talks to loopback.
pub(crate) async fn http_get_json(port: u16, path: &str, timeout: Duration) -> Result<Value> {
    let fut = async {
        let mut s = TcpStream::connect(("127.0.0.1", port)).await?;
        let req =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).await?;
        // The DevTools server may keep the socket open, so frame by
        // Content-Length instead of waiting for EOF.
        let mut buf = Vec::with_capacity(1024);
        let mut chunk = [0u8; 4096];
        loop {
            let n = s.read(&mut chunk).await?;
            buf.extend_from_slice(&chunk[..n]);
            if let Some(i) = find_subslice(&buf, b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..i]).to_ascii_lowercase();
                let len = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok());
                if let Some(len) = len {
                    if buf.len() >= i + 4 + len {
                        buf.truncate(i + 4 + len);
                        break;
                    }
                }
            }
            if n == 0 {
                break;
            }
            if buf.len() > 1 << 20 {
                bail!("DevTools response too large");
            }
        }
        anyhow::Ok(buf)
    };
    let buf = tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| anyhow!("timed out fetching {path}"))??;
    let text = String::from_utf8_lossy(&buf);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| anyhow!("malformed HTTP response from DevTools"))?;
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        bail!("DevTools {path}: {}", head.lines().next().unwrap_or(""));
    }
    serde_json::from_str(body).context("parsing DevTools JSON")
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Resolve the browser websocket URL for a running DevTools port, verifying
/// it is live via `/json/version`. Always loopback.
pub(crate) async fn browser_ws_url(port: u16, file_path: Option<&str>) -> Result<String> {
    let v = http_get_json(port, "/json/version", Duration::from_millis(1500)).await?;
    let path = v
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .and_then(|u| u.find("/devtools/").map(|i| u[i..].to_string()))
        .or_else(|| file_path.map(str::to_string))
        .ok_or_else(|| anyhow!("DevTools /json/version has no webSocketDebuggerUrl"))?;
    Ok(format!("ws://127.0.0.1:{port}{path}"))
}

/// If a browser is already running with remote debugging on this profile,
/// return its websocket URL.
pub(crate) async fn try_existing(profile_dir: &Path) -> Option<String> {
    let contents = std::fs::read_to_string(active_port_file(profile_dir)).ok()?;
    let (port, path) = parse_active_port(&contents)?;
    browser_ws_url(port, path.as_deref()).await.ok()
}

pub(crate) fn launch_args(opts: &LaunchOptions) -> Vec<OsString> {
    let mut user_data = OsString::from("--user-data-dir=");
    user_data.push(opts.profile_dir.as_os_str());
    let mut args: Vec<OsString> = vec![
        // Port 0 = pick a free port; the browser writes it to DevToolsActivePort.
        // Chrome binds the DevTools server to 127.0.0.1 by default.
        "--remote-debugging-port=0".into(),
        user_data,
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
    ];
    if opts.headless {
        args.push("--headless=new".into());
        args.push("--window-size=1280,900".into());
    }
    args.extend(opts.extra_args.iter().map(OsString::from));
    args.push("about:blank".into());
    args
}

/// Launch the browser and wait for its DevTools endpoint.
pub(crate) async fn launch(opts: &LaunchOptions) -> Result<(std::process::Child, String)> {
    let exe = opts
        .executable
        .clone()
        .or_else(find_browser)
        .ok_or_else(|| {
            anyhow!(
                "no Edge/Chrome found; install one or set {BROWSER_ENV} to the browser executable"
            )
        })?;
    std::fs::create_dir_all(&opts.profile_dir)
        .with_context(|| format!("creating profile dir {}", opts.profile_dir.display()))?;
    let port_file = active_port_file(&opts.profile_dir);
    // Stale file from a crashed run: remove so we only read the new port.
    let _ = std::fs::remove_file(&port_file);

    let mut child = std::process::Command::new(&exe)
        .args(launch_args(opts))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .with_context(|| format!("launching {}", exe.display()))?;

    let deadline = Instant::now() + opts.launch_timeout;
    loop {
        if let Ok(contents) = std::fs::read_to_string(&port_file) {
            if let Some((port, path)) = parse_active_port(&contents) {
                if let Ok(url) = browser_ws_url(port, path.as_deref()).await {
                    return Ok((child, url));
                }
            }
        }
        if let Ok(Some(status)) = child.try_wait() {
            bail!(
                "{} exited ({status}) before DevTools came up; is another instance already \
                 using profile {} without remote debugging?",
                exe.display(),
                opts.profile_dir.display()
            );
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            bail!(
                "timed out after {:?} waiting for {}",
                opts.launch_timeout,
                port_file.display()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// `file://` URL for a local path (handles Windows drive letters, backslashes
/// and characters that need percent-encoding).
pub fn file_url(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|d| d.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let s = abs.to_string_lossy().replace('\\', "/");
    // Strip Windows verbatim prefixes (\\?\C:\...).
    let s = s.strip_prefix("//?/").unwrap_or(&s).to_string();
    let mut out = String::from("file://");
    if !s.starts_with('/') {
        out.push('/');
    }
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b'~' | b':' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_active_port() {
        assert_eq!(
            parse_active_port("53001\n/devtools/browser/abc-123\n"),
            Some((53001, Some("/devtools/browser/abc-123".into())))
        );
        assert_eq!(
            parse_active_port("9222\r\n/devtools/browser/x\r\n"),
            Some((9222, Some("/devtools/browser/x".into())))
        );
        assert_eq!(parse_active_port("9222"), Some((9222, None)));
        assert_eq!(parse_active_port(""), None);
        assert_eq!(parse_active_port("0\n/devtools/browser/x"), None);
        assert_eq!(parse_active_port("garbage"), None);
    }

    #[test]
    fn candidates_prefer_edge_on_windows_chrome_on_mac() {
        let c = browser_candidates();
        assert!(!c.is_empty());
        let first = c[0].to_string_lossy().to_lowercase();
        if cfg!(windows) {
            assert!(first.ends_with("msedge.exe"), "{first}");
        } else if cfg!(target_os = "macos") {
            assert!(first.contains("google chrome"), "{first}");
        }
    }

    #[test]
    fn args_include_profile_and_port() {
        let opts = LaunchOptions {
            profile_dir: PathBuf::from("some dir").join("profile"),
            headless: true,
            ..Default::default()
        };
        let args: Vec<String> = launch_args(&opts)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"--remote-debugging-port=0".to_string()));
        assert!(args.contains(&"--headless=new".to_string()));
        let ud = args
            .iter()
            .find(|a| a.starts_with("--user-data-dir="))
            .unwrap();
        assert!(ud.ends_with("profile"));
        assert_eq!(args.last().unwrap(), "about:blank");
    }

    #[test]
    fn default_profile_is_namespaced() {
        let p = default_profile_dir();
        assert!(p.ends_with(Path::new("handsfree").join("browser-profile")));
    }

    #[test]
    fn file_urls() {
        if cfg!(windows) {
            assert_eq!(
                file_url(Path::new(r"C:\Users\A B\form.html")),
                "file:///C:/Users/A%20B/form.html"
            );
        } else {
            assert_eq!(
                file_url(Path::new("/tmp/a b/form#1.html")),
                "file:///tmp/a%20b/form%231.html"
            );
        }
    }

    #[tokio::test]
    async fn no_existing_browser_for_empty_profile() {
        let dir = std::env::temp_dir().join(format!("hf-browser-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(try_existing(&dir).await.is_none());
        // A stale port file pointing at nothing must not count as running.
        std::fs::write(active_port_file(&dir), "1\n/devtools/browser/x\n").unwrap();
        assert!(try_existing(&dir).await.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
