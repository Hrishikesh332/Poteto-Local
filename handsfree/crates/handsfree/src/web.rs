//! The toolkit, display (drawing pad) and settings: plain web pages served on 127.0.0.1,
//! so they look and work the same on Windows and macOS, in any browser, with
//! the screen reader the user already has.
//!
//! Only this machine can connect, every request needs the random token from
//! the page URL, and the Host header must be the loopback address, so other
//! web pages cannot drive the agent.

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::Result;
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::BroadcastStream;

use crate::agent::{Agent, PadSnap, Source};
use crate::config::Config;

const PANEL: &str = include_str!("../assets/panel.html");
const PAD: &str = include_str!("../assets/pad.html");
const TOOLKIT: &str = include_str!("../assets/toolkit.html");
const BABYCAM: &str = include_str!("../assets/babycam.html");

#[derive(Clone)]
struct App {
    agent: Arc<Agent>,
    token: String,
    port: u16,
}

pub struct Web {
    pub base: String,
    pub token: String,
}

pub async fn serve(agent: Arc<Agent>, port: u16) -> Result<Web> {
    let token: String = {
        use rand::Rng;
        let mut r = rand::thread_rng();
        (0..32).map(|_| format!("{:x}", r.gen_range(0..16u8))).collect()
    };
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    let port = listener.local_addr()?.port();
    let base = format!("http://127.0.0.1:{port}");
    let app = App { agent: agent.clone(), token: token.clone(), port };
    let router = Router::new()
        .route("/", get(|| async { page(PANEL) }))
        .route("/pad", get(|| async { page(PAD) }))
        .route("/toolkit", get(|| async { page(TOOLKIT) }))
        .route("/babycam", get(|| async { page(BABYCAM) }))
        .route("/babycam/video", get(babycam_video))
        .route("/babycam/live", get(babycam_live))
        .route("/api/babycam", get(babycam_status))
        .route("/api/babycam/frame/:seq", get(babycam_frame))
        .route("/api/babycam/watch", post(babycam_watch))
        .route("/api/babycam/playing", post(babycam_playing))
        .route("/api/listen", post(listen))
        .route("/api/show/:kind", post(show))
        .route("/api/quit", post(quit))
        .route("/events", get(events))
        .route("/api/status", get(status))
        .route("/api/say", post(say))
        .route("/api/confirm", post(confirm))
        .route("/api/stop", post(stop))
        .route("/api/talk", post(talk))
        .route("/api/config", get(get_config).post(set_config))
        .route("/api/pad/snapshot", post(snapshot))
        .route("/api/facts", get(facts))
        .route("/api/facts/:id", delete(delete_fact))
        .route("/api/audit", get(audit))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app);
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, router).await {
            tracing::error!("web server stopped: {e}");
        }
    });
    *agent.web.write().unwrap() = Some((base.clone(), token.clone()));
    if agent.config().robot.enabled {
        link_for_home_viewer(&base, &token, agent.cfg_path == crate::config::default_path());
    }
    Ok(Web { base, token })
}

/// The simulated home's viewer (sim/homesim) passes typed and spoken commands to
/// the agent and shows what it heard and did. Each running agent leaves its
/// address in home-viewer/<pid>.json, which only you can read. The viewer links
/// to the one using your normal settings, else the longest-running one, so a
/// test run with its own --config can't take the viewer over.
fn link_for_home_viewer(base: &str, token: &str, main: bool) {
    let dir = crate::config::data_dir().join("home-viewer");
    let p = dir.join(format!("{}.json", std::process::id()));
    let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let body = json!({"base": base, "token": token, "pid": std::process::id(), "started": started, "main": main}).to_string();
    let _ = std::fs::create_dir_all(&dir);
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        if let Ok(mut f) = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&p) {
            let _ = f.write_all(body.as_bytes());
        }
    }
    #[cfg(not(unix))]
    let _ = std::fs::write(&p, body);
    // the single link file of earlier builds
    let _ = std::fs::remove_file(crate::config::data_dir().join("agent.json"));
}

fn page(html: &'static str) -> Response {
    let mut r = Html(html).into_response();
    let h = r.headers_mut();
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'"),
    );
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

async fn guard(State(app): State<App>, req: Request, next: Next) -> Response {
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|h| h == format!("127.0.0.1:{}", app.port) || h == format!("localhost:{}", app.port));
    let token_ok = req.headers().get("x-handsfree-token").and_then(|t| t.to_str().ok()) == Some(app.token.as_str())
        || req.uri().query().unwrap_or("").split('&').any(|kv| kv == format!("t={}", app.token));
    if !host_ok || !token_ok {
        return (StatusCode::FORBIDDEN, "Open the link that handsfree printed; it carries the access token.").into_response();
    }
    next.run(req).await
}

#[derive(Deserialize)]
struct EventsQuery {
    #[serde(default)]
    pad: Option<String>,
    #[serde(default)]
    babycam: Option<String>,
}

/// Counts an open baby cam page while its event stream lives.
struct CamGuard(Arc<Agent>);
impl Drop for CamGuard {
    fn drop(&mut self) {
        self.0.babycam.clients.fetch_sub(1, Ordering::SeqCst);
    }
}

struct PadGuard(Arc<Agent>);
impl Drop for PadGuard {
    fn drop(&mut self) {
        self.0.pad_clients.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn events(State(app): State<App>, Query(q): Query<EventsQuery>) -> impl IntoResponse {
    let guard = q.pad.map(|_| {
        app.agent.pad_clients.fetch_add(1, Ordering::SeqCst);
        PadGuard(app.agent.clone())
    });
    let cam = q.babycam.map(|_| {
        app.agent.babycam.clients.fetch_add(1, Ordering::SeqCst);
        CamGuard(app.agent.clone())
    });
    let rx = app.agent.bus.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(move |item| {
        let _keep = (&guard, &cam);
        let out = item.ok().and_then(|e| serde_json::to_string(&e).ok()).map(|s| Ok::<_, Infallible>(SseEvent::default().data(s)));
        async move { out }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn status(State(app): State<App>) -> Json<Value> {
    let a = &app.agent;
    let cfg = a.config();
    let tools: Vec<Value> = crate::tools::all_tools()
        .iter()
        .map(|t| json!({"name": t.name, "description": t.description, "tier": crate::tools::tier_for(t.name, &json!({}), &cfg), "examples": t.examples}))
        .collect();
    let examples: Vec<Value> = crate::grammar::EXAMPLES.iter().map(|(k, v)| json!({"group": k, "phrases": v})).collect();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "os": format!("{:?}", hands::Os::current()),
        "backend": a.backend.status(),
        "tools": tools,
        "examples": examples,
        "mic": a.mic.read().unwrap().is_some(),
        "listening": a.listening(),
        "input": cfg.voice.input,
        "dry_run": a.dry_run,
        "pad_clients": a.pad_clients.load(Ordering::SeqCst),
        "large_text": cfg.accessibility.large_text,
        "high_contrast": cfg.accessibility.high_contrast,
        "animations": cfg.ui.animations,
        "animation_speed": cfg.ui.speed_factor(),
        "config_path": a.cfg_path.display().to_string(),
    }))
}

#[derive(Deserialize)]
struct SayBody {
    text: String,
}

async fn say(State(app): State<App>, Json(b): Json<SayBody>) -> StatusCode {
    app.agent.submit(b.text, Source::Panel);
    StatusCode::ACCEPTED
}

#[derive(Deserialize)]
struct ConfirmBody {
    yes: bool,
}

async fn confirm(State(app): State<App>, Json(b): Json<ConfirmBody>) -> Response {
    match app.agent.resolve_confirm(b.yes, Source::Panel) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => (StatusCode::CONFLICT, e).into_response(),
    }
}

async fn stop(State(app): State<App>) -> StatusCode {
    app.agent.stop_all().await;
    StatusCode::NO_CONTENT
}

async fn talk(State(app): State<App>) -> Response {
    match app.agent.talk() {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
struct ListenBody {
    on: bool,
}

async fn listen(State(app): State<App>, Json(b): Json<ListenBody>) -> Response {
    match app.agent.set_listening(b.on) {
        Ok(on) => Json(json!({"listening": on})).into_response(),
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}

async fn show(State(app): State<App>, Path(kind): Path<String>) -> Response {
    if !["display", "settings", "babycam"].contains(&kind.as_str()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    match app.agent.show(&kind) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}

async fn quit(State(app): State<App>) -> StatusCode {
    app.agent.shutdown.notify_one();
    StatusCode::NO_CONTENT
}

async fn get_config(State(app): State<App>) -> Json<Config> {
    Json(app.agent.config())
}

async fn set_config(State(app): State<App>, Json(cfg): Json<Config>) -> Response {
    match app.agent.update_config(cfg) {
        Ok(restart) => Json(json!({"saved": true, "restart": restart})).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, format!("{e:#}")).into_response(),
    }
}

#[derive(Deserialize)]
struct SnapBody {
    id: u64,
    png: String,
    strokes: usize,
}

async fn snapshot(State(app): State<App>, Json(b): Json<SnapBody>) -> StatusCode {
    if !b.png.starts_with("data:image/png;base64,") {
        return StatusCode::BAD_REQUEST;
    }
    app.agent.deliver_snapshot(b.id, PadSnap { png: b.png, strokes: b.strokes });
    StatusCode::NO_CONTENT
}

async fn facts(State(app): State<App>) -> Json<Value> {
    Json(json!(app.agent.memory.facts()))
}

async fn delete_fact(State(app): State<App>, Path(id): Path<String>) -> StatusCode {
    let r = if id == "all" { app.agent.memory.clear_facts().map(|_| true) } else { id.parse().map_err(anyhow::Error::from).and_then(|i| app.agent.memory.delete_fact(i)) };
    match r {
        Ok(true) => StatusCode::NO_CONTENT,
        Ok(false) => StatusCode::NOT_FOUND,
        Err(_) => StatusCode::BAD_REQUEST,
    }
}

async fn audit(State(app): State<App>) -> Json<Value> {
    let verify = app.agent.memory.verify_audit();
    Json(json!({
        "entries": app.agent.memory.recent_audit(100),
        "verified": verify.as_ref().ok(),
        "problem": verify.err().map(|e| e.to_string()),
    }))
}

// ----- the baby cam -----

async fn babycam_status(State(app): State<App>) -> Json<Value> {
    let a = &app.agent;
    let mut v = a.babycam.status();
    let cfg = a.config();
    v["camera"] = json!(cfg.babycam.camera_name);
    v["viewers"] = json!(a.babycam.clients.load(Ordering::SeqCst));
    v["source_ok"] = json!(crate::babycam::source_path(a).is_file());
    v["server"] = json!(if a.backend.is_lemonade() { "Lemonade" } else if a.backend.info.is_some() { "OpenAI-compatible (dev)" } else { "none" });
    v["server_url"] = json!(a.backend.client.base_url());
    if v["model"].as_str().unwrap_or("").is_empty() {
        v["model"] = json!(crate::babycam::model_for(a).await.unwrap_or_default());
    }
    Json(v)
}

async fn babycam_frame(State(app): State<App>, Path(seq): Path<u64>) -> Response {
    match app.agent.babycam.frame(seq) {
        Some(jpeg) => ([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "max-age=600")], jpeg).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn babycam_watch(State(app): State<App>, Json(b): Json<ListenBody>) -> Response {
    if b.on {
        match crate::babycam::start(&app.agent).await {
            Ok(_) => Json(json!({"watching": true})).into_response(),
            Err(e) => (StatusCode::CONFLICT, format!("{e:#}")).into_response(),
        }
    } else {
        app.agent.babycam.stop();
        app.agent.bus.send(crate::bus::Event::BabycamWatch { on: false, model: String::new() });
        Json(json!({"watching": false})).into_response()
    }
}

#[derive(Deserialize)]
struct PlayingBody {
    on: bool,
    #[serde(default)]
    why: String,
}

/// The page says whether its live video is actually playing (and if not, why).
async fn babycam_playing(State(app): State<App>, Json(b): Json<PlayingBody>) -> StatusCode {
    app.agent.babycam.playing.store(b.on, Ordering::SeqCst);
    if !b.on {
        tracing::info!("baby cam view: video not playing ({})", b.why);
    }
    StatusCode::NO_CONTENT
}

/// The live camera stream (MJPEG), shown in an <img>: no autoplay rules,
/// and every viewer sees the same live moment.
async fn babycam_live(State(app): State<App>) -> Response {
    use tokio::io::AsyncReadExt;
    let Some(feed) = app.agent.babycam.feed() else {
        return (StatusCode::CONFLICT, "the baby cam isn't on").into_response();
    };
    let mut child = match feed.live_mjpeg(15) {
        Ok(c) => c,
        Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")).into_response(),
    };
    let Some(out) = child.stdout.take() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    // The child lives in the stream's state: when the viewer disconnects the
    // stream is dropped and ffmpeg is killed.
    let stream = futures::stream::unfold((child, out), |(child, mut out)| async move {
        let mut buf = vec![0u8; 64 * 1024];
        match out.read(&mut buf).await {
            Ok(0) | Err(_) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok::<_, std::io::Error>(buf), (child, out)))
            }
        }
    });
    let mut r = axum::body::Body::from_stream(stream).into_response();
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("multipart/x-mixed-replace; boundary=frame"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

/// The camera feed, with byte ranges so the page can seek to the live moment.
async fn babycam_video(State(app): State<App>, headers: axum::http::HeaderMap) -> Response {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};
    let path = app.agent.babycam.feed().map(|f| f.path).unwrap_or_else(|| crate::babycam::source_path(&app.agent));
    let Ok(mut file) = tokio::fs::File::open(&path).await else {
        return (StatusCode::NOT_FOUND, "no baby cam feed").into_response();
    };
    let Ok(len) = file.metadata().await.map(|m| m.len()) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let kind = match path.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("webm") => "video/webm",
        Some("mov") => "video/quicktime",
        _ => "video/mp4",
    };
    // WebKit (Safari, the macOS window) asks for the whole file at once and
    // reads a shorter answer as a stall, so answer whole ranges up to 32 MB.
    const CHUNK: u64 = 32 * 1024 * 1024;
    tracing::debug!("baby cam video request: range {:?}", headers.get(header::RANGE));
    let range = headers.get(header::RANGE).and_then(|r| r.to_str().ok()).and_then(|r| parse_range(r, len));
    let (start, end, partial) = match range {
        Some((s, e)) => (s, e.min(s + CHUNK - 1), true),
        None if headers.contains_key(header::RANGE) => {
            return (StatusCode::RANGE_NOT_SATISFIABLE, [(header::CONTENT_RANGE, format!("bytes */{len}"))]).into_response();
        }
        None => (0, len.saturating_sub(1), false),
    };
    let n = (end + 1 - start) as usize;
    let mut buf = vec![0u8; n];
    if file.seek(std::io::SeekFrom::Start(start)).await.is_err() || file.read_exact(&mut buf).await.is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let mut r = buf.into_response();
    *r.status_mut() = if partial { StatusCode::PARTIAL_CONTENT } else { StatusCode::OK };
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if partial {
        if let Ok(v) = HeaderValue::from_str(&format!("bytes {start}-{end}/{len}")) {
            h.insert(header::CONTENT_RANGE, v);
        }
    }
    r
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` -> inclusive (start, end).
fn parse_range(h: &str, len: u64) -> Option<(u64, u64)> {
    let spec = h.strip_prefix("bytes=")?.split(',').next()?.trim();
    let (a, b) = spec.split_once('-')?;
    if len == 0 {
        return None;
    }
    let (s, e) = if a.is_empty() {
        let n: u64 = b.parse().ok()?;
        (len.saturating_sub(n), len - 1)
    } else {
        let s: u64 = a.parse().ok()?;
        let e = if b.is_empty() { len - 1 } else { b.parse::<u64>().ok()?.min(len - 1) };
        (s, e)
    };
    (s <= e && s < len).then_some((s, e))
}

#[cfg(test)]
mod tests {
    #[test]
    fn byte_ranges() {
        assert_eq!(super::parse_range("bytes=0-", 100), Some((0, 99)));
        assert_eq!(super::parse_range("bytes=10-19", 100), Some((10, 19)));
        assert_eq!(super::parse_range("bytes=90-500", 100), Some((90, 99)));
        assert_eq!(super::parse_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(super::parse_range("bytes=100-", 100), None);
        assert_eq!(super::parse_range("items=0-1", 100), None);
    }

    /// The overlay's webviews (wry) define a read-only global `window.ipc`. A
    /// page that declares its own top-level `ipc` fails to run at all there,
    /// though it works in a normal browser.
    #[test]
    fn pages_leave_wry_ipc_alone() {
        for page in [super::PANEL, super::PAD, super::TOOLKIT, super::BABYCAM] {
            for decl in ["const ipc", "let ipc", "var ipc", "function ipc", "class ipc"] {
                assert!(!page.contains(decl), "a page declares `{decl}`");
            }
        }
    }
}
