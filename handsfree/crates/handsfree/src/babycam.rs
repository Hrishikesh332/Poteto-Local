//! The baby cam: a nursery camera shown live, watched by the local
//! vision-language model that Lemonade serves, with risks flagged as they
//! happen.
//!
//! The feed is a video file played as a live stream (a stand-in for a real
//! camera): it runs on a wall clock from the moment monitoring starts and
//! loops, so every viewer joins at the same live moment. While watching, the
//! watcher grabs the frame at the live position with ffmpeg, asks the vision
//! model what each child is doing (JSON: a sentence, yes/no observations, and
//! a labelled box per child), and turns that into risk levels with fixed rules. The
//! model describes; the rules decide. Alerts are shown on the page, spoken
//! for high risk, and written to the audit log.
//!
//! Nothing here acts on the computer: it only looks and talks, so it needs
//! no confirmation (T0) and never goes through the action kernel.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use lemonade::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::agent::Agent;
use crate::bus::Event;
use crate::lang::Lang;

/// Frames are sent at this size: multiples of 28 (the Qwen-VL patch size),
/// so the model sees exactly these pixels and its boxes need no rescaling.
pub const FRAME_W: u32 = 644;
pub const FRAME_H: u32 = 364;

/// How many analyses, alerts and frames are kept for the page.
const KEEP_HISTORY: usize = 120;
const KEEP_ALERTS: usize = 60;
const KEEP_FRAMES: usize = 40;

/// First call may load the model into Lemonade: allow for it.
const MODEL_TIMEOUT: Duration = Duration::from_secs(180);

/// A medium or high risk stays on screen (and in answers) this long after the
/// last look that saw it: one calm-looking frame from a small model is not
/// proof the toddler is back in bed.
const HOLD_MS: i64 = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Risk {
    #[default]
    None,
    Low,
    Medium,
    High,
}

impl Risk {
    pub fn word(self) -> &'static str {
        match self {
            Risk::None => "safe",
            Risk::Low => "calm, keep an eye on it",
            Risk::Medium => "needs attention",
            Risk::High => "at risk",
        }
    }
}

/// One child the model found in the frame.
#[derive(Debug, Clone, Serialize)]
pub struct Child {
    /// `[x1, y1, x2, y2]` as fractions of the frame (0..1), if the model gave one.
    #[serde(rename = "box")]
    pub bbox: Option<[f32; 4]>,
    /// A few words: which child and what it is doing.
    pub label: String,
}

/// The yes/no observations the model makes about the whole frame.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Signals {
    pub climbing: bool,
    pub out_of_crib: bool,
    pub falling: bool,
    pub face_covered: bool,
    pub adult: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Trigger {
    pub key: String,
    pub level: Risk,
    pub text: String,
}

/// What the model saw in one frame, and what the rules made of it.
#[derive(Debug, Clone, Serialize)]
pub struct Analysis {
    pub seq: u64,
    /// Wall clock (Unix ms) when the frame was taken.
    pub at_ms: i64,
    /// Position in the feed (seconds).
    pub video_t: f64,
    pub latency_ms: u64,
    pub model: String,
    pub children: Vec<Child>,
    pub adult: bool,
    pub triggers: Vec<Trigger>,
    pub level: Risk,
    pub summary: String,
    pub error: Option<String>,
    /// A worse risk seen in the last few seconds, still being held.
    pub held: Option<Held>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Held {
    pub key: String,
    pub level: Risk,
    pub text: String,
    pub at_ms: i64,
}

impl Analysis {
    /// The level to show and act on: this look's, or a worse one being held.
    pub fn effective(&self) -> Risk {
        self.held.as_ref().map_or(self.level, |h| h.level.max(self.level))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Alert {
    pub seq: u64,
    pub at_ms: i64,
    pub video_t: f64,
    pub key: String,
    pub level: Risk,
    pub text: String,
}

/// A video file played as a live camera.
#[derive(Debug, Clone)]
pub struct Feed {
    pub path: PathBuf,
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    started: Instant,
}

impl Feed {
    pub async fn open(path: &Path) -> Result<Feed> {
        if !path.is_file() {
            bail!("the baby cam feed {} doesn't exist. Set [babycam] source in the settings file", path.display());
        }
        let out = tokio::process::Command::new(tool("ffprobe"))
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "json"])
            .arg(path)
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|_| anyhow!("the baby cam needs ffmpeg (ffprobe) to read the camera feed; install it and try again"))?;
        if !out.status.success() {
            bail!("couldn't read the baby cam feed: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        let v: Value = serde_json::from_slice(&out.stdout)?;
        let s = &v["streams"][0];
        let duration: f64 = v["format"]["duration"].as_str().and_then(|d| d.parse().ok()).unwrap_or(0.0);
        if duration <= 0.5 {
            bail!("the baby cam feed has no video");
        }
        let fps = s["r_frame_rate"]
            .as_str()
            .and_then(|r| r.split_once('/'))
            .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?.max(1.0)))
            .unwrap_or(30.0);
        Ok(Feed {
            path: path.to_path_buf(),
            duration,
            width: s["width"].as_u64().unwrap_or(0) as u32,
            height: s["height"].as_u64().unwrap_or(0) as u32,
            fps,
            started: Instant::now(),
        })
    }

    /// The live position: seconds into the (looping) feed.
    pub fn position(&self) -> f64 {
        self.started.elapsed().as_secs_f64() % self.duration
    }

    /// The live stream: MJPEG (multipart JPEG, boundary `frame`) from the live
    /// position on, in real time and looping, like a network baby monitor. It
    /// plays in any web view with no autoplay rules; the process ends when the
    /// viewer goes (kill on drop).
    pub fn live_mjpeg(&self, fps: u32) -> Result<tokio::process::Child> {
        tokio::process::Command::new(tool("ffmpeg"))
            .args(["-v", "error", "-re", "-stream_loop", "-1", "-ss", &format!("{:.2}", self.position()), "-i"])
            .arg(&self.path)
            .args(["-an", "-vf", &format!("fps={fps}"), "-q:v", "5", "-f", "mpjpeg", "-boundary_tag", "frame", "-"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| anyhow!("the baby cam needs ffmpeg to stream the camera; install it and try again"))
    }

    /// The frame at `t` seconds as a JPEG, FRAME_W x FRAME_H.
    pub async fn frame(&self, t: f64) -> Result<Vec<u8>> {
        let out = tokio::process::Command::new(tool("ffmpeg"))
            .args(["-v", "error", "-ss", &format!("{t:.3}"), "-i"])
            .arg(&self.path)
            .args(["-frames:v", "1", "-vf", &format!("scale={FRAME_W}:{FRAME_H}"), "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"])
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|_| anyhow!("the baby cam needs ffmpeg to read frames; install it and try again"))?;
        if !out.status.success() || out.stdout.len() < 100 {
            bail!("couldn't grab a frame: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(out.stdout)
    }
}

fn tool(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// How a vision model writes boxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoxUnits {
    /// Pixels of the image it was given (Qwen2.5-VL).
    Pixels,
    /// 0..1000 on both axes (Qwen3-VL, Qwen3.5, Gemma and most others).
    Thousandths,
}

impl BoxUnits {
    pub fn for_model(model: &str, setting: &str) -> BoxUnits {
        match setting {
            "pixels" => BoxUnits::Pixels,
            "normalized" | "thousandths" => BoxUnits::Thousandths,
            _ => {
                let m = model.to_lowercase().replace(['-', '_', ' '], "");
                if m.contains("qwen2.5vl") || m.contains("qwen2vl") {
                    BoxUnits::Pixels
                } else {
                    BoxUnits::Thousandths
                }
            }
        }
    }

    fn describe(self) -> String {
        match self {
            BoxUnits::Pixels => format!("pixel coordinates of this {FRAME_W}x{FRAME_H} image"),
            BoxUnits::Thousandths => "coordinates from 0 to 1000 across and down the image".into(),
        }
    }

    fn scale(self) -> (f32, f32) {
        match self {
            BoxUnits::Pixels => (FRAME_W as f32, FRAME_H as f32),
            BoxUnits::Thousandths => (1000.0, 1000.0),
        }
    }
}

/// The question asked about every frame. The image comes first and the
/// model describes before it decides: small vision models answer the yes/no
/// fields far more reliably after writing out what each child is doing, and
/// copy any example values they are shown, so there are none.
pub fn prompt(units: BoxUnits) -> String {
    format!(
        "This is a frame from a nursery baby-monitor camera. Answer with JSON only, filling in each field from what you see:\n\
{{\"doing\": <one sentence: what is each child doing right now?>,\n\
 \"climbing\": <true only if a child's leg, knee or belly is up on the top rail, or the child is climbing over it or hanging outside it; standing inside while holding or looking over the rail is false>,\n\
 \"out_of_crib\": <true only if a child's whole body is outside the crib, on the floor of the room; else false>,\n\
 \"falling\": <true if any child is falling, else false>,\n\
 \"face_covered\": <true if a child's face is covered by a blanket or object, else false>,\n\
 \"adult\": <true if a grown-up person is visible, else false>,\n\
 \"children\": [{{\"box\": [x1, y1, x2, y2], \"label\": <2 to 4 words: which child and what it is doing>}}]}}\n\
Boxes go around each whole child, in {units}.",
        units = units.describe()
    )
}

/// The model's JSON reply, tolerant of fences, prose and missing fields.
pub fn parse_reply(text: &str, units: BoxUnits) -> Option<(Vec<Child>, Signals, String)> {
    let t = crate::explain::strip_think(text);
    let start = t.find('{')?;
    let end = t.rfind('}')?;
    let v: Value = serde_json::from_str(t.get(start..=end)?).ok()?;
    let (sx, sy) = units.scale();
    let yes = |k: &str| match v.get(k) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "true" | "yes"),
        _ => false,
    };
    let children = v
        .get("children")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|c| c.is_object())
                .map(|c| {
                    let bbox = c.get("box").or_else(|| c.get("bbox_2d")).or_else(|| c.get("bbox")).and_then(Value::as_array).and_then(|b| {
                        let n: Vec<f32> = b.iter().filter_map(Value::as_f64).map(|x| x as f32).collect();
                        if n.len() != 4 {
                            return None;
                        }
                        let (x1, y1, x2, y2) = (n[0].min(n[2]) / sx, n[1].min(n[3]) / sy, n[0].max(n[2]) / sx, n[1].max(n[3]) / sy);
                        let c = |x: f32| x.clamp(0.0, 1.0);
                        let b = [c(x1), c(y1), c(x2), c(y2)];
                        (b[2] - b[0] > 0.01 && b[3] - b[1] > 0.01).then_some(b)
                    });
                    let label = c.get("label").and_then(Value::as_str).unwrap_or("child").trim().chars().take(48).collect();
                    Child { bbox, label }
                })
                .take(6)
                .collect()
        })
        .unwrap_or_default();
    let signals = Signals {
        climbing: yes("climbing"),
        out_of_crib: yes("out_of_crib"),
        falling: yes("falling"),
        face_covered: yes("face_covered"),
        adult: yes("adult"),
    };
    let doing = v.get("doing").and_then(Value::as_str).unwrap_or("").trim();
    let mut summary = capitalize(doing.trim_matches(['.', ' ']));
    if !summary.is_empty() {
        summary.push('.');
    }
    Some((children, signals, summary))
}

fn trigger(key: &str, level: Risk) -> Trigger {
    let text = match key {
        "falling" => "a child is falling",
        "climbing" => "a child is climbing the crib rail",
        "out_of_crib" => "a child is out of the crib",
        "face_covered" => "a child's face looks covered",
        "hazard" => "something risky is within a child's reach",
        "no_child" => "I can't see the children",
        "standing" => "a child is standing in the crib",
        "crying" => "a child looks upset",
        "adult" => "an adult is with the children",
        "sleeping" => "the children are resting",
        other => other,
    };
    Trigger { key: key.into(), level, text: text.into() }
}

/// Does a child's label say it is on or over the rail, or on the floor?
/// Labels are a few words, so there is no "not" to trip over.
fn label_cues(children: &[Child]) -> (bool, bool) {
    let has = |words: &[&str]| children.iter().any(|c| {
        let l = c.label.to_lowercase();
        words.iter().any(|w| l.contains(w))
    });
    (
        has(&["climb", "hanging", "over the rail", "over rail", "over the crib", "on crib rail", "on the crib rail", "on the rail"]),
        has(&["on floor", "on the floor", "out of crib", "out of the crib", "outside the crib"]),
    )
}

/// The rules: what each observation means for the children's safety. Fixed
/// and testable; the model only reports what it sees. A yes from the model
/// is an alert; the same thing only in a child's label is a "watch" (small
/// models are less sure there). An adult in view is noted, never used to
/// lower a risk: a model that imagines one must not silence an alert.
pub fn assess(children: &[Child], s: &Signals, seen_recently: bool) -> Vec<Trigger> {
    let mut v: Vec<Trigger> = Vec::new();
    let mut add = |k: &str, r: Risk| {
        if !v.iter().any(|t| t.key == k) {
            v.push(trigger(k, r));
        }
    };
    let (climb_cue, floor_cue) = label_cues(children);
    if s.falling {
        add("falling", Risk::High);
    }
    if s.face_covered {
        add("face_covered", Risk::High);
    }
    if s.climbing {
        add("climbing", Risk::High);
    } else if climb_cue {
        add("climbing", Risk::Medium);
    }
    if s.out_of_crib {
        add("out_of_crib", Risk::High);
    } else if floor_cue {
        add("out_of_crib", Risk::Medium);
    }
    if children.is_empty() && !s.adult {
        add("no_child", if seen_recently { Risk::Medium } else { Risk::Low });
    }
    if s.adult {
        add("adult", Risk::None);
    }
    v.sort_by(|a, b| b.level.cmp(&a.level));
    v
}

/// The live state shared by the watcher, the tools and the page.
#[derive(Default)]
pub struct Babycam {
    feed: Mutex<Option<Feed>>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    watching: AtomicBool,
    pub clients: AtomicUsize,
    /// A viewer reported its live video is playing (not stalled or blocked).
    pub playing: AtomicBool,
    seq: AtomicU64,
    model: Mutex<String>,
    history: Mutex<VecDeque<Analysis>>,
    alerts: Mutex<VecDeque<Alert>>,
    frames: Mutex<VecDeque<(u64, Vec<u8>)>>,
    cooldown: Mutex<HashMap<String, Instant>>,
    /// The number of the newest analysis, for anyone waiting for a fresh look.
    newest: Mutex<Option<tokio::sync::watch::Sender<u64>>>,
    last_child_seen: Mutex<Option<Instant>>,
    started_ms: AtomicU64,
}

impl Babycam {
    pub fn watching(&self) -> bool {
        self.watching.load(Ordering::SeqCst)
    }

    /// Use this feed (the live clock starts now).
    pub fn set_feed(&self, feed: Feed) {
        *self.feed.lock().unwrap() = Some(feed);
        self.started_ms.store(now_ms() as u64, Ordering::SeqCst);
    }

    /// Note that children were in view (for "I can't see the children").
    pub fn saw_children(&self) {
        *self.last_child_seen.lock().unwrap() = Some(Instant::now());
    }

    pub fn feed(&self) -> Option<Feed> {
        self.feed.lock().unwrap().clone()
    }

    pub fn latest(&self) -> Option<Analysis> {
        self.history.lock().unwrap().back().cloned()
    }

    pub fn frame(&self, seq: u64) -> Option<Vec<u8>> {
        self.frames.lock().unwrap().iter().find(|(s, _)| *s == seq).map(|(_, f)| f.clone())
    }

    pub fn alerts_since(&self, ms: i64) -> Vec<Alert> {
        self.alerts.lock().unwrap().iter().filter(|a| a.at_ms >= ms).cloned().collect()
    }

    fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        let mut g = self.newest.lock().unwrap();
        g.get_or_insert_with(|| tokio::sync::watch::channel(0).0).subscribe()
    }

    /// Everything the page needs to draw itself.
    pub fn status(&self) -> Value {
        let feed = self.feed();
        json!({
            "watching": self.watching(),
            "playing": self.playing.load(Ordering::SeqCst),
            "model": *self.model.lock().unwrap(),
            "feed": feed.as_ref().map(|f| json!({
                "name": f.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
                "duration": f.duration, "width": f.width, "height": f.height, "fps": f.fps,
                "position": f.position(),
            })),
            "started_ms": self.started_ms.load(Ordering::SeqCst),
            "history": self.history.lock().unwrap().iter().cloned().collect::<Vec<_>>(),
            "alerts": self.alerts.lock().unwrap().iter().cloned().collect::<Vec<_>>(),
            "frames": self.frames.lock().unwrap().iter().map(|(s, _)| *s).collect::<Vec<_>>(),
        })
    }

    pub fn stop(&self) -> bool {
        let was = self.watching.swap(false, Ordering::SeqCst);
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
        was
    }
}

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// The vision model for the baby cam: `[babycam] model`, else the profile's.
pub async fn model_for(agent: &Agent) -> Result<String> {
    let cfg = agent.config();
    agent.backend.vision_model(&cfg, Some(cfg.babycam.model.as_str())).await.context("the baby cam")
}

/// Where the camera feed comes from.
pub fn source_path(agent: &Agent) -> PathBuf {
    let cfg = agent.config();
    let s = cfg.babycam.source.trim();
    if s.is_empty() {
        cfg.workspace_dir().join("babycam").join("nursery.mp4")
    } else {
        let p = PathBuf::from(s);
        if p.is_absolute() {
            p
        } else {
            cfg.workspace_dir().join(p)
        }
    }
}

/// Start watching (if not already). Returns false if it was already running.
pub async fn start(agent: &Arc<Agent>) -> Result<bool> {
    let cam = &agent.babycam;
    if cam.watching() && cam.task.lock().unwrap().as_ref().is_some_and(|t| !t.is_finished()) {
        return Ok(false);
    }
    let model = model_for(agent).await?;
    if cam.feed().is_none() {
        cam.set_feed(Feed::open(&source_path(agent)).await?);
    }
    *cam.model.lock().unwrap() = model.clone();
    cam.watching.store(true, Ordering::SeqCst);
    agent.bus.send(Event::BabycamWatch { on: true, model: model.clone() });
    // Lemonade: load the vision model now so the first look isn't a cold start.
    if agent.backend.is_lemonade() && !agent.backend.info.as_ref().is_some_and(|i| i.loaded.iter().any(|l| l == &model)) {
        let (a, m) = (agent.clone(), model.clone());
        tokio::spawn(async move {
            if let Err(e) = a.backend.client.load(&m, false).await {
                tracing::warn!("baby cam: loading {m} in Lemonade: {e:#}");
            }
        });
    }
    let a = agent.clone();
    let task = tokio::spawn(async move { watch_loop(a, model).await });
    if let Some(old) = cam.task.lock().unwrap().replace(task) {
        old.abort();
    }
    Ok(true)
}

async fn watch_loop(agent: Arc<Agent>, model: String) {
    let mut failures = 0u32;
    while agent.babycam.watching() {
        let began = Instant::now();
        match look_once(&agent, &model, None).await {
            Ok(r) => {
                failures = 0;
                record(&agent, r).await;
            }
            Err(e) => {
                failures += 1;
                let msg = format!("{e:#}");
                tracing::warn!("baby cam: {msg}");
                agent.bus.send(Event::BabycamError { text: msg.clone() });
                if failures >= 5 {
                    agent.babycam.watching.store(false, Ordering::SeqCst);
                    agent.bus.send(Event::BabycamWatch { on: false, model: model.clone() });
                    agent.say(&format!("I stopped watching the baby cam: {msg}")).await;
                    return;
                }
                tokio::time::sleep(Duration::from_secs(2 * failures as u64)).await;
                continue;
            }
        }
        let gap = Duration::from_millis(agent.config().babycam.interval_ms.max(250) as u64);
        if let Some(rest) = gap.checked_sub(began.elapsed()) {
            tokio::time::sleep(rest).await;
        }
    }
}

/// Grab the live frame (or the one at `at` seconds) and ask the vision model about it.
pub async fn look_once(agent: &Agent, model: &str, at: Option<f64>) -> Result<(Analysis, Vec<u8>)> {
    let feed = agent.babycam.feed().ok_or_else(|| anyhow!("the baby cam isn't on"))?;
    let t = at.unwrap_or_else(|| feed.position());
    let at_ms = now_ms();
    let jpeg = feed.frame(t).await?;
    let began = Instant::now();
    let units = BoxUnits::for_model(model, &agent.config().babycam.box_units);
    let reply = ask_model(agent, model, &jpeg, units).await?;
    let latency_ms = began.elapsed().as_millis() as u64;
    let seq = agent.babycam.seq.fetch_add(1, Ordering::SeqCst) + 1;
    let seen_recently = agent.babycam.last_child_seen.lock().unwrap().is_some_and(|t| t.elapsed() < Duration::from_secs(90));
    Ok((analyse(seq, at_ms, t, latency_ms, model, &reply, units, seen_recently), jpeg))
}

/// Turn one model reply into an analysis (pure: used by tests and `handsfree babycam`).
#[allow(clippy::too_many_arguments)]
pub fn analyse(seq: u64, at_ms: i64, video_t: f64, latency_ms: u64, model: &str, reply: &str, units: BoxUnits, seen_recently: bool) -> Analysis {
    let mut a = Analysis {
        seq,
        at_ms,
        video_t,
        latency_ms,
        model: model.to_string(),
        children: vec![],
        adult: false,
        triggers: vec![],
        level: Risk::None,
        summary: String::new(),
        error: None,
        held: None,
    };
    match parse_reply(reply, units) {
        Some((children, signals, summary)) => {
            a.triggers = assess(&children, &signals, seen_recently);
            a.level = a.triggers.iter().map(|t| t.level).max().unwrap_or(Risk::None);
            // The model's sentence, else one made from the children's labels.
            a.summary = if summary.len() > 3 {
                summary
            } else if children.is_empty() {
                "No children in view.".into()
            } else {
                capitalize(&children.iter().map(|c| c.label.as_str()).collect::<Vec<_>>().join("; ")) + "."
            };
            a.children = children;
            a.adult = signals.adult;
        }
        None => a.error = Some("the vision model's answer wasn't readable".into()),
    }
    a
}

/// One vision-model call, through the agent's Lemonade client.
pub async fn ask_model(agent: &Agent, model: &str, jpeg: &[u8], units: BoxUnits) -> Result<String> {
    let url = format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(jpeg));
    let msg = ChatMessage {
        role: "user".into(),
        content: Some(json!([
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt(units)},
        ])),
        ..Default::default()
    };
    let mut req = agent.chat_request(model, vec![msg]);
    req.response_format = Some(json!({"type": "json_object"}));
    req.max_tokens = Some(400);
    req.temperature = Some(0.0);
    let resp = tokio::time::timeout(MODEL_TIMEOUT, agent.backend.client.chat(&req))
        .await
        .map_err(|_| anyhow!("the vision model took too long to answer"))?
        .context("the vision model")?;
    Ok(resp.first().and_then(|m| m.text()).unwrap_or("").to_string())
}

/// Keep the analysis, tell the page, and raise alerts.
async fn record(agent: &Arc<Agent>, (a, jpeg): (Analysis, Vec<u8>)) {
    let cam = &agent.babycam;
    if !a.children.is_empty() {
        cam.saw_children();
    }
    {
        let mut f = cam.frames.lock().unwrap();
        f.push_back((a.seq, jpeg));
        while f.len() > KEEP_FRAMES {
            f.pop_front();
        }
    }
    let mut a = a;
    a.held = held_risk(&cam.history.lock().unwrap(), &a);
    let fresh = new_alerts(cam, &a, agent.config().babycam.cooldown_s);
    {
        let mut h = cam.history.lock().unwrap();
        h.push_back(a.clone());
        while h.len() > KEEP_HISTORY {
            h.pop_front();
        }
    }
    agent.bus.send(Event::Babycam { analysis: a.clone() });
    if let Some(tx) = cam.newest.lock().unwrap().as_ref() {
        let _ = tx.send(a.seq);
    }
    for al in &fresh {
        {
            let mut q = cam.alerts.lock().unwrap();
            q.push_back(al.clone());
            while q.len() > KEEP_ALERTS {
                q.pop_front();
            }
        }
        let _ = agent.memory.audit("babycam", &al.key, "T0", "alert", &format!("{:?}: {} ({})", al.level, al.text, a.summary));
        agent.bus.send(Event::BabycamAlert { alert: al.clone() });
    }
    // Speak the most serious new alert, if it is serious enough.
    let speak_from = match agent.config().babycam.speak.as_str() {
        "off" => None,
        "medium" => Some(Risk::Medium),
        "all" | "low" => Some(Risk::Low),
        _ => Some(Risk::High),
    };
    if let (Some(min), Some(top)) = (speak_from, fresh.iter().max_by_key(|x| x.level)) {
        if top.level >= min {
            let text = alert_words(top, agent.lang());
            let a = agent.clone();
            tokio::spawn(async move {
                a.say(&text).await;
                if !a.is_busy() {
                    a.bus.state("idle");
                }
            });
        }
    }
}

/// The worst medium/high trigger from the last HOLD_MS that is worse than this look.
fn held_risk(history: &VecDeque<Analysis>, a: &Analysis) -> Option<Held> {
    history
        .iter()
        .rev()
        .take_while(|p| a.at_ms - p.at_ms <= HOLD_MS)
        .flat_map(|p| p.triggers.iter().map(move |t| (p.at_ms, t)))
        .filter(|(_, t)| t.level >= Risk::Medium && t.level > a.level)
        .max_by_key(|(at, t)| (t.level, *at))
        .map(|(at_ms, t)| Held { key: t.key.clone(), level: t.level, text: t.text.clone(), at_ms })
}

/// New alerts in this frame: medium and high triggers, at most one per kind
/// every `cooldown_s` seconds. A trigger that got worse alerts again at once.
fn new_alerts(cam: &Babycam, a: &Analysis, cooldown_s: u32) -> Vec<Alert> {
    let mut cd = cam.cooldown.lock().unwrap();
    let mut out = Vec::new();
    for t in a.triggers.iter().filter(|t| t.level >= Risk::Medium) {
        let key = format!("{}:{:?}", t.key, t.level);
        if cd.get(&key).is_some_and(|w| w.elapsed() < Duration::from_secs(cooldown_s as u64)) {
            continue;
        }
        cd.insert(key, Instant::now());
        out.push(Alert { seq: a.seq, at_ms: a.at_ms, video_t: a.video_t, key: t.key.clone(), level: t.level, text: t.text.clone() });
    }
    out
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// Wait for an analysis newer than `after`, up to `wait`.
pub async fn fresh_after(agent: &Agent, after: u64, wait: Duration) -> Option<Analysis> {
    let mut rx = agent.babycam.subscribe();
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        if let Some(a) = agent.babycam.latest().filter(|a| a.seq > after) {
            return Some(a);
        }
        if tokio::time::timeout_at(deadline, rx.changed()).await.map(|r| r.is_err()).unwrap_or(true) {
            return agent.babycam.latest().filter(|a| a.seq > after);
        }
    }
}

/// A trigger in words, in the user's language.
pub fn trigger_text(key: &str, lang: Lang) -> String {
    if lang == Lang::En {
        return trigger(key, Risk::None).text;
    }
    match key {
        "falling" => "ein Kind fällt",
        "climbing" => "ein Kind klettert am Gitter des Bettchens",
        "out_of_crib" => "ein Kind ist aus dem Bettchen heraus",
        "face_covered" => "das Gesicht eines Kindes scheint bedeckt",
        "hazard" => "etwas Gefährliches ist in Reichweite",
        "no_child" => "ich sehe die Kinder nicht",
        "adult" => "ein Erwachsener ist bei den Kindern",
        other => other,
    }
    .into()
}

/// The words spoken for a new alert.
pub fn alert_words(al: &Alert, lang: Lang) -> String {
    let what = capitalize(&trigger_text(&al.key, lang));
    match (lang, al.level >= Risk::High) {
        (Lang::En, true) => format!("Baby cam alert: {what}."),
        (Lang::En, false) => format!("Baby cam: {what}."),
        (Lang::De, true) => format!("Achtung, Babykamera: {what}."),
        (Lang::De, false) => format!("Babykamera: {what}."),
    }
}

/// What to say when asked "how's the baby": the newest look, a risk still
/// being held, and other alerts from the last few minutes. The model's own
/// sentence is English, so in German only the fixed phrases are used.
pub fn report(a: Option<&Analysis>, recent: &[Alert], lang: Lang) -> String {
    let de = lang == Lang::De;
    let Some(a) = a else {
        return if de {
            "Die Babykamera ist offen, aber ich hatte noch keinen klaren Blick. Ich sage dir sofort Bescheid, wenn etwas riskant aussieht.".into()
        } else {
            "The baby cam is open, but I haven't had a clear look yet. I'll tell you if anything looks risky.".into()
        };
    };
    let mut parts = Vec::new();
    let n = a.children.len();
    if de {
        parts.push(match n {
            0 => "Gerade sehe ich keine Kinder im Bild.".to_string(),
            1 => "Gerade ist ein Kind im Bild.".to_string(),
            n => format!("Gerade sind {n} Kinder im Bild."),
        });
    } else if a.summary.is_empty() {
        parts.push("I can see the nursery.".to_string());
    } else {
        parts.push(format!("Right now: {}", a.summary.trim_end_matches('.')) + ".");
    }
    let worrying: Vec<&str> = a.triggers.iter().filter(|t| t.level >= Risk::Medium).map(|t| t.key.as_str()).collect();
    let words = |keys: &[&str]| keys.iter().map(|k| trigger_text(k, lang)).collect::<Vec<_>>().join(if de { ", und " } else { ", and " });
    if a.level >= Risk::Medium {
        parts.push(format!("{}: {}.", if de { "Achtung" } else { "Warning" }, words(&worrying)));
    } else if let Some(h) = &a.held {
        let secs = ((a.at_ms - h.at_ms) / 1000).max(1);
        let what = trigger_text(&h.key, lang);
        parts.push(if de {
            format!("In diesem Bild sieht es ruhiger aus, aber vor {secs} Sekunden: {what}. Bitte schau nach.")
        } else {
            format!("It looks calmer in this frame, but {secs} seconds ago {what}. Please check on them.")
        });
    } else if a.level == Risk::Low {
        parts.push(if de { "Nichts Gefährliches, aber behalte es im Blick." } else { "Nothing dangerous, but worth keeping an eye on." }.into());
    } else {
        parts.push(if de { "Alles sieht sicher aus." } else { "Everything looks safe." }.into());
    }
    let held = a.held.as_ref().map(|h| h.key.as_str());
    let mut earlier: Vec<&str> = Vec::new();
    for al in recent.iter().rev() {
        let k = al.key.as_str();
        if al.seq != a.seq && Some(k) != held && !worrying.contains(&k) && !earlier.contains(&k) {
            earlier.push(k);
        }
    }
    earlier.truncate(3);
    if !earlier.is_empty() {
        let list = earlier.iter().map(|k| trigger_text(k, lang)).collect::<Vec<_>>().join("; ");
        parts.push(if de { format!("In den letzten Minuten habe ich gemeldet: {list}.") } else { format!("In the last few minutes I flagged: {list}.") });
    }
    parts.join(" ")
}

/// Alerts from the last five minutes.
pub fn recent_alerts(agent: &Agent) -> Vec<Alert> {
    agent.babycam.alerts_since(now_ms() - 5 * 60 * 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn child(label: &str) -> Child {
        Child { bbox: None, label: label.into() }
    }

    #[test]
    fn a_yes_from_the_model_is_high() {
        let s = Signals { climbing: true, ..Default::default() };
        let t = assess(&[child("child climbing"), child("child standing")], &s, true);
        assert_eq!((t[0].key.as_str(), t[0].level), ("climbing", Risk::High));
        let s = Signals { out_of_crib: true, falling: true, ..Default::default() };
        let t = assess(&[child("child lying on floor")], &s, true);
        assert!(t.iter().any(|t| t.key == "falling" && t.level == Risk::High));
        assert!(t.iter().any(|t| t.key == "out_of_crib" && t.level == Risk::High));
    }

    #[test]
    fn a_label_alone_is_a_watch() {
        let t = assess(&[child("child hanging from crib rail"), child("child standing")], &Signals::default(), true);
        assert_eq!((t[0].key.as_str(), t[0].level), ("climbing", Risk::Medium));
        let t = assess(&[child("laying on the floor")], &Signals::default(), true);
        assert_eq!((t[0].key.as_str(), t[0].level), ("out_of_crib", Risk::Medium));
    }

    #[test]
    fn an_adult_never_lowers_a_risk() {
        let s = Signals { out_of_crib: true, adult: true, ..Default::default() };
        let t = assess(&[child("toddler walking")], &s, true);
        assert!(t.iter().any(|t| t.key == "out_of_crib" && t.level == Risk::High));
        assert!(t.iter().any(|t| t.key == "adult" && t.level == Risk::None));
    }

    #[test]
    fn empty_frame_after_children_is_medium() {
        assert_eq!(assess(&[], &Signals::default(), true)[0].level, Risk::Medium);
        assert_eq!(assess(&[], &Signals::default(), false)[0].level, Risk::Low);
    }

    #[test]
    fn calm_children_raise_nothing() {
        assert!(assess(&[child("standing in crib"), child("standing in crib")], &Signals::default(), true).is_empty());
    }

    #[test]
    fn parses_fenced_json_and_scales_boxes() {
        let r = "```json\n{\"doing\": \"one twin is climbing over the rail\", \"climbing\": true, \"out_of_crib\": \"no\", \"children\":[{\"box\":[322,0,644,182],\"label\":\"child climbing\"}]}\n```";
        let a = analyse(7, 0, 12.5, 900, "qwen2.5vl:3b", r, BoxUnits::Pixels, true);
        assert_eq!(a.children.len(), 1);
        let b = a.children[0].bbox.unwrap();
        assert!((b[0] - 0.5).abs() < 1e-3 && (b[2] - 1.0).abs() < 1e-3 && (b[3] - 0.5).abs() < 1e-3);
        assert_eq!(a.level, Risk::High);
        assert_eq!(a.summary, "One twin is climbing over the rail.");
        let (c, ..) = parse_reply("{\"children\":[{\"box\":[100,200,500,900],\"label\":\"x\"}]}", BoxUnits::Thousandths).unwrap();
        assert_eq!(c[0].bbox.unwrap(), [0.1, 0.2, 0.5, 0.9]);
        assert!(analyse(1, 0, 0.0, 0, "m", "sorry, I can't", BoxUnits::Pixels, false).error.is_some());
    }

    #[test]
    fn a_recent_risk_is_held() {
        let climb = r#"{"doing": "a child climbs", "climbing": true, "children": [{"box": [0,0,10,10], "label": "child climbing"}]}"#;
        let calm = r#"{"doing": "both stand", "children": [{"box": [0,0,10,10], "label": "standing in crib"}]}"#;
        let mut h = VecDeque::new();
        h.push_back(analyse(1, 1_000, 0.0, 0, "m", climb, BoxUnits::Pixels, true));
        let now = analyse(2, 8_000, 0.0, 0, "m", calm, BoxUnits::Pixels, true);
        let held = held_risk(&h, &now).unwrap();
        assert_eq!((held.key.as_str(), held.level), ("climbing", Risk::High));
        let later = analyse(3, 1_000 + HOLD_MS + 1, 0.0, 0, "m", calm, BoxUnits::Pixels, true);
        assert!(held_risk(&h, &later).is_none());
    }

    #[test]
    fn reports_in_english_and_german() {
        let climb = r#"{"doing": "the twin in black is climbing over the rail", "climbing": true, "children": [{"box": [0,0,10,10], "label": "child climbing"}]}"#;
        let a = analyse(4, 0, 0.0, 0, "m", climb, BoxUnits::Pixels, true);
        let en = report(Some(&a), &[], Lang::En);
        assert!(en.starts_with("Right now: The twin in black is climbing over the rail. Warning: a child is climbing the crib rail."), "{en}");
        let de = report(Some(&a), &[], Lang::De);
        assert_eq!(de, "Gerade ist ein Kind im Bild. Achtung: ein Kind klettert am Gitter des Bettchens.");
        let al = Alert { seq: 1, at_ms: 0, video_t: 0.0, key: "out_of_crib".into(), level: Risk::High, text: String::new() };
        assert_eq!(alert_words(&al, Lang::De), "Achtung, Babykamera: Ein Kind ist aus dem Bettchen heraus.");
        let calm = analyse(5, 0, 0.0, 0, "m", r#"{"doing": "both stand", "children": [{"label": "standing in crib"}]}"#, BoxUnits::Pixels, true);
        assert!(report(Some(&calm), &[al], Lang::En).ends_with("In the last few minutes I flagged: a child is out of the crib."));
    }

    #[test]
    fn box_units_follow_the_model() {
        assert_eq!(BoxUnits::for_model("qwen2.5vl:3b", "auto"), BoxUnits::Pixels);
        assert_eq!(BoxUnits::for_model("Qwen2.5-VL-7B-Instruct-GGUF", "auto"), BoxUnits::Pixels);
        assert_eq!(BoxUnits::for_model("Gemma-4-26B-A4B-it-GGUF", "auto"), BoxUnits::Thousandths);
        assert_eq!(BoxUnits::for_model("Qwen3.5-9B-GGUF", "auto"), BoxUnits::Thousandths);
        assert_eq!(BoxUnits::for_model("Gemma-4-26B-A4B-it-GGUF", "pixels"), BoxUnits::Pixels);
    }
}
