//! The brain: turns what the user said into actions.
//!
//! Cascade, cheapest first:
//! 1. the user's own macros (exact phrase);
//! 2. Stage 0 grammar: instant, offline, deterministic;
//! 3. macros by meaning (embeddings, on the NPU with the AMD profile);
//! 4. Stage 1 router: a decision model (`/v1/systemone`) picks act / chat / unclear;
//! 5. Stage 2 planner: an LLM with the most relevant tools, one call at a time.
//!
//! Every tool call goes through the control kernel ([`crate::gate`]): refusals
//! for credentials and payments, spoken read-back for T2 (unless auto mode is
//! on), a non-voice factor for T3, approval bound to a digest of the exact
//! action, and a hash-chained transcript that replays offline.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use base64::Engine as _;
use hands::{Hands, Tier, ToolSpec};
use lemonade::{ChatMessage, ChatRequest};
use serde_json::{json, Value};
use tokio::sync::oneshot;

use crate::backend::Backend;
use crate::bus::{Bus, Event};
use crate::config::{Config, Step};
use crate::gate::{self, AutoAsk, Gate};
use crate::browse::Browse;
use crate::lang::{self, Lang, Phrase};
use crate::workspace::Workspace;
use kernel::{AutoScope, Effect, Event as KEvent, Proposal, Via};
use crate::explain::{self, Diagram};
use crate::grammar::{self, Grammar};
use crate::memory::{cosine, Memory};
use crate::speech::{self, Speaker};
use crate::tools;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Voice,
    Keyboard,
    Panel,
}

struct Pending {
    id: u64,
    needs_key: bool,
    tx: oneshot::Sender<Answer>,
}

/// How a waiting action was answered.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Answer {
    Yes(Via),
    No,
    /// Confirmed auto mode let it run (the kernel already logged the execute).
    Released,
}

fn via_of(source: Source) -> Via {
    match source {
        Source::Voice => Via::Voice,
        Source::Keyboard => Via::Key,
        Source::Panel => Via::Click,
    }
}

/// The microphone switches: `armed` = listening now, `one_shot` = stop after
/// one command (push-to-talk) instead of listening all the time.
pub struct Mic {
    pub armed: Arc<std::sync::atomic::AtomicBool>,
    pub one_shot: Arc<std::sync::atomic::AtomicBool>,
}

pub struct PadSnap {
    pub png: String,
    pub strokes: usize,
}

#[derive(Default)]
struct Ctx {
    declined: bool,
    selection: Option<String>,
    screen: Option<PathBuf>,
    pad_opened: bool,
    /// Text that came from files, pages or the screen this task. Arguments
    /// copied from it are data, not the user's words: they raise the tier.
    untrusted: Vec<String>,
    /// The on-screen element the current action resolved to.
    target: Option<kernel::Target>,
    /// Read-back result of the last write.
    verified: Option<bool>,
}

struct Prep {
    specs: Vec<ToolSpec>,
    fast: Option<ToolSpec>,
    front: String,
    facts: Vec<(f32, String)>,
}

/// The fast path needs a confident, unambiguous tool match.
const FAST_PATH_SCORE: f32 = 0.80;
const FAST_PATH_MARGIN: f32 = 0.08;

/// Argument keys that name a target, not content (their tier comes from the target).
const TARGET_KEYS: &[&str] = &["field", "target", "path", "file", "folder", "option"];

/// Does any content argument repeat text from an untrusted source?
fn tainted(args: &Value, untrusted: &[String]) -> bool {
    fn walk(v: &Value, key: &str, hay: &[String]) -> bool {
        match v {
            Value::String(s) if !TARGET_KEYS.contains(&key) => {
                let t = s.trim().to_lowercase();
                t.chars().filter(|c| c.is_alphanumeric()).count() >= 3 && hay.iter().any(|h| h.contains(&t))
            }
            Value::Object(m) => m.iter().any(|(k, v)| walk(v, if key == "row" { "row" } else { k }, hay)),
            Value::Array(a) => a.iter().any(|v| walk(v, key, hay)),
            _ => false,
        }
    }
    !untrusted.is_empty() && walk(args, "", untrusted)
}

fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// A target came from an old snapshot; look again and retry.
#[derive(Debug)]
struct StaleTarget;

impl std::fmt::Display for StaleTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the page changed since I looked")
    }
}

impl std::error::Error for StaleTarget {}

pub struct Agent {
    pub cfg: RwLock<Config>,
    pub cfg_path: PathBuf,
    pub backend: Backend,
    hands: RwLock<Hands>,
    pub memory: Memory,
    pub bus: Bus,
    pub speaker: Speaker,
    index: RwLock<Vec<(String, Vec<f32>)>>,
    pending: Mutex<Option<Pending>>,
    /// An auto mode offer waiting for Enter, a click or "confirm auto mode".
    auto_offer: Mutex<Option<oneshot::Sender<Option<Via>>>>,
    next_id: AtomicU64,
    pub pad_clients: AtomicUsize,
    /// The baby cam: live feed, vision-model watcher and alerts.
    pub babycam: crate::babycam::Babycam,
    snapshots: Mutex<HashMap<u64, oneshot::Sender<PadSnap>>>,
    /// (base URL, token) of the local web UI, once it is running.
    pub web: RwLock<Option<(String, String)>>,
    /// Commands to the on-screen overlay (toolkit, display, glow), if running.
    pub overlay: RwLock<Option<tokio::sync::mpsc::UnboundedSender<String>>>,
    pub mic: RwLock<Option<Mic>>,
    pub shutdown: tokio::sync::Notify,
    busy: tokio::sync::Mutex<()>,
    generation: AtomicU64,
    /// Set once this agent has sent the home robots or devices work, so that
    /// quitting stops only what it started (other agents may share the home).
    robot_used: std::sync::atomic::AtomicBool,
    /// Woken by [`Agent::stop_all`] so a model call in flight gives up at once.
    stop_signal: tokio::sync::Notify,
    last_said: Mutex<String>,
    pub dry_run: bool,
    /// Approve T1/T2 without asking (scripted runs). T3 always asks.
    pub auto_yes: std::sync::atomic::AtomicBool,
    /// The control kernel and this session's transcript.
    pub gate: Gate,
    pub browse: Browse,
    pub workspace: Workspace,
    /// Print how long each stage took (`--timings`).
    pub timings_on: std::sync::atomic::AtomicBool,
    timings: Mutex<Vec<(String, f64)>>,
    task_seq: AtomicU64,
    /// Language of the current turn.
    lang: Mutex<Lang>,
    /// The current task wrote workspace files (record their hashes at the end).
    touched_files: std::sync::atomic::AtomicBool,
}

/// The error a model call returns when "stop" cancelled it.
const STOPPED: &str = "stopped";

const YES: &[&str] = &[
    "yes", "yeah", "yep", "yup", "confirm", "confirmed", "do it", "go ahead", "ok", "okay", "sure", "yes please", "please do", "affirmative", "proceed", "y",
    "ja", "jawohl", "genau", "bestätigen", "bestätige", "mach das", "mach es", "los",
];
const NO: &[&str] = &[
    "no", "nope", "cancel", "stop", "don't", "do not", "never mind", "nevermind", "abort", "n", "no thanks",
    "nein", "abbrechen", "stopp", "halt", "lieber nicht", "nicht",
];

pub fn speaker_engine(cfg: &Config, backend: &Backend) -> speech::Engine {
    match cfg.voice.tts.as_str() {
        "off" => speech::Engine::Off,
        "system" => speech::Engine::System,
        "lemonade" => backend.models.tts.clone().map(|m| speech::Engine::Lemonade { model: m }).unwrap_or(speech::Engine::System),
        _ => match (&backend.models.tts, backend.available.tts) {
            (Some(m), true) => speech::Engine::Lemonade { model: m.clone() },
            _ => speech::Engine::System,
        },
    }
}

/// The engine for German replies: the configured Lemonade model when the
/// server has it, else the system's German voice.
pub fn german_engine(cfg: &Config, backend: &Backend) -> speech::Engine {
    match cfg.voice.tts.as_str() {
        "off" => speech::Engine::Off,
        "system" => speech::Engine::System,
        _ => {
            let m = cfg.voice.tts_de.trim();
            let has = !m.is_empty() && backend.is_lemonade() && backend.info.as_ref().is_some_and(|i| i.has_model(m));
            if has {
                speech::Engine::Lemonade { model: m.to_string() }
            } else {
                speech::Engine::System
            }
        }
    }
}

impl Agent {
    pub fn new(cfg: Config, cfg_path: PathBuf, backend: Backend, memory: Memory, dry_run: bool) -> Self {
        let hands = Hands {
            dry_run,
            app_aliases: cfg.apps.clone(),
            search_url: cfg.search_url.clone(),
            ..Hands::default()
        };
        let speaker = Speaker::new(speaker_engine(&cfg, &backend), backend.client.clone(), cfg.voice.voice.clone(), cfg.voice.speed);
        speaker.set_german(german_engine(&cfg, &backend), &cfg.voice.voice_de);
        // Default: T2 and T3 need Enter or a click (a spoken yes could be our
        // own echo). `voice_only_confirm` is for people who cannot use either.
        let voice = cfg.accessibility.voice_only_confirm;
        let rules = kernel::Rules { voice_approves_t2: voice, voice_approves_t3: voice };
        let cfg_browser_headless = cfg.browser.headless;
        let workspace_dir = cfg.workspace_dir();
        let transcripts = gate::transcripts_dir();
        let gate = Gate::new(rules, Some(transcripts.as_path()));
        Self {
            cfg: RwLock::new(cfg),
            cfg_path,
            backend,
            hands: RwLock::new(hands),
            memory,
            bus: Bus::new(),
            speaker,
            index: RwLock::new(Vec::new()),
            pending: Mutex::new(None),
            auto_offer: Mutex::new(None),
            next_id: AtomicU64::new(1),
            pad_clients: AtomicUsize::new(0),
            babycam: crate::babycam::Babycam::default(),
            snapshots: Mutex::new(HashMap::new()),
            web: RwLock::new(None),
            overlay: RwLock::new(None),
            mic: RwLock::new(None),
            shutdown: tokio::sync::Notify::new(),
            busy: tokio::sync::Mutex::new(()),
            generation: AtomicU64::new(0),
            robot_used: std::sync::atomic::AtomicBool::new(false),
            stop_signal: tokio::sync::Notify::new(),
            last_said: Mutex::new(String::new()),
            dry_run,
            auto_yes: std::sync::atomic::AtomicBool::new(false),
            gate,
            browse: Browse::new(cfg_browser_headless),
            workspace: Workspace::new(workspace_dir),
            timings_on: std::sync::atomic::AtomicBool::new(std::env::var("HANDSFREE_TIMINGS").is_ok_and(|v| v == "1")),
            timings: Mutex::new(Vec::new()),
            task_seq: AtomicU64::new(1),
            lang: Mutex::new(Lang::En),
            touched_files: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> Config {
        self.cfg.read().unwrap().clone()
    }

    fn hands(&self) -> Hands {
        self.hands.read().unwrap().clone()
    }

    /// Save new settings and apply what can change while running. Returns
    /// true when a restart is needed (server, profile or models changed).
    pub fn update_config(&self, mut new: Config) -> Result<bool> {
        let old = self.config();
        new.apps = new.apps.into_iter().map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string())).filter(|(k, v)| !k.is_empty() && !v.is_empty()).collect();
        let restart = old.profile != new.profile
            || serde_json::to_value(&old.server)? != serde_json::to_value(&new.server)?
            || serde_json::to_value(&old.models)? != serde_json::to_value(&new.models)?
            || old.voice.input != new.voice.input;
        new.save(&self.cfg_path)?;
        {
            let mut h = self.hands.write().unwrap();
            h.app_aliases = new.apps.clone();
            h.search_url = new.search_url.clone();
        }
        self.speaker.set_voice(&new.voice.voice, new.voice.speed);
        self.speaker.set_engine(speaker_engine(&new, &self.backend));
        self.speaker.set_german(german_engine(&new, &self.backend), &new.voice.voice_de);
        *self.cfg.write().unwrap() = new;
        self.bus.send(Event::Config);
        Ok(restart)
    }

    // ----- input -----

    /// A request is running or waiting for a confirmation.
    pub fn is_busy(&self) -> bool {
        self.busy.try_lock().is_err() || self.has_pending()
    }

    pub fn has_pending(&self) -> bool {
        self.pending.lock().unwrap().is_some() || self.auto_offer.lock().unwrap().is_some()
    }

    /// The exact phrase "confirm auto mode" (or Enter/click via
    /// [`Agent::resolve_confirm`]) accepts an open auto mode offer.
    fn confirm_auto_offer(&self, via: Via) -> bool {
        match self.auto_offer.lock().unwrap().take() {
            Some(tx) => tx.send(Some(via)).is_ok(),
            None => false,
        }
    }

    /// Decline everything waiting: the auto mode offer and the action.
    fn decline_all(&self) {
        if let Some(tx) = self.auto_offer.lock().unwrap().take() {
            let _ = tx.send(None);
        }
        let _ = self.resolve_confirm(false, Source::Keyboard);
    }

    /// Answer a waiting confirmation. Voice can't approve a T3 action unless
    /// the user enabled voice-only confirmation.
    pub fn resolve_confirm(&self, yes: bool, source: Source) -> Result<(), &'static str> {
        // An open auto mode offer is the newest question, so it is answered first.
        {
            let mut offer = self.auto_offer.lock().unwrap();
            if offer.is_some() {
                if yes && source == Source::Voice {
                    return Err("To turn on auto mode, press Enter or say: confirm auto mode.");
                }
                let tx = offer.take().expect("checked above");
                let _ = tx.send(yes.then(|| via_of(source)));
                return Ok(());
            }
        }
        let mut guard = self.pending.lock().unwrap();
        let Some(p) = guard.take() else { return Err("nothing is waiting for confirmation") };
        if yes && p.needs_key && source == Source::Voice {
            *guard = Some(p);
            return Err("This one needs a key press: press Enter, or click Confirm on the panel.");
        }
        self.bus.send(Event::ConfirmDone { id: p.id, approved: yes });
        let _ = p.tx.send(if yes { Answer::Yes(via_of(source)) } else { Answer::No });
        Ok(())
    }

    /// Take a command from voice, keyboard or the panel. Returns the task
    /// that handles it, if one was started.
    pub fn submit(self: &Arc<Self>, text: String, source: Source) -> Option<tokio::task::JoinHandle<()>> {
        let mut text = text.trim().to_string();
        if text.is_empty() {
            return None;
        }
        let cfg = self.config();
        if source == Source::Voice && cfg.voice.input == "continuous" && !cfg.voice.wake_phrase.trim().is_empty() && !self.has_pending() {
            let wake = cfg.voice.wake_phrase.trim().to_lowercase();
            let lower = text.to_lowercase();
            let pos = lower.find(&wake)?;
            text = text[pos + wake.len()..].trim_start_matches([',', '.', ' ', '!']).to_string();
            if text.is_empty() {
                let me = self.clone();
                return Some(tokio::spawn(async move { me.say("Yes?").await }));
            }
        }
        if gate::is_auto_confirm(&text) {
            self.bus.send(Event::Heard { text });
            if self.confirm_auto_offer(Via::Voice) {
                return None;
            }
            let me = self.clone();
            return Some(tokio::spawn(async move { me.say("Auto mode wasn't offered. Say auto mode for this task first.").await }));
        }
        if let Some(ask) = gate::parse_auto(&text) {
            self.bus.send(Event::Heard { text });
            let me = self.clone();
            return Some(tokio::spawn(async move { me.auto_mode(ask, source).await }));
        }
        let word = grammar::clean(&text).to_lowercase();
        if self.has_pending() {
            let yes = YES.contains(&word.as_str());
            let no = NO.contains(&word.as_str());
            if yes || no {
                self.bus.send(Event::Heard { text: text.clone() });
                if let Err(msg) = self.resolve_confirm(yes, source) {
                    let me = self.clone();
                    return Some(tokio::spawn(async move { me.say(msg).await }));
                }
                return None;
            }
            let _ = self.resolve_confirm(false, Source::Keyboard);
        }
        if matches!(self.grammar_step(&text).map(|s| s.tool), Some(ref t) if t == "stop") {
            self.bus.send(Event::Heard { text });
            let me = self.clone();
            return Some(tokio::spawn(async move { me.stop_all().await }));
        }
        let me = self.clone();
        Some(tokio::spawn(async move {
            let _turn = me.busy.lock().await;
            me.handle(text).await;
        }))
    }

    fn grammar_step(&self, text: &str) -> Option<Step> {
        let cfg = self.cfg.read().unwrap();
        let g = Grammar { aliases: &cfg.apps };
        g.parse_clause(text).or_else(|| lang::german_to_grammar(text).and_then(|t| g.parse_clause(&t)))
    }

    pub fn lang(&self) -> Lang {
        *self.lang.lock().unwrap()
    }

    /// Record how long a stage took (shown with `--timings`).
    fn mark(&self, stage: impl Into<String>, since: std::time::Instant) {
        let ms = since.elapsed().as_secs_f64() * 1000.0;
        tracing::debug!("timing {:.1} ms", ms);
        self.timings.lock().unwrap().push((stage.into(), ms));
    }

    pub fn take_timings(&self) -> Vec<(String, f64)> {
        std::mem::take(&mut *self.timings.lock().unwrap())
    }

    /// Where a request would go, without running anything: `grammar:<tools>`,
    /// `macro`, `chat`, `unclear` or `planner`. For `handsfree eval`.
    pub async fn classify(&self, text: &str) -> String {
        *self.lang.lock().unwrap() = Lang::for_turn(&self.config().voice.language, text);
        let cfg = self.config();
        let norm = grammar::clean(text).to_lowercase();
        if cfg.macros.iter().any(|m| m.phrases.iter().any(|p| grammar::clean(p).to_lowercase() == norm)) {
            return "macro".into();
        }
        let g = Grammar { aliases: &cfg.apps };
        let parsed = g.parse(text).or_else(|| lang::german_to_grammar(text).and_then(|t| g.parse(&t)));
        if let Some(steps) = parsed {
            return format!("grammar:{}", steps.iter().map(|s| s.tool.as_str()).collect::<Vec<_>>().join("+"));
        }
        if let Some((score, _)) = self.best_macro(text).await {
            if score >= 0.86 {
                return "macro".into();
            }
        }
        match self.route(text).await {
            Some((c, conf)) if conf >= cfg.policy.confidence && (c == "chat" || c == "unclear") => c,
            _ => "planner".into(),
        }
    }

    /// Look at the browser page and tell the kernel this is the current snapshot.
    async fn observe(&self) -> Result<String> {
        let t = std::time::Instant::now();
        let (id, text) = self.browse.look().await?;
        self.gate.feed(KEvent::Observe { snapshot: id });
        self.mark("browser look", t);
        Ok(text)
    }

    pub async fn stop_all(&self) {
        self.halt(true).await
    }

    /// Stop on the way out: the home robots too, but only if this agent gave
    /// them work. A second agent quitting mustn't freeze another one's errand.
    pub async fn stop_on_exit(&self) {
        self.halt(self.robot_used.load(Ordering::SeqCst)).await
    }

    async fn halt(&self, robots: bool) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.stop_signal.notify_waiters();
        self.bus.send(Event::Stopped);
        self.gate.feed(KEvent::Stop);
        self.speaker.stop().await;
        self.decline_all();
        // "Stop" is also the home robots' emergency stop: they hold still,
        // and moving doors and blinds stop where they are.
        if robots {
            let robot = self.config().robot.clone();
            tokio::spawn(async move {
                let _ = robot::stop_all(&robot).await;
            });
        }
        self.bus.state("idle");
    }

    fn cancelled(&self, gen: u64) -> bool {
        self.generation.load(Ordering::SeqCst) != gen
    }

    /// Run a model call, but give up as soon as "stop" is used, instead of
    /// waiting for a slow model to finish an answer nobody wants any more.
    /// Dropping the request closes the connection; nothing has acted yet.
    async fn model<T>(&self, call: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        let gen = self.generation.load(Ordering::SeqCst);
        let stopped = async {
            loop {
                let woken = self.stop_signal.notified();
                tokio::pin!(woken);
                woken.as_mut().enable();
                if self.cancelled(gen) {
                    return;
                }
                woken.await;
            }
        };
        tokio::select! {
            r = call => r,
            _ = stopped => Err(anyhow!(STOPPED)),
        }
    }

    // ----- speaking -----

    pub async fn say(&self, text: &str) {
        let text = speech::speakable(text);
        if text.is_empty() {
            return;
        }
        *self.last_said.lock().unwrap() = text.clone();
        self.bus.send(Event::Say { text: text.clone() });
        self.bus.state("speaking");
        self.speaker.say_in(&text, self.lang() == Lang::De).await;
    }

    async fn announce(&self, text: &str) {
        let cfg = self.config();
        if !cfg.accessibility.announce_actions {
            self.bus.send(Event::Say { text: text.to_string() });
            return;
        }
        if cfg.accessibility.verbosity == "brief" {
            self.say(&speech::brief(text)).await;
        } else {
            self.say(text).await;
        }
    }

    // ----- the cascade -----

    /// "Auto mode for this task / for 10 minutes / off". For this task, it
    /// also approves the action waiting now (a T3 action still needs a key).
    async fn auto_mode(self: &Arc<Self>, ask: AutoAsk, source: Source) {
        let event = match ask {
            AutoAsk::ForTask => KEvent::AutoMode { on: true, scope: AutoScope::Task },
            AutoAsk::ForMinutes(m) => KEvent::AutoMode { on: true, scope: AutoScope::ForMs(m * 60_000) },
            AutoAsk::Off => KEvent::AutoMode { on: false, scope: AutoScope::Task },
        };
        let fx = self.gate.feed(event);
        if fx.iter().any(|f| matches!(f, Effect::Reject { .. })) {
            if !self.gate.in_task() {
                *self.lang.lock().unwrap() = Lang::for_turn(&self.config().voice.language, &format!("{ask:?}"));
            }
            self.say(&lang::say(self.lang(), Phrase::AutoNeedsTask)).await;
            return;
        }
        let Some(prompt) = fx.iter().find_map(|f| match f {
            Effect::AskAutoConfirm { text, .. } => Some(text.clone()),
            _ => None,
        }) else {
            // Turning it off: just say so.
            self.speak_announcements(&fx).await;
            return;
        };
        // The request is only an offer. It needs a second, explicit
        // confirmation: Enter, a click, or the exact phrase "confirm auto mode".
        let (tx, rx) = oneshot::channel();
        if let Some(old) = self.auto_offer.lock().unwrap().replace(tx) {
            let _ = old.send(None);
        }
        let _ = source;
        self.say(&lang::kernel_announcement(self.lang(), &prompt)).await;
        let answer = match tokio::time::timeout(Duration::from_millis(kernel::AUTO_OFFER_MS), rx).await {
            Ok(Ok(a)) => a,
            _ => None,
        };
        self.auto_offer.lock().unwrap().take();
        let Some(via) = answer else {
            self.say(&lang::say(self.lang(), Phrase::AutoNotOn)).await;
            return;
        };
        let fx = self.gate.feed(KEvent::AutoConfirm { via });
        if let Some(Effect::Reject { .. }) = fx.first() {
            self.say(&lang::say(self.lang(), Phrase::AutoNotOn)).await;
            return;
        }
        // A T2 action that was waiting is released by the grant: let it run.
        let released = fx.iter().any(|f| matches!(f, Effect::Execute { .. }));
        self.speak_announcements(&fx).await;
        if released {
            if let Some(p) = self.pending.lock().unwrap().take() {
                self.bus.send(Event::ConfirmDone { id: p.id, approved: true });
                let _ = p.tx.send(Answer::Released);
            }
        }
    }

    async fn speak_announcements(&self, fx: &[Effect]) {
        for f in fx {
            if let Effect::Announce { text } = f {
                self.say(&lang::kernel_announcement(self.lang(), text)).await;
            }
        }
    }

    async fn handle(self: &Arc<Self>, text: String) {
        let gen = self.generation.load(Ordering::SeqCst);
        self.bus.send(Event::Heard { text: text.clone() });
        self.bus.state("thinking");
        *self.lang.lock().unwrap() = Lang::for_turn(&self.config().voice.language, &text);
        let task = self.task_seq.fetch_add(1, Ordering::SeqCst);
        self.gate.feed(KEvent::TaskStart { task, text: text.clone() });
        let auto_yes = self.auto_yes.load(Ordering::SeqCst);
        if auto_yes {
            // Scripted runs: the `--yes` flag the user typed is the confirmation.
            // Logged as auto mode; T3 still asks.
            self.gate.feed(KEvent::AutoMode { on: true, scope: AutoScope::Task });
            self.gate.feed(KEvent::AutoConfirm { via: Via::Key });
        }
        self.timings.lock().unwrap().clear();
        let started = std::time::Instant::now();
        let outcome = self.handle_inner(&text, gen).await;
        self.mark("total", started);
        if self.touched_files.swap(false, Ordering::SeqCst) {
            self.gate.feed(KEvent::Artifacts { hashes: self.workspace.hashes() });
        }
        let end = self.gate.feed(KEvent::TaskEnd { task });
        if let Some(head) = self.gate.head() {
            crate::term::line(&format!("  transcript head {}", &head[..16.min(head.len())]));
        }
        if self.timings_on.load(Ordering::SeqCst) {
            for (stage, ms) in self.take_timings() {
                crate::term::line(&format!("  {ms:>9.1} ms  {stage}"));
            }
        }
        if !auto_yes {
            self.speak_announcements(&end).await;
        }
        let (route, summary) = match outcome {
            Ok(v) => v,
            // Stopped on purpose: nothing to apologise for.
            Err(_) if self.cancelled(gen) => ("stopped".to_string(), "Stopped.".to_string()),
            Err(e) => {
                let msg = friendly(&e);
                self.say(&msg).await;
                ("error".to_string(), msg)
            }
        };
        self.memory.log_history(&text, &route, &summary);
        // which path answered (grammar, macro, chat~0.93, planner...): the home viewer shows it
        self.bus.send(Event::Log { text: format!("route {route}") });
        self.bus.state("idle");
    }

    async fn handle_inner(self: &Arc<Self>, text: &str, gen: u64) -> Result<(String, String)> {
        let cfg = self.config();
        let norm = grammar::clean(text).to_lowercase();

        if let Some(m) = cfg.macros.iter().find(|m| m.phrases.iter().any(|p| grammar::clean(p).to_lowercase() == norm)) {
            let out = self.run_steps(m.steps.clone(), gen, true).await?;
            return Ok(("macro".into(), out));
        }

        let t_grammar = std::time::Instant::now();
        let grammar = Grammar { aliases: &cfg.apps };
        let parsed = grammar.parse(text).or_else(|| {
            // German commands take the same instant path, rewritten to the grammar's phrasing.
            (self.lang() == Lang::De).then(|| lang::german_to_grammar(text)).flatten().and_then(|t| grammar.parse(&t))
        });
        self.mark("grammar", t_grammar);
        if let Some(steps) = parsed {
            let out = self.run_steps(steps, gen, true).await?;
            return Ok(("grammar".into(), out));
        }

        if let Some((score, idx)) = self.best_macro(text).await {
            if score >= 0.86 {
                if let Some(m) = cfg.macros.get(idx) {
                    let out = self.run_steps(m.steps.clone(), gen, true).await?;
                    return Ok((format!("macro~{score:.2}"), out));
                }
            }
        }

        if self.backend.info.is_none() || !self.backend.available.planner {
            let hint = if self.backend.info.is_none() {
                "I can only do simple commands right now because no AI model server is running. Say help to hear them."
            } else {
                "I didn't understand that, and the planning model isn't available. Say help to hear what I can do."
            };
            self.say(hint).await;
            return Ok(("unknown".into(), hint.into()));
        }

        let t_route = std::time::Instant::now();
        let route_fut = async {
            let r = self.route(text).await;
            self.mark("router", t_route);
            r
        };
        let (routed, prep) = tokio::join!(route_fut, self.plan_prep(text));
        if let Some((choice, conf)) = routed {
            if conf >= cfg.policy.confidence {
                match choice.as_str() {
                    "chat" => {
                        self.bus.state("thinking");
                        let a = self.answer(text, None).await?;
                        self.say(&a).await;
                        return Ok((format!("chat~{conf:.2}"), a));
                    }
                    "unclear" => {
                        let a = "Sorry, I didn't catch that. Could you say it again?";
                        self.say(a).await;
                        return Ok((format!("unclear~{conf:.2}"), a.into()));
                    }
                    _ => {}
                }
            }
        }
        let out = self.plan(text, gen, Some(prep)).await?;
        self.say(&out).await;
        Ok(("planner".into(), out))
    }

    async fn run_steps(self: &Arc<Self>, steps: Vec<Step>, gen: u64, speak: bool) -> Result<String> {
        let mut ctx = Ctx::default();
        // "open the pad and explain this": look at the screen before the pad covers it.
        let explain_at = steps.iter().position(|s| s.tool == "explain_this");
        if let Some(i) = explain_at {
            if steps[..i].iter().any(|s| s.tool == "pad_open") {
                self.prefetch(&mut ctx).await;
            }
        }
        let mut said = Vec::new();
        let mut acted = false;
        let n = steps.len();
        for (i, step) in steps.into_iter().enumerate() {
            if self.cancelled(gen) {
                break;
            }
            let tool = step.tool.clone();
            if hands::catalog::find(&tool).is_some_and(|t| t.tier >= Tier::T1) {
                acted = true;
            }
            let mut out = self.run_tool(&step, &mut ctx, gen).await?;
            if ctx.declined {
                break;
            }
            // Opening a page: say which page; the field list is for the planner.
            if tool == "browser_open" {
                out = out.lines().next().unwrap_or("").to_string();
            }
            if speak && !out.is_empty() {
                let tier = tools::tier_for(&tool, &step.args, &self.config());
                if tier == Tier::T0 { self.say(&out).await } else { self.announce(&out).await }
            }
            said.push(out);
            if i + 1 < n {
                let pause = match tool.as_str() {
                    "open_app" | "open_url" | "pad_open" => 1500,
                    "switch_to_app" | "quit_app" => 600,
                    _ => 150,
                };
                if !self.dry_run {
                    tokio::time::sleep(Duration::from_millis(pause)).await;
                }
            }
        }
        if speak && acted && !self.dry_run && !self.cancelled(gen) && self.config().accessibility.describe_after_actions {
            if let Ok(o) = self.hands().call("active_window", &json!({})).await {
                self.say(&o.text).await;
            }
        }
        Ok(said.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" "))
    }

    /// Run one tool call through the policy gate. Returns text to speak
    /// (empty when the tool already spoke).
    async fn run_tool(self: &Arc<Self>, step: &Step, ctx: &mut Ctx, gen: u64) -> Result<String> {
        if step.tool == "browser_fill_form" {
            return Box::pin(self.fill_form(step, ctx, gen)).await;
        }
        if step.tool == "file_receipt" {
            return Box::pin(self.file_receipt(step, ctx, gen)).await;
        }
        // "Open the expense form" is the demo page, not a desktop app.
        if step.tool == "open_app" {
            let n = step.args.get("name").and_then(Value::as_str).unwrap_or("").to_lowercase();
            if matches!(n.trim_start_matches("the ").trim_start_matches("my "), "expense form" | "expense page" | "expense report" | "expenses form" | "spesenformular") {
                let s2 = Step { tool: "browser_open".into(), args: json!({"url": "expense form"}) };
                return Box::pin(self.run_tool(&s2, ctx, gen)).await;
            }
        }
        // "Click Save" while our browser shows a page with a Save button: use
        // the browser lane (structured, verified) instead of the desktop one.
        if step.tool == "click_element" {
            let name = step.args.get("name").and_then(Value::as_str).unwrap_or("");
            if !name.is_empty() && self.browse.current().is_some_and(|(_, snap)| snap.find_element(name).is_some()) {
                let s2 = Step { tool: "browser_click".into(), args: json!({"target": name}) };
                return Box::pin(self.run_tool(&s2, ctx, gen)).await;
            }
        }
        match self.run_tool_once(step, ctx, gen).await {
            // The page changed under a target: look again and try once more.
            Err(e) if e.downcast_ref::<StaleTarget>().is_some() => {
                self.observe().await?;
                self.run_tool_once(step, ctx, gen).await
            }
            r => r,
        }
    }

    /// The expense workflow as checked steps: read the receipt, fill the form,
    /// save, log the CSV row, file the receipt. The model is asked once, only
    /// to read the receipt; every step goes through the kernel on its own.
    async fn file_receipt(self: &Arc<Self>, step: &Step, ctx: &mut Ctx, gen: u64) -> Result<String> {
        let say = |en: &str, de: &str| if self.lang() == Lang::De { de.to_string() } else { en.to_string() };
        // 1. Which receipt.
        let path = match step.args.get("path").and_then(Value::as_str).map(str::trim).filter(|p| !p.is_empty()) {
            Some(p) => p.to_string(),
            None => {
                let listing = self.workspace.list("inbox")?;
                let first = listing.split_once(": ").map(|(_, f)| f.split(", ").find(|f| !f.ends_with('/')).unwrap_or("").to_string()).unwrap_or_default();
                if first.is_empty() {
                    return Ok(say("There's no receipt in the inbox.", "Im Eingang liegt kein Beleg."));
                }
                format!("inbox/{first}")
            }
        };
        let text = self.run_tool(&Step { tool: "read_file".into(), args: json!({"path": path}) }, ctx, gen).await?;
        // 2. Open the form (and look at it).
        self.run_tool(&Step { tool: "browser_open".into(), args: json!({"url": "expense form"}) }, ctx, gen).await?;
        let categories: Vec<String> = self
            .browse
            .current()
            .and_then(|(_, snap)| snap.find_element("Category").map(|e| e.options.clone()))
            .unwrap_or_default();
        // 3. Read the receipt. What it states outright is used as is; the
        //    model is asked (once, JSON only) only when something is missing.
        let stated = crate::receipt::fallback(&text, &categories);
        let mut from_model = None;
        if !stated.is_complete() && self.backend.available.planner && !self.dry_run {
            let t = std::time::Instant::now();
            let mut req = self.chat_request(&self.backend.models.planner, vec![ChatMessage::user(crate::receipt::prompt(&text, &categories))]);
            req.response_format = Some(json!({"type": "json_object"}));
            req.max_tokens = Some(250);
            req.temperature = Some(0.0);
            if let Ok(resp) = self.model(self.backend.client.chat(&req)).await {
                from_model = resp.first().and_then(|m| m.text()).and_then(|a| crate::receipt::parse(a, &categories));
            }
            self.mark("receipt model call", t);
        }
        let mut r = crate::receipt::merge(stated, from_model);
        if !categories.iter().any(|c| c == &r.category) {
            r.category = categories.iter().find(|c| c.as_str() == "Office supplies").cloned().unwrap_or_default();
        }
        if !r.is_usable() {
            return Ok(say("I couldn't read the merchant and total from that receipt.", "Ich konnte Händler und Betrag auf dem Beleg nicht lesen."));
        }
        if self.cancelled(gen) {
            return Ok(String::new());
        }
        // 4. Fill every field: one checked action each (values from the receipt ask first).
        let form = json!({"fields": [
            {"field": "Date", "value": r.date},
            {"field": "Amount", "value": r.amount},
            {"field": "Merchant", "value": r.merchant},
            {"field": "Category", "value": r.category},
            {"field": "Business purpose", "value": r.purpose},
            {"field": "Billable", "value": r.billable},
        ]});
        let filled = self.run_tool(&Step { tool: "browser_fill_form".into(), args: form }, ctx, gen).await?;
        if ctx.declined || self.cancelled(gen) {
            return Ok(say("Stopped. Nothing was saved.", "Abgebrochen. Nichts wurde gespeichert."));
        }
        // 5. Save (T2: asks first unless auto mode).
        let saved = self.run_tool(&Step { tool: "browser_click".into(), args: json!({"target": "Save expense"}) }, ctx, gen).await?;
        if ctx.declined || self.cancelled(gen) {
            return Ok(say("The form is filled but not saved.", "Das Formular ist ausgefüllt, aber nicht gespeichert."));
        }
        // 6. Log the row, 7. file the receipt.
        let logged = self.run_tool(&Step { tool: "append_csv".into(), args: json!({"file": crate::workspace::CSV, "row": r.row()}) }, ctx, gen).await?;
        if ctx.declined || self.cancelled(gen) {
            return Ok(say("Saved in the form, but not logged in expenses.csv.", "Im Formular gespeichert, aber nicht in expenses.csv eingetragen."));
        }
        let filed = self.run_tool(&Step { tool: "file_document".into(), args: json!({"path": path}) }, ctx, gen).await?;
        tracing::info!("file_receipt: {filled} | {saved} | {logged} | {filed}");
        Ok(say(
            &format!("Done: {} {} at {} on {}, saved in the form, logged in expenses.csv, and the receipt is filed.", r.amount, r.currency, r.merchant, r.date),
            &format!("Erledigt: {} {} bei {} am {}, im Formular gespeichert, in expenses.csv eingetragen und den Beleg abgelegt.", r.amount, r.currency, r.merchant, r.date),
        ))
    }

    /// The whole form in one planner call: one gated, read-back action per field.
    async fn fill_form(self: &Arc<Self>, step: &Step, ctx: &mut Ctx, gen: u64) -> Result<String> {
        if let Some(spec) = tools::find("browser_fill_form") {
            validate(&spec, &step.args)?;
        }
        if self.dry_run {
            return Ok(format!("(dry run) would fill {}", step.args["fields"]));
        }
        if self.browse.current().is_none() {
            self.observe().await?;
        }
        let fields = step.args["fields"].as_array().cloned().unwrap_or_default();
        let mut done = Vec::new();
        for f in fields {
            if self.cancelled(gen) || ctx.declined {
                break;
            }
            let field = f.get("field").cloned().unwrap_or(Value::Null);
            let value = f.get("value").cloned().unwrap_or(Value::Null);
            let role = self.browse.resolve(&field).map(|t| t.role).unwrap_or_default();
            let sub = match (role.as_str(), &value) {
                ("checkbox" | "switch" | "radio", v) => {
                    let on = match v {
                        Value::Bool(b) => *b,
                        Value::String(s) => matches!(s.trim().to_lowercase().as_str(), "true" | "yes" | "ja" | "on" | "x" | "1"),
                        _ => false,
                    };
                    Step { tool: "browser_check".into(), args: json!({"field": field, "checked": on}) }
                }
                ("combobox" | "listbox", v) => Step { tool: "browser_select".into(), args: json!({"field": field, "option": value_text(v)}) },
                (_, v) => Step { tool: "browser_fill".into(), args: json!({"field": field, "text": value_text(v)}) },
            };
            match self.run_tool(&sub, ctx, gen).await {
                Ok(t) if !t.is_empty() => done.push(t),
                Ok(_) => {}
                Err(e) => done.push(format!("{}: {}", value_text(&field), friendly(&e))),
            }
        }
        if ctx.declined {
            done.push("The user said no to the next field, so I stopped there.".into());
        }
        Ok(done.join(" "))
    }

    async fn run_tool_once(self: &Arc<Self>, step: &Step, ctx: &mut Ctx, gen: u64) -> Result<String> {
        let cfg = self.config();
        let tool = step.tool.as_str();
        let args = if step.args.is_null() { json!({}) } else { step.args.clone() };
        let tier = tools::tier_for(tool, &args, &cfg);
        let args_text = args.to_string();

        if let Some(spec) = tools::find(tool) {
            validate(&spec, &args)?;
        } else if !tools::META_TOOLS.contains(&tool) {
            bail!("I don't have a tool called {tool}");
        }

        // Actions on a page element: resolve it in the current snapshot. Its
        // role and label set the tier, and the label is read back.
        ctx.target = None;
        let mut shown = args.clone();
        let field_key = match tool {
            "browser_fill" | "browser_select" | "browser_check" => Some("field"),
            "browser_click" => Some("target"),
            _ => None,
        };
        if let Some(k) = field_key {
            if !self.dry_run {
                if self.browse.current().is_none() {
                    self.observe().await?;
                }
                let t = self.browse.resolve(&args[k])?;
                shown["name"] = json!(t.label);
                ctx.target = Some(t);
            } else {
                shown["name"] = args[k].clone();
            }
        }
        // A native field: look at the front window's fields first. The label
        // sets the tier and is read back; the window's snapshot id rides
        // along so a changed window fails closed, here and in the script.
        let mut args = args.clone();
        if tool == "set_field" && !self.dry_run {
            let out = self.hands().call("list_fields", &json!({})).await?;
            let data = out.data.unwrap_or_default();
            let snap = data.get("snapshot").and_then(Value::as_str).unwrap_or("").to_string();
            let f = native_field(data.get("fields").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]), &args["field"])?;
            let label = f.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let index = f.get("index").and_then(Value::as_u64).unwrap_or(0);
            self.gate.feed(KEvent::Observe { snapshot: snap.clone() });
            args["field"] = json!(index);
            args["snapshot"] = json!(snap);
            shown["name"] = json!(label);
            ctx.target = Some(kernel::Target {
                snapshot: snap,
                elem: index.to_string(),
                role: f.get("kind").and_then(Value::as_str).unwrap_or("text").to_string(),
                label,
            });
        }
        let args = &args;

        // One gate for every action: the kernel decides.
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let proposal = Proposal {
            id,
            tool: tool.to_string(),
            args: args.clone(),
            tier: gate::to_kernel_tier(tier),
            tainted: tainted(args, &ctx.untrusted),
            refusal: tools::refusal(tool, &shown),
            readback: lang::readback(self.lang(), tool, &shown, tools::readback(tool, &shown)),
            target: ctx.target.clone(),
        };
        // Report the tier the kernel applies (target and tainted text included).
        let tier = match proposal.effective_tier() {
            kernel::Tier::T0 => Tier::T0,
            kernel::Tier::T1 => Tier::T1,
            kernel::Tier::T2 => Tier::T2,
            kernel::Tier::T3 => Tier::T3,
        };
        let mut fx = self.gate.feed(KEvent::Propose(proposal));
        if fx.iter().any(|f| matches!(f, Effect::Stale { .. })) {
            return Err(StaleTarget.into());
        }
        self.speak_announcements(&fx).await;
        let mut decision = "allowed";
        if let Some((digest, readback, ktier, needs_key)) = fx.iter().find_map(|f| match f {
            Effect::AskApproval { digest, readback, tier, needs_key, .. } => Some((digest.clone(), readback.clone(), *tier, *needs_key)),
            _ => None,
        }) {
            match self.confirm(&readback, ktier, needs_key).await {
                Answer::Yes(via) => {
                    fx = self.gate.feed(KEvent::Approve { digest, via });
                    if fx.iter().any(|f| matches!(f, Effect::Stale { .. })) {
                        return Err(StaleTarget.into());
                    }
                    decision = "confirmed";
                }
                Answer::Released => {
                    // The kernel executed it when auto mode was confirmed.
                    fx = vec![Effect::Execute { id, tool: tool.to_string(), args: args.clone(), digest, announce: true }];
                    decision = "auto mode";
                }
                Answer::No => {
                    self.gate.feed(KEvent::Decline { digest });
                    let _ = self.memory.audit(tool, &args_text, &format!("{tier:?}"), "declined", "");
                    ctx.declined = true;
                    return Ok(String::new());
                }
            }
        }
        if let Some(reason) = fx.iter().find_map(|f| match f {
            Effect::Refuse { reason, .. } | Effect::Reject { reason } => Some(reason.clone()),
            _ => None,
        }) {
            let _ = self.memory.audit(tool, &args_text, &format!("{tier:?}"), "refused", &reason);
            self.bus.send(Event::Action { tool: tool.into(), args: args.clone(), tier, ok: false, result: reason.clone() });
            bail!(reason);
        }
        if !fx.iter().any(|f| matches!(f, Effect::Execute { .. })) {
            // Nothing allowed it to run (should not happen): fail closed.
            bail!("that action wasn't allowed to run");
        }

        self.bus.state("working");
        let started = std::time::Instant::now();
        ctx.verified = None;
        let result = self.exec(tool, args, ctx, gen).await;
        let (ok, text) = match &result {
            Ok(t) => (true, t.clone()),
            Err(e) => (false, friendly(e)),
        };
        self.mark(format!("tool {tool}"), started);
        let verified = ctx.verified.take();
        self.gate.feed(KEvent::Result { id, ok, output: text.clone(), verified });
        // What a tool read from a file, page or screen is data, not the user's words.
        if ok && matches!(tool, "read_file" | "browser_read" | "browser_look" | "read_selection" | "read_clipboard" | "describe_screen" | "list_elements" | "babycam_check") {
            ctx.untrusted.push(text.to_lowercase());
        }
        if ok && matches!(tool, "append_csv" | "file_document") {
            self.touched_files.store(true, Ordering::SeqCst);
        }
        let result = match (result, verified) {
            // (a robot's own words already say what went wrong)
            (Ok(t), Some(false)) if !robot::is_tool(tool) => Ok(format!("{t} (The read-back didn't match: check this field.)")),
            (r, _) => r,
        };
        let _ = self.memory.audit(tool, &args_text, &format!("{tier:?}"), decision, &text);
        self.bus.send(Event::Action { tool: tool.into(), args: args.clone(), tier, ok, result: text.clone() });
        result
    }

    async fn exec(self: &Arc<Self>, tool: &str, args: &Value, ctx: &mut Ctx, gen: u64) -> Result<String> {
        let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        match tool {
            "stop" => {
                self.stop_all().await;
                Ok(String::new())
            }
            "repeat" => {
                let last = self.last_said.lock().unwrap().clone();
                Ok(if last.is_empty() { "I haven't said anything yet.".into() } else { last })
            }
            "help" => Ok(HELP.into()),
            "set_voice" => self.set_voice(&s("speed"), &s("verbosity")),
            "open_panel" => {
                self.show("settings")?;
                Ok("Opened settings.".into())
            }
            "pad_open" => {
                self.open_pad().await?;
                ctx.pad_opened = true;
                Ok("The drawing pad is open.".into())
            }
            "pad_clear" => {
                self.bus.send(Event::PadClear);
                Ok("Cleared the pad.".into())
            }
            "pad_explain" => {
                self.explain_topic(&s("topic"), true, gen).await?;
                Ok(String::new())
            }
            "explain" => {
                let visual = ctx.pad_opened || self.pad_clients.load(Ordering::SeqCst) > 0;
                self.explain_topic(&s("topic"), visual, gen).await?;
                Ok(String::new())
            }
            "explain_this" => {
                self.explain_this(&s("question"), ctx, gen).await?;
                Ok(String::new())
            }
            "describe_screen" => self.describe_screen().await,
            t if robot::is_tool(t) => self.robot_tool(t, args, ctx).await,
            "babycam_open" => self.babycam_open().await,
            "babycam_check" => self.babycam_check().await,
            "babycam_stop" => {
                let was = self.babycam.stop();
                self.bus.send(Event::BabycamWatch { on: false, model: String::new() });
                Ok(match (self.lang(), was) {
                    (Lang::De, true) => "Ich beobachte die Babykamera nicht mehr.",
                    (Lang::De, false) => "Ich habe die Babykamera nicht beobachtet.",
                    (Lang::En, true) => "I've stopped watching the baby cam.",
                    (Lang::En, false) => "I wasn't watching the baby cam.",
                }
                .into())
            }
            t if t.starts_with("browser_") && self.dry_run => Ok(format!("(dry run) {}", tools::readback(t, args))),
            "browser_open" => {
                let u = s("url");
                let url = match u.to_lowercase().trim_start_matches("the ") {
                    "demo" | "expense form" | "expense page" | "expenses" | "expense report" | "spesenformular" | "formular" => self.workspace.demo_url(),
                    _ => u,
                };
                let out = self.browse.open(&url).await?;
                // Look right away: the planner needs the fields, and the kernel the snapshot.
                let page = self.observe().await?;
                ctx.untrusted.push(page.to_lowercase());
                Ok(format!("{out}\n{page}"))
            }
            "browser_look" => self.observe().await,
            "browser_read" => self.browse.read().await,
            "browser_press" => self.browse.press(&s("key")).await,
            "browser_fill" | "browser_select" | "browser_check" | "browser_click" => {
                let t = ctx.target.clone().ok_or_else(|| anyhow!("look at the page first"))?;
                let w = match tool {
                    "browser_fill" => self.browse.fill(&t, &s("text")).await?,
                    "browser_select" => self.browse.select(&t, &s("option")).await?,
                    "browser_check" => self.browse.check(&t, args.get("checked").and_then(Value::as_bool).unwrap_or(true)).await?,
                    _ => self.browse.click(&t).await?,
                };
                ctx.verified = w.verified;
                Ok(w.text)
            }
            "workspace_list" => self.workspace.list(&s("folder")),
            "read_file" => self.workspace.read(&s("path")),
            "append_csv" | "file_document" if self.dry_run => Ok(format!("(dry run) {}", tools::readback(tool, args))),
            "append_csv" => {
                let file = if s("file").is_empty() { crate::workspace::CSV.to_string() } else { s("file") };
                let r = self.workspace.append_csv(&file, &args["row"])?;
                ctx.verified = Some(true);
                Ok(r)
            }
            "file_document" => self.workspace.file_doc(&s("path")),
            "remember" => {
                let text = s("text");
                let model = self.backend.models.embed.clone().filter(|_| self.backend.available.embed);
                let v = match &model {
                    Some(_) => self.embed_one(&text).await.ok(),
                    None => None,
                };
                self.memory.add_fact(&text, model.as_deref().filter(|_| v.is_some()), v.as_deref())?;
                Ok("Okay, I'll remember that.".into())
            }
            "recall" => {
                let q = s("query");
                let hits = self.facts_for(&q, 2).await;
                match hits.first() {
                    Some((score, fact)) if *score >= 0.3 => Ok(format!("You told me: {fact}")),
                    _ => Ok(format!("I don't have anything saved about {q}.")),
                }
            }
            _ => {
                let out = self.hands().call(tool, args).await?;
                if tool == "set_field" {
                    ctx.verified = out.data.as_ref().and_then(|d| d.get("ok")).and_then(Value::as_bool);
                }
                if let Some(img) = out.image {
                    ctx.screen = Some(img);
                }
                Ok(out.text)
            }
        }
    }

    fn set_voice(&self, speed: &str, verbosity: &str) -> Result<String> {
        let mut cfg = self.config();
        let mut said = Vec::new();
        match speed {
            "slower" => {
                cfg.voice.speed = (cfg.voice.speed * 0.85).max(0.5);
                said.push("I'll speak slower.");
            }
            "faster" => {
                cfg.voice.speed = (cfg.voice.speed * 1.15).min(2.0);
                said.push("I'll speak faster.");
            }
            "normal" => {
                cfg.voice.speed = 1.0;
                said.push("Back to normal speed.");
            }
            _ => {}
        }
        if ["brief", "normal", "detailed"].contains(&verbosity) {
            cfg.accessibility.verbosity = verbosity.to_string();
            said.push(match verbosity {
                "brief" => "I'll keep it short.",
                "detailed" => "I'll give more detail.",
                _ => "Normal detail.",
            });
        }
        self.update_config(cfg)?;
        Ok(if said.is_empty() { "Okay.".into() } else { said.join(" ") })
    }

    // ----- confirmation -----

    /// Read the action back and wait for an answer. `Some(how)` = approved.
    async fn confirm(&self, what: &str, tier: kernel::Tier, needs_key: bool) -> Answer {
        let tier = match tier {
            kernel::Tier::T0 => Tier::T0,
            kernel::Tier::T1 => Tier::T1,
            kernel::Tier::T2 => Tier::T2,
            kernel::Tier::T3 => Tier::T3,
        };
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        *self.pending.lock().unwrap() = Some(Pending { id, needs_key, tx });
        let prompt = if needs_key {
            lang::say(self.lang(), Phrase::ConfirmKey(what))
        } else {
            lang::say(self.lang(), Phrase::ConfirmVoice(what))
        };
        self.bus.send(Event::Confirm { id, prompt: prompt.clone(), tier, needs_key });
        self.say(&prompt).await;
        self.bus.state("confirm");
        let answer = match tokio::time::timeout(Duration::from_secs(60), rx).await {
            Ok(Ok(a)) => a,
            _ => Answer::No,
        };
        {
            let mut p = self.pending.lock().unwrap();
            if p.as_ref().is_some_and(|p| p.id == id) {
                p.take();
                self.bus.send(Event::ConfirmDone { id, approved: false });
            }
        }
        if answer == Answer::No {
            self.say(&lang::say(self.lang(), Phrase::Cancelled)).await;
        }
        answer
    }

    // ----- routing, retrieval and planning -----

    /// Stage 1: a decision model answers "act, chat or unclear?" without
    /// generating text (`/v1/systemone`; d3 on the NPU takes ~0.4 s).
    async fn route(&self, text: &str) -> Option<(String, f64)> {
        if !self.backend.available.decision {
            return None;
        }
        let model = self.backend.models.decision.as_deref()?;
        let q = json!({"route": {
            "type": "choice",
            "instructions": "What does the user want from their computer assistant?",
            "criteria": {"act": "do something on the computer", "chat": "an answer or a conversation", "unclear": "unclear or not a request"}
        }});
        match self.model(self.backend.client.systemone(model, &format!("The user said: \"{text}\""), q)).await {
            Ok(r) => {
                let a = r.answers.get("route")?;
                Some((a.choice.clone()?, a.confidence.unwrap_or(0.0)))
            }
            Err(e) => {
                tracing::warn!("router failed, using the planner: {e:#}");
                None
            }
        }
    }

    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let model = self.backend.models.embed.clone().ok_or_else(|| anyhow!("no embedding model"))?;
        if let Some(v) = self.memory.cached_embedding(&model, text) {
            return Ok(v);
        }
        let v = self.backend.embed(&[text.to_string()]).await?.into_iter().next().ok_or_else(|| anyhow!("empty embedding"))?;
        self.memory.store_embedding(&model, text, &v);
        Ok(v)
    }

    /// Embed every tool and macro phrase once (cached in SQLite across runs).
    pub async fn build_index(&self) -> Result<usize> {
        if !self.backend.available.embed {
            return Ok(0);
        }
        let mut items: Vec<(String, String)> = tools::all_tools().iter().map(|t| (format!("tool:{}", t.name), t.retrieval_text())).collect();
        for (i, m) in self.config().macros.iter().enumerate() {
            for p in &m.phrases {
                items.push((format!("macro:{i}"), p.clone()));
            }
        }
        let mut index = Vec::new();
        for (key, text) in items {
            match self.embed_one(&text).await {
                Ok(v) => index.push((key, v)),
                Err(e) => {
                    tracing::warn!("embedding failed, tool search falls back to all tools: {e:#}");
                    return Ok(0);
                }
            }
        }
        let n = index.len();
        *self.index.write().unwrap() = index;
        Ok(n)
    }

    async fn ranked(&self, text: &str, prefix: &str) -> Vec<(f32, String)> {
        if self.index.read().unwrap().is_empty() {
            return vec![];
        }
        let Ok(q) = self.embed_one(text).await else { return vec![] };
        let index = self.index.read().unwrap();
        let mut v: Vec<(f32, String)> = index
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, e)| (cosine(&q, e), k[prefix.len()..].to_string()))
            .collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v
    }

    async fn best_macro(&self, text: &str) -> Option<(f32, usize)> {
        self.ranked(text, "macro:").await.into_iter().next().and_then(|(s, k)| k.parse().ok().map(|i| (s, i)))
    }

    /// The planner sees the most relevant hands tools plus the agent's own
    /// (which include the whole browser and workspace lanes). Also returns a
    /// fast-path tool when one desktop action clearly matches.
    async fn select_tools(&self, text: &str) -> (Vec<ToolSpec>, Option<ToolSpec>) {
        let ranked = self.ranked(text, "tool:").await;
        let fast = match ranked.as_slice() {
            [(a, name), (b, _), ..] if *a >= FAST_PATH_SCORE && a - b >= FAST_PATH_MARGIN => {
                hands::catalog::find(name).filter(|t| t.domain != "browser")
            }
            _ => None,
        };
        (self.tools_from(ranked), fast)
    }

    fn tools_from(&self, ranked: Vec<(f32, String)>) -> Vec<ToolSpec> {
        let all = tools::all_tools();
        if ranked.is_empty() {
            return all;
        }
        let agent: Vec<&str> = tools::agent_tools().iter().map(|t| t.name).collect();
        let top: Vec<String> = ranked.into_iter().filter(|(_, n)| !agent.contains(&n.as_str())).take(8).map(|(_, n)| n).collect();
        all.into_iter().filter(|t| agent.contains(&t.name) || top.iter().any(|n| n == t.name)).collect()
    }

    async fn facts_for(&self, q: &str, k: usize) -> Vec<(f32, String)> {
        let model = self.backend.models.embed.clone().filter(|_| self.backend.available.embed);
        let qv = match &model {
            Some(_) => self.embed_one(q).await.ok(),
            None => None,
        };
        self.memory.search_facts(q, model.as_deref(), qv.as_deref(), k)
    }

    pub(crate) fn chat_request(&self, model: &str, messages: Vec<ChatMessage>) -> ChatRequest {
        ChatRequest {
            model: model.to_string(),
            messages,
            temperature: Some(0.2),
            max_tokens: Some(900),
            enable_thinking: if self.backend.is_lemonade() { Some(false) } else { None },
            ..Default::default()
        }
    }

    /// Reply style plus the turn's language.
    fn style_and_lang(&self) -> String {
        let lang = match self.lang() {
            Lang::De => "The user is speaking German: always reply in German (Deutsch), even when tool results are in English.",
            Lang::En => "Reply in English.",
        };
        format!("{} {lang}", self.style())
    }

    fn style(&self) -> &'static str {
        match self.config().accessibility.verbosity.as_str() {
            "brief" => "Reply in one short sentence.",
            "detailed" => "Reply in up to five short sentences.",
            _ => "Reply in one to three short sentences.",
        }
    }

    async fn answer(&self, text: &str, context: Option<&str>) -> Result<String> {
        let facts = self.facts_for(text, 3).await;
        let facts: Vec<String> = facts.into_iter().filter(|(s, _)| *s >= 0.3).map(|(_, f)| f).collect();
        let mut sys = format!(
            "You are Handsfree, a friendly voice assistant that runs entirely on this computer. {} \
             Your reply is read aloud: plain words, no markdown, no lists, no emojis.",
            self.style_and_lang()
        );
        if !facts.is_empty() {
            sys.push_str(&format!(" Things the user asked you to remember: {}.", facts.join("; ")));
        }
        if let Some(c) = context {
            sys.push_str(&format!(" Context: {c}"));
        }
        let mut messages = vec![ChatMessage::system(sys)];
        for (u, route, r) in self.memory.recent_history(3) {
            if route != "error" && !r.is_empty() {
                messages.push(ChatMessage::user(u));
                messages.push(ChatMessage::assistant(r));
            }
        }
        messages.push(ChatMessage::user(text));
        let req = self.chat_request(&self.backend.models.planner, messages);
        let resp = self.model(self.backend.client.chat(&req)).await?;
        Ok(explain::strip_think(resp.first().and_then(|m| m.text()).unwrap_or("")))
    }

    /// Stage 2: the planner calls tools one at a time until it can answer.
    /// What the planner needs before its first call. Independent lookups run
    /// at the same time (and at the same time as the router).
    async fn plan_prep(&self, text: &str) -> Prep {
        let t0 = std::time::Instant::now();
        let front_fut = async {
            if self.dry_run {
                "unknown".to_string()
            } else {
                self.hands().call("active_window", &json!({})).await.map(|o| o.text).unwrap_or_else(|_| "unknown".into())
            }
        };
        let ((specs, fast), front, facts) = tokio::join!(self.select_tools(text), front_fut, self.facts_for(text, 3));
        self.mark("planner prep (tools, window, memory)", t0);
        Prep { specs, fast, front, facts }
    }

    async fn plan(self: &Arc<Self>, text: &str, gen: u64, prep: Option<Prep>) -> Result<String> {
        let cfg = self.config();
        let Prep { specs, fast, front, facts } = match prep {
            Some(p) => p,
            None => self.plan_prep(text).await,
        };
        let names: Vec<&str> = specs.iter().map(|t| t.name).collect();
        let facts: Vec<String> = facts.into_iter().filter(|(s, _)| *s >= 0.3).map(|(_, f)| f).collect();
        let page = self.browse.current().map(|(_, snap)| format!("{} <{}>", snap.title, snap.url));
        let inbox = self.workspace.list("inbox").ok();
        let os = match hands::Os::current() {
            hands::Os::Windows => "Windows",
            hands::Os::MacOs => "macOS",
            hands::Os::Other => "Linux",
        };
        let mut sys = format!(
            "You are Handsfree, a voice assistant that operates this {os} computer for the user. Many users are blind, \
have low vision, or cannot use a mouse or keyboard, so you act for them.\n\
- Use the tools to do what the user asks. Read each result before deciding the next step.\n\
- Prefer direct tools (open_app, click_element, type_text, press_keys, shortcut) over explaining how.\n\
- For web pages and forms use the browser tools: browser_open shows the page's numbered fields; fill a whole form with ONE browser_fill_form call, then click its save button. The expense form opens with browser_open url \"expense form\".\n\
- To file a receipt in the expense form, call file_receipt (it does every step, checked).\n\
- Files live in the workspace folder (inbox/ has new receipts). read_file reads one; append_csv logs a row in expenses.csv; file_document files a receipt.\n\
- To find out what is on screen, call list_elements or describe_screen.\n\
- Never type passwords, card numbers or other secrets, and never press buttons that pay, buy or move money: tell the user to do that part.\n\
- If the request is unclear, ask one short question instead of guessing.\n\
- When finished, reply with what you did. {} Plain words only: it is read aloud.\n\
Current app: {front}.",
            self.style_and_lang()
        );
        if !facts.is_empty() {
            sys.push_str(&format!("\nThings the user asked you to remember: {}.", facts.join("; ")));
        }
        if let Some(p) = page {
            sys.push_str(&format!("\nOpen browser page: {p}."));
        }
        if let Some(i) = inbox {
            sys.push_str(&format!("\nWorkspace {i}."));
        }
        let tools_json: Vec<Value> = specs.iter().map(|t| t.openai()).collect();
        let mut messages = vec![ChatMessage::system(sys), ChatMessage::user(text)];
        let mut ctx = Ctx::default();
        // Fast path: when one desktop action clearly matches, the first call
        // offers only that tool (a much shorter prompt). If the model wants
        // anything else, the step is redone with the full list.
        let mut fast = fast.map(|t| (t.name, vec![t.openai()]));
        for _ in 0..cfg.policy.max_steps.max(1).max(10) {
            if self.cancelled(gen) {
                return Ok(String::new());
            }
            self.bus.state("thinking");
            let mut req = self.chat_request(&self.backend.models.planner, messages.clone());
            req.tool_choice = Some("auto".into());
            let mut msg = None;
            if let Some((only, one)) = fast.take() {
                req.tools = one;
                let t_model = std::time::Instant::now();
                let resp = self.model(self.backend.client.chat(&req)).await?;
                self.mark(format!("planner model call (fast path: {only})"), t_model);
                let m = resp.first().cloned();
                let calls_only = m.as_ref().and_then(|m| m.tool_calls.as_ref()).is_some_and(|c| !c.is_empty() && c.iter().all(|c| c.function.name == only));
                if calls_only {
                    msg = m;
                }
            }
            let msg = match msg {
                Some(m) => m,
                None => {
                    req.tools = tools_json.clone();
                    let t_model = std::time::Instant::now();
                    let resp = self.model(self.backend.client.chat(&req)).await?;
                    self.mark("planner model call", t_model);
                    resp.first().cloned().ok_or_else(|| anyhow!("the planner returned nothing"))?
                }
            };
            let mut calls: Vec<(String, String, Value)> = msg
                .tool_calls
                .clone()
                .unwrap_or_default()
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let id = if c.id.is_empty() { format!("call_{i}") } else { c.id.clone() };
                    let args = c.function.args().unwrap_or_else(|_| json!({}));
                    (id, c.function.name, args)
                })
                .collect();
            let mut assistant = msg.clone();
            if calls.is_empty() {
                // Some small models write the call as JSON text instead.
                if let Some((name, args)) = text_tool_call(msg.text().unwrap_or(""), &names) {
                    calls.push(("call_0".into(), name.clone(), args.clone()));
                    assistant = ChatMessage {
                        role: "assistant".into(),
                        content: None,
                        tool_calls: Some(vec![lemonade::ToolCall {
                            id: "call_0".into(),
                            kind: "function".into(),
                            function: lemonade::FunctionCall { name, arguments: Value::String(args.to_string()) },
                        }]),
                        tool_call_id: None,
                    };
                }
            }
            if calls.is_empty() {
                return Ok(explain::strip_think(msg.text().unwrap_or("")));
            }
            messages.push(assistant);
            for (id, name, args) in calls {
                let result = if !names.contains(&name.as_str()) {
                    format!("error: there is no tool named {name}")
                } else {
                    ctx.declined = false;
                    match self.run_tool(&Step { tool: name.clone(), args }, &mut ctx, gen).await {
                        Ok(_) if ctx.declined => "the user said no, so this was not done. Do not try it again.".into(),
                        Ok(t) if t.is_empty() => "done (already spoken to the user)".into(),
                        Ok(t) => t,
                        Err(e) => format!("error: {}", friendly(&e)),
                    }
                };
                messages.push(ChatMessage::tool_result(id, result));
            }
        }
        Ok("I stopped after several steps. Tell me if you want me to continue.".into())
    }

    // ----- seeing and explaining -----

    pub fn web_url(&self, path: &str) -> Option<String> {
        let w = self.web.read().unwrap();
        let (base, token) = w.as_ref()?;
        let sep = if path.contains('?') { '&' } else { '?' };
        Some(format!("{base}{path}{sep}t={token}"))
    }

    /// Open the display (`display`) or the settings sheet (`settings`): in
    /// the overlay's own window when it runs, else in the browser.
    pub fn show(&self, kind: &str) -> Result<()> {
        let path = match kind {
            "settings" => "/",
            "babycam" => "/babycam",
            _ => "/pad",
        };
        let url = self.web_url(path).ok_or_else(|| anyhow!("the local pages aren't running"))?;
        if let Some(tx) = self.overlay.read().unwrap().as_ref() {
            if tx.send(format!("open {kind} {url}")).is_ok() {
                return Ok(());
            }
        }
        if !self.dry_run {
            open::that_detached(&url)?;
        }
        Ok(())
    }

    pub fn listening(&self) -> Option<bool> {
        self.mic.read().unwrap().as_ref().map(|m| m.armed.load(Ordering::SeqCst) && !m.one_shot.load(Ordering::SeqCst))
    }

    /// Always-listening on or off. Off still allows push-to-talk.
    pub fn set_listening(&self, on: bool) -> Result<bool> {
        let guard = self.mic.read().unwrap();
        let m = guard.as_ref().ok_or_else(|| anyhow!("voice input needs a microphone and a speech model in Lemonade"))?;
        m.one_shot.store(!on, Ordering::SeqCst);
        m.armed.store(on, Ordering::SeqCst);
        self.bus.state(if on { "listening" } else { "idle" });
        Ok(on)
    }

    /// Push-to-talk: listen for one command.
    pub fn talk(&self) -> Result<()> {
        let guard = self.mic.read().unwrap();
        let m = guard.as_ref().ok_or_else(|| anyhow!("voice input needs a microphone and a speech model in Lemonade"))?;
        let on = !m.armed.load(Ordering::SeqCst);
        m.armed.store(on, Ordering::SeqCst);
        self.bus.state(if on { "listening" } else { "idle" });
        Ok(())
    }

    async fn open_pad(&self) -> Result<()> {
        if self.pad_clients.load(Ordering::SeqCst) > 0 {
            return Ok(());
        }
        if self.dry_run && self.overlay.read().unwrap().is_none() {
            return Ok(());
        }
        self.show("display")?;
        for _ in 0..50 {
            if self.pad_clients.load(Ordering::SeqCst) > 0 {
                tokio::time::sleep(Duration::from_millis(300)).await;
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(())
    }

    pub fn deliver_snapshot(&self, id: u64, snap: PadSnap) {
        if let Some(tx) = self.snapshots.lock().unwrap().remove(&id) {
            let _ = tx.send(snap);
        }
    }

    async fn pad_snapshot(&self) -> Option<PadSnap> {
        if self.pad_clients.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.snapshots.lock().unwrap().insert(id, tx);
        self.bus.send(Event::PadSnapshot { id });
        let r = tokio::time::timeout(Duration::from_secs(3), rx).await.ok().and_then(Result::ok);
        self.snapshots.lock().unwrap().remove(&id);
        r
    }

    async fn prefetch(&self, ctx: &mut Ctx) {
        if self.dry_run {
            return;
        }
        let hands = self.hands();
        if let Ok(o) = hands.call("read_selection", &json!({})).await {
            if !o.text.trim().is_empty() {
                ctx.selection = Some(o.text);
            }
        }
        if ctx.selection.is_none() && self.vision().await.is_some() {
            if let Ok(o) = hands.call("screenshot", &json!({})).await {
                ctx.screen = o.image;
            }
        }
    }

    fn data_url(path: &PathBuf) -> Result<String> {
        let bytes = std::fs::read(path)?;
        Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
    }

    /// The vision model, if there is one (asks the server again when there
    /// was none at startup).
    async fn vision(&self) -> Option<String> {
        self.backend.vision_model(&self.config(), None).await.ok()
    }

    /// Accessibility-tree summary, used when there is no vision model.
    async fn screen_text(&self) -> String {
        let hands = self.hands();
        let front = hands.call("active_window", &json!({})).await.map(|o| o.text).unwrap_or_default();
        let els = hands.call("list_elements", &json!({})).await.map(|o| o.text).unwrap_or_default();
        format!("{front} {els}").trim().to_string()
    }

    async fn diagram(&self, user: String, image: Option<String>, title: &str) -> Result<Diagram> {
        let model = if image.is_some() {
            self.backend.vision_model(&self.config(), None).await?
        } else {
            self.backend.models.planner.clone()
        };
        let verbosity = self.config().accessibility.verbosity;
        let user_msg = match image {
            Some(url) => ChatMessage::user_with_image(user, url),
            None => ChatMessage::user(user),
        };
        let mut req = self.chat_request(&model, vec![ChatMessage::system(explain::system_prompt(&verbosity)), user_msg]);
        req.response_format = Some(json!({"type": "json_object"}));
        req.max_tokens = Some(1400);
        let resp = self.model(self.backend.client.chat(&req)).await?;
        let text = resp.first().and_then(|m| m.text()).unwrap_or("").to_string();
        Ok(explain::parse(&text).unwrap_or_else(|| explain::fallback(title, &text)))
    }

    /// Narrate a diagram: each step is drawn, captioned and spoken in turn.
    async fn present(&self, d: &Diagram, visual: bool, gen: u64) {
        if visual {
            self.bus.send(Event::PadDiagram { diagram: serde_json::to_value(d).unwrap_or_default() });
        }
        for (i, s) in d.steps.iter().enumerate() {
            if self.cancelled(gen) {
                return;
            }
            if visual {
                self.bus.send(Event::PadStep { index: i, text: s.say.clone() });
            }
            self.say(&s.say).await;
        }
    }

    async fn explain_topic(&self, topic: &str, visual: bool, gen: u64) -> Result<()> {
        if topic.is_empty() {
            bail!("what should I explain?");
        }
        if !self.backend.available.planner {
            bail!("explaining needs the planning model ({}), which isn't available", self.backend.models.planner);
        }
        if visual {
            self.open_pad().await?;
        }
        let speaker = self.speaker.clone();
        let intro = format!("Let me explain {topic}.");
        self.bus.send(Event::Say { text: intro.clone() });
        let intro_task = tokio::spawn(async move { speaker.say(&intro).await });
        self.bus.state("thinking");
        let d = if visual {
            self.diagram(format!("Explain: {topic}"), None, topic).await?
        } else {
            let text = self.answer(&format!("Explain simply: {topic}"), None).await?;
            explain::fallback(topic, &text)
        };
        let _ = intro_task.await;
        self.present(&d, visual, gen).await;
        Ok(())
    }

    async fn explain_this(&self, question: &str, ctx: &mut Ctx, gen: u64) -> Result<()> {
        let ask = if question.is_empty() { "Explain this." } else { question };
        if self.dry_run {
            self.say("Dry run: I would look at your drawing, selection or screen and explain it.").await;
            return Ok(());
        }
        let visual = ctx.pad_opened || self.pad_clients.load(Ordering::SeqCst) > 0;
        // 1. The user's drawing on the pad
        if !ctx.pad_opened {
            if let Some(snap) = self.pad_snapshot().await {
                if snap.strokes > 0 {
                    if let Err(e) = self.backend.vision_model(&self.config(), None).await {
                        bail!("to look at your drawing I need a vision model: {e}");
                    }
                    let d = self.diagram(format!("This is a drawing the user made on a whiteboard. {ask} Say what it shows and explain it."), Some(snap.png), "Your drawing").await?;
                    self.present(&d, true, gen).await;
                    return Ok(());
                }
            }
        }
        // 2. Selected text
        if ctx.selection.is_none() && !ctx.pad_opened && !self.dry_run {
            if let Ok(o) = self.hands().call("read_selection", &json!({})).await {
                if !o.text.trim().is_empty() {
                    ctx.selection = Some(o.text);
                }
            }
        }
        if let Some(sel) = ctx.selection.clone() {
            if !self.backend.available.planner {
                bail!("explaining needs the planning model, which isn't available");
            }
            let d = self.diagram(format!("The user selected this text:\n\"\"\"\n{}\n\"\"\"\n{ask}", sel.chars().take(6000).collect::<String>()), None, "The selected text").await?;
            self.present(&d, visual, gen).await;
            return Ok(());
        }
        // 3. The screen
        if self.vision().await.is_some() {
            if ctx.screen.is_none() && !self.dry_run {
                ctx.screen = self.hands().call("screenshot", &json!({})).await?.image;
            }
            if let Some(path) = ctx.screen.clone() {
                let d = self.diagram(format!("This is the user's screen. {ask} Explain the main thing they are looking at."), Some(Self::data_url(&path)?), "Your screen").await?;
                self.present(&d, visual, gen).await;
                return Ok(());
            }
        }
        if !self.backend.available.planner {
            bail!("nothing is selected and no vision model is available. Select some text and try again");
        }
        let context = self.screen_text().await;
        let d = self.diagram(format!("I can't see images, but the screen's accessibility information says: {context}\n{ask} Explain what the user is probably looking at."), None, "Your screen").await?;
        self.present(&d, visual, gen).await;
        Ok(())
    }

    // ----- home robots and the smart home (sim/) -----

    /// Run a robot or home tool against the simulator. The simulator checks
    /// the world afterwards; that check is what the kernel records. A robot
    /// job that is still going answers so now, and says how it ended later.
    async fn robot_tool(self: &Arc<Self>, tool: &str, args: &Value, ctx: &mut Ctx) -> Result<String> {
        if self.dry_run && !matches!(tool, "robot_status" | "home_status" | "robot_find") {
            return Ok(format!("(dry run) {}", tools::readback(tool, args)));
        }
        let cfg = self.config().robot;
        if !matches!(tool, "robot_status" | "home_status" | "robot_find" | "robot_look" | "robot_open_view") {
            self.robot_used.store(true, Ordering::SeqCst);
        }
        let out = robot::call(&cfg, tool, args).await?;
        ctx.verified = out.verified;
        if let Some(url) = &out.open {
            if !self.dry_run {
                open::that_detached(url)?;
            }
        }
        if let Some(id) = out.pending.clone() {
            let a = self.clone();
            tokio::spawn(async move {
                if let Ok(done) = robot::wait_task(&cfg, &id, Duration::from_secs(900)).await {
                    if !done.text.is_empty() {
                        a.say(&done.text).await;
                        if !a.is_busy() {
                            a.bus.state("idle");
                        }
                    }
                }
            });
        }
        Ok(out.text)
    }

    // ----- the baby cam -----

    /// Start watching and show the live feed (once: an open view is reused).
    async fn babycam_open(self: &Arc<Self>) -> Result<String> {
        if self.dry_run {
            return Ok("(dry run) open the baby cam and watch it".into());
        }
        let started = crate::babycam::start(self).await?;
        self.show_babycam().await?;
        let model = crate::babycam::model_for(self).await.unwrap_or_default();
        Ok(match (self.lang(), started) {
            (Lang::De, _) => "Die Babykamera ist offen. Ich beobachte sie und sage dir sofort Bescheid, wenn etwas riskant aussieht.".into(),
            (Lang::En, true) => format!("The baby cam is open. I'm watching it with {model} and will tell you right away if anything looks risky."),
            (Lang::En, false) => "The baby cam is open, and I'm watching it.".into(),
        })
    }

    /// "How's the baby?": open the view if needed, take a fresh look, answer.
    async fn babycam_check(self: &Arc<Self>) -> Result<String> {
        if self.dry_run {
            return Ok("(dry run) look at the baby cam and say how the children are".into());
        }
        let after = self.babycam.latest().map(|a| a.seq).unwrap_or(0);
        crate::babycam::start(self).await?;
        self.show_babycam().await?;
        let fresh = self.model(async { Ok(crate::babycam::fresh_after(self, after, Duration::from_secs(60)).await) }).await?;
        let a = fresh.or_else(|| self.babycam.latest());
        Ok(crate::babycam::report(a.as_ref(), &crate::babycam::recent_alerts(self), self.lang()))
    }

    async fn show_babycam(&self) -> Result<()> {
        if self.babycam.clients.load(Ordering::SeqCst) > 0 {
            return Ok(());
        }
        self.show("babycam")?;
        for _ in 0..30 {
            if self.babycam.clients.load(Ordering::SeqCst) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(())
    }

    async fn describe_screen(&self) -> Result<String> {
        let vision = if self.dry_run { None } else { self.vision().await };
        if let Some(model) = vision {
            let shot = self.hands().call("screenshot", &json!({})).await?;
            if let Some(path) = shot.image {
                let sys = format!(
                    "Describe this computer screen for a person who cannot see it. Say which app it is, the main content, \
                     the most important buttons or fields, and any message or error. {} Plain spoken words, no markdown.",
                    self.style()
                );
                let req = self.chat_request(&model, vec![ChatMessage::system(sys), ChatMessage::user_with_image("Describe my screen.", Self::data_url(&path)?)]);
                let resp = self.model(self.backend.client.chat(&req)).await?;
                return Ok(explain::strip_think(resp.first().and_then(|m| m.text()).unwrap_or("")));
            }
        }
        let text = self.screen_text().await;
        Ok(if text.is_empty() { "I couldn't read the screen.".into() } else { text })
    }
}

pub const HELP: &str = "You can say things like: open calculator, type hello, press enter, what can I click, click OK, \
describe my screen, read this, open the drawing pad and explain this, search for something, volume up, or remember something. \
Say stop to interrupt me. Say open settings, or use the Handsfree button in the corner, to change how I work.";

fn friendly(e: &anyhow::Error) -> String {
    let s = format!("{e:#}");
    let s = s.trim_end_matches('.');
    let mut c = s.chars();
    match c.next() {
        Some(f) => format!("{}{}.", f.to_uppercase(), c.as_str()),
        None => "Something went wrong.".into(),
    }
}

/// Check arguments against the tool's schema before anything runs.
/// A field from `list_fields` by number, "[n]", exact label, or unique label prefix.
fn native_field<'a>(fields: &'a [Value], want: &Value) -> Result<&'a Value> {
    let name = |f: &Value| f.get("name").and_then(Value::as_str).unwrap_or("").trim().trim_end_matches([':', '*']).trim().to_lowercase();
    let index = want.as_u64().or_else(|| want.as_str().and_then(|s| s.trim().trim_matches(['[', ']']).parse().ok()));
    if let Some(i) = index {
        if let Some(f) = fields.iter().find(|f| f.get("index").and_then(Value::as_u64) == Some(i)) {
            return Ok(f);
        }
    }
    let w = want.as_str().unwrap_or("").trim().trim_end_matches([':', '*']).trim().to_lowercase();
    if w.is_empty() {
        bail!("which field?");
    }
    if let Some(f) = fields.iter().find(|f| name(f) == w) {
        return Ok(f);
    }
    let starts: Vec<&Value> = fields.iter().filter(|f| name(f).starts_with(&w)).collect();
    match starts.as_slice() {
        [one] => Ok(one),
        [] => bail!("I can't find a field called {w}"),
        many => bail!("more than one field starts with {w}: {}", many.iter().map(|f| name(f)).collect::<Vec<_>>().join(", ")),
    }
}

fn validate(spec: &ToolSpec, args: &Value) -> Result<()> {
    let obj = args.as_object().ok_or_else(|| anyhow!("{} needs named arguments", spec.name))?;
    let props = spec.params.get("properties").and_then(|p| p.as_object());
    if let Some(req) = spec.params.get("required").and_then(|r| r.as_array()) {
        for k in req.iter().filter_map(|k| k.as_str()) {
            match obj.get(k) {
                None | Some(Value::Null) => bail!("{} is missing {k}", spec.name),
                Some(Value::String(s)) if s.trim().is_empty() && k != "text" && k != "value" => bail!("{} is missing {k}", spec.name),
                _ => {}
            }
        }
    }
    if let Some(props) = props {
        for (k, v) in obj {
            let Some(p) = props.get(k) else { continue };
            let ok = match p.get("type").and_then(|t| t.as_str()) {
                Some("string") => v.is_string(),
                Some("integer") => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|f| f.fract() == 0.0),
                Some("boolean") => v.is_boolean(),
                Some("array") => v.is_array(),
                _ => true,
            };
            if !ok {
                bail!("{}: {k} has the wrong type", spec.name);
            }
            if let (Some(allowed), Some(s)) = (p.get("enum").and_then(|e| e.as_array()), v.as_str()) {
                if !allowed.iter().any(|a| a.as_str() == Some(s)) {
                    bail!("{}: {k} can't be {s}", spec.name);
                }
            }
        }
    }
    Ok(())
}

/// `{"name": "open_app", "parameters": {...}}` written as text by small models.
fn text_tool_call(text: &str, names: &[&str]) -> Option<(String, Value)> {
    let t = explain::strip_think(text);
    let start = t.find('{')?;
    let end = t.rfind('}')?;
    let v: Value = serde_json::from_str(&t[start..=end]).ok()?;
    let name = v.get("name").and_then(|n| n.as_str())?;
    if !names.contains(&name) {
        return None;
    }
    let args = v.get("parameters").or_else(|| v.get("arguments")).cloned().unwrap_or_else(|| json!({}));
    let args = match args {
        Value::String(s) => serde_json::from_str(&s).unwrap_or_else(|_| json!({})),
        other => other,
    };
    Some((name.to_string(), args))
}

#[cfg(test)]
mod tests {
    #[test]
    fn native_fields_resolve_by_number_label_or_prefix() {
        let f = vec![
            json!({"index": 1, "name": "Betrag:", "kind": "text"}),
            json!({"index": 2, "name": "Beschreibung", "kind": "text"}),
            json!({"index": 3, "name": "Bezahlt", "kind": "toggle"}),
        ];
        assert_eq!(native_field(&f, &json!(2)).unwrap()["index"], 2);
        assert_eq!(native_field(&f, &json!("[3]")).unwrap()["index"], 3);
        assert_eq!(native_field(&f, &json!("betrag")).unwrap()["index"], 1);
        assert_eq!(native_field(&f, &json!("Beschr")).unwrap()["index"], 2);
        assert!(native_field(&f, &json!("Be")).is_err(), "ambiguous");
        assert!(native_field(&f, &json!("Total")).is_err());
    }

    use super::*;

    #[test]
    fn validation() {
        let spec = tools::find("volume").unwrap();
        assert!(validate(&spec, &json!({"action": "up"})).is_ok());
        assert!(validate(&spec, &json!({"action": "loud"})).is_err());
        assert!(validate(&spec, &json!({})).is_err());
        assert!(validate(&tools::find("open_app").unwrap(), &json!({"name": 5})).is_err());
    }

    #[test]
    fn json_text_tool_calls() {
        let (n, a) = text_tool_call(r#"{"name": "open_app", "parameters": {"name": "Notes"}}"#, &["open_app"]).unwrap();
        assert_eq!(n, "open_app");
        assert_eq!(a, json!({"name": "Notes"}));
        assert!(text_tool_call(r#"{"name": "rm_rf"}"#, &["open_app"]).is_none());
    }
}
