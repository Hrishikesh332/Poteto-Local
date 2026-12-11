//! `handsfree`: control your computer by voice, with models running locally
//! in AMD Lemonade.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use handsfree::agent::{Agent, Mic, Source};
use handsfree::backend::Backend;
use handsfree::bus::Event;
use handsfree::config::{self, Config};
use handsfree::memory::Memory;
use handsfree::{grammar, overlay, talkkey, voice, web};
use lemonade::npu::{engine_of, lint, Level, Profile};
use tokio::io::AsyncBufReadExt;

#[derive(Parser)]
#[command(name = "handsfree", version, about = "Control your computer by voice, with AI running locally in AMD Lemonade")]
struct Cli {
    /// Settings file (default: your config folder, handsfree/config.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Show what would run without touching any app
    #[arg(long, global = true)]
    dry_run: bool,
    /// Print how long each stage took (speech, grammar, router, model calls, actions)
    #[arg(long, global = true)]
    timings: bool,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the assistant (the default)
    Run {
        /// Type commands instead of speaking
        #[arg(long)]
        text: bool,
        /// Listen all the time instead of push-to-talk
        #[arg(long)]
        continuous: bool,
        /// Don't open settings in the browser when the overlay can't start
        #[arg(long)]
        no_panel: bool,
        /// No screen-edge glow
        #[arg(long)]
        no_glow: bool,
        /// No floating toolkit button
        #[arg(long)]
        no_toolkit: bool,
    },
    /// Run one command, then exit
    Say {
        words: Vec<String>,
        /// Approve normal confirmations automatically (never the riskiest ones)
        #[arg(long)]
        yes: bool,
    },
    /// Check the AI server, models, microphone and permissions
    Doctor,
    /// Download the models this machine's profile needs, then load the
    /// always-on ones. Shows sizes and asks before downloading.
    Setup {
        /// Download without asking
        #[arg(long, short)]
        yes: bool,
    },
    /// Write a settings file to edit
    Init {
        #[arg(long)]
        force: bool,
    },
    /// Show the model plan for each profile and check it against the NPU rules
    Models {
        #[arg(long)]
        profile: Option<String>,
    },
    /// List what you can say and every action with its risk tier
    Commands,
    /// Replay a session transcript offline: check its hash chain and that
    /// the control kernel makes exactly the same decisions again
    Replay {
        /// Transcript file (default: the newest one)
        path: Option<PathBuf>,
        /// Print every step
        #[arg(long)]
        show: bool,
        /// Also re-run the recorded actions against the reset demo (never the
        /// model) and check the files come out identical
        #[arg(long)]
        rerun: bool,
        /// Run the browser without a window during --rerun
        #[arg(long)]
        headless: bool,
    },
    /// Set up (or reset) the expense demo: the form, a receipt in the inbox,
    /// and expenses.csv
    Demo {
        /// Also open the form in the browser
        #[arg(long)]
        open: bool,
    },
    /// Check where requests are routed (grammar, router, planner) and how
    /// fast, against a fixed English and German test set
    Eval {
        /// A JSONL file of {"text": ..., "expect": ...} (default: the built-in set)
        file: Option<PathBuf>,
    },
    /// Check the baby cam: the vision model (in Lemonade) looks at the camera
    /// feed and prints what it sees and flags, without the voice app
    Babycam {
        /// Video to use as the camera feed; saved as [babycam] source
        #[arg(long)]
        source: Option<PathBuf>,
        /// Vision model (default: [babycam] model, else the profile's vision model)
        #[arg(long)]
        model: Option<String>,
        /// Look at these moments of the feed, in seconds (e.g. --at 5,18,25)
        #[arg(long, value_delimiter = ',')]
        at: Vec<f64>,
        /// Otherwise: how many looks at the live feed
        #[arg(long, default_value_t = 5)]
        looks: usize,
    },
    /// Start the simulated home (MuJoCo): home robots and smart devices that
    /// the robot and home tools control. Runs until Ctrl-C.
    Robot {
        /// Simulated seconds per real second
        #[arg(long, default_value_t = 1.0)]
        speed: f64,
        /// Also open the live view (cameras, switches, stop button)
        #[arg(long)]
        open: bool,
    },
    /// Show or verify the audit log of actions taken
    Audit {
        #[arg(long)]
        verify: bool,
        #[arg(short, default_value_t = 20)]
        n: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn,handsfree=info,lemonade=info,hands=info".into()),
        )
        .init();
    let (cfg, path) = Config::load(cli.config.as_deref())?;
    if cli.timings {
        std::env::set_var("HANDSFREE_TIMINGS", "1");
    }
    match cli.cmd.unwrap_or(Cmd::Run { text: false, continuous: false, no_panel: false, no_glow: false, no_toolkit: false }) {
        Cmd::Run { text, continuous, no_panel, no_glow, no_toolkit } => {
            run(cfg, path, cli.dry_run, text, continuous, no_panel, no_glow, no_toolkit).await
        }
        Cmd::Say { words, yes } => say(cfg, path, cli.dry_run, words.join(" "), yes).await,
        Cmd::Doctor => doctor(cfg, path).await,
        Cmd::Setup { yes } => setup_models(cfg, yes).await,
        Cmd::Init { force } => {
            if path.exists() && !force {
                println!("{} already exists (use --force to overwrite).", path.display());
            } else {
                Config::default().save(&path)?;
                println!("Wrote {}", path.display());
            }
            Ok(())
        }
        Cmd::Models { profile } => {
            models(&cfg, profile.as_deref());
            Ok(())
        }
        Cmd::Replay { path, show, rerun, headless } => {
            replay(path.clone(), show)?;
            if rerun {
                rerun_session(&cfg, path, headless || cfg.browser.headless).await?;
            }
            Ok(())
        }
        Cmd::Demo { open } => demo(&cfg, open).await,
        Cmd::Eval { file } => eval(cfg, path, file).await,
        Cmd::Babycam { source, model, at, looks } => babycam_check(cfg, path, source, model, at, looks).await,
        Cmd::Robot { speed, open } => robot_sim(&cfg, speed, open),
        Cmd::Commands => {
            commands(&cfg);
            Ok(())
        }
        Cmd::Audit { verify, n } => {
            let mem = Memory::open(&config::data_dir().join("handsfree.db"))?;
            for e in mem.recent_audit(n).into_iter().rev() {
                println!("{}  {:>2}  {:<9} {} {}  -> {}", e.ts, e.tier, e.decision, e.tool, e.args, e.result);
            }
            if verify {
                match mem.verify_audit() {
                    Ok(k) => println!("Audit log intact: {k} entries verified."),
                    Err(e) => println!("AUDIT LOG PROBLEM: {e}"),
                }
            }
            Ok(())
        }
    }
}

async fn setup(cfg: Config, path: PathBuf, dry_run: bool) -> Result<Arc<Agent>> {
    // Start the OS action host now, while we connect to the AI server, so the
    // first action doesn't pay for a process start (PowerShell + UI
    // Automation on Windows, osascript on macOS).
    if !dry_run {
        hands::host::prewarm();
    }
    let backend = Backend::connect(&cfg).await;
    let mem = Memory::open(&config::data_dir().join("handsfree.db"))?;
    let agent = Arc::new(Agent::new(cfg, path, backend, mem, dry_run));
    let b = &agent.backend;
    match &b.info {
        Some(i) => println!(
            "AI server: {} ({}{}) - profile {}",
            b.client.base_url(),
            if b.is_lemonade() { "Lemonade" } else { "OpenAI-compatible" },
            i.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default(),
            b.profile.name()
        ),
        None => println!("AI server: none. {}", b.error.as_deref().unwrap_or("")),
    }
    for f in b.findings.iter().filter(|f| f.level != Level::Info) {
        println!("  model check: {}", f.message);
    }
    if dry_run {
        println!("Dry run: actions are described, not performed.");
    }
    let a = agent.clone();
    tokio::spawn(async move {
        for note in a.backend.pin_models().await {
            tracing::info!("{note}");
        }
        match a.build_index().await {
            Ok(0) => {}
            Ok(n) => tracing::info!("tool search ready ({n} items embedded)"),
            Err(e) => tracing::warn!("tool search unavailable: {e:#}"),
        }
    });
    Ok(agent)
}

/// Print captions in the terminal: everything heard, said and done.
fn print_captions(agent: &Arc<Agent>) {
    use handsfree::term;
    let mut rx = agent.bus.subscribe();
    tokio::spawn(async move {
        // Set by a Stopped event, so the status line ends with "Stopped".
        let mut stopped = false;
        let mut tick = tokio::time::interval(term::TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let e = tokio::select! {
                _ = tick.tick() => {
                    term::tick();
                    continue;
                }
                e = rx.recv() => match e {
                    Ok(e) => e,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                },
            };
            let line = match e {
                Event::Heard { text } => format!("you: {text}"),
                Event::Say { text } => format!("handsfree: {text}"),
                Event::Action { tool, args, tier, ok, result } => {
                    format!("  [{tier:?}] {tool} {args} -> {}{}", if ok { "" } else { "FAILED: " }, result)
                }
                Event::Confirm { prompt, needs_key, .. } => {
                    format!("  >> {prompt}  ({})", if needs_key { "press Enter to confirm, or type no" } else { "type yes or no" })
                }
                Event::Error { text } => format!("  ! {text}"),
                Event::BabycamAlert { alert } => format!("  !! baby cam {:?}: {}", alert.level, alert.text).to_uppercase(),
                Event::BabycamWatch { on, model } => {
                    if on {
                        format!("  (baby cam: watching with {model})")
                    } else {
                        "  (baby cam: stopped watching)".into()
                    }
                }
                Event::Stopped => {
                    stopped = true;
                    continue;
                }
                Event::State { state } => {
                    if state == "listening" {
                        term::line("  (listening...)");
                    }
                    term::state(&state, stopped);
                    if term::busy_words(&state).is_none() {
                        stopped = false;
                    }
                    continue;
                }
                _ => continue,
            };
            term::line(&line);
        }
    });
}

#[allow(clippy::too_many_arguments)]
async fn run(mut cfg: Config, path: PathBuf, dry_run: bool, text: bool, continuous: bool, no_panel: bool, no_glow: bool, no_toolkit: bool) -> Result<()> {
    if continuous {
        cfg.voice.input = "continuous".into();
    }
    if text {
        cfg.voice.input = "text".into();
    }
    let ui = cfg.ui.clone();
    let voice_cfg = cfg.voice.clone();
    let agent = setup(cfg, path, dry_run).await?;
    print_captions(&agent);

    // Voice input needs a microphone and a speech model.
    let armed = Arc::new(AtomicBool::new(voice_cfg.input == "continuous"));
    let stop = Arc::new(AtomicBool::new(false));
    let held = Arc::new(AtomicBool::new(false));
    let discard = Arc::new(AtomicBool::new(false));
    let mut voice_on = false;
    let mut talk_key = None;
    if voice_cfg.input != "text" {
        if !agent.backend.available.asr {
            println!(
                "Voice input needs the speech model {} in Lemonade; using typed commands for now.",
                agent.backend.models.asr.as_deref().unwrap_or("(none for this profile)")
            );
        } else {
            let (tx, mut rx) = tokio::sync::mpsc::channel(8);
            let opts = voice::ListenOptions { silence_ms: voice_cfg.silence_ms, sensitivity: voice_cfg.sensitivity };
            let one_shot = Arc::new(AtomicBool::new(voice_cfg.input != "continuous"));
            let controls = voice::Controls {
                armed: armed.clone(),
                speaking: agent.speaker.speaking_flag(),
                stop: stop.clone(),
                one_shot: one_shot.clone(),
                held: held.clone(),
                discard: discard.clone(),
            };
            match voice::start(opts, controls, tx) {
                Ok(_) => {
                    voice_on = true;
                    *agent.mic.write().unwrap() = Some(Mic { armed: armed.clone(), one_shot });
                    talk_key = start_talk_key(&agent, &voice_cfg.talk_key, armed.clone(), held, discard);
                    let a = agent.clone();
                    let lang = voice_cfg.language.clone();
                    tokio::spawn(async move {
                        while let Some(h) = rx.recv().await {
                            let voice::Heard::Audio(wav) = h else {
                                a.bus.state("idle");
                                continue;
                            };
                            a.bus.state("thinking");
                            let model = a.backend.models.asr.clone().unwrap_or_default();
                            // "auto": let Whisper detect English or German.
                            let lang = matches!(lang.as_str(), "en" | "de").then_some(lang.as_str());
                            match a.backend.client.transcribe(&model, wav, lang).await {
                                Ok(t) if !voice::is_noise(&t) => {
                                    a.submit(t, Source::Voice);
                                }
                                Ok(_) => a.bus.state("idle"),
                                Err(e) => a.bus.send(Event::Error { text: format!("transcription failed: {e:#}") }),
                            }
                        }
                    });
                }
                Err(e) => println!("Microphone unavailable ({e:#}); using typed commands."),
            }
        }
    }

    let web = web::serve(agent.clone(), ui.panel_port).await?;
    let panel = format!("{}/?t={}", web.base, web.token);
    let started = overlay::start(&agent, ui.toolkit && !no_toolkit, if no_glow { "off" } else { &ui.glow });
    match &started {
        Some(s) if s.toolkit => println!("The Handsfree button is in the bottom-right corner of your screen (glow: {}).", s.glow),
        Some(s) => println!("Overlay running (glow: {}).", s.glow),
        None => println!("The on-screen overlay isn't available (build handsfree-overlay); using the browser instead."),
    }
    println!("Settings: {panel}");
    let toolkit_shown = started.as_ref().is_some_and(|s| s.toolkit);
    if (ui.open_panel_on_start || !toolkit_shown) && !no_panel && !dry_run {
        let _ = agent.show("settings");
    }

    let how = match (voice_on, voice_cfg.input.as_str()) {
        (true, "continuous") if !voice_cfg.wake_phrase.is_empty() => format!("Listening. Start commands with \"{}\".", voice_cfg.wake_phrase),
        (true, "continuous") => "Listening all the time. Just speak.".into(),
        (true, _) => "Press Enter (or the Talk button) and speak.".into(),
        _ => "Type a command and press Enter.".into(),
    };
    if let Some((key, _)) = &talk_key {
        println!("{}", key.hint(&voice_cfg.language, hands::Os::current()));
    }
    println!("{how} Type \"help\" for ideas. Type \"stop\" or press Ctrl+C to stop a request; \"quit\" (or Ctrl+C when idle) exits.");
    agent.say(if voice_on { "Handsfree is ready." } else { "Handsfree is ready. Type a command." }).await;

    let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                // Ctrl+C stops what's running; when nothing is, it quits.
                if agent.is_busy() {
                    agent.stop_all().await;
                    continue;
                }
                break;
            }
            _ = agent.shutdown.notified() => break,
            line = lines.next_line() => {
                let Ok(Some(line)) = line else { break };
                let l = line.trim();
                if l.eq_ignore_ascii_case("quit") || l.eq_ignore_ascii_case("exit") {
                    break;
                }
                if l.is_empty() {
                    if agent.has_pending() {
                        let _ = agent.resolve_confirm(true, Source::Keyboard);
                    } else if voice_on && agent.listening() != Some(true) {
                        agent.speaker.stop().await;
                        armed.store(true, Ordering::SeqCst);
                        agent.bus.state("listening");
                    }
                    continue;
                }
                agent.submit(l.to_string(), Source::Keyboard);
            }
        }
    }
    stop.store(true, Ordering::SeqCst);
    agent.stop_on_exit().await;
    println!("Bye.");
    // Closing the overlay's input makes it exit too.
    *agent.overlay.write().unwrap() = None;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    // Exit now: the terminal reader is blocked on stdin and would keep the
    // runtime alive.
    std::process::exit(0)
}

/// Hold-to-talk: key down stops any speech and starts recording, key up
/// ends the utterance at once. It only records: a waiting confirmation is
/// answered by what is said (voice rules apply), never by the key itself.
fn start_talk_key(
    agent: &Arc<Agent>,
    name: &str,
    armed: Arc<AtomicBool>,
    held: Arc<AtomicBool>,
    discard: Arc<AtomicBool>,
) -> Option<(talkkey::Key, talkkey::Handle)> {
    let key = match talkkey::Key::parse(name) {
        Ok(Some(k)) => k,
        Ok(None) => return None,
        Err(e) => {
            println!("{e}");
            return None;
        }
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    let handle = match talkkey::start(key, tx) {
        Ok(h) => h,
        Err(e) => {
            tracing::warn!("talk key unavailable: {e:#}");
            return None;
        }
    };
    let a = agent.clone();
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                talkkey::TalkEvent::Down => {
                    a.speaker.stop().await;
                    discard.store(false, Ordering::SeqCst);
                    held.store(true, Ordering::SeqCst);
                    armed.store(true, Ordering::SeqCst);
                    a.bus.state("listening");
                }
                talkkey::TalkEvent::Up => held.store(false, Ordering::SeqCst),
                talkkey::TalkEvent::Cancel => {
                    discard.store(true, Ordering::SeqCst);
                    held.store(false, Ordering::SeqCst);
                }
            }
        }
    });
    Some((key, handle))
}

async fn say(cfg: Config, path: PathBuf, dry_run: bool, text: String, yes: bool) -> Result<()> {
    if text.trim().is_empty() {
        anyhow::bail!("say what? e.g. handsfree say \"open calculator\"");
    }
    let agent = setup(cfg, path, dry_run).await?;
    agent.auto_yes.store(yes, std::sync::atomic::Ordering::SeqCst);
    print_captions(&agent);
    let web = web::serve(agent.clone(), 0).await?;
    // A display window for the drawing pad, without the button or glow.
    overlay::start(&agent, false, "off");
    // Confirmations from the keyboard while the command runs.
    let a = agent.clone();
    tokio::spawn(async move {
        let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(l)) = lines.next_line().await {
            if l.trim().is_empty() {
                let _ = a.resolve_confirm(true, Source::Keyboard);
            } else {
                a.submit(l, Source::Keyboard);
            }
        }
    });
    if let Some(task) = agent.submit(text, Source::Keyboard) {
        let _ = task.await;
    }
    if agent.pad_clients.load(Ordering::SeqCst) > 0 {
        println!("The drawing pad is open at {}/pad?t={} - press Ctrl+C to quit.", web.base, web.token);
        let _ = tokio::signal::ctrl_c().await;
    }
    Ok(())
}

/// Download the profile's models through Lemonade (`/v1/pull`), then load
/// and pin the always-on ones.
async fn setup_models(cfg: Config, yes: bool) -> Result<()> {
    let b = Backend::connect(&cfg).await;
    if !b.is_lemonade() {
        anyhow::bail!(
            "{}\nInstall Lemonade Server from https://lemonade-server.ai and start it, then run `handsfree setup` again.",
            b.error.as_deref().unwrap_or("The AI server that answered is not Lemonade.")
        );
    }
    println!("Lemonade at {}  (profile {})", b.client.base_url(), b.profile.name());
    let m = &b.models;
    let mut wanted: Vec<&str> = Vec::new();
    for id in [m.asr.as_deref(), m.embed.as_deref(), m.decision.as_deref(), m.router_llm.as_deref(), Some(m.planner.as_str()), m.vision.as_deref(), m.tts.as_deref()]
        .into_iter()
        .flatten()
    {
        if !wanted.contains(&id) {
            wanted.push(id);
        }
    }
    let catalog = b.client.catalog().await?;
    let mut todo: Vec<(&str, Option<f64>)> = Vec::new();
    for id in &wanted {
        match catalog.iter().find(|x| x.id == *id) {
            None => println!("  {id:<32} not in this Lemonade's catalog (update Lemonade, or set another model in [models])"),
            Some(x) if x.downloaded == Some(true) => println!("  {id:<32} downloaded"),
            Some(x) => {
                println!("  {id:<32} to download{}", x.size.map(|g| format!(" ({g:.1} GB)")).unwrap_or_default());
                todo.push((id, x.size));
            }
        }
    }
    if !todo.is_empty() {
        let total: f64 = todo.iter().filter_map(|(_, s)| *s).sum();
        if !yes {
            print!("\nDownload {} model(s), about {total:.1} GB? [y/N] ", todo.len());
            std::io::stdout().flush()?;
            let mut answer = String::new();
            std::io::stdin().read_line(&mut answer)?;
            if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
                println!("Nothing downloaded.");
                return Ok(());
            }
        }
        for (id, _) in &todo {
            println!("\nDownloading {id}");
            b.client
                .pull(id, |p| {
                    if p.total_files > 0 {
                        print!(
                            "\r  file {}/{}  {:<40.40}  {:>5.1}%   ",
                            p.file_index, p.total_files, p.file, p.percent
                        );
                        let _ = std::io::stdout().flush();
                    }
                })
                .await?;
            println!("\r  done{:<70}", "");
        }
    }
    // Reconnect so the pin step sees the new downloads.
    let b = Backend::connect(&cfg).await;
    println!();
    for note in b.pin_models().await {
        println!("  {note}");
    }
    println!("\nReady. Run `handsfree doctor` to check everything, or `handsfree` to start.");
    Ok(())
}

fn replay(path: Option<PathBuf>, show: bool) -> Result<()> {
    use kernel::{Effect, Event as K};
    let path = match path.or_else(handsfree::gate::latest_transcript) {
        Some(p) => p,
        None => anyhow::bail!("no transcripts yet in {}", handsfree::gate::transcripts_dir().display()),
    };
    let (header, entries) = kernel::transcript::read(&path)?;
    println!("Transcript {}  ({} steps)", path.display(), entries.len());
    if show {
        let t0 = entries.first().map(|e| e.stamped.at_ms).unwrap_or(0);
        for e in &entries {
            let what = match &e.stamped.event {
                K::TaskStart { text, .. } => format!("task: \"{text}\""),
                K::Propose(p) => format!("propose #{} {} {} ({:?})", p.id, p.tool, p.args, p.effective_tier()),
                K::Approve { via, .. } => format!("approved by {via:?}"),
                K::Decline { .. } => "declined".into(),
                K::Result { id, ok, output, .. } => format!("result #{id} {}: {}", if *ok { "ok" } else { "FAILED" }, output.chars().take(80).collect::<String>()),
                K::AutoMode { on, scope } => format!("auto mode {} {scope:?}", if *on { "asked" } else { "off" }),
                K::AutoConfirm { via } => format!("auto mode confirmed by {via:?}"),
                K::Observe { snapshot } => format!("looked at the page (snapshot {snapshot})"),
                K::Artifacts { hashes } => format!("artifacts: {}", hashes.keys().cloned().collect::<Vec<_>>().join(", ")),
                K::Stop => "stop".into(),
                K::TaskEnd { .. } => "task end".into(),
            };
            let fx: Vec<String> = e
                .effects
                .iter()
                .map(|f| match f {
                    Effect::Execute { id, .. } => format!("EXECUTE #{id}"),
                    Effect::AskApproval { id, needs_key, .. } => format!("ASK #{id}{}", if *needs_key { " (key)" } else { "" }),
                    Effect::Refuse { id, .. } => format!("REFUSE #{id}"),
                    Effect::Stale { id } => format!("STALE #{id}"),
                    Effect::Cancelled { ids } => format!("CANCEL {ids:?}"),
                    Effect::Announce { .. } => "ANNOUNCE".into(),
                    Effect::AskAutoConfirm { .. } => "ASK AUTO (key or phrase)".into(),
                    Effect::Reject { .. } => "REJECT".into(),
                })
                .collect();
            println!("  {:>4} +{:>7.2}s  {:<70} {}", e.seq, (e.stamped.at_ms - t0) as f64 / 1000.0, what, fx.join(", "));
        }
    }
    match kernel::transcript::replay(&header, &entries) {
        Ok(r) => {
            println!(
                "Replay OK: chain intact, same decisions. {} executed, {} asked for approval, {} refused, {} cancelled.",
                r.executed, r.approvals_asked, r.refused, r.cancelled
            );
            println!("Head hash: {}", r.head);
            Ok(())
        }
        Err(e) => anyhow::bail!("REPLAY FAILED: {e}"),
    }
}

/// `handsfree robot`: run the simulated home (`sim/`, Python + MuJoCo) on the
/// port in [robot] url. It writes its token where the robot tools find it.
fn robot_sim(cfg: &Config, speed: f64, open: bool) -> Result<()> {
    let has_sim = |d: &std::path::Path| d.join("homesim").join("server.py").is_file();
    let mut tries: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("HANDSFREE_SIM_DIR") {
        tries.push(PathBuf::from(d));
    }
    for start in [std::env::current_dir().ok(), std::env::current_exe().ok()].into_iter().flatten() {
        tries.extend(start.ancestors().map(|a| a.join("sim")));
    }
    tries.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../sim"));
    let dir = tries.into_iter().find(|d| has_sim(d)).context("can't find the simulator (sim/homesim); set HANDSFREE_SIM_DIR")?;
    let venv = if cfg!(windows) { dir.join(".venv/Scripts/python.exe") } else { dir.join(".venv/bin/python") };
    if !venv.is_file() {
        println!("The simulator needs its Python environment first. In {}:", dir.display());
        println!("  uv venv --python 3.12 && uv pip install -r requirements.txt");
        println!("(or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)");
        return Ok(());
    }
    let port = cfg.robot.url.rsplit(':').next().and_then(|p| p.trim_end_matches('/').parse::<u16>().ok()).unwrap_or(8765);
    let mut cmd = std::process::Command::new(&venv);
    cmd.current_dir(&dir).args(["-m", "homesim.server", "--port", &port.to_string(), "--speed", &speed.to_string()]);
    if open {
        cmd.arg("--open");
    }
    let status = cmd.status().with_context(|| format!("starting {}", venv.display()))?;
    if !status.success() {
        anyhow::bail!("the simulator stopped ({status})");
    }
    Ok(())
}

/// Set up or reset the expense demo.
/// `handsfree babycam`: run the vision model over the feed and print each look.
async fn babycam_check(mut cfg: Config, path: PathBuf, source: Option<PathBuf>, model: Option<String>, at: Vec<f64>, looks: usize) -> Result<()> {
    use handsfree::babycam::{self, Risk};
    if let Some(src) = source {
        let src = std::fs::canonicalize(&src).map_err(|e| anyhow::anyhow!("{}: {e}", src.display()))?;
        cfg.babycam.source = src.display().to_string();
        cfg.save(&path)?;
        println!("Baby cam feed saved in {}: {}", path.display(), src.display());
    }
    if let Some(m) = model {
        cfg.babycam.model = m;
    }
    let agent = setup(cfg, path, false).await?;
    let model = babycam::model_for(&agent).await?;
    let feed = babycam::Feed::open(&babycam::source_path(&agent)).await?;
    println!(
        "Feed: {} ({:.0} s, {}x{}, {:.0} fps)\nVision model: {model} via {} ({})\n",
        feed.path.display(),
        feed.duration,
        feed.width,
        feed.height,
        feed.fps,
        if agent.backend.is_lemonade() { "Lemonade" } else { "an OpenAI-compatible dev server" },
        agent.backend.client.base_url()
    );
    agent.babycam.set_feed(feed);
    let moments: Vec<Option<f64>> = if at.is_empty() { (0..looks).map(|_| None).collect() } else { at.into_iter().map(Some).collect() };
    let mut worst = Risk::None;
    for t in moments {
        let (a, _) = babycam::look_once(&agent, &model, t).await?;
        if !a.children.is_empty() {
            agent.babycam.saw_children();
        }
        worst = worst.max(a.level);
        let flags: Vec<String> = a.triggers.iter().map(|t| format!("{} ({:?})", t.key, t.level).to_lowercase()).collect();
        let kids: Vec<&str> = a.children.iter().map(|c| c.label.as_str()).collect();
        println!(
            "{:>6.1}s  {:<7} {:>5.1}s  {}\n         children: {}{}",
            a.video_t,
            format!("{:?}", a.level).to_uppercase(),
            a.latency_ms as f64 / 1000.0,
            a.error.as_deref().unwrap_or(&a.summary),
            if kids.is_empty() { "none".to_string() } else { kids.join(", ") },
            if flags.is_empty() { String::new() } else { format!("\n         flags: {}", flags.join(", ")) },
        );
    }
    println!("\nHighest risk seen: {}", worst.word());
    Ok(())
}

async fn demo(cfg: &Config, open: bool) -> Result<()> {
    let ws = handsfree::workspace::Workspace::new(cfg.workspace_dir());
    std::fs::create_dir_all(ws.root())?;
    ws.reset_demo()?;
    println!("Demo ready in {}", ws.root().display());
    println!("  form:    {}", ws.demo_url());
    println!("  inbox:   {}", ws.list("inbox")?);
    println!("  ledger:  {} (header only)", handsfree::workspace::CSV);
    println!("\nThen run `handsfree` and say (or type):");
    println!("  \"File this receipt in my expense form.\"");
    println!("  German: \"Trag den Beleg in mein Spesenformular ein.\"");
    println!("Afterwards: `handsfree replay --show --rerun` checks the transcript and re-runs it against a reset demo.");
    if open {
        let b = handsfree::browse::Browse::new(cfg.browser.headless);
        println!("{}", b.open(&ws.demo_url()).await?);
    }
    Ok(())
}

/// Re-run a recorded session's actions against the reset demo, never calling
/// the model, and check the page looks the same and the files come out the same.
async fn rerun_session(cfg: &Config, path: Option<PathBuf>, headless: bool) -> Result<()> {
    use handsfree::browse::Browse;
    use kernel::{Effect, Event as K, Proposal};
    let path = path.or_else(handsfree::gate::latest_transcript).ok_or_else(|| anyhow::anyhow!("no transcript"))?;
    let (_, entries) = kernel::transcript::read(&path)?;
    let proposals: std::collections::BTreeMap<u64, Proposal> = entries
        .iter()
        .filter_map(|e| if let K::Propose(p) = &e.stamped.event { Some((p.id, p.clone())) } else { None })
        .collect();
    let expected = entries.iter().rev().find_map(|e| if let K::Artifacts { hashes } = &e.stamped.event { Some(hashes.clone()) } else { None });
    let ws = handsfree::workspace::Workspace::new(cfg.workspace_dir());
    std::fs::create_dir_all(ws.root())?;
    ws.reset_demo()?;
    println!("\nRe-running against the reset demo ({}); the model is not called.", ws.root().display());
    let browse = Browse::new(headless);
    let (mut ran, mut skipped, mut page_checks) = (0, 0, 0);
    let mut problems = Vec::new();
    for e in &entries {
        if let K::Observe { snapshot } = &e.stamped.event {
            if browse.active().await {
                let (now, _) = browse.look().await?;
                page_checks += 1;
                if &now != snapshot {
                    problems.push(format!("step {}: the page looks different from the recording", e.seq));
                }
            }
        }
        for f in &e.effects {
            let Effect::Execute { id, tool, args, .. } = f else { continue };
            let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
            let target = proposals.get(id).and_then(|p| p.target.clone());
            let r: Result<String> = match tool.as_str() {
                "browser_open" => {
                    let u = s("url");
                    let url = match u.to_lowercase().trim_start_matches("the ") {
                        "demo" | "expense form" | "expense page" | "expenses" | "expense report" | "spesenformular" | "formular" => ws.demo_url(),
                        _ => u,
                    };
                    browse.open(&url).await
                }
                "browser_fill" | "browser_select" | "browser_check" | "browser_click" => match &target {
                    None => Err(anyhow::anyhow!("no recorded target")),
                    Some(t) => {
                        let w = match tool.as_str() {
                            "browser_fill" => browse.fill(t, &s("text")).await,
                            "browser_select" => browse.select(t, &s("option")).await,
                            "browser_check" => browse.check(t, args.get("checked").and_then(|v| v.as_bool()).unwrap_or(true)).await,
                            _ => browse.click(t).await,
                        }?;
                        if w.verified == Some(false) {
                            problems.push(format!("#{id} {tool}: read-back didn't match"));
                        }
                        Ok(w.text)
                    }
                },
                "browser_press" => browse.press(&s("key")).await,
                "append_csv" => ws.append_csv(&if s("file").is_empty() { handsfree::workspace::CSV.to_string() } else { s("file") }, &args["row"]),
                "file_document" => ws.file_doc(&s("path")),
                // Reads change nothing; desktop actions can't be reset, so they are shown, not re-run.
                _ => {
                    skipped += 1;
                    println!("  #{id:<3} {tool:<16} (not re-run)");
                    continue;
                }
            };
            ran += 1;
            match r {
                Ok(t) => println!("  #{id:<3} {tool:<16} {}", t.lines().next().unwrap_or("").chars().take(90).collect::<String>()),
                Err(err) => {
                    println!("  #{id:<3} {tool:<16} FAILED: {err:#}");
                    problems.push(format!("#{id} {tool} failed: {err:#}"));
                }
            }
        }
    }
    browse.close().await;
    println!("Re-ran {ran} actions ({skipped} shown only); {page_checks} page checks.");
    match expected {
        Some(want) => {
            let got = ws.hashes();
            if got == want {
                println!("Files match the recording: {}", want.keys().cloned().collect::<Vec<_>>().join(", "));
            } else {
                for k in want.keys().chain(got.keys()).collect::<std::collections::BTreeSet<_>>() {
                    if want.get(k) != got.get(k) {
                        problems.push(format!("{k}: {} recorded, {} now", short(want.get(k)), short(got.get(k))));
                    }
                }
            }
        }
        None => println!("(This session recorded no files to compare.)"),
    }
    if problems.is_empty() {
        println!("RERUN OK: same page, same actions, same files.");
        Ok(())
    } else {
        for p in &problems {
            println!("  - {p}");
        }
        anyhow::bail!("RERUN FAILED: {} problem(s)", problems.len())
    }
}

fn short(h: Option<&String>) -> String {
    h.map(|h| h[..12.min(h.len())].to_string()).unwrap_or_else(|| "missing".into())
}

/// Routing test set: where each request goes, and how fast.
async fn eval(cfg: Config, path: PathBuf, file: Option<PathBuf>) -> Result<()> {
    let text = match &file {
        Some(f) => std::fs::read_to_string(f)?,
        None => include_str!("../eval/routing.jsonl").to_string(),
    };
    let agent = setup(cfg, path, true).await?;
    let (mut ok, mut total, mut needs_router) = (0, 0, 0);
    let mut times: Vec<f64> = Vec::new();
    let mut misses = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("//")) {
        let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("bad line: {line}"))?;
        let (t, want) = (v["text"].as_str().unwrap_or(""), v["expect"].as_str().unwrap_or(""));
        let start = std::time::Instant::now();
        let got = agent.classify(t).await;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        total += 1;
        let hit = match want.split_once(':') {
            Some(("grammar", tool)) => got.starts_with("grammar:") && got.contains(tool),
            _ if want == "grammar" => got.starts_with("grammar:"),
            _ => got == want,
        };
        if hit {
            ok += 1;
        } else if want == "chat" && got == "planner" && !agent.backend.available.decision {
            needs_router += 1;
        } else {
            misses.push(format!("  {t:<52} want {want:<26} got {got}"));
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| times.get(((times.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(0.0);
    println!("Routing eval: {ok}/{total} as expected{}.", if needs_router > 0 { format!(", {needs_router} need the router model (not available)") } else { String::new() });
    println!("Time to decide: median {:.2} ms, p95 {:.2} ms, max {:.2} ms", pct(0.5), pct(0.95), pct(1.0));
    if !misses.is_empty() {
        println!("Misses:");
        for m in &misses {
            println!("{m}");
        }
    }
    Ok(())
}

async fn doctor(cfg: Config, path: PathBuf) -> Result<()> {
    println!("handsfree {}  ({:?})", env!("CARGO_PKG_VERSION"), hands::Os::current());
    println!("Settings: {}{}", path.display(), if path.exists() { "" } else { "  (not created yet: run `handsfree init`)" });
    println!("Data:     {}", config::data_dir().display());
    let b = Backend::connect(&cfg).await;
    println!("\nAI server");
    match &b.info {
        Some(i) => {
            println!("  {} answered: {}{}", b.client.base_url(), if b.is_lemonade() { "Lemonade" } else { "OpenAI-compatible server" }, i.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default());
            if !i.loaded.is_empty() {
                println!("  loaded now: {}", i.loaded.join(", "));
            }
        }
        None => println!("  none: {}", b.error.as_deref().unwrap_or("")),
    }
    println!("\nProfile: {}", b.profile.name());
    let m = &b.models;
    let row = |job: &str, model: Option<&str>, ok: bool| {
        match model {
            Some(x) => println!("  {:<10} {:<32} {:<12} {}", job, x, format!("{:?}", engine_of(x)), if ok { "ready" } else { "MISSING (run `handsfree setup`)" }),
            None => println!("  {:<10} {:<32}", job, "(none)"),
        }
    };
    row("speech in", m.asr.as_deref(), b.available.asr);
    row("embedding", m.embed.as_deref(), b.available.embed);
    row("router", m.decision.as_deref(), b.available.decision);
    row("planner", Some(&m.planner), b.available.planner);
    row("vision", m.vision.as_deref(), b.available.vision);
    row("speech out", m.tts.as_deref(), b.available.tts);
    if !m.pin.is_empty() {
        println!("  pinned at start: {}", m.pin.join(", "));
    }
    for f in &b.findings {
        println!("  {:?}: {}", f.level, f.message);
    }
    println!("\nMicrophones");
    let mics = voice::input_devices();
    if mics.is_empty() {
        println!("  none found");
    }
    for d in mics {
        println!("  {d}");
    }
    println!("\nParts");
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()));
    for name in ["handsfree-hands", "handsfree-overlay"] {
        let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
        let found = dir.as_ref().map(|d| d.join(&file)).filter(|p| p.exists());
        println!("  {:<16} {}", name, found.map(|p| p.display().to_string()).unwrap_or_else(|| "not built (cargo build --release)".into()));
    }
    println!("\nPermissions");
    match hands::Os::current() {
        hands::Os::MacOs => {
            println!("  macOS asks once for each of these; allow them for the app you run handsfree from (e.g. Terminal):");
            println!("  - Accessibility: pressing keys, clicking buttons, reading windows");
            println!("  - Automation: controlling System Events, Notes and other apps");
            println!("  - Screen Recording: describe-screen and explain-this");
            println!("  - Microphone: voice input");
        }
        hands::Os::Windows => {
            println!("  No special permissions. Apps running as administrator can't be controlled from a normal window;");
            println!("  run handsfree as administrator only if you need that.");
        }
        hands::Os::Other => println!("  Most actions are not available on this system yet."),
    }
    let mem = Memory::open(&config::data_dir().join("handsfree.db"))?;
    match mem.verify_audit() {
        Ok(n) => println!("\nAudit log: {n} entries, chain intact."),
        Err(e) => println!("\nAudit log: PROBLEM: {e}"),
    }
    Ok(())
}

fn models(cfg: &Config, only: Option<&str>) {
    for p in Profile::all() {
        if only.is_some_and(|o| Profile::parse(o) != Some(*p)) {
            continue;
        }
        let m = cfg.model_set(*p);
        println!("{}  (server {})", p.name(), p.default_base_url());
        let show = |job: &str, x: Option<&str>| {
            if let Some(x) = x {
                println!("  {:<10} {:<32} {:?}", job, x, engine_of(x));
            }
        };
        show("speech in", m.asr.as_deref());
        show("embedding", m.embed.as_deref());
        show("router", m.decision.as_deref());
        show("router LLM", m.router_llm.as_deref());
        show("planner", Some(&m.planner));
        show("vision", m.vision.as_deref());
        show("speech out", m.tts.as_deref());
        let findings = lint(*p, &m);
        if findings.is_empty() {
            println!("  NPU rules: ok");
        }
        for f in findings {
            println!("  {:?}: {}", f.level, f.message);
        }
        println!();
    }
}

fn commands(cfg: &Config) {
    println!("Things you can say (no AI model needed for these):\n");
    for (group, phrases) in grammar::EXAMPLES {
        println!("{group}");
        for p in *phrases {
            println!("  \"{p}\"");
        }
    }
    println!("\nAnything else goes to the AI planner, which can combine these actions:\n");
    for t in handsfree::tools::all_tools() {
        let tier = handsfree::tools::tier_for(t.name, &serde_json::json!({}), cfg);
        println!("  {:?}  {:<16} {}", tier, t.name, t.description);
    }
    println!("\nT0 runs silently, T1 is announced, T2 asks you to confirm, T3 also needs a key press or click.");
    if !cfg.macros.is_empty() {
        println!("\nYour macros:");
        for m in &cfg.macros {
            println!("  \"{}\" -> {}", m.phrases.join("\" / \""), m.steps.iter().map(|s| s.tool.as_str()).collect::<Vec<_>>().join(", "));
        }
    }
}
