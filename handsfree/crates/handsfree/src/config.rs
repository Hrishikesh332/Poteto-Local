//! User settings. Everything the agent does can be changed here, from the
//! settings sheet, or by editing `config.toml` (`handsfree init` writes one).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hands::Os;
use lemonade::npu::{ModelSet, Profile};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// `auto`, `amd-npu`, `amd-gpu`, `mac-lemonade` or `ollama-dev`.
    pub profile: String,
    pub server: ServerCfg,
    /// Override any model the profile picks. Leave empty to use the profile's.
    pub models: ModelOverrides,
    pub voice: VoiceCfg,
    pub accessibility: AccessibilityCfg,
    pub ui: UiCfg,
    pub policy: PolicyCfg,
    /// Spoken app names -> real app names. `@pad` is the built-in drawing pad.
    pub apps: BTreeMap<String, String>,
    /// Search page, with `{q}` for the query.
    pub search_url: String,
    /// Your own voice commands: say a phrase, run the steps.
    pub macros: Vec<MacroCfg>,
    /// The browser lane.
    pub browser: BrowserCfg,
    /// The one folder the agent may read and write files in. Empty: the
    /// default (`<data dir>/workspace`).
    pub workspace: String,
    /// The baby cam: a nursery camera watched by the local vision model.
    pub babycam: BabycamCfg,
    /// Home robots and smart devices in the physics simulation (`sim/`).
    pub robot: robot::RobotCfg,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BabycamCfg {
    /// The camera feed: a video file played as a live stream. Empty:
    /// `<workspace>/babycam/nursery.mp4`; a relative path is in the workspace.
    pub source: String,
    /// Shown on the feed.
    pub camera_name: String,
    /// Vision model in Lemonade. Empty: the profile's vision model.
    pub model: String,
    /// Least time between two looks (ms). The model's own speed is the real limit.
    pub interval_ms: u32,
    /// Speak alerts from this level up: `high`, `medium`, `all` or `off`.
    pub speak: String,
    /// Seconds before the same alert is raised again.
    pub cooldown_s: u32,
    /// How the model writes boxes: `auto` (by model name), `pixels` or `normalized` (0-1000).
    pub box_units: String,
}

impl Default for BabycamCfg {
    fn default() -> Self {
        Self {
            source: String::new(),
            camera_name: "Nursery".into(),
            model: String::new(),
            interval_ms: 1000,
            speak: "high".into(),
            cooldown_s: 20,
            box_units: "auto".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct BrowserCfg {
    /// Run the browser without a window (tests, servers). Off for demos.
    pub headless: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerCfg {
    /// OpenAI-compatible base URL ending in /v1. Empty: the profile's default.
    pub base_url: String,
    /// Environment variable holding the server API key, if any.
    pub api_key_env: String,
    /// Load and pin the always-on models (speech, embeddings, router) at start.
    pub pin_models: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ModelOverrides {
    pub asr: Option<String>,
    pub embed: Option<String>,
    pub decision: Option<String>,
    pub router_llm: Option<String>,
    pub planner: Option<String>,
    pub vision: Option<String>,
    pub tts: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceCfg {
    /// `push-to-talk` (press Enter or the Talk button), `continuous`
    /// (always listening, best for people who can't use a keyboard) or `text`.
    pub input: String,
    /// Hold this key anywhere to talk, release to send: `right-alt` (Right
    /// Option on a Mac), `left-alt`, `f13`, `f14`, `f15` or `off`.
    pub talk_key: String,
    /// In continuous mode, only act on speech that starts with this phrase.
    pub wake_phrase: String,
    /// `auto` (detect English or German each turn), `en` or `de`.
    pub language: String,
    /// Lemonade speech model for German replies (Kokoro has no German voice).
    /// Empty, or not installed: the system's German voice.
    pub tts_de: String,
    /// Voice for German replies. For OpenMOSS models, a description such as
    /// "a calm female voice"; empty for the model's default.
    pub voice_de: String,
    /// How long a pause ends your command. Raise it if you speak slowly.
    pub silence_ms: u32,
    /// Microphone sensitivity: lower hears quieter voices.
    pub sensitivity: f32,
    /// `auto` (Lemonade's Kokoro, else the system voice), `lemonade`, `system` or `off`.
    pub tts: String,
    pub voice: String,
    pub speed: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AccessibilityCfg {
    /// `brief`, `normal` or `detailed` spoken replies.
    pub verbosity: String,
    /// Say what each action did.
    pub announce_actions: bool,
    /// Allow voice alone to confirm the riskiest (T3) actions. Off by
    /// default; turn on if you cannot use a keyboard or mouse.
    pub voice_only_confirm: bool,
    /// After each action, briefly describe what changed on screen.
    pub describe_after_actions: bool,
    /// Bigger text and controls in the display and settings.
    pub large_text: bool,
    pub high_contrast: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiCfg {
    /// The small floating button that opens the menu.
    pub toolkit: bool,
    /// Edge glow while the agent works: `auto` (on) or `off`.
    pub glow: String,
    /// Port for the local pages (127.0.0.1 only); 0 picks a free one.
    pub panel_port: u16,
    /// Open the settings sheet at start.
    pub open_panel_on_start: bool,
    /// Moving effects in the glow and the button. Off keeps the colours but
    /// stops the motion (the system's reduced-motion setting does the same).
    pub animations: bool,
    /// How fast the glow and the button's ring move: `slow`, `normal` or `fast`.
    pub animation_speed: String,
    /// Brightness of the screen-edge glow, in percent (10 to 100).
    pub glow_intensity: u8,
    /// The halo and trailing dot around the mouse pointer.
    pub cursor_halo: bool,
}

impl UiCfg {
    /// Multiplier for animation durations: above 1 is slower.
    pub fn speed_factor(&self) -> f32 {
        match self.animation_speed.trim().to_lowercase().as_str() {
            "slow" => 1.75,
            "fast" => 0.55,
            _ => 1.0,
        }
    }

    /// Glow brightness as a 0.1 to 1 factor.
    pub fn intensity(&self) -> f32 {
        f32::from(self.glow_intensity.clamp(10, 100)) / 100.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PolicyCfg {
    /// Router confidence needed to act without planning.
    pub confidence: f64,
    /// Most tool calls the planner may make for one request.
    pub max_steps: usize,
    /// Change an action's risk tier, e.g. `quit_app = "T1"`.
    pub tiers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroCfg {
    pub phrases: Vec<String>,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Step {
    pub tool: String,
    #[serde(default)]
    pub args: Value,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            profile: "auto".into(),
            server: ServerCfg::default(),
            models: ModelOverrides::default(),
            voice: VoiceCfg::default(),
            accessibility: AccessibilityCfg::default(),
            ui: UiCfg::default(),
            policy: PolicyCfg::default(),
            apps: default_aliases(Os::current()),
            search_url: "https://duckduckgo.com/?q={q}".into(),
            macros: vec![MacroCfg {
                phrases: vec!["start my day".into(), "good morning".into()],
                steps: vec![
                    Step { tool: "open_app".into(), args: serde_json::json!({"name": "calendar"}) },
                    Step { tool: "open_app".into(), args: serde_json::json!({"name": "mail"}) },
                ],
            }],
            browser: BrowserCfg::default(),
            workspace: String::new(),
            babycam: BabycamCfg::default(),
            robot: robot::RobotCfg::default(),
        }
    }
}

impl Default for ServerCfg {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            api_key_env: "LEMONADE_API_KEY".into(),
            pin_models: true,
        }
    }
}

impl Default for VoiceCfg {
    fn default() -> Self {
        Self {
            input: "push-to-talk".into(),
            talk_key: "right-alt".into(),
            wake_phrase: String::new(),
            language: "auto".into(),
            tts_de: "MOSS-TTS-Local".into(),
            voice_de: String::new(),
            silence_ms: 900,
            sensitivity: 1.0,
            tts: "auto".into(),
            voice: "af_heart".into(),
            speed: 1.0,
        }
    }
}

impl Default for AccessibilityCfg {
    fn default() -> Self {
        Self {
            verbosity: "normal".into(),
            announce_actions: true,
            voice_only_confirm: false,
            describe_after_actions: false,
            large_text: false,
            high_contrast: false,
        }
    }
}

impl Default for UiCfg {
    fn default() -> Self {
        Self {
            toolkit: true,
            glow: "auto".into(),
            panel_port: 0,
            open_panel_on_start: false,
            animations: true,
            animation_speed: "normal".into(),
            glow_intensity: 100,
            cursor_halo: true,
        }
    }
}

impl Default for PolicyCfg {
    fn default() -> Self {
        Self { confidence: 0.85, max_steps: 8, tiers: BTreeMap::new() }
    }
}

/// The same spoken names work on both systems.
pub fn default_aliases(os: Os) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for pad in ["drawing pad", "drawing board", "whiteboard", "sketch pad", "sketchpad", "pad", "canvas", "board"] {
        m.insert(pad.to_string(), "@pad".to_string());
    }
    let pairs: &[(&str, &str)] = match os {
        Os::Windows => &[
            ("browser", "Microsoft Edge"),
            ("web browser", "Microsoft Edge"),
            ("edge", "Microsoft Edge"),
            ("chrome", "Google Chrome"),
            ("notes", "Notepad"),
            ("notepad", "Notepad"),
            ("text editor", "Notepad"),
            ("files", "File Explorer"),
            ("file explorer", "File Explorer"),
            ("finder", "File Explorer"),
            ("settings", "Settings"),
            ("system settings", "Settings"),
            ("calculator", "Calculator"),
            ("mail", "Outlook"),
            ("email", "Outlook"),
            ("calendar", "Outlook"),
            ("paint", "Paint"),
            ("music", "Media Player"),
            ("word", "Word"),
            ("terminal", "Terminal"),
        ],
        _ => &[
            ("browser", "Safari"),
            ("web browser", "Safari"),
            ("edge", "Microsoft Edge"),
            ("chrome", "Google Chrome"),
            ("notes", "Notes"),
            ("notepad", "TextEdit"),
            ("text editor", "TextEdit"),
            ("files", "Finder"),
            ("file explorer", "Finder"),
            ("finder", "Finder"),
            ("settings", "System Settings"),
            ("system settings", "System Settings"),
            ("calculator", "Calculator"),
            ("mail", "Mail"),
            ("email", "Mail"),
            ("calendar", "Calendar"),
            ("paint", "@pad"),
            ("music", "Music"),
            ("word", "Microsoft Word"),
            ("terminal", "Terminal"),
        ],
    };
    for (k, v) in pairs {
        m.insert(k.to_string(), v.to_string());
    }
    // German names for the same apps ("öffne Notizen").
    let german: &[(&str, &str)] = &[
        ("notizen", "notes"),
        ("notizblock", "notepad"),
        ("editor", "text editor"),
        ("rechner", "calculator"),
        ("taschenrechner", "calculator"),
        ("dateien", "files"),
        ("datei-explorer", "file explorer"),
        ("explorer", "file explorer"),
        ("einstellungen", "settings"),
        ("systemeinstellungen", "system settings"),
        ("kalender", "calendar"),
        ("musik", "music"),
        ("e-mail", "email"),
        ("zeichenbrett", "drawing pad"),
        ("tafel", "whiteboard"),
    ];
    for (de, en) in german {
        if let Some(v) = m.get(*en).cloned() {
            m.insert(de.to_string(), v);
        }
    }
    m
}

pub fn config_dir() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join("handsfree")
}

impl Config {
    pub fn workspace_dir(&self) -> PathBuf {
        if self.workspace.trim().is_empty() {
            crate::workspace::Workspace::default_root()
        } else {
            PathBuf::from(self.workspace.trim())
        }
    }
}

pub fn data_dir() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("handsfree")
}

pub fn default_path() -> PathBuf {
    config_dir().join("config.toml")
}

impl Config {
    pub fn load(path: Option<&Path>) -> Result<(Config, PathBuf)> {
        let path = path.map(Path::to_path_buf).unwrap_or_else(default_path);
        if !path.exists() {
            return Ok((Config::default(), path));
        }
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let mut cfg: Config = toml::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        // Built-in aliases stay available unless the user overrides them.
        let mut merged = default_aliases(Os::current());
        merged.extend(cfg.apps.into_iter().map(|(k, v)| (k.to_lowercase(), v)));
        cfg.apps = merged;
        Ok((cfg, path))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    /// The profile's models with the user's overrides applied.
    pub fn model_set(&self, profile: Profile) -> ModelSet {
        let mut m = profile.models();
        let o = &self.models;
        let pick = |v: &Option<String>| v.as_ref().map(|s| s.trim().to_string());
        let opt = |cur: &mut Option<String>, v: &Option<String>| {
            if let Some(s) = pick(v) {
                *cur = if s.is_empty() || s == "off" { None } else { Some(s) };
            }
        };
        opt(&mut m.asr, &o.asr);
        opt(&mut m.embed, &o.embed);
        opt(&mut m.decision, &o.decision);
        opt(&mut m.router_llm, &o.router_llm);
        opt(&mut m.vision, &o.vision);
        opt(&mut m.tts, &o.tts);
        if let Some(p) = pick(&o.planner).filter(|s| !s.is_empty()) {
            m.planner = p;
        }
        m.pin.retain(|p| [&m.asr, &m.embed, &m.decision, &m.router_llm].iter().any(|x| x.as_deref() == Some(p.as_str())));
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_animation_options_default_and_map() {
        // An older config without the new keys keeps today's look.
        let ui: UiCfg = toml::from_str("glow = \"auto\"").unwrap();
        assert!(ui.animations && ui.cursor_halo);
        assert_eq!((ui.speed_factor(), ui.intensity()), (1.0, 1.0));
        let ui: UiCfg = toml::from_str("animation_speed = \"Fast\"\nglow_intensity = 3").unwrap();
        assert_eq!((ui.speed_factor(), ui.intensity()), (0.55, 0.1));
        let ui = UiCfg { animation_speed: "slow".into(), ..UiCfg::default() };
        assert_eq!(ui.speed_factor(), 1.75);
    }

    #[test]
    fn default_config_round_trips_through_toml() {
        let cfg = Config::default();
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.profile, "auto");
        assert_eq!(back.macros[0].steps, cfg.macros[0].steps);
    }

    #[test]
    fn older_configs_get_the_default_talk_key() {
        let cfg: Config = toml::from_str("[voice]\ninput = \"push-to-talk\"\n").unwrap();
        assert_eq!(cfg.voice.talk_key, "right-alt");
        let cfg: Config = toml::from_str("[voice]\ntalk_key = \"off\"\n").unwrap();
        assert_eq!(cfg.voice.talk_key, "off");
    }

    #[test]
    fn overrides_apply_and_off_disables() {
        let mut cfg = Config::default();
        cfg.models.planner = Some("Qwen3.5-4B-GGUF".into());
        cfg.models.decision = Some("off".into());
        let m = cfg.model_set(Profile::AmdNpu);
        assert_eq!(m.planner, "Qwen3.5-4B-GGUF");
        assert!(m.decision.is_none());
        assert!(!m.pin.contains(&"d3-lite-FLM".to_string()));
    }

    #[test]
    fn both_systems_have_the_same_spoken_names() {
        let mac = default_aliases(Os::MacOs);
        let win = default_aliases(Os::Windows);
        let a: Vec<_> = mac.keys().collect();
        let b: Vec<_> = win.keys().collect();
        assert_eq!(a, b);
        assert_eq!(win["drawing pad"], "@pad");
    }
}
