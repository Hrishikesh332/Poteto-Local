//! Home robots and the smart home, running in a physics simulation.
//!
//! The house lives in `sim/` (Python, MuJoCo): Stretch 3 from Hello Robot, a
//! helper robot with LeRobot's SO-101 arm on a mobile base, a robot vacuum,
//! and the smart devices (lights with wall switches, TV, fan, stove, kettle,
//! fridge, blinds, front-door lock, thermostat), all physical. Its server
//! listens on 127.0.0.1 only. This crate is the agent's side of it:
//!
//! * [`tools`]: the tool specs, with the risk tier of each.
//! * [`raise`]: tiers that go up with the arguments (heat sources, the front
//!   door, medication) so the gate reads them back and asks first.
//! * [`grammar::parse`]: instant phrases ("lights off", "bring me my glasses").
//! * [`call`]: run a tool against the simulator.
//!
//! The language model never moves a joint: it asks for a skill, the
//! simulator plans and runs it, and checks the world afterwards. That check
//! comes back as `verified`, which the kernel records with the result.

pub mod grammar;
pub mod names;

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use hands::{Tier, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RobotCfg {
    /// The robot and home tools. Off: they answer that they are switched off.
    pub enabled: bool,
    /// Where the home simulator listens (`python -m homesim.server`).
    pub url: String,
    /// The simulator's token file. Empty: `<data dir>/handsfree/homesim.token`.
    pub token_file: String,
    /// Seconds to wait for a robot job before saying it is still going; the
    /// result is spoken when it ends.
    pub wait_s: u32,
    /// Bring up the home viewer, on the room or robot a command is about,
    /// when a home or robot command runs and no viewer is open.
    pub popup: bool,
}

impl Default for RobotCfg {
    fn default() -> Self {
        Self { enabled: true, url: "http://127.0.0.1:8765".into(), token_file: String::new(), wait_s: 30, popup: true }
    }
}

impl RobotCfg {
    pub fn token_path(&self) -> PathBuf {
        if self.token_file.trim().is_empty() {
            dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("handsfree").join("homesim.token")
        } else {
            PathBuf::from(self.token_file.trim())
        }
    }

    /// The viewer page for a camera.
    pub fn view_url(&self, camera: &str) -> String {
        let base = self.url.trim_end_matches('/');
        if camera.is_empty() { format!("{base}/") } else { format!("{base}/#{camera}") }
    }
}

// ----- tools -----

fn obj(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

const ROBOT_PARAM: &str = "which robot: stretch (tall, reaches the floor and high shelves), helper (small arm on a base), or empty to let the house choose";

pub fn tools() -> Vec<ToolSpec> {
    use Tier::*;
    let robot = json!({"type": "string", "description": ROBOT_PARAM});
    vec![
        ToolSpec {
            name: "robot_bring",
            description: "Have a home robot fetch a thing and bring it to the user (on the sofa), like their glasses, phone, keys, a mug, fruit or the TV remote. The robot drives, picks it up and puts it down beside them; the result says whether it really arrived.",
            domain: "robot",
            tier: T1,
            params: obj(json!({"object": {"type": "string"}, "robot": robot.clone(), "to": {"type": "string", "description": "where to bring it; empty: to the user"}}), &["object"]),
            examples: &["bring me my glasses", "fetch the TV remote", "can you get me an apple", "Stretch, bring me my phone"],
        },
        ToolSpec {
            name: "robot_pick_up",
            description: "Have a home robot pick up a thing (from the floor, a table, the counter...) and hold it",
            domain: "robot",
            tier: T1,
            params: obj(json!({"object": {"type": "string"}, "robot": robot.clone()}), &["object"]),
            examples: &["pick up the sock", "grab the keys from the desk", "pick the toy up off the floor"],
        },
        ToolSpec {
            name: "robot_put",
            description: "Have a home robot put down what it is holding (or a named thing) on or in a place: counter, sink, kitchen table, fruit bowl, coffee table, TV stand, shelf, bed, nightstand, laundry basket, desk",
            domain: "robot",
            tier: T1,
            params: obj(json!({"place": {"type": "string"}, "object": {"type": "string"}, "robot": robot.clone()}), &["place"]),
            examples: &["put it in the sink", "put the sock in the laundry basket", "tidy the mug onto the kitchen table"],
        },
        ToolSpec {
            name: "robot_go_to",
            description: "Send a home robot to a room or place, or back home to its dock",
            domain: "robot",
            tier: T1,
            params: obj(json!({"place": {"type": "string"}, "robot": robot.clone()}), &["place"]),
            examples: &["send Stretch to the kitchen", "helper, go back to your dock", "move the robot to the bedroom"],
        },
        ToolSpec {
            name: "vacuum_clean",
            description: "Have the robot vacuum clean the floor of a room (kitchen, living room, bedroom, study), then return to its dock",
            domain: "robot",
            tier: T1,
            params: obj(json!({"room": {"type": "string"}}), &[]),
            examples: &["vacuum the living room", "clean the kitchen floor", "start the robot vacuum"],
        },
        ToolSpec {
            name: "robot_find",
            description: "Say where a thing in the home is (keys, glasses, phone, pills...)",
            domain: "robot",
            tier: T0,
            params: obj(json!({"object": {"type": "string"}}), &["object"]),
            examples: &["where are my keys", "where did I leave my glasses", "have you seen my phone"],
        },
        ToolSpec {
            name: "robot_look",
            description: "Look through a home robot's camera and say what things it can see",
            domain: "robot",
            tier: T0,
            params: obj(json!({"robot": robot.clone()}), &[]),
            examples: &["what can Stretch see", "look around with the robot"],
        },
        ToolSpec {
            name: "robot_status",
            description: "Say what the home robots are doing and where they are, and how the house is (lights, doors, appliances)",
            domain: "robot",
            tier: T0,
            params: obj(json!({}), &[]),
            examples: &["what are the robots doing", "where is the vacuum", "home status"],
        },
        ToolSpec {
            name: "robot_stop",
            description: "Stop the home robots at once (or one of them): they hold still where they are",
            domain: "robot",
            tier: T0,
            params: obj(json!({"robot": robot}), &[]),
            examples: &["stop the robots", "stop the vacuum", "freeze Stretch"],
        },
        ToolSpec {
            name: "robot_open_view",
            description: "Show the simulated home: live cameras of the rooms, robots and front door, with switches and a stop button",
            domain: "robot",
            tier: T0,
            params: obj(json!({"camera": {"type": "string", "description": "overview, living_room, kitchen, bedroom, study, front_door, stretch_follow, helper_follow or helper_eye"}}), &[]),
            examples: &["show me the robots", "open the home view", "show the front door camera", "show me the kitchen", "switch to stretch's camera"],
        },
        ToolSpec {
            name: "robot_reset",
            description: "Put the simulated home back how it started: robots home, things back in place, devices reset",
            domain: "robot",
            tier: T2,
            params: obj(json!({}), &[]),
            examples: &["reset the simulated home", "reset the home simulation"],
        },
        ToolSpec {
            name: "home_control",
            description: "Control a smart-home device: lights (on, off, dim, brightness 0-100), TV, ceiling fan (on, off, low, medium, high), stove, kettle, fridge door (open, close), microwave (on with value = seconds, off, open, close), washing machine (on to start a wash, off), blinds (open, close), front door (lock, unlock, open, close), thermostat (set degrees C, warmer, cooler). 'lights' alone means the room the user is in; 'all lights' and 'everything' work too.",
            domain: "home",
            tier: T1,
            params: obj(json!({
                "device": {"type": "string", "description": "e.g. kitchen light, lights, all lights, tv, fan, stove, kettle, fridge, microwave, washing machine, blinds, bedroom blinds, front door, thermostat, everything"},
                "action": {"type": "string", "description": "on, off, dim, brighten, set, open, close, lock, unlock, warmer, cooler"},
                "value": {"type": ["number", "string"], "description": "brightness percent, fan speed, degrees, or microwave seconds"}
            }), &["device", "action"]),
            examples: &["turn off the kitchen light", "dim the lights to 30 percent", "lock the front door", "set the thermostat to 21", "open the blinds", "turn on the TV"],
        },
        ToolSpec {
            name: "home_scene",
            description: "Run a home scene: good night (lights, TV, fan, stove off; blinds closed; door locked), movie (lights dimmed, TV on, blinds closed), morning (blinds open, kitchen light, kettle on), away (everything off, door locked), home (lights on, blinds open)",
            domain: "home",
            tier: T1,
            params: obj(json!({"scene": {"type": "string", "enum": ["good night", "movie", "morning", "away", "home"]}}), &["scene"]),
            examples: &["good night", "movie time", "I'm leaving", "I'm home", "start the morning scene"],
        },
        ToolSpec {
            name: "home_status",
            description: "Say how the home's devices are: which lights are on, the TV, fan, stove, kettle, fridge, blinds, whether the front door is locked, and the temperature",
            domain: "home",
            tier: T0,
            params: obj(json!({"device": {"type": "string"}}), &[]),
            examples: &["is the stove on", "is the front door locked", "what's the temperature inside", "which lights are on"],
        },
    ]
}

pub fn is_tool(name: &str) -> bool {
    name.starts_with("robot_") || name.starts_with("home_") || name == "vacuum_clean"
}

fn s<'a>(args: &'a Value, k: &str) -> &'a str {
    args.get(k).and_then(|v| v.as_str()).unwrap_or("").trim()
}

fn words(t: &str) -> Vec<String> {
    t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

fn any_word(t: &str, list: &[&str]) -> bool {
    let w = words(t);
    list.iter().any(|x| w.iter().any(|y| y == x))
}

fn turns_on(action: &str) -> bool {
    matches!(action.to_lowercase().trim(), "on" | "turn on" | "switch on" | "start" | "boil" | "toggle")
}

/// A higher tier for riskier arguments: heat sources switched on, the front
/// door unlocked or opened, and medication fetched are read back first.
pub fn raise(tool: &str, args: &Value) -> Option<Tier> {
    match tool {
        "robot_bring" | "robot_pick_up" if any_word(s(args, "object"), names::MEDICATION) => Some(Tier::T2),
        "home_control" => {
            let (d, a) = (s(args, "device"), s(args, "action").to_lowercase());
            let door = any_word(d, &["door", "lock", "entrance"]);
            if door && matches!(a.as_str(), "unlock" | "open") {
                return Some(Tier::T2);
            }
            if any_word(d, names::HEAT) && turns_on(&a) {
                return Some(Tier::T2);
            }
            None
        }
        // the morning scene switches the kettle on
        "home_scene" if s(args, "scene").to_lowercase().contains("morning") => Some(Tier::T2),
        _ => None,
    }
}

/// What will happen, in words, for the spoken read-back.
pub fn readback(tool: &str, args: &Value) -> String {
    let robot = match s(args, "robot") {
        "" => "a robot".to_string(),
        "helper" => "the helper robot".to_string(),
        r => r[..1].to_uppercase() + &r[1..],
    };
    match tool {
        "robot_bring" => format!("have {robot} bring you the {}", s(args, "object")),
        "robot_pick_up" => format!("have {robot} pick up the {}", s(args, "object")),
        "robot_put" => format!("have {robot} put it on the {}", s(args, "place")),
        "robot_go_to" => format!("send {robot} to the {}", s(args, "place")),
        "vacuum_clean" => format!("vacuum the {}", if s(args, "room").is_empty() { "living room" } else { s(args, "room") }),
        "robot_reset" => "reset the simulated home".into(),
        "home_scene" => format!("run the {} scene", s(args, "scene")),
        "home_control" => {
            let (d, a) = (s(args, "device"), s(args, "action"));
            match (a.to_lowercase().as_str(), args.get("value")) {
                ("on" | "off", _) => format!("turn {a} the {d}"),
                (_, Some(v)) if !v.is_null() => format!("{a} the {d} to {}", v.as_str().map(str::to_string).unwrap_or(v.to_string())),
                _ => format!("{a} the {d}"),
            }
        }
        _ => format!("run {}", tool.replace('_', " ")),
    }
}

// ----- talking to the simulator -----

/// What a tool did.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub ok: bool,
    pub text: String,
    /// Did the world really change? (None: nothing to check)
    pub verified: Option<bool>,
    /// A robot job still running: its task id, to report when it ends.
    pub pending: Option<String>,
    /// A page to show the user.
    pub open: Option<String>,
}

fn http() -> &'static reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().no_proxy().build().expect("http client"))
}

fn not_running(cfg: &RobotCfg) -> anyhow::Error {
    anyhow!(
        "The home simulator isn't running. Start it with `handsfree robot` (or `python -m homesim.server` in sim/), then ask again. ({})",
        cfg.url
    )
}

fn token(cfg: &RobotCfg) -> Result<String> {
    let p = cfg.token_path();
    let t = std::fs::read_to_string(&p).map_err(|_| not_running(cfg))?;
    Ok(t.trim().to_string())
}

fn local(cfg: &RobotCfg) -> Result<String> {
    let base = cfg.url.trim_end_matches('/').to_string();
    let host = base.trim_start_matches("http://").split(['/', ':']).next().unwrap_or("");
    if !base.starts_with("http://") || !matches!(host, "127.0.0.1" | "localhost" | "[") {
        bail!("The home simulator must be on this computer (http://127.0.0.1); [robot] url is {base}.");
    }
    Ok(base)
}

async fn get(cfg: &RobotCfg, path: &str) -> Result<Value> {
    let r = http().get(format!("{}{path}", local(cfg)?)).timeout(Duration::from_secs(10)).send().await.map_err(|_| not_running(cfg))?;
    r.json().await.context("the home simulator sent something unexpected")
}

async fn post(cfg: &RobotCfg, path: &str, body: Value, wait: Duration) -> Result<Value> {
    let r = http()
        .post(format!("{}{path}", local(cfg)?))
        .header("X-Homesim-Token", token(cfg)?)
        .json(&body)
        .timeout(wait + Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| if e.is_timeout() { anyhow!("The home simulator didn't answer in time.") } else { not_running(cfg) })?;
    if r.status() == reqwest::StatusCode::UNAUTHORIZED {
        bail!("The home simulator refused the request: its token changed. Restart it, or check [robot] token_file.");
    }
    r.json().await.context("the home simulator sent something unexpected")
}

fn outcome(v: &Value) -> Outcome {
    Outcome {
        ok: v.get("ok").and_then(Value::as_bool).unwrap_or(false),
        text: v.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
        verified: v.get("verified").and_then(Value::as_bool),
        pending: if v.get("pending").and_then(Value::as_bool) == Some(true) { v.get("task").and_then(Value::as_str).map(str::to_string) } else { None },
        open: None,
    }
}

async fn act(cfg: &RobotCfg, body: Value) -> Result<Outcome> {
    let wait = Duration::from_secs(cfg.wait_s.max(1) as u64);
    let mut body = body;
    body["wait"] = json!(true);
    body["show"] = json!(cfg.popup);
    body["timeout"] = json!(cfg.wait_s.max(1));
    let v = post(cfg, "/api/act", body, wait).await?;
    let mut o = outcome(&v);
    if o.pending.is_some() {
        o.ok = true;
        o.text = format!("{}. I'll tell you when it's done.", o.text.trim_end().trim_end_matches('.'));
    }
    Ok(o)
}

fn opt(args: &Value, k: &str) -> Value {
    match s(args, k) {
        "" => Value::Null,
        v => json!(v),
    }
}

/// Run one robot or home tool.
pub async fn call(cfg: &RobotCfg, tool: &str, args: &Value) -> Result<Outcome> {
    if !cfg.enabled {
        bail!("Robot and home control is switched off in settings ([robot] enabled).");
    }
    let quick = Duration::from_secs(20);
    let o = match tool {
        "robot_bring" => act(cfg, json!({"skill": "bring", "object": s(args, "object"), "robot": opt(args, "robot"), "to": opt(args, "to")})).await?,
        "robot_pick_up" => act(cfg, json!({"skill": "pick", "object": s(args, "object"), "robot": opt(args, "robot")})).await?,
        "robot_put" => act(cfg, json!({"skill": "put", "place": s(args, "place"), "object": opt(args, "object"), "robot": opt(args, "robot")})).await?,
        "robot_go_to" => {
            let p = s(args, "place");
            let skill = if matches!(p.to_lowercase().as_str(), "home" | "dock" | "base" | "charger") { "home" } else { "go_to" };
            act(cfg, json!({"skill": skill, "room": p, "robot": opt(args, "robot")})).await?
        }
        "vacuum_clean" => act(cfg, json!({"skill": "clean", "room": opt(args, "room"), "robot": "vacuum"})).await?,
        "robot_find" => outcome(&post(cfg, "/api/act", json!({"skill": "find", "object": s(args, "object")}), quick).await?),
        "robot_look" => outcome(&post(cfg, "/api/act", json!({"skill": "look", "robot": opt(args, "robot"), "show": cfg.popup}), quick).await?),
        "robot_stop" => outcome(&post(cfg, "/api/stop", json!({"robot": opt(args, "robot")}), quick).await?),
        "robot_reset" => outcome(&post(cfg, "/api/reset", json!({}), quick).await?),
        "home_control" => {
            let mut body = json!({"device": s(args, "device"), "action": s(args, "action"), "show": cfg.popup});
            if let Some(v) = args.get("value").filter(|v| !v.is_null() && v.as_str() != Some("")) {
                body["value"] = v.clone();
            }
            outcome(&post(cfg, "/api/home", body, quick).await?)
        }
        "home_scene" => outcome(&post(cfg, "/api/home", json!({"scene": s(args, "scene"), "show": cfg.popup}), quick).await?),
        "robot_status" => {
            let st = get(cfg, "/api/state").await?;
            Outcome { ok: true, text: status_text(&st, None), verified: None, ..Default::default() }
        }
        "home_status" => {
            let st = get(cfg, "/api/state").await?;
            Outcome { ok: true, text: devices_text(&st, s(args, "device")), verified: None, ..Default::default() }
        }
        "robot_open_view" => {
            // The simulator opens the viewer, or turns an open one to the camera.
            let cam = s(args, "camera");
            let v = post(cfg, "/api/view", json!({"camera": if cam.is_empty() { "overview" } else { cam }, "show": true}), quick).await?;
            let ok = v.get("ok").and_then(Value::as_bool) == Some(true);
            let shown = v.get("opened").and_then(Value::as_bool) == Some(true) || v.get("viewers").and_then(Value::as_u64).unwrap_or(0) > 0;
            if ok && shown {
                outcome(&v)
            } else if !ok && v.get("text").and_then(Value::as_str).is_some_and(|t| t.starts_with("No camera")) {
                outcome(&v)
            } else {
                // an older simulator without /api/view, or one that can't open a browser
                Outcome { ok: true, text: "Here's the home.".into(), open: Some(cfg.view_url(cam)), ..Default::default() }
            }
        }
        _ => bail!("unknown robot tool {tool}"),
    };
    if !o.ok {
        bail!("{}", if o.text.is_empty() { "That didn't work." } else { &o.text });
    }
    Ok(o)
}

/// Wait for a robot job that was still running, then say how it ended.
pub async fn wait_task(cfg: &RobotCfg, id: &str, max: Duration) -> Result<Outcome> {
    let start = std::time::Instant::now();
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let v = get(cfg, &format!("/api/task?id={id}")).await?;
        if v.get("pending").and_then(Value::as_bool) != Some(true) {
            return Ok(outcome(&v));
        }
        if start.elapsed() > max {
            bail!("The robot is still busy.");
        }
    }
}

/// Stop every robot and moving part now (used by the global "stop").
pub async fn stop_all(cfg: &RobotCfg) -> Result<()> {
    if !cfg.enabled || token(cfg).is_err() {
        return Ok(());
    }
    post(cfg, "/api/stop", json!({}), Duration::from_millis(500)).await.map(|_| ())
}

fn robot_name(n: &str) -> &str {
    match n {
        "stretch" => "Stretch",
        "helper" => "The helper robot",
        "vacuum" => "The vacuum",
        x => x,
    }
}

/// "Stretch is idle in the study. The helper robot is in the kitchen, holding the apple..."
pub fn status_text(st: &Value, _only: Option<&str>) -> String {
    let mut out = Vec::new();
    if let Some(robots) = st.get("robots").and_then(Value::as_object) {
        for (n, r) in robots {
            let room = r.get("room").and_then(Value::as_str).unwrap_or("");
            let status = r.get("status").and_then(Value::as_str).unwrap_or("idle");
            let mut line = format!("{} is {status}{}", robot_name(n), if room.is_empty() { String::new() } else { format!(" in the {room}") });
            if let Some(h) = r.get("holding").and_then(Value::as_str) {
                line.push_str(&format!(", holding the {h}"));
            }
            out.push(line + ".");
        }
    }
    if st.get("stopped").and_then(Value::as_bool) == Some(true) {
        out.push("Everything is stopped.".into());
    }
    let on: Vec<String> = st
        .get("home")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|d| d["kind"] == "light" && d["on"] == true).filter_map(|d| d["name"].as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    out.push(if on.is_empty() { "All the lights are off.".into() } else { format!("Lights on: {}.", on.join(", ")) });
    out.join(" ")
}

/// The devices, or the ones a phrase names ("stove", "front door", "lights").
pub fn devices_text(st: &Value, device: &str) -> String {
    let all: Vec<&Value> = st.get("home").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default();
    let want = words(device);
    let lightish = want.iter().any(|w| matches!(w.as_str(), "light" | "lights" | "lamp" | "lamps"));
    let pick: Vec<&&Value> = all
        .iter()
        .filter(|d| {
            if want.is_empty() {
                return true;
            }
            let name = d["name"].as_str().unwrap_or("").to_lowercase();
            let kind = d["kind"].as_str().unwrap_or("");
            (lightish && kind == "light")
                || want.iter().any(|w| w.len() > 2 && !matches!(w.as_str(), "the" | "all" | "lights" | "light") && (name.contains(w.as_str()) || kind == w))
                || (want.iter().any(|w| matches!(w.as_str(), "temperature" | "heating" | "heat" | "ac")) && kind == "thermostat")
                || (want.iter().any(|w| matches!(w.as_str(), "door" | "lock" | "locked")) && kind == "door")
        })
        .collect();
    if pick.is_empty() {
        return format!("I don't know a device called {device}.");
    }
    let texts: Vec<String> = pick.iter().filter_map(|d| d["text"].as_str().map(str::to_string)).collect();
    let mut t = texts.join("; ");
    if let Some(f) = t.get_mut(0..1) {
        f.make_ascii_uppercase();
    }
    t + "."
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_go_up_for_risky_arguments() {
        assert_eq!(raise("home_control", &json!({"device": "stove", "action": "on"})), Some(Tier::T2));
        assert_eq!(raise("home_control", &json!({"device": "stove", "action": "off"})), None);
        assert_eq!(raise("home_control", &json!({"device": "the kettle", "action": "boil"})), Some(Tier::T2));
        assert_eq!(raise("home_control", &json!({"device": "front door", "action": "unlock"})), Some(Tier::T2));
        assert_eq!(raise("home_control", &json!({"device": "front door", "action": "lock"})), None);
        assert_eq!(raise("home_control", &json!({"device": "kitchen light", "action": "on"})), None);
        assert_eq!(raise("home_control", &json!({"device": "microwave", "action": "on", "value": 60})), Some(Tier::T2));
        assert_eq!(raise("home_control", &json!({"device": "washing machine", "action": "on"})), None);
        assert_eq!(raise("robot_bring", &json!({"object": "my pills"})), Some(Tier::T2));
        assert_eq!(raise("robot_bring", &json!({"object": "apple"})), None);
        assert_eq!(raise("home_scene", &json!({"scene": "morning"})), Some(Tier::T2));
        assert_eq!(raise("home_scene", &json!({"scene": "good night"})), None);
    }

    #[test]
    fn tools_are_named_for_this_crate_and_unique() {
        let t = tools();
        let mut names: Vec<&str> = t.iter().map(|x| x.name).collect();
        assert!(names.iter().all(|n| is_tool(n)));
        names.sort();
        names.dedup();
        assert_eq!(names.len(), t.len());
        // every phrase the grammar produces names a real tool
        for p in ["lights off", "bring me the apple", "good night", "is the stove on", "stop the robots", "show me the robots"] {
            let (tool, _) = grammar::parse(p).unwrap();
            assert!(t.iter().any(|x| x.name == tool), "{tool}");
        }
    }

    #[test]
    fn readbacks() {
        assert_eq!(readback("home_control", &json!({"device": "stove", "action": "on"})), "turn on the stove");
        assert_eq!(readback("home_control", &json!({"device": "front door", "action": "unlock"})), "unlock the front door");
        assert_eq!(readback("robot_bring", &json!({"object": "pill bottle", "robot": "stretch"})), "have Stretch bring you the pill bottle");
        assert_eq!(readback("home_scene", &json!({"scene": "morning"})), "run the morning scene");
    }

    #[test]
    fn only_local_simulators() {
        let mut cfg = RobotCfg::default();
        assert!(local(&cfg).is_ok());
        cfg.url = "http://example.com:8765".into();
        assert!(local(&cfg).is_err());
    }

    #[test]
    fn summaries() {
        let st = json!({"robots": {"stretch": {"room": "study", "status": "idle", "holding": null},
                                   "helper": {"room": "kitchen", "status": "idle", "holding": "apple"}},
                        "stopped": false,
                        "home": [{"name": "kitchen light", "kind": "light", "on": true, "text": "kitchen light: on"},
                                 {"name": "stove", "kind": "stove", "on": false, "text": "stove: off"},
                                 {"name": "front door", "kind": "door", "text": "front door: closed, locked"}]});
        let t = status_text(&st, None);
        assert!(t.contains("Stretch is idle in the study.") && t.contains("holding the apple") && t.contains("Lights on: kitchen light."), "{t}");
        assert_eq!(devices_text(&st, "stove"), "Stove: off.");
        assert_eq!(devices_text(&st, "is the front door locked"), "Front door: closed, locked.");
        assert_eq!(devices_text(&st, "lights"), "Kitchen light: on.");
    }
}
