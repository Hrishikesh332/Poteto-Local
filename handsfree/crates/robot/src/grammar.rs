//! Stage 0 for the home: everyday phrases about lights, appliances, scenes
//! and the robots, understood instantly with no model. Only phrases that name
//! something the home really has match; everything else goes on to the
//! router and planner, which see the same tools.

use std::sync::OnceLock;

use regex::{Captures, Regex};
use serde_json::{json, Value};

use crate::names::{DEVICES, OBJECTS, PLACES, ROBOTS, ROOMS, SCENES};

fn alt(words: &[&str]) -> String {
    let mut w: Vec<String> = words.iter().map(|s| regex::escape(s).replace(r"\ ", " ")).collect();
    w.sort_by_key(|s| std::cmp::Reverse(s.len()));
    w.join("|")
}

fn robot_alt() -> String {
    alt(&ROBOTS.iter().map(|(w, _)| *w).collect::<Vec<_>>())
}

fn cap(c: &Captures, name: &str) -> String {
    c.name(name).map(|m| m.as_str().trim().to_string()).unwrap_or_default()
}

fn robot_of(c: &Captures) -> Option<String> {
    for n in ["r", "r2"] {
        let r = cap(c, n).to_lowercase();
        if !r.is_empty() {
            let id = ROBOTS.iter().find(|(w, _)| *w == r).map(|(_, id)| *id).unwrap_or("");
            return (!id.is_empty()).then(|| id.to_string());
        }
    }
    None
}

fn with_robot(mut args: Value, c: &Captures) -> Value {
    if let Some(r) = robot_of(c) {
        args["robot"] = json!(r);
    }
    args
}

/// "thirty five", "35", "70 degrees" -> 35, 70.
fn number(s: &str) -> Option<f64> {
    let s = s.trim().trim_end_matches('%').trim_end_matches("percent").trim().to_lowercase();
    if let Ok(n) = s.parse() {
        return Some(n);
    }
    const W: &[(&str, f64)] = &[
        ("one", 1.0), ("two", 2.0), ("three", 3.0), ("four", 4.0), ("five", 5.0), ("six", 6.0), ("seven", 7.0), ("eight", 8.0),
        ("nine", 9.0), ("ten", 10.0), ("eleven", 11.0), ("twelve", 12.0), ("thirteen", 13.0), ("fourteen", 14.0), ("fifteen", 15.0),
        ("sixteen", 16.0), ("seventeen", 17.0), ("eighteen", 18.0), ("nineteen", 19.0), ("twenty", 20.0), ("thirty", 30.0),
        ("forty", 40.0), ("fifty", 50.0), ("sixty", 60.0), ("seventy", 70.0), ("eighty", 80.0), ("ninety", 90.0),
        ("half", 50.0), ("a hundred", 100.0), ("hundred", 100.0), ("full", 100.0),
    ];
    if let Some((_, v)) = W.iter().find(|(w, _)| *w == s) {
        return Some(*v);
    }
    let mut total = 0.0;
    for w in s.split([' ', '-']) {
        total += W.iter().find(|(n, _)| *n == w).map(|(_, v)| *v)?;
    }
    Some(total)
}

struct Rules {
    on_off_a: Regex,
    on_off_b: Regex,
    on_off_c: Regex,
    dim: Regex,
    brighten: Regex,
    level: Regex,
    open_close: Regex,
    lock: Regex,
    thermo_set: Regex,
    thermo_rel: Regex,
    fan: Regex,
    kettle: Regex,
    appliance: Regex,
    scenes: Vec<(Regex, &'static str)>,
    dev_status: Regex,
    temp_status: Regex,
    bring: Regex,
    pick: Regex,
    put: Regex,
    go: Regex,
    vacuum: Regex,
    find: Regex,
    look: Regex,
    stop: Regex,
    view: Regex,
    status: Regex,
    reset: Regex,
}

fn rules() -> &'static Rules {
    static R: OnceLock<Rules> = OnceLock::new();
    R.get_or_init(|| {
        let dev = alt(DEVICES);
        let obj = alt(OBJECTS);
        let place = alt(PLACES);
        let room = alt(ROOMS);
        let robot = robot_alt();
        let det = r"(?:the |my |our |all (?:of )?the |all )?";
        // "stretch, ...", "ask the helper to ...", "have the robot ..."
        let who = format!(r"(?:(?:ask|tell|have|get) (?P<r>{robot}) to |(?P<r2>{robot})[, ]+(?:please |can you |could you )?)?");
        let light_devs: Vec<&str> = DEVICES.iter().copied().filter(|d| d.contains("light") || d.contains("lamp")).collect();
        let lights = format!(r"(?:(?:{room}) )?(?:lights?|lamps?|lighting)|{}", alt(&light_devs));
        let r = |p: String| Regex::new(&format!("(?i)^(?:{p})$")).expect("home grammar");
        Rules {
            on_off_a: r(format!(r"(?:turn|switch|put|flip|power) (?P<a>on|off) {det}(?P<d>(?:{room}) (?:lights?|lamps?)|{dev})(?: in the (?P<room>{room}))?")),
            on_off_b: r(format!(r"(?:turn|switch|put|flip|power) {det}(?P<d>(?:{room}) (?:lights?|lamps?)|{dev})(?: in the (?P<room>{room}))? (?P<a>on|off)")),
            on_off_c: r(format!(r"{det}(?P<d>(?:{room}) (?:lights?|lamps?)|{dev}) (?P<a>on|off)")),
            dim: r(format!(r"(?:dim|lower|turn down) {det}(?P<d>{lights})(?: (?:to|at|down to) (?P<n>[\w -]+?)(?: ?%| percent)?)?")),
            brighten: r(format!(r"(?:brighten|turn up|raise) {det}(?P<d>{lights})(?: (?:to|up to) (?P<n>[\w -]+?)(?: ?%| percent)?)?")),
            level: r(format!(r"(?:set|put|make) {det}(?P<d>{lights}) (?:to|at) (?P<n>[\w -]+?)(?: ?%| percent| brightness)")),
            open_close: r(format!(r"(?P<a>open|close|shut|raise|lower|pull up|pull down|draw) {det}(?P<d>fridge door|fridge|refrigerator|microwave door|microwave|(?:(?:{room}) )?(?:blinds|shades|curtains)|(?:front |main )?door)")),
            lock: r(r"(?P<a>lock|unlock|bolt) (?:the |my |our )?(?:front |main )?(?:door|house|home)(?: up)?".to_string()),
            thermo_set: r(r"(?:set|turn|put|change) (?:the )?(?:thermostat|heating|heat|temperature|ac|air conditioning)(?: up| down)? to (?P<n>[\w -]+?)(?: degrees?)?(?: (?P<u>celsius|centigrade|fahrenheit|c|f))?".to_string()),
            thermo_rel: r(r"make it (?P<a>warmer|cooler|colder)(?: in here)?|(?:turn|crank) (?P<b>up|down) (?:the )?(?:heat|heating|thermostat|temperature)|(?:turn|crank) (?:the )?(?:heat|heating|thermostat|temperature) (?P<c>up|down)|i'?m (?P<d>cold|freezing|hot|too hot|too warm|boiling)".to_string()),
            fan: r(r"(?:set|turn|put|switch) (?:the )?(?:ceiling )?fan (?:on )?(?:to |on )?(?P<s>low|medium|high|max|full)(?: speed)?|(?:ceiling )?fan (?:on )?(?P<t>low|medium|high)".to_string()),
            kettle: r(r"(?:boil|heat) (?:the |some )?(?:kettle|water)|put (?:the )?kettle on|(?:turn|switch) the kettle on".to_string()),
            appliance: r(r"(?P<a>start|run|stop|pause|cancel) (?:the |a |my )?(?P<d>washing machine|washer|laundry|wash|microwave)(?: (?:for|on) (?P<n>[\w -]+?) (?P<u>seconds?|secs?|minutes?|mins?))?|microwave (?:it |this |that |something |my food )?for (?P<n2>[\w -]+?) (?P<u2>seconds?|secs?|minutes?|mins?)".to_string()),
            scenes: SCENES.iter().map(|(p, s)| (r(format!(r"(?:(?:start|run|set|turn on|activate|go to|switch to) )?(?:the )?(?:{p})")), *s)).collect(),
            dev_status: r(format!(r"(?:is|are) {det}(?P<d>(?:{room}) (?:lights?|lamps?)|{dev}) (?:on|off|open|closed|shut|locked|unlocked|running|still on)")),
            temp_status: r(r"what(?:'s| is) the (?:temperature|thermostat)(?: set to)?(?: (?:inside|in here|at home|in the house))?|how (?:warm|cold|hot) is it(?: inside| in here| at home)?".to_string()),
            bring: r(format!(r"{who}(?:bring|fetch|get|grab|hand|pass)(?: me| us| over)? (?:the |my |a |an |some )?(?P<o>{obj})(?: (?:to me|over|here|over here|from the \w+(?: \w+)?))?")),
            pick: r(format!(r"{who}(?:pick up|lift up|lift|pick) (?:the |my )?(?P<o>{obj})(?: up)?(?: (?:from|off) the (?:{place}|floor))?")),
            put: r(format!(r"{who}(?:put|place|set|drop|leave|move)(?: down)? (?:(?:the |my )?(?P<o>{obj})|it|that|this|them)(?: down| back)? (?:on|in|into|onto|on top of|in the|back on|back in|by) (?:the |my )?(?P<p>{place})")),
            go: r(format!(r"(?:send|move|drive|take) (?P<r>{robot}) (?:to|into|back to|over to) (?:the |its )?(?P<p>{room}|{place}|home|dock|base|charger)|(?P<r2>{robot})[, ]+(?:go|come|drive) (?:to|back to|into|over to) (?:the |your )?(?P<p2>{room}|{place}|home|dock|base|charger)")),
            vacuum: r(format!(r"(?:vacuum|hoover|clean)(?: up)? (?:the |my )?(?P<room>{room})(?: floor)?|(?:send|start|run|turn on) (?:the )?(?:robot )?(?:vacuum|hoover)(?: (?:to|and) (?:clean|vacuum|hoover)(?: up)?)?(?: (?:(?:in|on|to) )?the (?P<room2>{room}))?|(?:vacuum|hoover) (?:the floors?|the house|everywhere)")),
            find: r(format!(r"where(?:'s| is| are| did i (?:put|leave)| have i (?:put|left)) (?:the |my )?(?P<o>{obj})")),
            look: r(format!(r"what (?:can|does) (?P<r>{robot}) see|look around(?: (?P<r2>{robot}))?")),
            stop: r(r"(?:stop|halt|freeze|pause) (?:the |all (?:the )?|both )?(?P<r>robots?|stretch|helper(?: robot)?|vacuum|robot vacuum|hoover)".to_string()),
            view: r(r"(?:show|open|pull up|bring up)(?: me)? (?:the )?(?:robots?(?: view| cameras?)?|home ?sim(?:ulator|ulation)?|simulated home|home (?:view|cameras?|simulation|portal)|house (?:view|cameras?|portal)|portal|(?P<c1>front door|door|porch|kitchen|living room|lounge|bedroom|study|office|stretch'?s?|helper(?: robot)?'?s?) (?:camera|cam|view))|(?:show|pull up|bring up)(?: me)? (?:the )?(?P<c2>kitchen|living room|lounge|bedroom|study|office|porch|whole house|house|stretch|helper(?: robot)?)|(?:switch|change|turn|flip|go)(?: the (?:view|camera))? (?:to|over to) (?:the )?(?P<c3>kitchen|living room|lounge|bedroom|study|office|porch|front door|whole house|house|overview|stretch'?s?|helper(?: robot)?'?s?)(?: (?:camera|cam|view))?".to_string()),
            status: r(format!(r"where(?:'s| is| are) (?:the )?(?P<r>{robot}|robots)|what(?:'s| is| are) (?:the )?(?:robots?|{robot}) doing|robot status|(?:home|house) status|what(?:'s| is) on in the house")),
            reset: r(r"reset (?:the )?(?:simulated home|home ?sim(?:ulation)?|simulation|house simulation|robots and the house)".to_string()),
        }
    })
}

fn verb(a: &str) -> &'static str {
    match a.to_lowercase().as_str() {
        "open" | "raise" | "pull up" => "open",
        "close" | "shut" | "lower" | "pull down" | "draw" => "close",
        "lock" | "bolt" => "lock",
        "unlock" => "unlock",
        "on" => "on",
        _ => "off",
    }
}

fn device(c: &Captures) -> String {
    let d = cap(c, "d");
    let room = cap(c, "room");
    if room.is_empty() { d } else { format!("{room} {d}") }
}

/// The home tool and arguments for a phrase, if it is one.
pub fn parse(t: &str) -> Option<(&'static str, Value)> {
    let t = t.trim().trim_end_matches(['.', '!', '?']);
    let r = rules();
    // Scenes first: "good night" is a scene, not "night light off".
    for (re, scene) in &r.scenes {
        if re.is_match(t) {
            return Some(("home_scene", json!({"scene": scene})));
        }
    }
    if let Some(c) = r.lock.captures(t) {
        return Some(("home_control", json!({"device": "front door", "action": verb(&cap(&c, "a"))})));
    }
    for re in [&r.on_off_a, &r.on_off_b, &r.on_off_c] {
        if let Some(c) = re.captures(t) {
            return Some(("home_control", json!({"device": device(&c), "action": verb(&cap(&c, "a"))})));
        }
    }
    if let Some(c) = r.dim.captures(t) {
        let mut args = json!({"device": cap(&c, "d"), "action": "dim"});
        if let Some(n) = number(&cap(&c, "n")) {
            args["value"] = json!(n);
        }
        return Some(("home_control", args));
    }
    if let Some(c) = r.brighten.captures(t) {
        let mut args = json!({"device": cap(&c, "d"), "action": "brighten"});
        if let Some(n) = number(&cap(&c, "n")) {
            args["value"] = json!(n);
        }
        return Some(("home_control", args));
    }
    if let Some(c) = r.level.captures(t) {
        let n = number(&cap(&c, "n"))?;
        return Some(("home_control", json!({"device": cap(&c, "d"), "action": "set", "value": n})));
    }
    if let Some(c) = r.open_close.captures(t) {
        return Some(("home_control", json!({"device": cap(&c, "d"), "action": verb(&cap(&c, "a"))})));
    }
    if let Some(c) = r.thermo_set.captures(t) {
        let mut n = number(&cap(&c, "n"))?;
        if matches!(cap(&c, "u").to_lowercase().as_str(), "fahrenheit" | "f") {
            n = ((n - 32.0) * 5.0 / 9.0 * 2.0).round() / 2.0;
        }
        return Some(("home_control", json!({"device": "thermostat", "action": "set", "value": n})));
    }
    if let Some(c) = r.thermo_rel.captures(t) {
        let a = [cap(&c, "a"), cap(&c, "b"), cap(&c, "c")].concat().to_lowercase();
        let feel = cap(&c, "d").to_lowercase();
        let warmer = a == "warmer" || a == "up" || feel == "cold" || feel == "freezing";
        return Some(("home_control", json!({"device": "thermostat", "action": if warmer { "warmer" } else { "cooler" }})));
    }
    if let Some(c) = r.fan.captures(t) {
        let s = [cap(&c, "s"), cap(&c, "t")].concat().to_lowercase();
        let s = if s == "max" || s == "full" { "high".to_string() } else { s };
        return Some(("home_control", json!({"device": "ceiling fan", "action": "set", "value": s})));
    }
    if r.kettle.is_match(t) {
        return Some(("home_control", json!({"device": "kettle", "action": "on"})));
    }
    if let Some(c) = r.appliance.captures(t) {
        let d = cap(&c, "d").to_lowercase();
        let device = if d.is_empty() || d == "microwave" { "microwave" } else { "washing machine" };
        let a = cap(&c, "a").to_lowercase();
        let on = a.is_empty() || a == "start" || a == "run";
        let mut args = json!({"device": device, "action": if on { "on" } else { "off" }});
        let (n, u) = ([cap(&c, "n"), cap(&c, "n2")].concat(), [cap(&c, "u"), cap(&c, "u2")].concat());
        if let Some(v) = number(&n) {
            args["value"] = json!(if u.starts_with("min") { v * 60.0 } else { v });
        }
        return Some(("home_control", args));
    }
    if let Some(c) = r.dev_status.captures(t) {
        return Some(("home_status", json!({"device": cap(&c, "d")})));
    }
    if r.temp_status.is_match(t) {
        return Some(("home_status", json!({"device": "thermostat"})));
    }
    if r.reset.is_match(t) {
        return Some(("robot_reset", json!({})));
    }
    if let Some(c) = r.stop.captures(t) {
        let who = cap(&c, "r").to_lowercase();
        let robot = if who.starts_with("robot") { "" } else if who.starts_with("helper") { "helper" } else if who.contains("vacuum") || who == "hoover" { "vacuum" } else { "stretch" };
        return Some(("robot_stop", if robot.is_empty() { json!({}) } else { json!({"robot": robot}) }));
    }
    if let Some(c) = r.view.captures(t) {
        let which = [cap(&c, "c1"), cap(&c, "c2"), cap(&c, "c3")].concat().to_lowercase();
        let cam = match which.as_str() {
            w if w.contains("door") || w == "porch" => "front_door",
            "kitchen" => "kitchen",
            "living room" | "lounge" => "living_room",
            "bedroom" => "bedroom",
            "study" | "office" => "study",
            w if w.starts_with("stretch") => "stretch_follow",
            w if w.starts_with("helper") => "helper_follow",
            _ if t.to_lowercase().contains("door camera") => "front_door",
            _ => "overview",
        };
        return Some(("robot_open_view", json!({"camera": cam})));
    }
    if let Some(c) = r.vacuum.captures(t) {
        let room = [cap(&c, "room"), cap(&c, "room2")].concat();
        return Some(("vacuum_clean", if room.is_empty() { json!({}) } else { json!({"room": room}) }));
    }
    if let Some(c) = r.put.captures(t) {
        let mut args = with_robot(json!({"place": cap(&c, "p")}), &c);
        let o = cap(&c, "o");
        if !o.is_empty() {
            args["object"] = json!(o);
        }
        return Some(("robot_put", args));
    }
    if let Some(c) = r.bring.captures(t) {
        return Some(("robot_bring", with_robot(json!({"object": cap(&c, "o")}), &c)));
    }
    if let Some(c) = r.pick.captures(t) {
        return Some(("robot_pick_up", with_robot(json!({"object": cap(&c, "o")}), &c)));
    }
    if let Some(c) = r.go.captures(t) {
        let p = [cap(&c, "p"), cap(&c, "p2")].concat();
        let p = if matches!(p.to_lowercase().as_str(), "dock" | "base" | "charger") { "home".to_string() } else { p };
        return Some(("robot_go_to", with_robot(json!({"place": p}), &c)));
    }
    if let Some(c) = r.find.captures(t) {
        return Some(("robot_find", json!({"object": cap(&c, "o")})));
    }
    if let Some(c) = r.look.captures(t) {
        return Some(("robot_look", with_robot(json!({}), &c)));
    }
    if r.status.is_match(t) {
        return Some(("robot_status", json!({})));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(t: &str) -> (&'static str, Value) {
        parse(t).unwrap_or_else(|| panic!("no match: {t}"))
    }

    #[test]
    fn lights_and_switches() {
        assert_eq!(one("turn off the kitchen light"), ("home_control", json!({"device": "kitchen light", "action": "off"})));
        assert_eq!(one("Turn on the lights"), ("home_control", json!({"device": "lights", "action": "on"})));
        assert_eq!(one("lights off"), ("home_control", json!({"device": "lights", "action": "off"})));
        assert_eq!(one("switch the tv on"), ("home_control", json!({"device": "tv", "action": "on"})));
        assert_eq!(one("turn off all the lights"), ("home_control", json!({"device": "lights", "action": "off"})));
        assert_eq!(one("turn on the lights in the bedroom"), ("home_control", json!({"device": "bedroom lights", "action": "on"})));
        assert_eq!(one("turn off everything"), ("home_control", json!({"device": "everything", "action": "off"})));
        assert_eq!(one("dim the living room lights to 30 percent").1, json!({"device": "living room lights", "action": "dim", "value": 30.0}));
        assert_eq!(one("dim the lights").1, json!({"device": "lights", "action": "dim"}));
        assert_eq!(one("set the desk lamp to fifty percent").1, json!({"device": "desk lamp", "action": "set", "value": 50.0}));
    }

    #[test]
    fn appliances_doors_and_heat() {
        assert_eq!(one("open the fridge").1, json!({"device": "fridge", "action": "open"}));
        assert_eq!(one("open the microwave").1, json!({"device": "microwave", "action": "open"}));
        assert_eq!(one("start the washing machine").1, json!({"device": "washing machine", "action": "on"}));
        assert_eq!(one("stop the washing machine").1, json!({"device": "washing machine", "action": "off"}));
        assert_eq!(one("microwave it for two minutes").1, json!({"device": "microwave", "action": "on", "value": 120.0}));
        assert_eq!(one("run the microwave for 30 seconds").1, json!({"device": "microwave", "action": "on", "value": 30.0}));
        assert_eq!(one("turn on the washing machine").1, json!({"device": "washing machine", "action": "on"}));
        assert_eq!(one("is the washing machine running").0, "home_status");
        assert_eq!(one("close the blinds").1, json!({"device": "blinds", "action": "close"}));
        assert_eq!(one("lower the bedroom blinds").1, json!({"device": "bedroom blinds", "action": "close"}));
        assert_eq!(one("lock the front door").1, json!({"device": "front door", "action": "lock"}));
        assert_eq!(one("unlock the door").1, json!({"device": "front door", "action": "unlock"}));
        assert_eq!(one("set the thermostat to 22 degrees").1, json!({"device": "thermostat", "action": "set", "value": 22.0}));
        assert_eq!(one("set the heating to seventy degrees fahrenheit").1["value"], json!(21.0));
        assert_eq!(one("make it warmer").1["action"], "warmer");
        assert_eq!(one("I'm too hot").1["action"], "cooler");
        assert_eq!(one("make it colder").1["action"], "cooler");
        assert_eq!(one("I'm cold").1["action"], "warmer");
        assert_eq!(one("set the fan to high").1, json!({"device": "ceiling fan", "action": "set", "value": "high"}));
        assert_eq!(one("put the kettle on").1, json!({"device": "kettle", "action": "on"}));
        assert_eq!(one("turn on the stove").1, json!({"device": "stove", "action": "on"}));
        assert_eq!(one("is the stove on"), ("home_status", json!({"device": "stove"})));
        assert_eq!(one("what's the temperature inside").0, "home_status");
    }

    #[test]
    fn scenes() {
        assert_eq!(one("good night"), ("home_scene", json!({"scene": "good night"})));
        assert_eq!(one("movie time"), ("home_scene", json!({"scene": "movie"})));
        assert_eq!(one("start movie mode").1["scene"], "movie");
        assert_eq!(one("I'm leaving").1["scene"], "away");
        assert_eq!(one("I'm home").1["scene"], "home");
        // "good morning" is the user's own macro by default: left alone here
        assert!(parse("good morning").is_none());
    }

    #[test]
    fn robots() {
        assert_eq!(one("bring me the apple"), ("robot_bring", json!({"object": "apple"})));
        assert_eq!(one("fetch my glasses"), ("robot_bring", json!({"object": "glasses"})));
        assert_eq!(one("Stretch, bring me my pills"), ("robot_bring", json!({"object": "pills", "robot": "stretch"})));
        assert_eq!(one("ask the helper to get me the remote"), ("robot_bring", json!({"object": "remote", "robot": "helper"})));
        assert_eq!(one("pick up the sock"), ("robot_pick_up", json!({"object": "sock"})));
        assert_eq!(one("put the sock in the laundry basket"), ("robot_put", json!({"object": "sock", "place": "laundry basket"})));
        assert_eq!(one("put it on the kitchen table"), ("robot_put", json!({"place": "kitchen table"})));
        assert_eq!(one("vacuum the living room"), ("vacuum_clean", json!({"room": "living room"})));
        assert_eq!(one("start the robot vacuum"), ("vacuum_clean", json!({})));
        assert_eq!(one("where are my keys"), ("robot_find", json!({"object": "keys"})));
        assert_eq!(one("send stretch to the kitchen"), ("robot_go_to", json!({"place": "kitchen", "robot": "stretch"})));
        assert_eq!(one("helper, go back to your dock"), ("robot_go_to", json!({"place": "home", "robot": "helper"})));
        assert_eq!(one("stop the robots"), ("robot_stop", json!({})));
        assert_eq!(one("stop the vacuum"), ("robot_stop", json!({"robot": "vacuum"})));
        assert_eq!(one("what can stretch see"), ("robot_look", json!({"robot": "stretch"})));
        assert_eq!(one("show me the robots").0, "robot_open_view");
        assert_eq!(one("send the vacuum to clean the kitchen"), ("vacuum_clean", json!({"room": "kitchen"})));
        assert_eq!(one("send the vacuum to the bedroom"), ("vacuum_clean", json!({"room": "bedroom"})));
        assert_eq!(one("show me the kitchen"), ("robot_open_view", json!({"camera": "kitchen"})));
        assert_eq!(one("open the home portal"), ("robot_open_view", json!({"camera": "overview"})));
        assert_eq!(one("switch to stretch's camera"), ("robot_open_view", json!({"camera": "stretch_follow"})));
        assert_eq!(one("show the front door camera"), ("robot_open_view", json!({"camera": "front_door"})));
        assert_eq!(one("show me the porch"), ("robot_open_view", json!({"camera": "front_door"})));
        // still the door itself, not its camera
        assert_eq!(one("open the front door").0, "home_control");
        assert_eq!(one("where is the vacuum").0, "robot_status");
    }

    #[test]
    fn leaves_other_things_alone() {
        for t in ["turn on dark mode", "open notes", "close the window", "lock the screen", "where are my tax files",
                  "bring up the settings", "what's my teacher's email", "turn up the volume", "find my resume"] {
            assert!(parse(t).is_none(), "{t} should not be a home command: {:?}", parse(t));
        }
    }
}
