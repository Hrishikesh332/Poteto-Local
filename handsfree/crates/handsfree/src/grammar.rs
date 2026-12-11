//! Stage 0: instant, offline understanding of everyday commands.
//!
//! Most of what people say to a computer is short and predictable ("open
//! notes", "press enter", "scroll down", "what can I click"). These never
//! need a model: they run in microseconds, work with no AI server at all,
//! and behave the same every time. Anything else goes to the router and
//! planner. "and" / "then" split a request into steps when the next part
//! starts with a command word ("open the pad and explain this").

use std::collections::BTreeMap;

use regex::{Captures, Regex};
use serde_json::{json, Value};

use crate::config::Step;

macro_rules! re {
    ($pat:expr) => {{
        static R: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        R.get_or_init(|| Regex::new(concat!("(?i)^(?:", $pat, ")$")).expect($pat))
    }};
}

pub struct Grammar<'a> {
    pub aliases: &'a BTreeMap<String, String>,
}

fn step(tool: &str, args: Value) -> Step {
    Step { tool: tool.into(), args }
}

fn cap<'t>(c: &Captures<'t>, name: &str) -> String {
    c.name(name).map(|m| m.as_str().trim().to_string()).unwrap_or_default()
}

/// Trim, collapse spaces, drop end punctuation and polite filler.
pub fn clean(text: &str) -> String {
    let mut t: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let lead = re!(r"(?:hey|hi|hello|ok|okay|so|um+|uh+|well|please|kindly|can you|could you|would you|will you|can u|i want you to|i'd like you to|i would like you to|i want to|i'd like to|i would like to|i need you to|i need to|let's|lets|go ahead and|just)[ ,]+(?P<rest>.+)");
    let trail = re!(r"(?P<rest>.+?)[ ,]+(?:please|for me|now|right now|thanks|thank you|quickly|real quick)");
    loop {
        let before = t.clone();
        t = t.trim_matches(|c: char| ".,!?;: \"'".contains(c)).to_string();
        if let Some(c) = lead.captures(&t) {
            t = cap(&c, "rest");
        }
        if let Some(c) = trail.captures(&t) {
            t = cap(&c, "rest");
        }
        if t == before {
            return t;
        }
    }
}

const VERBS: &str = r"open|launch|start|run|close|quit|exit|type|write|dictate|press|hit|click|tap|select|choose|search|google|look|go|switch|show|bring|explain|teach|draw|diagram|sketch|describe|read|take|find|locate|where|turn|set|mute|unmute|make|create|copy|cut|paste|save|undo|redo|scroll|zoom|lock|remember|tell|what|new|refresh|reload|clear|erase|email|note|jot|volume|enable|disable|minimize|print|speak|talk|dim|brighten|unlock|boil|vacuum|hoover|pick|put|send|fetch|grab|pull|change|flip";

/// Split "open notes and then type hello" into steps. Only splits where the
/// next part starts with a command word, so "type fish and chips" stays whole.
pub fn split_clauses(text: &str) -> Vec<String> {
    static SPLIT: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let split = SPLIT.get_or_init(|| Regex::new(r"(?i)(?:\s*,\s*|\s+)(?:and then|and also|then|and|after that|also)\s+|\s*;\s*|\.\s+").unwrap());
    static VERB: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let verb = VERB.get_or_init(|| Regex::new(&format!(r"(?i)^(?:please\s+)?(?:{VERBS})\b")).unwrap());
    let mut out = Vec::new();
    let mut start = 0;
    for m in split.find_iter(text) {
        let rest = &text[m.end()..];
        if verb.is_match(rest) && !text[start..m.start()].trim().is_empty() {
            out.push(text[start..m.start()].trim().to_string());
            start = m.end();
        }
    }
    out.push(text[start..].trim().to_string());
    out.into_iter().map(|c| clean(&c)).filter(|c| !c.is_empty()).collect()
}

const NUMBERS: &[(&str, u32)] = &[
    ("zero", 0), ("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6), ("seven", 7),
    ("eight", 8), ("nine", 9), ("ten", 10), ("eleven", 11), ("twelve", 12), ("thirteen", 13), ("fourteen", 14),
    ("fifteen", 15), ("sixteen", 16), ("seventeen", 17), ("eighteen", 18), ("nineteen", 19), ("twenty", 20),
    ("thirty", 30), ("forty", 40), ("fifty", 50), ("sixty", 60), ("seventy", 70), ("eighty", 80), ("ninety", 90),
];

/// "thirty five", "35", "half", "max" -> number.
pub fn number(s: &str) -> Option<u32> {
    let s = s.trim().trim_end_matches('%').trim_end_matches(" percent").trim().to_lowercase();
    if let Ok(n) = s.parse() {
        return Some(n);
    }
    match s.as_str() {
        "half" | "halfway" => return Some(50),
        "max" | "maximum" | "full" | "a hundred" | "one hundred" | "hundred" => return Some(100),
        "min" | "minimum" | "nothing" => return Some(0),
        _ => {}
    }
    let mut total = 0;
    for w in s.split([' ', '-']) {
        total += NUMBERS.iter().find(|(n, _)| *n == w).map(|(_, v)| *v)?;
    }
    Some(total)
}

const SITES: &[(&str, &str)] = &[
    ("youtube", "https://www.youtube.com"),
    ("gmail", "https://mail.google.com"),
    ("google", "https://www.google.com"),
    ("wikipedia", "https://www.wikipedia.org"),
    ("github", "https://github.com"),
    ("google maps", "https://maps.google.com"),
    ("google docs", "https://docs.google.com"),
    ("google drive", "https://drive.google.com"),
    ("netflix", "https://www.netflix.com"),
    ("reddit", "https://www.reddit.com"),
    ("linkedin", "https://www.linkedin.com"),
    ("whatsapp web", "https://web.whatsapp.com"),
];

fn url_like(s: &str) -> bool {
    re!(r"(?:https?://)?[\w-]+(?:\.[\w-]+)+(?:/\S*)?").is_match(s) && !s.contains(' ')
}

/// App, button and menu names are short and not sentences.
fn name_like(s: &str) -> bool {
    const LINKS: &[&str] = &["with", "about", "to", "for", "that", "which", "because", "so", "if", "when", "and", "then", "it", "my", "me"];
    let words: Vec<String> = s.split_whitespace().map(|w| w.to_lowercase()).collect();
    !words.is_empty() && words.len() <= 5 && !words.iter().skip(1).any(|w| LINKS.contains(&w.as_str()))
}

fn strip_article(s: &str) -> String {
    let c = re!(r"(?:the|a|an|my|this|that)\s+(?P<x>.+)");
    let s = s.trim();
    c.captures(s).map(|c| cap(&c, "x")).unwrap_or_else(|| s.to_string())
}

impl Grammar<'_> {
    fn alias(&self, name: &str) -> Option<&str> {
        self.aliases.get(&name.to_lowercase()).map(String::as_str)
    }

    fn open_target(&self, raw: &str, switch: bool) -> Option<Step> {
        let name = strip_article(raw);
        if !name_like(&name) {
            return None;
        }
        let name = re!(r"(?P<x>.+?)\s+(?:app|application|program|window)").captures(&name).map(|c| cap(&c, "x")).unwrap_or(name);
        if self.alias(&name) == Some("@pad") {
            return Some(step("pad_open", json!({})));
        }
        if self.alias(&name).is_none() {
            let lower = name.to_lowercase();
            if let Some((_, url)) = SITES.iter().find(|(n, _)| *n == lower || format!("{n}.com") == lower) {
                return Some(step("open_url", json!({"url": url})));
            }
            if url_like(&name) {
                return Some(step("open_url", json!({"url": name})));
            }
        }
        Some(step(if switch { "switch_to_app" } else { "open_app" }, json!({"name": name})))
    }

    /// Parse the whole request; `None` unless every step is understood.
    pub fn parse(&self, text: &str) -> Option<Vec<Step>> {
        let cleaned = clean(text);
        let clauses = split_clauses(&cleaned);
        if clauses.is_empty() || (clauses.len() > 1 && cleaned.split_whitespace().count() > 24) {
            return None;
        }
        clauses
            .iter()
            .map(|c| {
                let s = self.parse_clause(c)?;
                // Long clauses are sentences, not commands, unless they carry content.
                let carries = ["type_text", "new_note", "remember", "web_search", "compose_email", "pad_explain", "explain", "recall"];
                (carries.contains(&s.tool.as_str()) || c.split_whitespace().count() <= 9).then_some(s)
            })
            .collect()
    }

    pub fn parse_clause(&self, t: &str) -> Option<Step> {
        let t = clean(t);
        let t = t.as_str();
        let none = || json!({});

        // Conversation control
        if re!(r"stop|cancel|never ?mind|shut up|be quiet|quiet|stop talking|silence|that's enough|enough|hush").is_match(t) {
            return Some(step("stop", none()));
        }
        if re!(r"repeat(?: that| it| please)?|say (?:that|it) again|what did you (?:just )?say|come again|pardon|sorry what").is_match(t) {
            return Some(step("repeat", none()));
        }
        if re!(r"help|what can you do|what can i say|what do you do|what commands (?:are there|can i use)|list (?:the )?commands|how do i use (?:you|this)").is_match(t) {
            return Some(step("help", none()));
        }
        // The baby cam. Asking about the baby opens the cam too, so these
        // come before the generic "open X" and "close X".
        const CAM: &str = r"(?:baby[ -]?cam(?:era)?|baby[ -]?monitor|baby (?:video|feed|stream)|nursery (?:cam(?:era)?|monitor|video|feed)|crib (?:cam(?:era)?|monitor)|kids?(?:'s)? (?:cam(?:era)?|room camera))";
        const KIDS: &str = r"(?:baby|babies|twins|kids|children|toddlers?|little ones?|my son|my daughter|the boys|the girls)";
        let cam_re = |pat: &str| Regex::new(&format!("(?i)^(?:{})$", pat.replace("CAM", CAM).replace("KIDS", KIDS))).unwrap();
        static BABYCAM: std::sync::OnceLock<[Regex; 3]> = std::sync::OnceLock::new();
        let [stop_cam, check_cam, open_cam] = BABYCAM.get_or_init(|| [
            cam_re(r"(?:stop|quit|end) (?:watching|monitoring) (?:the |my )?(?:KIDS|CAM|nursery)|(?:close|turn off|switch off|stop|shut) (?:the |my )?CAM(?: (?:video|feed|stream))?"),
            cam_re(r"how(?:'s| is| are) (?:the |my |our )?KIDS(?: doing)?|(?:is|are) (?:the |my |our )?KIDS (?:ok|okay|alright|all right|safe|fine|asleep|sleeping|awake|still (?:asleep|sleeping|in (?:the |their |his |her )?(?:crib|cot|bed)))|is everything (?:ok|okay|alright|all right|fine) (?:with|in) (?:the |my )?(?:KIDS|nursery)|what(?:'s| is| are) (?:the |my )?KIDS doing|check (?:on )?(?:the |my )?(?:KIDS|nursery|CAM)|(?:is there |are there )?(?:any )?(?:risks?|danger|problems?|trouble) (?:with|for|in|on) (?:the |my )?(?:KIDS|nursery|CAM)|what(?:'s| is) (?:happening|going on) (?:in|on|with) (?:the |my )?(?:nursery|CAM|KIDS)|(?:what do you see|anything (?:wrong|happening)?) (?:on|in) (?:the |my )?(?:CAM|nursery)|look at (?:the |my )?(?:CAM|KIDS)|where (?:is|are) (?:the |my )?KIDS"),
            cam_re(r"(?:open|show|start|launch|bring up|pull up|turn on|switch on|put on|play)(?: me| up)? (?:the |my )?CAM(?: (?:video|feed|stream|view))?|(?:watch|monitor|keep an eye on|keep watch on) (?:the |my )?(?:KIDS|nursery|CAM)(?: for me)?|CAM"),
        ]);
        if stop_cam.is_match(t) {
            return Some(step("babycam_stop", none()));
        }
        if check_cam.is_match(t) {
            return Some(step("babycam_check", none()));
        }
        if open_cam.is_match(t) {
            return Some(step("babycam_open", none()));
        }
        // The home: lights, appliances, scenes and the robots. Only phrases
        // naming something the home has match, so "open notes" or "lock the
        // screen" go on to the rules below.
        if let Some((tool, args)) = robot::grammar::parse(t) {
            return Some(step(tool, args));
        }
        if re!(r"(?:speak|talk|read|go) (?:a (?:bit|little) )?(?:more )?(?:slower|more slowly|slowly)|slow down").is_match(t) {
            return Some(step("set_voice", json!({"speed": "slower"})));
        }
        if re!(r"(?:speak|talk|read|go) (?:a (?:bit|little) )?(?:more )?(?:faster|quicker|more quickly)|speed up").is_match(t) {
            return Some(step("set_voice", json!({"speed": "faster"})));
        }
        if re!(r"(?:speak|talk) (?:at )?normal(?: speed)?|normal speed").is_match(t) {
            return Some(step("set_voice", json!({"speed": "normal"})));
        }
        if re!(r"be (?:more )?(?:brief|short|concise)|shorter (?:answers|replies)|less detail|keep it short").is_match(t) {
            return Some(step("set_voice", json!({"verbosity": "brief"})));
        }
        if re!(r"(?:give me )?more detail(?:s)?|be more detailed|longer (?:answers|replies)|explain more").is_match(t) {
            return Some(step("set_voice", json!({"verbosity": "detailed"})));
        }
        if re!(r"(?:open|show)(?: me)? (?:the )?(?:handsfree (?:settings|panel|control panel)|control panel|settings panel|assistant settings|your settings)").is_match(t) {
            return Some(step("open_panel", none()));
        }
        if re!(r"(?:clear|erase|wipe|clean) (?:the |my )?(?:drawing ?pad|drawing board|drawing|pad|board|canvas|whiteboard)|(?:clear|erase) (?:it all|everything|all)|start over on the (?:pad|board)").is_match(t) {
            return Some(step("pad_clear", none()));
        }

        // Where am I / what is on screen
        if re!(r"(?:what|which) (?:app|application|program|window) (?:am i (?:in|on|using)|is (?:this|open|in front|active|focused))|where am i").is_match(t) {
            return Some(step("active_window", none()));
        }
        if re!(r"(?:what|which) (?:apps|applications|programs|windows) (?:are |do i have )?(?:open|running)|list (?:my |the |all )?(?:open )?(?:apps|applications|windows|programs)").is_match(t) {
            return Some(step("list_apps", none()));
        }
        if re!(r"what can i (?:click|press|do here|select)|(?:read|list|tell me|say) (?:out )?(?:the |all )?(?:the )?(?:buttons|options|controls|links|choices)(?: on (?:the |this )?(?:screen|window|page))?|what (?:buttons|options|controls) (?:are there|do i have|can i use)").is_match(t) {
            return Some(step("list_elements", none()));
        }
        if re!(r"(?:describe|read) (?:the |my |this )?(?:screen|window|page)|what(?:'s| is) on (?:my |the |this )?(?:screen|window|page)|what am i looking at|what do you see|look at (?:my |the )?screen|what(?:'s| is) happening on (?:my |the )?screen").is_match(t) {
            return Some(step("describe_screen", none()));
        }
        if re!(r"read (?:this|that|it|the selection|the selected text|selected text|what i(?:'ve| have)? selected|the highlighted (?:text|part))(?: (?:out|aloud|out loud|to me))?|read (?:it )?(?:out|aloud|out loud)|what does (?:this|that|it) say").is_match(t) {
            return Some(step("read_selection", none()));
        }
        if re!(r"(?:read|what(?:'s| is) (?:on|in)) (?:the |my )?clipboard|what did i (?:just )?copy").is_match(t) {
            return Some(step("read_clipboard", none()));
        }

        // Explaining and the drawing pad
        if re!(r"(?:explain|describe|tell me about|tell me what is|what(?:'s| is)|help me understand) (?:me |to me )?(?:this|that|it|this one|what i(?:'ve| have)? drew|what i(?:'ve| have) drawn|my drawing|the drawing|my sketch|this (?:drawing|picture|image|diagram|chart|graph|page|error|code|text))|what did i draw|what is this|what's this").is_match(t) {
            return Some(step("explain_this", none()));
        }
        if let Some(c) = re!(r"(?:draw|diagram|sketch|visuali[sz]e|illustrate|map out)(?: me)?(?: a (?:diagram|picture|drawing|sketch|map) (?:of|for|about|showing))?(?: how)? (?P<t>.+?)(?: on (?:the |a )?(?:drawing ?pad|drawing board|pad|board|whiteboard|canvas))?").captures(t) {
            return Some(step("pad_explain", json!({"topic": cap(&c, "t")})));
        }
        if let Some(c) = re!(r"(?:explain|teach me|show me|walk me through|help me understand|tell me about)(?: me| to me)?(?: about| how)? (?P<t>.+?) (?:on|using|with) (?:the |a )?(?:drawing ?pad|drawing board|pad|board|whiteboard|canvas)").captures(t) {
            return Some(step("pad_explain", json!({"topic": cap(&c, "t")})));
        }
        if let Some(c) = re!(r"(?:explain|teach me(?: about)?|walk me through|help me understand)(?: to me| me)?(?: about)? (?P<t>.+)").captures(t) {
            return Some(step("explain", json!({"topic": cap(&c, "t")})));
        }

        // Memory
        if let Some(c) = re!(r"(?:remember|note to self|keep in mind|don't forget)(?: that)?[:,]? (?P<f>.+)").captures(t) {
            return Some(step("remember", json!({"text": cap(&c, "f")})));
        }
        if let Some(c) = re!(r"(?:what(?:'s| is| are| was| were) my|do you remember(?: my)?|what did i (?:say|tell you) about|remind me (?:of )?my) (?P<q>.+)").captures(t) {
            return Some(step("recall", json!({"query": cap(&c, "q")})));
        }

        // Email (an address is needed; names go to the planner, which can look them up)
        if let Some(c) = re!(r"(?:e-?mail|mail|(?:write|send|compose|draft) (?:an |a )?(?:e-?mail|mail|message) to) (?P<to>\S+@\S+)(?: (?:about|saying|regarding|with (?:the )?subject)[:,]? (?P<s>.+))?").captures(t) {
            return Some(step("compose_email", json!({"to": cap(&c, "to"), "subject": cap(&c, "s")})));
        }

        // Notes
        if let Some(c) = re!(r"(?:make|create|take|add|write|start) (?:a |an )?(?:new )?note (?:called|titled|named) (?P<t>.+?)(?:(?:,| saying| that says| with| which says| about)[:,]? (?P<b>.+))?").captures(t) {
            let title = cap(&c, "t");
            return Some(step("new_note", json!({"title": title, "body": cap(&c, "b")})));
        }
        if let Some(c) = re!(r"(?:(?:make|create|take|add|write) (?:a |an )?(?:new )?note(?: that| saying)?|note (?:that |down )?|write (?:this |that |it )?down|jot (?:this |that )?down)[:,]? (?P<b>.+)").captures(t) {
            let body = cap(&c, "b");
            let title: String = body.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
            return Some(step("new_note", json!({"title": title, "body": body})));
        }

        // Shortcuts that look like other commands, before the general rules
        if re!(r"(?:open )?(?:a )?new (?:browser )?tab").is_match(t) {
            return Some(step("shortcut", json!({"action": "new_tab"})));
        }
        if re!(r"(?:close|shut) (?:the |this )?tab").is_match(t) {
            return Some(step("shortcut", json!({"action": "close_tab"})));
        }
        if re!(r"(?:close|shut) (?:the |this )?window|close (?:it|this|that)").is_match(t) {
            return Some(step("shortcut", json!({"action": "close_window"})));
        }
        if let Some(c) = re!(r"open (?:the )?(?P<m>file|edit|view|format|insert|tools|window|help|history|bookmarks) menu").captures(t) {
            let mut m = cap(&c, "m");
            m[..1].make_ascii_uppercase();
            return Some(step("click_menu", json!({"path": [m]})));
        }

        // Web
        if let Some(c) = re!(r"(?:go to|open|visit|browse to|navigate to|take me to) (?P<u>(?:https?://)?[\w-]+(?:\.[\w-]+)+(?:/\S*)?)").captures(t) {
            return Some(step("open_url", json!({"url": cap(&c, "u")})));
        }
        if let Some(c) = re!(r"(?:search|google|look up|bing|search the web|search online|search the internet|search google)(?: for| about)? (?P<q>.+)").captures(t) {
            return Some(step("web_search", json!({"query": cap(&c, "q")})));
        }

        // The expense demo: one command, a whole checked workflow.
        if re!(r"(?:file|submit|enter|log|expense|put|add) (?:this|the|my|that)(?: new| latest| dinner| lunch| taxi| hotel)? receipts?(?: (?:in|into|to|on) (?:my |the )?(?:expense ?(?:form|report|page)?s?|expenses))?(?: and (?:save|file|submit) it)?|(?:do|file) my expenses?").is_match(t) {
            return Some(step("file_receipt", json!({})));
        }

        // Files
        if let Some(c) = re!(r"(?:find|locate|where(?:'s| is| are| did i (?:put|save))) (?:my |the |a |all )?(?P<q>.+?)(?: (?:files?|documents?|docs?|spreadsheets?|presentations?|pdfs?|photos?|pictures?))?(?: on (?:my|the|this) (?:computer|mac|pc|laptop))?").captures(t) {
            let q = cap(&c, "q");
            // "find files named budget" -> "budget"
            let q = re!(r"(?:files?|documents?|folders?|anything) (?:named|called|about|with) (?P<n>.+)").captures(&q).map(|c| cap(&c, "n")).unwrap_or(q);
            // "find the cheapest flight to Munich" is not a file search: leave it to the planner.
            let filey = re!(r".*\b(?:files?|documents?|folders?|pdfs?|photos?|downloads?|desktop|resume|cv|invoice|receipt|spreadsheet|report)\b.*").is_match(&q);
            if !filey && (q.split_whitespace().count() > 3 || re!(r".*\b(?:cheapest|best|flights?|hotels?|restaurants?|near me|prices?|tickets?)\b.*").is_match(&q)) {
                return None;
            }
            if !re!(r"(?:on )?(?:this |the )?(?:page|document)").is_match(&q) {
                return Some(step("find_files", json!({"query": q})));
            }
            return Some(step("shortcut", json!({"action": "find"})));
        }

        // Keys and editing
        if re!(r"(?:press |hit )?(?:enter|return)(?: key)?").is_match(t) {
            return Some(step("press_keys", json!({"keys": "enter"})));
        }
        if re!(r"save(?: (?:this|it|that|the file|the document|my work|everything|changes))?").is_match(t) {
            return Some(step("shortcut", json!({"action": "save"})));
        }
        for (pat, action) in [
            (re!(r"undo(?: (?:that|it|this|the last (?:thing|change|step)))?"), "undo"),
            (re!(r"redo(?: (?:that|it))?"), "redo"),
            (re!(r"copy(?: (?:this|that|it|the selection|the selected text|selected text))?"), "copy"),
            (re!(r"cut(?: (?:this|that|it|the selection))?"), "cut"),
            (re!(r"paste(?: (?:it|that|this|here))?"), "paste"),
            (re!(r"select (?:all|everything)(?: the text)?"), "select_all"),
            (re!(r"(?:find|search) (?:in|on) (?:this |the )?(?:page|document)"), "find"),
            (re!(r"zoom in|make (?:it|this|the text|text|everything|things) (?:bigger|larger)|bigger text"), "zoom_in"),
            (re!(r"zoom out|make (?:it|this|the text|text|everything|things) smaller|smaller text"), "zoom_out"),
            (re!(r"(?:scroll|page|go) down(?: a bit| a little| more)?|next page"), "scroll_down"),
            (re!(r"(?:scroll|page|go) up(?: a bit| a little| more)?"), "scroll_up"),
            (re!(r"(?:go |scroll )?(?:to )?(?:the )?top(?: of (?:the|this) page)?"), "top"),
            (re!(r"(?:go |scroll )?(?:to )?(?:the )?bottom(?: of (?:the|this) page)?"), "bottom"),
            (re!(r"(?:go |navigate )?back|previous page"), "back"),
            (re!(r"(?:go |navigate )?forward"), "forward"),
            (re!(r"(?:refresh|reload)(?: (?:the|this) page)?"), "refresh"),
            (re!(r"(?:switch|change) (?:apps|windows|app|window)"), "switch_app"),
            (re!(r"(?:make (?:it|this|that|the text) )?bold(?: (?:it|this|that|the text))?"), "bold"),
            (re!(r"(?:make (?:it|this|that|the text) )?(?:italic|italics|italicize)(?: (?:it|this|that|the text))?"), "italic"),
            (re!(r"underline(?: (?:it|this|that|the text))?"), "underline"),
            (re!(r"print(?: (?:it|this|the page|the document))?"), "print"),
        ] {
            if pat.is_match(t) {
                return Some(step("shortcut", json!({"action": action})));
            }
        }

        // System
        if re!(r"louder|(?:turn|crank) (?:it|the volume|the sound|the music) up|(?:volume|sound) up|(?:increase|raise) (?:the )?(?:volume|sound)").is_match(t) {
            return Some(step("volume", json!({"action": "up"})));
        }
        if re!(r"quieter|softer|(?:turn) (?:it|the volume|the sound|the music) down|(?:volume|sound) down|(?:decrease|lower|reduce) (?:the )?(?:volume|sound)").is_match(t) {
            return Some(step("volume", json!({"action": "down"})));
        }
        if re!(r"(?:mute|silence)(?: (?:the )?(?:sound|volume|audio|computer|it|everything))?|turn (?:the )?(?:sound|volume) off").is_match(t) {
            return Some(step("volume", json!({"action": "mute"})));
        }
        if re!(r"unmute(?: (?:the )?(?:sound|volume|audio|computer|it))?|turn (?:the )?(?:sound|volume) (?:back )?on").is_match(t) {
            return Some(step("volume", json!({"action": "unmute"})));
        }
        if let Some(c) = re!(r"(?:set|change|turn|put) (?:the )?(?:volume|sound) (?:to|at) (?P<n>.+?)(?: percent| %|%)?").captures(t) {
            if let Some(n) = number(&cap(&c, "n")) {
                return Some(step("volume", json!({"action": "set", "level": n.min(100)})));
            }
        }
        if re!(r"(?:turn|switch|set|put) (?:on )?dark mode(?: on)?|(?:enable|use|go) dark(?: mode)?|dark mode(?: on| please)?|(?:turn|switch) off light mode").is_match(t) {
            return Some(step("dark_mode", json!({"on": true})));
        }
        if re!(r"(?:turn|switch) off dark mode|(?:turn|switch|set|put) (?:on )?light mode(?: on)?|(?:enable|use|go) light(?: mode)?|light mode|disable dark mode").is_match(t) {
            return Some(step("dark_mode", json!({"on": false})));
        }
        if re!(r"lock (?:the |my |this )?(?:screen|computer|pc|mac|laptop|machine)").is_match(t) {
            return Some(step("lock_screen", none()));
        }
        if re!(r"(?:take|grab|capture|make) (?:a )?(?:screenshot|screen ?shot|screen capture|picture of (?:the |my )?screen)|screenshot").is_match(t) {
            return Some(step("screenshot", none()));
        }

        // Typing
        if let Some(c) = re!(r#"(?P<v>type|dictate|enter|input)(?: out| in)?[:,]? (?P<x>.+)|write(?: out)?[:,]? (?P<w>["“].+)"#).captures(t) {
            let x = if c.name("x").is_some() { cap(&c, "x") } else { cap(&c, "w") };
            // "enter the receipt into the expense form" is a task, not text to type.
            let verb = cap(&c, "v").to_lowercase();
            if (verb == "enter" || verb == "input") && !x.starts_with(['"', '“']) && re!(r".*\b(?:into|in the|from (?:my|the)|form|field|spreadsheet|and save)\b.*").is_match(&x) {
                return None;
            }
            let x = re!(r#"["“](?P<q>.+?)["”]?"#).captures(&x).map(|c| cap(&c, "q")).unwrap_or(x);
            return Some(step("type_text", json!({"text": x})));
        }

        // Keys: "press command s", "press the OK button"
        if let Some(c) = re!(r"(?:press|hit|push|tap|use) (?:the )?(?P<k>.+?)(?P<kind> keys?| buttons?| shortcut)?").captures(t) {
            let k = cap(&c, "k");
            let kind = cap(&c, "kind");
            if !kind.starts_with("button") && hands::keys::parse(&k).is_ok() {
                return Some(step("press_keys", json!({"keys": k})));
            }
            return name_like(&k).then(|| step("click_element", json!({"name": k})));
        }
        if let Some(c) = re!(r"(?:click|tap|select|choose|check|tick|uncheck|untick|toggle|activate|pick)(?: on)? (?:the )?(?P<x>.+?)(?: button| link| tab| checkbox| check box| option| menu item| icon| box)?").captures(t) {
            let x = cap(&c, "x");
            return name_like(&x).then(|| step("click_element", json!({"name": x})));
        }

        // Apps
        if let Some(c) = re!(r"(?:close|quit|exit|kill|shut down|shut) (?P<x>.+?)").captures(t) {
            let x = strip_article(&cap(&c, "x"));
            if self.alias(&x) == Some("@pad") || !name_like(&x) {
                return None;
            }
            return Some(step("quit_app", json!({"name": x})));
        }
        if let Some(c) = re!(r"(?:open|launch|start|run|load|fire up|bring up|pull up|show)(?: up)?(?: me)? (?P<x>.+?)").captures(t) {
            return self.open_target(&cap(&c, "x"), false);
        }
        if let Some(c) = re!(r"(?:switch to|go to|go back to|change to|focus(?: on)?|bring)(?: the)? (?P<x>.+?)(?: to the front)?").captures(t) {
            return self.open_target(&cap(&c, "x"), true);
        }
        None
    }
}

/// Example phrases for help screens.
pub const EXAMPLES: &[(&str, &[&str])] = &[
    ("Apps", &["open calculator", "switch to notes", "close spotify", "what app am I in", "what apps are open"]),
    ("Type and edit", &["type hello world", "press enter", "press command s", "save", "undo", "copy", "paste", "select all"]),
    ("Buttons and menus", &["what can I click", "click OK", "press the save button", "open the file menu"]),
    ("Read and see", &["read this", "describe my screen", "what's on my clipboard", "take a screenshot"]),
    ("Drawing pad", &["open the drawing pad", "explain this", "draw how the heart pumps blood", "explain gravity on the board", "clear the pad"]),
    ("Web and files", &["search for weather in Pune", "go to wikipedia.org", "open youtube", "find my resume"]),
    ("System", &["volume up", "mute", "set volume to 30", "dark mode on", "lock the screen"]),
    ("Notes, mail, memory", &["make a note called groceries saying milk and eggs", "email sam@school.edu about homework", "remember my locker code is 1234", "what's my locker code"]),
    ("Baby cam", &["open the baby cam", "how's the baby", "is the baby okay", "what are the twins doing", "stop watching the baby"]),
    ("Talking", &["stop", "repeat that", "speak slower", "be brief", "help"]),
    ("Multi-step", &["open notes and type hello", "open the drawing pad and explain this", "open chrome then go to github.com"]),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::default_aliases;

    fn parse(t: &str) -> Option<Vec<(String, Value)>> {
        let aliases = default_aliases(hands::Os::MacOs);
        let g = Grammar { aliases: &aliases };
        g.parse(t).map(|v| v.into_iter().map(|s| (s.tool, s.args)).collect())
    }

    fn one(t: &str) -> (String, Value) {
        let v = parse(t).unwrap_or_else(|| panic!("no parse: {t}"));
        assert_eq!(v.len(), 1, "{t}: {v:?}");
        v.into_iter().next().unwrap()
    }

    #[test]
    fn baby_cam() {
        for t in ["open the baby cam", "Show me the baby monitor.", "open the babycam", "pull up the nursery camera", "watch the twins", "baby cam", "keep an eye on the baby for me"] {
            assert_eq!(one(t).0, "babycam_open", "{t}");
        }
        for t in ["how's the baby", "How are the twins doing?", "is the baby okay", "is the baby still in the crib", "what are the kids doing", "check on the baby", "any risk with the baby", "what's happening on the baby cam", "look at the baby cam", "where are the twins"] {
            assert_eq!(one(t).0, "babycam_check", "{t}");
        }
        for t in ["stop watching the baby", "close the baby cam", "turn off the baby monitor"] {
            assert_eq!(one(t).0, "babycam_stop", "{t}");
        }
        assert_eq!(one("stop").0, "stop");
        assert_eq!(one("open notes").0, "open_app");
    }

    #[test]
    fn the_headline_request() {
        let v = parse("Open a drawing pad and explain me this").unwrap();
        assert_eq!(v[0].0, "pad_open");
        assert_eq!(v[1].0, "explain_this");
    }

    #[test]
    fn apps_and_sites() {
        assert_eq!(one("Please open Calculator."), ("open_app".into(), json!({"name": "Calculator"})));
        assert_eq!(one("open the browser").1, json!({"name": "browser"}));
        assert_eq!(one("launch the notes app").1, json!({"name": "notes"}));
        assert_eq!(one("open youtube"), ("open_url".into(), json!({"url": "https://www.youtube.com"})));
        assert_eq!(one("go to wikipedia.org"), ("open_url".into(), json!({"url": "wikipedia.org"})));
        assert_eq!(one("switch to mail"), ("switch_to_app".into(), json!({"name": "mail"})));
        assert_eq!(one("close spotify"), ("quit_app".into(), json!({"name": "spotify"})));
        assert_eq!(one("close this tab").1, json!({"action": "close_tab"}));
        assert_eq!(one("open the whiteboard").0, "pad_open");
    }

    #[test]
    fn typing_keeps_case_and_does_not_split_inside_text() {
        assert_eq!(one("type Fish and Chips"), ("type_text".into(), json!({"text": "Fish and Chips"})));
        let v = parse("open notes and type Hello World then press enter").unwrap();
        let tools: Vec<&str> = v.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(tools, ["open_app", "type_text", "press_keys"]);
        assert_eq!(v[1].1, json!({"text": "Hello World"}));
    }

    #[test]
    fn keys_vs_buttons() {
        assert_eq!(one("press command s"), ("press_keys".into(), json!({"keys": "command s"})));
        assert_eq!(one("hit escape").0, "press_keys");
        assert_eq!(one("press the OK button"), ("click_element".into(), json!({"name": "OK"})));
        assert_eq!(one("click Sign in"), ("click_element".into(), json!({"name": "Sign in"})));
        assert_eq!(one("press enter").1, json!({"keys": "enter"}));
    }

    #[test]
    fn accessibility_phrases() {
        assert_eq!(one("what can I click?").0, "list_elements");
        assert_eq!(one("what's on my screen").0, "describe_screen");
        assert_eq!(one("read this out loud").0, "read_selection");
        assert_eq!(one("what app am I in").0, "active_window");
        assert_eq!(one("speak slower").1, json!({"speed": "slower"}));
        assert_eq!(one("stop").0, "stop");
        assert_eq!(one("could you repeat that please").0, "repeat");
    }

    #[test]
    fn explain_variants() {
        assert_eq!(one("explain this").0, "explain_this");
        assert_eq!(one("what did I draw").0, "explain_this");
        assert_eq!(one("draw how photosynthesis works"), ("pad_explain".into(), json!({"topic": "photosynthesis works"})));
        assert_eq!(one("explain gravity on the board"), ("pad_explain".into(), json!({"topic": "gravity"})));
        assert_eq!(one("explain how vaccines work"), ("explain".into(), json!({"topic": "how vaccines work"})));
    }

    #[test]
    fn system_and_web() {
        assert_eq!(one("set the volume to thirty five percent").1, json!({"action": "set", "level": 35}));
        assert_eq!(one("turn it up").1, json!({"action": "up"}));
        assert_eq!(one("mute").1, json!({"action": "mute"}));
        assert_eq!(one("turn on dark mode").1, json!({"on": true}));
        assert_eq!(one("search for weather in Pune"), ("web_search".into(), json!({"query": "weather in Pune"})));
        assert_eq!(one("find my resume"), ("find_files".into(), json!({"query": "resume"})));
        assert_eq!(one("find files named budget"), ("find_files".into(), json!({"query": "budget"})));
        assert_eq!(one("file this receipt in my expense form").0, "file_receipt");
        assert_eq!(one("submit my dinner receipt").0, "file_receipt");
        assert!(parse("find the cheapest flight to Munich next Friday").is_none(), "a web task, not a file search");
        assert!(parse("enter the receipt from my inbox into the expense form").is_none(), "a task, not text to type");
        assert_eq!(one("enter hello world").0, "type_text");
        assert_eq!(one("scroll down").1, json!({"action": "scroll_down"}));
    }

    #[test]
    fn notes_mail_memory() {
        assert_eq!(
            one("make a note called Groceries saying milk and eggs"),
            ("new_note".into(), json!({"title": "Groceries", "body": "milk and eggs"}))
        );
        assert_eq!(one("email sam@school.edu about homework").1, json!({"to": "sam@school.edu", "subject": "homework"}));
        assert!(parse("email my teacher about homework").is_none(), "names need the planner");
        assert_eq!(one("remember that my locker code is 1234").1, json!({"text": "my locker code is 1234"}));
        assert_eq!(one("what's my locker code").1, json!({"query": "locker code"}));
    }

    #[test]
    fn unknown_goes_to_the_planner() {
        assert!(parse("book me a table for two tomorrow").is_none());
        assert!(parse("why is the sky blue").is_none());
        assert!(parse("I need to write to my landlord about the broken heater, open a text editor and start the letter with Dear landlord").is_none());
        assert!(parse("start the letter with dear landlord").is_none());
        assert!(parse("close the window that has my report in it").is_none());
        assert!(parse("click the button next to the photo of my dog and then wait").is_none());
    }

    #[test]
    fn write_with_quotes_is_typing() {
        assert_eq!(one("write \"see you soon\"").1, json!({"text": "see you soon"}));
    }

    #[test]
    fn numbers() {
        assert_eq!(number("thirty five"), Some(35));
        assert_eq!(number("80%"), Some(80));
        assert_eq!(number("half"), Some(50));
        assert_eq!(number("banana"), None);
    }
}
