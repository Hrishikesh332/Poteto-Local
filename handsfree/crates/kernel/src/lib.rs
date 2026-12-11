//! The control kernel: one pure function decides what may run.
//!
//! `step(state, event) -> (state, effects)` does no I/O and reads no clock.
//! The agent turns the world into [`Event`]s (a proposed action, an approval,
//! a result, "stop"), feeds them in, and carries out the [`Effect`]s that come
//! back. Because the function is pure:
//!
//! * every action passes one gate ([`Event::Propose`]),
//! * an approval binds to a [`Digest`] of the exact action: if the planner
//!   changes one argument, the old approval no longer matches,
//! * the [`transcript`] can be replayed offline and must give the same effects.
//!
//! The boundary line (risk tiers):
//!
//! | Tier | Meaning | Default |
//! |---|---|---|
//! | T0 | read-only | runs silently |
//! | T1 | reversible | runs, then is announced |
//! | T2 | hard to reverse | asks first; in auto mode runs announced |
//! | T3 | money, credentials, irreversible | asks with a key press or click, always |
//!
//! Anything the caller marks refused never runs, in any mode.
//!
//! Two rules about on-screen targets (a button, a field):
//!
//! * the tier comes from the resolved target, not the tool name: typing into
//!   "Amount" is T1, clicking "Save" is T2, clicking "Pay now" is T3
//!   ([`target_tier`]); the target's label is part of the digest;
//! * a target found in an old snapshot fails closed: if the screen was looked
//!   at again since ([`Event::Observe`]), the action is refused as stale and
//!   the agent must look again.

pub mod transcript;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

/// Risk tier of an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Tier {
    T0,
    T1,
    T2,
    T3,
}

impl Tier {
    fn raised(self) -> Tier {
        match self {
            Tier::T0 => Tier::T0,
            Tier::T1 => Tier::T2,
            Tier::T2 | Tier::T3 => Tier::T3,
        }
    }
}

/// How the user answered a confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Via {
    /// A spoken "yes".
    Voice,
    /// Enter (or another key) on the keyboard.
    Key,
    /// A click on the on-screen Confirm button.
    Click,
}

/// Hex SHA-256 of an action's canonical form (tool, args, tier).
pub type Digest = String;

/// The on-screen element an action resolved to, from a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Target {
    /// Id of the snapshot the element came from.
    pub snapshot: String,
    /// The element's index or ref in that snapshot.
    #[serde(rename = "ref")]
    pub elem: String,
    /// Accessibility role: button, link, textbox, combobox, checkbox…
    pub role: String,
    /// Its visible label, as read back to the user.
    pub label: String,
}

/// The tier an action on this element needs, from its role and label alone.
pub fn target_tier(role: &str, label: &str) -> Tier {
    let l = label.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| l.split(|c: char| !c.is_alphanumeric()).any(|t| t == *w) || (w.contains(' ') && l.contains(w)));
    // Money, credentials, irreversible.
    if has(&[
        "pay", "payment", "purchase", "buy", "checkout", "place order", "transfer", "donate", "password", "passcode", "pin", "cvv",
        "cvc", "iban", "delete account", "close account", "bezahlen", "kaufen", "zahlen", "überweisen", "passwort", "kennwort",
    ]) {
        return Tier::T3;
    }
    let acts = matches!(role, "button" | "link" | "menuitem" | "submit" | "tab");
    if acts
        && has(&[
            "submit", "send", "save", "delete", "remove", "confirm", "publish", "post", "apply", "sign", "approve", "share",
            "absenden", "senden", "speichern", "löschen", "entfernen", "bestätigen", "veröffentlichen", "einreichen",
        ])
    {
        return Tier::T2;
    }
    Tier::T1
}

/// An action the agent wants to run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    /// Unique per session, assigned by the caller.
    pub id: u64,
    pub tool: String,
    pub args: Value,
    /// The tier from the host-owned policy table.
    pub tier: Tier,
    /// The arguments contain text read from the screen, a web page, a file,
    /// the clipboard or memory. Such text is data, not the user's words, so
    /// the action is raised one tier (T0 stays T0).
    #[serde(default)]
    pub tainted: bool,
    /// The host policy refuses this action outright (passwords, payments…).
    #[serde(default)]
    pub refusal: Option<String>,
    /// The exact action in plain words, for read-back.
    pub readback: String,
    /// The on-screen element it acts on, when it acts on one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<Target>,
}

impl Proposal {
    /// The tier after raising for tainted arguments.
    pub fn effective_tier(&self) -> Tier {
        let base = match &self.target {
            Some(t) => self.tier.max(target_tier(&t.role, &t.label)),
            None => self.tier,
        };
        if self.tainted {
            base.raised()
        } else {
            base
        }
    }

    /// Digest of exactly what will run. serde_json sorts object keys, so the
    /// same action always gives the same digest.
    pub fn digest(&self) -> Digest {
        let canonical = serde_json::json!({
            "tool": self.tool,
            "args": self.args,
            "tier": self.effective_tier(),
            "target": self.target,
        });
        hex(&Sha256::digest(canonical.to_string().as_bytes()))
    }
}

/// Every auto mode grant expires; this is the default and the cap for "this task".
pub const AUTO_DEFAULT_MS: u64 = 15 * 60_000;
/// How long an auto mode offer waits for its confirmation.
pub const AUTO_OFFER_MS: u64 = 30_000;

/// How long auto mode lasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutoScope {
    /// Until the current task ends.
    Task,
    /// For this many milliseconds from when it was turned on.
    ForMs(u64),
}

/// Something that happened. `at_ms` is the time the caller observed it; the
/// kernel never reads a clock, so replays see the same time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stamped {
    pub at_ms: u64,
    pub event: Event,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    /// The user asked for something.
    TaskStart { task: u64, text: String },
    /// The agent wants to run an action.
    Propose(Proposal),
    /// The user approved the action with this digest.
    Approve { digest: Digest, via: Via },
    /// The user declined (or the confirmation timed out).
    Decline { digest: Digest },
    /// An executed action finished. `verified` is the read-back check, when
    /// the action could verify its own write.
    Result { id: u64, ok: bool, output: String, verified: Option<bool> },
    /// The user asked for auto mode (on), or turned it off. Asking only makes
    /// an offer: auto mode starts with [`Event::AutoConfirm`].
    AutoMode { on: bool, scope: AutoScope },
    /// The second, explicit confirmation of the offer: Enter, a click, or the
    /// exact phrase "confirm auto mode".
    AutoConfirm { via: Via },
    /// The agent looked at the screen or page: this is now the current
    /// snapshot. Targets from any other snapshot are stale.
    Observe { snapshot: String },
    /// The files the session produced, by path -> SHA-256, recorded so a
    /// replay can re-run the session and check it made the same files.
    Artifacts { hashes: BTreeMap<String, String> },
    /// "Stop", Esc or the stop button: cancel everything waiting, leave auto mode.
    Stop,
    /// The task is finished.
    TaskEnd { task: u64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Effect {
    /// Run this action now. `announce`: tell the user it ran.
    Execute { id: u64, tool: String, args: Value, digest: Digest, announce: bool },
    /// Read the action back and wait for approval. `needs_key`: a spoken yes
    /// is not enough (T3).
    AskApproval { id: u64, digest: Digest, readback: String, tier: Tier, needs_key: bool },
    /// The action will not run.
    Refuse { id: u64, reason: String },
    /// Its target came from an old snapshot: look again, then propose again.
    Stale { id: u64 },
    /// These waiting actions were cancelled (declined or stopped).
    Cancelled { ids: Vec<u64> },
    /// Say this to the user.
    Announce { text: String },
    /// Auto mode was asked for: say this and wait for [`Event::AutoConfirm`].
    AskAutoConfirm { text: String, expires_ms: u64 },
    /// The event broke a rule and changed nothing.
    Reject { reason: String },
}

/// Settings the kernel enforces. Part of the state, so replays use the same.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Rules {
    /// Allow a spoken yes for T2. Off by default: T2 needs Enter or a click,
    /// because the agent's own voice echoing back could approve it.
    #[serde(default)]
    pub voice_approves_t2: bool,
    /// Allow a spoken yes for T3. Off by default: T3 needs a key or click.
    #[serde(default)]
    pub voice_approves_t3: bool,
}

impl Rules {
    /// Does approving this tier need a key press or click?
    pub fn needs_key(&self, tier: Tier) -> bool {
        match tier {
            Tier::T0 | Tier::T1 => false,
            Tier::T2 => !self.voice_approves_t2,
            Tier::T3 => !self.voice_approves_t3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Auto {
    pub scope: AutoScope,
    pub since_ms: u64,
    /// When it ends at the latest (every grant has an expiry).
    pub until_ms: u64,
    /// The task it was granted in (for [`AutoScope::Task`]).
    pub task: Option<u64>,
}

/// Auto mode was asked for and waits for its confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoOffer {
    pub scope: AutoScope,
    pub at_ms: u64,
    pub task: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub rules: Rules,
    /// Actions waiting for approval, by digest.
    pub pending: BTreeMap<Digest, Proposal>,
    pub auto: Option<Auto>,
    #[serde(default)]
    pub auto_offer: Option<AutoOffer>,
    pub task: Option<u64>,
    /// The snapshot the agent last looked at.
    #[serde(default)]
    pub snapshot: Option<String>,
    /// Ids that were allowed to execute and have not reported a result yet.
    pub running: Vec<u64>,
}

impl State {
    pub fn new(rules: Rules) -> Self {
        Self { rules, ..Default::default() }
    }

    /// Is auto mode in force at `now_ms`?
    pub fn auto_active(&self, now_ms: u64) -> bool {
        match self.auto {
            None => false,
            Some(a) if now_ms >= a.until_ms => false,
            Some(Auto { scope: AutoScope::Task, task, .. }) => task.is_some() && task == self.task,
            Some(Auto { scope: AutoScope::ForMs(_), .. }) => true,
        }
    }
}

/// The kernel. Pure: the same state and event always give the same result.
pub fn step(state: &State, ev: &Stamped) -> (State, Vec<Effect>) {
    let mut s = state.clone();
    let mut fx = Vec::new();
    let now = ev.at_ms;

    // An expired grant ends here, visibly.
    if let Some(a) = s.auto {
        if now >= a.until_ms {
            s.auto = None;
            fx.push(Effect::Announce { text: "Auto mode ended.".into() });
        }
    }
    if s.auto_offer.is_some_and(|o| now >= o.at_ms.saturating_add(AUTO_OFFER_MS)) {
        s.auto_offer = None;
    }

    match &ev.event {
        Event::TaskStart { task, .. } => {
            s.task = Some(*task);
        }
        Event::Propose(p) => {
            if let Some(reason) = &p.refusal {
                fx.push(Effect::Refuse { id: p.id, reason: reason.clone() });
            } else if p.target.as_ref().is_some_and(|t| s.snapshot.as_deref() != Some(t.snapshot.as_str())) {
                fx.push(Effect::Stale { id: p.id });
            } else if s.running.contains(&p.id) || s.pending.values().any(|q| q.id == p.id) {
                fx.push(Effect::Reject { reason: format!("action {} was already proposed", p.id) });
            } else {
                let tier = p.effective_tier();
                let digest = p.digest();
                let run = |s: &mut State, fx: &mut Vec<Effect>, announce: bool| {
                    s.running.push(p.id);
                    fx.push(Effect::Execute { id: p.id, tool: p.tool.clone(), args: p.args.clone(), digest: digest.clone(), announce });
                };
                match tier {
                    Tier::T0 => run(&mut s, &mut fx, false),
                    Tier::T1 => run(&mut s, &mut fx, true),
                    Tier::T2 if s.auto_active(now) => run(&mut s, &mut fx, true),
                    Tier::T2 | Tier::T3 => {
                        let needs_key = s.rules.needs_key(tier);
                        fx.push(Effect::AskApproval { id: p.id, digest: digest.clone(), readback: p.readback.clone(), tier, needs_key });
                        s.pending.insert(digest, p.clone());
                    }
                }
            }
        }
        Event::Approve { digest, via } => match s.pending.get(digest) {
            None => fx.push(Effect::Reject { reason: "nothing with that digest is waiting for approval".into() }),
            Some(p) if p.target.as_ref().is_some_and(|t| s.snapshot.as_deref() != Some(t.snapshot.as_str())) => {
                // The screen changed while it waited: never act on an old target.
                let id = p.id;
                s.pending.remove(digest);
                fx.push(Effect::Stale { id });
            }
            Some(p) => {
                let tier = p.effective_tier();
                if *via == Via::Voice && s.rules.needs_key(tier) {
                    fx.push(Effect::Reject { reason: "this action needs a key press or a click, not a spoken yes".into() });
                } else {
                    let p = s.pending.remove(digest).expect("checked above");
                    s.running.push(p.id);
                    fx.push(Effect::Execute { id: p.id, tool: p.tool, args: p.args, digest: digest.clone(), announce: false });
                }
            }
        },
        Event::Decline { digest } => match s.pending.remove(digest) {
            Some(p) => fx.push(Effect::Cancelled { ids: vec![p.id] }),
            None => fx.push(Effect::Reject { reason: "nothing with that digest is waiting for approval".into() }),
        },
        Event::Result { id, .. } => {
            if let Some(i) = s.running.iter().position(|x| x == id) {
                s.running.remove(i);
            } else {
                fx.push(Effect::Reject { reason: format!("result for action {id}, which was never allowed to run") });
            }
        }
        Event::AutoMode { on: true, scope } => {
            if *scope == AutoScope::Task && s.task.is_none() {
                fx.push(Effect::Reject { reason: "auto mode for this task needs a task in progress".into() });
            } else {
                s.auto_offer = Some(AutoOffer { scope: *scope, at_ms: now, task: s.task });
                fx.push(Effect::AskAutoConfirm {
                    text: format!("Auto mode {}. Press Enter or say confirm auto mode.", auto_how(*scope)),
                    expires_ms: AUTO_OFFER_MS,
                });
            }
        }
        Event::AutoConfirm { .. } => match s.auto_offer.take() {
            Some(o) if o.scope == AutoScope::Task && (o.task.is_none() || o.task != s.task) => {
                fx.push(Effect::Reject { reason: "the task that auto mode was offered for has ended".into() });
            }
            Some(o) => {
                let len = match o.scope {
                    AutoScope::Task => AUTO_DEFAULT_MS,
                    AutoScope::ForMs(ms) => ms,
                };
                s.auto = Some(Auto { scope: o.scope, since_ms: now, until_ms: now.saturating_add(len), task: o.task });
                fx.push(Effect::Announce {
                    text: format!(
                        "Auto mode on {}. I'll still ask before anything involving money, passwords or permanent changes.",
                        auto_how(o.scope)
                    ),
                });
                // A T2 action already waiting in this task runs now, announced.
                // T3 keeps waiting for its own key press.
                let release: Vec<Digest> =
                    s.pending
                        .iter()
                        .filter(|(_, p)| p.effective_tier() == Tier::T2)
                        .filter(|(_, p)| p.target.as_ref().is_none_or(|t| s.snapshot.as_deref() == Some(t.snapshot.as_str())))
                        .map(|(d, _)| d.clone())
                        .collect();
                for d in release {
                    let p = s.pending.remove(&d).expect("listed above");
                    s.running.push(p.id);
                    fx.push(Effect::Execute { id: p.id, tool: p.tool, args: p.args, digest: d, announce: true });
                }
            }
            None => fx.push(Effect::Reject { reason: "auto mode was not offered, or the offer expired".into() }),
        },
        Event::AutoMode { on: false, .. } => {
            s.auto_offer = None;
            if s.auto.take().is_some() {
                fx.push(Effect::Announce { text: "Auto mode off.".into() });
            }
        }
        Event::Observe { snapshot } => {
            s.snapshot = Some(snapshot.clone());
        }
        Event::Artifacts { .. } => {}
        Event::Stop => {
            s.auto_offer = None;
            let ids: Vec<u64> = s.pending.values().map(|p| p.id).collect();
            s.pending.clear();
            if !ids.is_empty() {
                fx.push(Effect::Cancelled { ids });
            }
            if s.auto.take().is_some() {
                fx.push(Effect::Announce { text: "Auto mode off.".into() });
            }
        }
        Event::TaskEnd { task } => {
            if s.task == Some(*task) {
                let ids: Vec<u64> = s.pending.values().map(|p| p.id).collect();
                s.pending.clear();
                if !ids.is_empty() {
                    fx.push(Effect::Cancelled { ids });
                }
                if s.auto_offer.is_some_and(|o| o.scope == AutoScope::Task) {
                    s.auto_offer = None;
                }
                if matches!(s.auto, Some(Auto { scope: AutoScope::Task, .. })) {
                    s.auto = None;
                    fx.push(Effect::Announce { text: "Auto mode off.".into() });
                }
                s.task = None;
            }
        }
    }
    (s, fx)
}

fn auto_how(scope: AutoScope) -> String {
    match scope {
        AutoScope::Task => format!("for this task, at most {} minutes", AUTO_DEFAULT_MS / 60_000),
        AutoScope::ForMs(ms) => format!("for {} minutes", ms.div_ceil(60_000)),
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests;
