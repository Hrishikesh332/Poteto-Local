use serde_json::json;

use super::transcript::{read_from, replay, Recorder};
use super::*;

fn prop(id: u64, tool: &str, tier: Tier) -> Proposal {
    Proposal { id, tool: tool.into(), args: json!({"x": id}), tier, tainted: false, refusal: None, readback: format!("do {tool}"), target: None }
}

fn on(id: u64, snapshot: &str, role: &str, label: &str) -> Proposal {
    let mut p = prop(id, "browser_click", Tier::T1);
    p.target = Some(Target { snapshot: snapshot.into(), elem: id.to_string(), role: role.into(), label: label.into() });
    p
}

fn at(ms: u64, event: Event) -> Stamped {
    Stamped { at_ms: ms, event }
}

/// Ask for auto mode and confirm it.
fn grant(s: &State, ms: u64, scope: AutoScope) -> State {
    let (s, fx) = step(s, &at(ms, Event::AutoMode { on: true, scope }));
    assert!(matches!(fx[..], [Effect::AskAutoConfirm { .. }]), "asking only makes an offer: {fx:?}");
    let (s, fx) = step(&s, &at(ms, Event::AutoConfirm { via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Announce { .. }]), "{fx:?}");
    s
}

fn executes(fx: &[Effect]) -> Vec<u64> {
    fx.iter().filter_map(|f| if let Effect::Execute { id, .. } = f { Some(*id) } else { None }).collect()
}

#[test]
fn tiers_follow_the_boundary_line() {
    let s = State::default();
    let (_, fx) = step(&s, &at(0, Event::Propose(prop(1, "list_apps", Tier::T0))));
    assert!(matches!(fx[..], [Effect::Execute { announce: false, .. }]));
    let (_, fx) = step(&s, &at(0, Event::Propose(prop(2, "open_app", Tier::T1))));
    assert!(matches!(fx[..], [Effect::Execute { announce: true, .. }]));
    let (s2, fx) = step(&s, &at(0, Event::Propose(prop(3, "quit_app", Tier::T2))));
    assert!(matches!(fx[..], [Effect::AskApproval { needs_key: true, .. }]), "T2 needs Enter by default");
    assert_eq!(s2.pending.len(), 1);
    let voice_t2 = State::new(Rules { voice_approves_t2: true, ..Default::default() });
    let (_, fx) = step(&voice_t2, &at(0, Event::Propose(prop(3, "quit_app", Tier::T2))));
    assert!(matches!(fx[..], [Effect::AskApproval { needs_key: false, .. }]), "unless the voice flag is on");
    let (_, fx) = step(&s, &at(0, Event::Propose(prop(4, "send", Tier::T3))));
    assert!(matches!(fx[..], [Effect::AskApproval { needs_key: true, .. }]));
}

#[test]
fn tier_comes_from_the_resolved_target() {
    assert_eq!(target_tier("textbox", "Amount (USD)"), Tier::T1);
    assert_eq!(target_tier("button", "Save"), Tier::T2);
    assert_eq!(target_tier("button", "Speichern"), Tier::T2);
    assert_eq!(target_tier("button", "Pay now"), Tier::T3);
    assert_eq!(target_tier("textbox", "Password"), Tier::T3);
    assert_eq!(target_tier("link", "Saved items"), Tier::T1, "whole words only");
    assert_eq!(target_tier("textbox", "Send to"), Tier::T1, "typing into a field named Send is not sending");
    assert_eq!(on(1, "s1", "button", "Pay now").effective_tier(), Tier::T3);
    // The label is part of the digest: approving "Save" can't click "Pay".
    assert_ne!(on(1, "s1", "button", "Save").digest(), on(1, "s1", "button", "Pay").digest());
}

#[test]
fn stale_targets_fail_closed() {
    let s = step(&State::default(), &at(0, Event::Observe { snapshot: "s1".into() })).0;
    let (_, fx) = step(&s, &at(1, Event::Propose(on(1, "s0", "textbox", "Amount"))));
    assert!(matches!(fx[..], [Effect::Stale { id: 1 }]), "target from an older snapshot");
    let (_, fx) = step(&s, &at(1, Event::Propose(on(1, "s1", "textbox", "Amount"))));
    assert_eq!(executes(&fx), vec![1]);
    // Waiting for approval, then the page changes: the approval can't land.
    let p = on(2, "s1", "button", "Save");
    let (s, fx) = step(&s, &at(2, Event::Propose(p.clone())));
    assert!(matches!(fx[..], [Effect::AskApproval { tier: Tier::T2, .. }]));
    let s = step(&s, &at(3, Event::Observe { snapshot: "s2".into() })).0;
    let (s, fx) = step(&s, &at(4, Event::Approve { digest: p.digest(), via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Stale { id: 2 }]));
    assert!(s.pending.is_empty());
}

#[test]
fn approval_binds_to_the_exact_action() {
    let s = State::default();
    let p = prop(1, "quit_app", Tier::T2);
    let (s, _) = step(&s, &at(0, Event::Propose(p.clone())));
    let mut changed = p.clone();
    changed.args = json!({"x": 999});
    let (s2, fx) = step(&s, &at(1, Event::Approve { digest: changed.digest(), via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]), "approving a different action must not run anything");
    assert_eq!(s2.pending.len(), 1);
    let (s2, fx) = step(&s, &at(1, Event::Approve { digest: p.digest(), via: Via::Voice }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]), "a spoken yes does not approve T2 by default");
    assert_eq!(s2.pending.len(), 1);
    let (s3, fx) = step(&s, &at(1, Event::Approve { digest: p.digest(), via: Via::Key }));
    assert_eq!(executes(&fx), vec![1]);
    assert!(s3.pending.is_empty());
}

#[test]
fn t3_needs_a_key_or_click() {
    let p = prop(1, "pay", Tier::T3);
    let (s, _) = step(&State::default(), &at(0, Event::Propose(p.clone())));
    let (s, fx) = step(&s, &at(1, Event::Approve { digest: p.digest(), via: Via::Voice }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]));
    let (_, fx) = step(&s, &at(2, Event::Approve { digest: p.digest(), via: Via::Key }));
    assert_eq!(executes(&fx), vec![1]);
}

#[test]
fn refused_never_runs() {
    let mut p = prop(1, "type_text", Tier::T1);
    p.refusal = Some("I never type passwords.".into());
    let mut s = State::default();
    for ev in [
        Event::TaskStart { task: 1, text: "x".into() },
        Event::AutoMode { on: true, scope: AutoScope::Task },
        Event::AutoConfirm { via: Via::Key },
    ] {
        s = step(&s, &at(0, ev)).0;
    }
    let (_, fx) = step(&s, &at(1, Event::Propose(p)));
    assert!(matches!(fx[..], [Effect::Refuse { .. }]));
}

#[test]
fn auto_mode_runs_t2_announced_but_never_t3() {
    let mut s = State::default();
    s = step(&s, &at(0, Event::TaskStart { task: 7, text: "file the receipt".into() })).0;
    let s2 = grant(&s, 1, AutoScope::Task);
    let (_, fx) = step(&s2, &at(2, Event::Propose(prop(1, "submit", Tier::T2))));
    assert!(matches!(fx[..], [Effect::Execute { announce: true, .. }]));
    let (_, fx) = step(&s2, &at(2, Event::Propose(prop(2, "pay", Tier::T3))));
    assert!(matches!(fx[..], [Effect::AskApproval { needs_key: true, .. }]));
    // Task ends: auto mode ends with it.
    let (s3, fx) = step(&s2, &at(3, Event::TaskEnd { task: 7 }));
    assert!(fx.iter().any(|f| matches!(f, Effect::Announce { .. })));
    let s3 = step(&s3, &at(4, Event::TaskStart { task: 8, text: "next".into() })).0;
    let (_, fx) = step(&s3, &at(5, Event::Propose(prop(3, "submit", Tier::T2))));
    assert!(matches!(fx[..], [Effect::AskApproval { .. }]));
}

#[test]
fn auto_mode_needs_a_second_confirmation() {
    let s = step(&State::default(), &at(0, Event::TaskStart { task: 1, text: "x".into() })).0;
    let (offered, _) = step(&s, &at(0, Event::AutoMode { on: true, scope: AutoScope::Task }));
    // Asking alone changes nothing.
    let (_, fx) = step(&offered, &at(1, Event::Propose(prop(1, "submit", Tier::T2))));
    assert!(matches!(fx[..], [Effect::AskApproval { .. }]));
    // A confirmation with no offer, or after the offer lapsed, is rejected.
    let (_, fx) = step(&s, &at(1, Event::AutoConfirm { via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]));
    let (late, fx) = step(&offered, &at(AUTO_OFFER_MS + 1, Event::AutoConfirm { via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]) && late.auto.is_none());
    // Stop withdraws the offer.
    let (stopped, _) = step(&offered, &at(1, Event::Stop));
    let (_, fx) = step(&stopped, &at(2, Event::AutoConfirm { via: Via::Key }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]));
}

#[test]
fn confirming_auto_mode_releases_a_waiting_t2_but_not_t3() {
    let mut s = step(&State::default(), &at(0, Event::TaskStart { task: 1, text: "x".into() })).0;
    s = step(&s, &at(0, Event::Propose(prop(1, "submit", Tier::T2)))).0;
    s = step(&s, &at(0, Event::Propose(prop(2, "pay", Tier::T3)))).0;
    s = step(&s, &at(1, Event::AutoMode { on: true, scope: AutoScope::Task })).0;
    let (s, fx) = step(&s, &at(2, Event::AutoConfirm { via: Via::Key }));
    assert_eq!(executes(&fx), vec![1]);
    assert_eq!(s.pending.len(), 1, "the T3 action still waits");
}

#[test]
fn auto_mode_for_a_task_still_expires() {
    let s = step(&State::default(), &at(0, Event::TaskStart { task: 1, text: "long task".into() })).0;
    let s = grant(&s, 0, AutoScope::Task);
    assert!(s.auto_active(AUTO_DEFAULT_MS - 1));
    let (s2, fx) = step(&s, &at(AUTO_DEFAULT_MS, Event::Propose(prop(1, "submit", Tier::T2))));
    assert!(matches!(fx[0], Effect::Announce { .. }), "expiry is announced");
    assert!(matches!(fx[1], Effect::AskApproval { .. }));
    assert!(s2.auto.is_none());
}

#[test]
fn timed_auto_mode_expires_visibly() {
    let s = grant(&State::default(), 1_000, AutoScope::ForMs(60_000));
    let (_, fx) = step(&s, &at(30_000, Event::Propose(prop(1, "submit", Tier::T2))));
    assert_eq!(executes(&fx), vec![1]);
    let (s2, fx) = step(&s, &at(61_001, Event::Propose(prop(2, "submit", Tier::T2))));
    assert!(matches!(fx[0], Effect::Announce { .. }), "expiry is announced");
    assert!(matches!(fx[1], Effect::AskApproval { .. }));
    assert!(s2.auto.is_none());
}

#[test]
fn stop_cancels_waiting_actions_and_auto_mode() {
    let mut s = step(&State::default(), &at(0, Event::TaskStart { task: 1, text: "x".into() })).0;
    s = step(&s, &at(0, Event::Propose(prop(1, "send", Tier::T3)))).0;
    s = grant(&s, 0, AutoScope::Task);
    let (s, fx) = step(&s, &at(1, Event::Stop));
    assert!(fx.contains(&Effect::Cancelled { ids: vec![1] }));
    assert!(s.pending.is_empty() && s.auto.is_none());
}

#[test]
fn tainted_arguments_raise_the_tier() {
    let mut p = prop(1, "type_text", Tier::T1);
    p.tainted = true;
    let (_, fx) = step(&State::default(), &at(0, Event::Propose(p)));
    assert!(matches!(fx[..], [Effect::AskApproval { tier: Tier::T2, .. }]));
}

#[test]
fn results_only_for_actions_allowed_to_run() {
    let (_, fx) = step(&State::default(), &at(0, Event::Result { id: 5, ok: true, output: "".into(), verified: None }));
    assert!(matches!(fx[..], [Effect::Reject { .. }]));
}

/// Tiny deterministic generator so the property test needs no extra crates.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Random event streams: the safety invariants hold after every step.
#[test]
fn invariants_hold_for_random_event_streams() {
    let tiers = [Tier::T0, Tier::T1, Tier::T2, Tier::T3];
    for seed in 0..300u64 {
        let mut g = Lcg(seed + 1);
        let mut rec = Recorder::new(Rules::default());
        let mut proposals: Vec<Proposal> = Vec::new();
        let mut now = 0u64;
        let mut task = 0u64;
        for _ in 0..60 {
            now += g.pick(20_000);
            let ev = match g.pick(12) {
                9 => Event::Observe { snapshot: format!("s{}", g.pick(3)) },
                10 => {
                    let roles = ["button", "textbox", "link"];
                    let labels = ["Save", "Amount", "Pay now", "Category"];
                    let mut p = on(proposals.len() as u64 + 1, &format!("s{}", g.pick(3)), roles[g.pick(3) as usize], labels[g.pick(4) as usize]);
                    p.tier = tiers[g.pick(2) as usize];
                    proposals.push(p.clone());
                    Event::Propose(p)
                }
                8 => Event::AutoConfirm { via: [Via::Voice, Via::Key, Via::Click][g.pick(3) as usize] },
                0 => {
                    task += 1;
                    Event::TaskStart { task, text: "t".into() }
                }
                1 | 2 => {
                    let mut p = prop(proposals.len() as u64 + 1, "act", tiers[g.pick(4) as usize]);
                    p.tainted = g.pick(4) == 0;
                    if g.pick(8) == 0 {
                        p.refusal = Some("no".into());
                    }
                    proposals.push(p.clone());
                    Event::Propose(p)
                }
                3 | 4 if !proposals.is_empty() => {
                    let p = &proposals[g.pick(proposals.len() as u64) as usize];
                    let via = [Via::Voice, Via::Key, Via::Click][g.pick(3) as usize];
                    Event::Approve { digest: p.digest(), via }
                }
                5 if !proposals.is_empty() => {
                    let p = &proposals[g.pick(proposals.len() as u64) as usize];
                    Event::Decline { digest: p.digest() }
                }
                6 => Event::AutoMode {
                    on: g.pick(3) != 0,
                    scope: if g.pick(2) == 0 { AutoScope::Task } else { AutoScope::ForMs(g.pick(60_000)) },
                },
                7 => Event::Stop,
                _ => Event::TaskEnd { task },
            };
            let before = rec.state.clone();
            let stamped = at(now, ev.clone());
            let fx = rec.feed(stamped);
            for f in &fx {
                if let Effect::Execute { id, .. } = f {
                    let p = proposals.iter().find(|p| p.id == *id).expect("executes a known proposal");
                    // Never execute a refused action.
                    assert!(p.refusal.is_none(), "seed {seed}: refused action ran");
                    // Never act on a target from an old snapshot.
                    if let Some(t) = &p.target {
                        assert_eq!(rec.state.snapshot.as_deref(), Some(t.snapshot.as_str()), "seed {seed}: stale target ran");
                    }
                    match p.effective_tier() {
                        Tier::T0 | Tier::T1 => {}
                        // T2 runs only with a key/click approval or in confirmed, unexpired auto mode.
                        Tier::T2 => assert!(
                            matches!(ev, Event::Approve { via: Via::Key | Via::Click, .. })
                                || before.auto_active(now)
                                || (matches!(ev, Event::AutoConfirm { .. }) && rec.state.auto_active(now)),
                            "seed {seed}: T2 ran without approval or auto mode"
                        ),
                        // T3 runs only on a key or click approval, never in auto mode.
                        Tier::T3 => assert!(
                            matches!(ev, Event::Approve { via: Via::Key | Via::Click, .. }),
                            "seed {seed}: T3 ran without a key or click"
                        ),
                    }
                }
            }
            // Auto mode starts only from a confirmation of an offer, and always expires.
            if let Some(a) = rec.state.auto {
                if before.auto != rec.state.auto {
                    assert!(matches!(ev, Event::AutoConfirm { .. }), "seed {seed}: auto mode started without confirmation");
                    assert!(before.auto_offer.is_some(), "seed {seed}: auto mode started without an offer");
                }
                assert!(a.until_ms <= a.since_ms + AUTO_DEFAULT_MS.max(60_000), "seed {seed}: grant without a bounded expiry");
            }
            // An action never runs twice.
            let mut ids: Vec<u64> = rec.entries.iter().flat_map(|e| executes(&e.effects)).collect();
            let n = ids.len();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), n, "seed {seed}: an action executed twice");
            // Feed results for executed actions so `running` drains.
            for id in executes(&fx) {
                rec.feed(at(now, Event::Result { id, ok: true, output: "ok".into(), verified: Some(true) }));
            }
        }
        // Every random session replays to the same effects.
        let mut buf = Vec::new();
        rec.write_to(&mut buf).unwrap();
        let (h, entries) = read_from(&buf[..]).unwrap();
        replay(&h, &entries).unwrap_or_else(|e| panic!("seed {seed}: replay failed: {e}"));
    }
}

#[test]
fn replay_detects_tampering() {
    let mut rec = Recorder::new(Rules::default());
    rec.feed(at(0, Event::TaskStart { task: 1, text: "file the receipt".into() }));
    let p = prop(1, "fill", Tier::T2);
    rec.feed(at(1, Event::Propose(p.clone())));
    rec.feed(at(2, Event::Approve { digest: p.digest(), via: Via::Key }));
    rec.feed(at(3, Event::Result { id: 1, ok: true, output: "42.50".into(), verified: Some(true) }));
    let h = rec.header();
    let report = replay(&h, &rec.entries).unwrap();
    assert_eq!((report.executed, report.approvals_asked), (1, 1));

    // Edit an argument: the hash no longer matches.
    let mut edited = rec.entries.clone();
    if let Event::Propose(p) = &mut edited[1].stamped.event {
        p.args = json!({"x": 1000});
    }
    assert!(replay(&h, &edited).unwrap_err().to_string().contains("hash mismatch"));

    // Drop an entry: the chain breaks.
    let mut dropped = rec.entries.clone();
    dropped.remove(1);
    assert!(replay(&h, &dropped).is_err());

    // Forge effects and re-hash: the replay disagrees.
    let mut forged = rec.entries.clone();
    forged[1].effects = vec![Effect::Execute { id: 1, tool: "fill".into(), args: p.args.clone(), digest: p.digest(), announce: false }];
    let prev = forged[1].prev.clone();
    forged[1].hash = super::transcript::tests_support::rehash(&prev, &forged[1]);
    let mut prev = forged[1].hash.clone();
    for e in forged.iter_mut().skip(2) {
        e.prev = prev.clone();
        e.hash = super::transcript::tests_support::rehash(&prev, e);
        prev = e.hash.clone();
    }
    assert!(replay(&h, &forged).unwrap_err().to_string().contains("different effects"));
}
