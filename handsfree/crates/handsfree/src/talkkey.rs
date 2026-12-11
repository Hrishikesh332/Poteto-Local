//! Hold-to-talk: hold a key anywhere on the system, speak, release.
//!
//! A small thread polls the key's state every ~16 ms. There is no keyboard
//! hook and nothing needs admin rights, so it works whichever app is in
//! front. The pure part ([`Hold`]) turns raw key samples into events:
//!
//! - [`TalkEvent::Down`] once the key has been held for [`MIN_HOLD`] with no
//!   other key pressed. Shorter taps are ignored (an accidental Alt tap), and
//!   so are chords like Alt+Tab or AltGr+Q (Right Alt is AltGr on many
//!   European layouts, used to type `@`, `{` or `€`).
//! - [`TalkEvent::Up`] when the key is released after a `Down`.
//! - [`TalkEvent::Cancel`] when another key joins in after a `Down`: the
//!   key was used as a modifier after all, so the recording is thrown away.
//!
//! The key never approves anything: it only records. Confirmations stay on
//! Enter or a click.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use hands::Os;
use tokio::sync::mpsc;

/// Presses shorter than this are taps, not talk.
pub const MIN_HOLD: Duration = Duration::from_millis(150);
/// How often the key state is read.
pub const POLL: Duration = Duration::from_millis(16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// Right Alt on Windows (AltGr on many layouts), Right Option on macOS.
    RightAlt,
    /// Left Alt on Windows, Left Option on macOS.
    LeftAlt,
    F13,
    F14,
    F15,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TalkEvent {
    /// Held long enough: start recording.
    Down,
    /// Released: end the utterance now and transcribe it.
    Up,
    /// Another key was pressed during the hold: drop the recording.
    Cancel,
}

impl Key {
    /// Parse `voice.talk_key`. `Ok(None)` means off.
    pub fn parse(name: &str) -> Result<Option<Key>, String> {
        let n: String = name.trim().to_lowercase().chars().filter(|c| !matches!(c, '-' | '_' | ' ')).collect();
        Ok(Some(match n.as_str() {
            "" | "off" | "none" | "disabled" => return Ok(None),
            "rightalt" | "rightoption" | "ralt" | "roption" | "altgr" => Key::RightAlt,
            "leftalt" | "leftoption" | "lalt" | "loption" | "alt" | "option" => Key::LeftAlt,
            "f13" => Key::F13,
            "f14" => Key::F14,
            "f15" => Key::F15,
            _ => {
                return Err(format!(
                    "Unknown voice.talk_key \"{name}\": use right-alt (right-option), left-alt (alt), f13, f14, f15 or off."
                ))
            }
        }))
    }

    /// The key's name as printed on the keyboard of this system.
    pub fn name(self, os: Os) -> &'static str {
        match (self, os) {
            (Key::RightAlt, Os::MacOs) => "Right Option",
            (Key::LeftAlt, Os::MacOs) => "Left Option",
            (Key::RightAlt, _) => "Right Alt",
            (Key::LeftAlt, _) => "Left Alt",
            (Key::F13, _) => "F13",
            (Key::F14, _) => "F14",
            (Key::F15, _) => "F15",
        }
    }

    /// The startup line, in German when `voice.language` is `de`.
    pub fn hint(self, language: &str, os: Os) -> String {
        if !language.trim().to_lowercase().starts_with("de") {
            return format!("Hold {} to talk.", self.name(os));
        }
        let name = match (self, os) {
            (Key::RightAlt, Os::MacOs) => "die rechte Wahltaste (Option)",
            (Key::LeftAlt, Os::MacOs) => "die linke Wahltaste (Option)",
            (Key::RightAlt, _) => "die rechte Alt-Taste",
            (Key::LeftAlt, _) => "die linke Alt-Taste",
            (k, _) => k.name(os),
        };
        format!("Zum Sprechen {name} gedrückt halten.")
    }
}

/// Where key state comes from: the real keyboard, or a script in tests.
pub trait KeySource: Send + 'static {
    /// Is the talk key down right now?
    fn key_down(&mut self) -> bool;
    /// Is any other key (or modifier) down right now? Only asked while the
    /// talk key is down.
    fn other_down(&mut self) -> bool;
    /// Called just before [`TalkEvent::Down`] is sent, with the key still down.
    fn talk_started(&mut self) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The key was already down at start (or after a cancel): wait for a release.
    WaitUp,
    Idle,
    Pressed { at: Instant, chord: bool },
    Talking,
}

/// The pure hold-to-talk state machine: feed it samples, get events.
#[derive(Debug, Clone)]
pub struct Hold {
    min_hold: Duration,
    phase: Phase,
}

impl Hold {
    pub fn new(min_hold: Duration) -> Self {
        Self { min_hold, phase: Phase::WaitUp }
    }

    /// One sample: `key` = talk key down, `other` = another key down too.
    pub fn step(&mut self, key: bool, other: bool, now: Instant) -> Option<TalkEvent> {
        let (next, ev) = match self.phase {
            Phase::WaitUp if key => (Phase::WaitUp, None),
            Phase::WaitUp | Phase::Idle if !key => (Phase::Idle, None),
            Phase::WaitUp | Phase::Idle => (Phase::Pressed { at: now, chord: other }, None),
            Phase::Pressed { .. } if !key => (Phase::Idle, None),
            Phase::Pressed { at, chord } => {
                let chord = chord || other;
                if !chord && now.saturating_duration_since(at) >= self.min_hold {
                    (Phase::Talking, Some(TalkEvent::Down))
                } else {
                    (Phase::Pressed { at, chord }, None)
                }
            }
            Phase::Talking if !key => (Phase::Idle, Some(TalkEvent::Up)),
            Phase::Talking if other => (Phase::WaitUp, Some(TalkEvent::Cancel)),
            Phase::Talking => (Phase::Talking, None),
        };
        self.phase = next;
        ev
    }
}

/// Stops the polling thread when dropped.
pub struct Handle {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Handle {
    /// Stop polling and wait for the thread to finish.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

/// Watch the real keyboard for `key`. Fails on systems without support.
pub fn start(key: Key, tx: mpsc::Sender<TalkEvent>) -> Result<Handle> {
    start_with(platform::Source::new(key)?, MIN_HOLD, POLL, tx)
}

/// Poll any [`KeySource`]. The thread ends when the handle is stopped or
/// dropped, or when the receiver is gone.
pub fn start_with(mut src: impl KeySource, min_hold: Duration, poll: Duration, tx: mpsc::Sender<TalkEvent>) -> Result<Handle> {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let thread = std::thread::Builder::new().name("handsfree-talkkey".into()).spawn(move || {
        let mut hold = Hold::new(min_hold);
        while !flag.load(Ordering::SeqCst) {
            let key = src.key_down();
            let other = key && src.other_down();
            if let Some(ev) = hold.step(key, other, Instant::now()) {
                if ev == TalkEvent::Down {
                    src.talk_started();
                }
                if tx.blocking_send(ev).is_err() {
                    break;
                }
            }
            std::thread::sleep(poll);
        }
    })?;
    Ok(Handle { stop, thread: Some(thread) })
}

#[cfg(windows)]
mod platform {
    //! `GetAsyncKeyState` reads the global key state: no hook, no admin.
    //!
    //! Releasing Alt on its own opens the menu bar of the app in front (and
    //! the agent's next keystrokes would land in that menu). So when talk
    //! starts on an Alt key, a tap of the unassigned key 0xE8 is injected
    //! while Alt is still down: Windows then sees Alt+something, not a lone
    //! Alt, and leaves the menu alone.
    use super::{Key, KeySource};
    use anyhow::Result;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;

    pub struct Source {
        vk: VIRTUAL_KEY,
        /// Keys that don't count as "another key": the talk key itself, the
        /// generic and sided Alt keys, mouse buttons, and for Right Alt the
        /// Ctrl keys too (AltGr layouts send a fake Left Ctrl with it), and
        /// the 0xE8 mask key this source injects itself.
        ignore: Vec<VIRTUAL_KEY>,
        alt: bool,
    }

    /// Unassigned virtual key, used only to mask the Alt menu.
    const MASK_KEY: VIRTUAL_KEY = 0xE8;

    impl Source {
        pub fn new(key: Key) -> Result<Self> {
            let vk = match key {
                Key::RightAlt => VK_RMENU,
                Key::LeftAlt => VK_LMENU,
                Key::F13 => VK_F13,
                Key::F14 => VK_F14,
                Key::F15 => VK_F15,
            };
            let mut ignore = vec![vk, VK_LBUTTON, VK_RBUTTON, VK_MBUTTON, VK_XBUTTON1, VK_XBUTTON2, VK_MENU, VK_LMENU, VK_RMENU, MASK_KEY];
            if key == Key::RightAlt {
                ignore.extend([VK_CONTROL, VK_LCONTROL]);
            }
            Ok(Self { vk, ignore, alt: matches!(key, Key::RightAlt | Key::LeftAlt) })
        }
    }

    fn down(vk: VIRTUAL_KEY) -> bool {
        // SAFETY: GetAsyncKeyState takes any virtual-key code and only reads state.
        (unsafe { GetAsyncKeyState(vk as i32) } as u16 & 0x8000) != 0
    }

    impl KeySource for Source {
        fn key_down(&mut self) -> bool {
            down(self.vk)
        }
        fn other_down(&mut self) -> bool {
            (0x08u16..0xFF).any(|vk| !self.ignore.contains(&vk) && down(vk))
        }
        fn talk_started(&mut self) {
            if !self.alt {
                return;
            }
            let tap = |flags| INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: MASK_KEY, wScan: 0, dwFlags: flags, time: 0, dwExtraInfo: 0 } },
            };
            let inputs = [tap(0), tap(KEYEVENTF_KEYUP)];
            // SAFETY: a valid array of two keyboard INPUTs and its element size.
            let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32) };
            if sent != inputs.len() as u32 {
                tracing::debug!("could not mask the Alt menu (an elevated window may be in front)");
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod platform {
    //! `CGEventSourceFlagsState` / `CGEventSourceKeyState` from CoreGraphics.
    //!
    //! macOS may require Input Monitoring (System Settings > Privacy &
    //! Security) for the app handsfree runs from before it reports global
    //! key state. This fails soft: without it the state simply never
    //! changes, no event fires, and Enter and the Talk button still work.
    use super::{Key, KeySource};
    use anyhow::Result;

    const HID_SYSTEM_STATE: i32 = 1; // kCGEventSourceStateHIDSystemState
    const FLAG_SHIFT: u64 = 0x0002_0000;
    const FLAG_CONTROL: u64 = 0x0004_0000;
    const FLAG_ALTERNATE: u64 = 0x0008_0000;
    const FLAG_COMMAND: u64 = 0x0010_0000;
    const NX_DEVICELALTKEYMASK: u64 = 0x20;
    const NX_DEVICERALTKEYMASK: u64 = 0x40;
    /// Virtual key codes of the modifier keys (Shift, Command, Option,
    /// Control, Caps Lock, Fn), skipped when looking for other keys.
    const MODIFIER_CODES: std::ops::RangeInclusive<u16> = 0x36..=0x3F;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceFlagsState(state: i32) -> u64;
        fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
    }

    pub struct Source {
        key: Key,
    }

    impl Source {
        pub fn new(key: Key) -> Result<Self> {
            Ok(Self { key })
        }
    }

    fn flags() -> u64 {
        // SAFETY: plain read of the HID system modifier state.
        unsafe { CGEventSourceFlagsState(HID_SYSTEM_STATE) }
    }

    fn key_state(code: u16) -> bool {
        // SAFETY: plain read of one key's state.
        unsafe { CGEventSourceKeyState(HID_SYSTEM_STATE, code) }
    }

    fn fn_code(key: Key) -> Option<u16> {
        match key {
            Key::F13 => Some(0x69),
            Key::F14 => Some(0x6B),
            Key::F15 => Some(0x71),
            _ => None,
        }
    }

    impl KeySource for Source {
        fn key_down(&mut self) -> bool {
            match self.key {
                Key::RightAlt => {
                    let f = flags();
                    f & FLAG_ALTERNATE != 0 && f & NX_DEVICERALTKEYMASK != 0
                }
                Key::LeftAlt => {
                    let f = flags();
                    f & FLAG_ALTERNATE != 0 && f & NX_DEVICELALTKEYMASK != 0
                }
                k => fn_code(k).is_some_and(key_state),
            }
        }
        fn other_down(&mut self) -> bool {
            let own = fn_code(self.key);
            flags() & (FLAG_SHIFT | FLAG_CONTROL | FLAG_COMMAND) != 0
                || (0u16..0x7F).any(|c| !MODIFIER_CODES.contains(&c) && Some(c) != own && key_state(c))
        }
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
mod platform {
    use super::{Key, KeySource};
    use anyhow::{bail, Result};

    pub enum Source {}

    impl Source {
        pub fn new(_key: Key) -> Result<Self> {
            bail!("the hold-to-talk key isn't supported on this system")
        }
    }

    impl KeySource for Source {
        fn key_down(&mut self) -> bool {
            match *self {}
        }
        fn other_down(&mut self) -> bool {
            match *self {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_key_names() {
        assert_eq!(Key::parse("right-alt"), Ok(Some(Key::RightAlt)));
        assert_eq!(Key::parse("Right Option"), Ok(Some(Key::RightAlt)));
        assert_eq!(Key::parse("right_option"), Ok(Some(Key::RightAlt)));
        assert_eq!(Key::parse("left-alt"), Ok(Some(Key::LeftAlt)));
        assert_eq!(Key::parse("alt"), Ok(Some(Key::LeftAlt)));
        assert_eq!(Key::parse("F13"), Ok(Some(Key::F13)));
        assert_eq!(Key::parse("f14"), Ok(Some(Key::F14)));
        assert_eq!(Key::parse(" f15 "), Ok(Some(Key::F15)));
        assert_eq!(Key::parse("off"), Ok(None));
        assert_eq!(Key::parse(""), Ok(None));
        assert!(Key::parse("f16").is_err());
        assert!(Key::parse("space").is_err());
        assert_eq!(Key::parse(&crate::config::VoiceCfg::default().talk_key), Ok(Some(Key::RightAlt)));
    }

    #[test]
    fn startup_line_is_localized() {
        assert_eq!(Key::RightAlt.hint("en", Os::Windows), "Hold Right Alt to talk.");
        assert_eq!(Key::RightAlt.hint("", Os::MacOs), "Hold Right Option to talk.");
        assert_eq!(Key::RightAlt.hint("de", Os::Windows), "Zum Sprechen die rechte Alt-Taste gedrückt halten.");
        assert_eq!(Key::F13.hint("de", Os::Windows), "Zum Sprechen F13 gedrückt halten.");
    }

    /// Feed (ms, key, other) samples; collect (ms, event).
    fn run(samples: &[(u64, bool, bool)]) -> Vec<(u64, TalkEvent)> {
        let t0 = Instant::now();
        let mut h = Hold::new(MIN_HOLD);
        samples
            .iter()
            .filter_map(|&(ms, key, other)| h.step(key, other, t0 + Duration::from_millis(ms)).map(|e| (ms, e)))
            .collect()
    }

    /// The key held from `from` to `to` ms, sampled every 16 ms.
    fn hold(from: u64, to: u64, end: u64) -> Vec<(u64, bool, bool)> {
        (0..=end).step_by(16).map(|ms| (ms, ms >= from && ms < to, false)).collect()
    }

    #[test]
    fn a_hold_gives_down_then_up() {
        let ev = run(&hold(32, 800, 1000));
        assert_eq!(ev.len(), 2, "{ev:?}");
        assert_eq!(ev[0].1, TalkEvent::Down);
        assert!(ev[0].0 >= 32 + 150 && ev[0].0 < 32 + 150 + 16, "down after the minimum hold: {ev:?}");
        assert_eq!(ev[1], (800, TalkEvent::Up));
    }

    #[test]
    fn short_taps_are_ignored() {
        assert!(run(&hold(32, 32 + 100, 1000)).is_empty());
        assert!(run(&hold(32, 32 + 140, 1000)).is_empty());
    }

    fn events(samples: &[(u64, bool, bool)]) -> Vec<TalkEvent> {
        run(samples).into_iter().map(|e| e.1).collect()
    }

    /// Mark another key as down between `from` and `to` ms.
    fn with_other(mut s: Vec<(u64, bool, bool)>, from: u64, to: u64) -> Vec<(u64, bool, bool)> {
        for x in s.iter_mut().filter(|x| x.0 >= from && x.0 < to) {
            x.2 = true;
        }
        s
    }

    #[test]
    fn chords_never_start_talk_and_cancel_after_down() {
        // Alt+Tab / AltGr+Q: another key goes down before the minimum hold.
        assert!(run(&with_other(hold(16, 600, 800), 64, 112)).is_empty());
        // Another key held at the moment of the press.
        assert!(run(&with_other(hold(16, 600, 800), 0, 32)).is_empty());
        // Another key after talking started: cancel, then nothing until release.
        assert_eq!(events(&with_other(hold(16, 600, 800), 304, 352)), [TalkEvent::Down, TalkEvent::Cancel]);
    }

    #[test]
    fn key_already_down_at_start_waits_for_release() {
        assert!(run(&hold(0, 600, 800)).is_empty());
        let s = [(0, true, false), (200, true, false), (400, false, false), (416, true, false), (600, true, false), (700, false, false)];
        assert_eq!(events(&s), [TalkEvent::Down, TalkEvent::Up]);
    }

    #[test]
    fn two_holds_in_a_row() {
        let s: Vec<_> = (0..=1200u64).step_by(16).map(|ms| (ms, (16..400).contains(&ms) || (600..1000).contains(&ms), false)).collect();
        assert_eq!(events(&s), [TalkEvent::Down, TalkEvent::Up, TalkEvent::Down, TalkEvent::Up]);
    }

    /// A scripted keyboard: the talk key is down between two instants.
    struct Script {
        t0: Instant,
        down: (Duration, Duration),
    }

    impl KeySource for Script {
        fn key_down(&mut self) -> bool {
            let t = self.t0.elapsed();
            t >= self.down.0 && t < self.down.1
        }
        fn other_down(&mut self) -> bool {
            false
        }
    }

    fn poll(down_ms: (u64, u64), wait_ms: u64) -> Vec<TalkEvent> {
        let (tx, mut rx) = mpsc::channel(16);
        let src = Script { t0: Instant::now(), down: (Duration::from_millis(down_ms.0), Duration::from_millis(down_ms.1)) };
        let h = start_with(src, MIN_HOLD, Duration::from_millis(2), tx).unwrap();
        std::thread::sleep(Duration::from_millis(wait_ms));
        h.stop();
        let mut out = vec![];
        while let Some(e) = rx.blocking_recv() {
            out.push(e);
        }
        out
    }

    #[test]
    fn polling_thread_reports_a_hold_and_ignores_a_tap() {
        assert_eq!(poll((40, 450), 600), [TalkEvent::Down, TalkEvent::Up]);
        assert!(poll((40, 90), 300).is_empty());
    }
}
