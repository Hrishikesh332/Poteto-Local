//! The terminal while the assistant runs: one place that prints lines, and a
//! live status line ("⠹ Thinking… 3s  ·  type stop or press Ctrl+C") that
//! animates while a request is in progress, so it's clear when to wait.
//!
//! The status line sits just above the input line. Every other line goes
//! through [`line`], which prints it above the status line, so the two never
//! overwrite each other. When stdout is not a terminal (piped, logged), the
//! status line is printed once as plain text and never redrawn.

use std::io::{IsTerminal, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// How often the status line is redrawn.
pub const TICK: Duration = Duration::from_millis(120);

struct Status {
    words: &'static str,
    since: Instant,
    frame: usize,
}

struct Term {
    tty: bool,
    status: Option<Status>,
    /// The status line is on screen (one line above the cursor).
    drawn: bool,
}

fn term() -> &'static Mutex<Term> {
    static T: OnceLock<Mutex<Term>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(Term { tty: std::io::stdout().is_terminal(), status: None, drawn: false }))
}

/// Words for a busy agent state, or `None` when the state means "not busy".
pub fn busy_words(state: &str) -> Option<&'static str> {
    match state {
        "thinking" => Some("Thinking…"),
        "working" => Some("Working…"),
        "speaking" => Some("Speaking…"),
        "confirm" => Some("Waiting for your OK…"),
        _ => None,
    }
}

fn status_text(s: &Status) -> String {
    let secs = s.since.elapsed().as_secs_f64();
    let hint = if s.words.starts_with("Waiting") { "press Enter or type yes / no" } else { "type stop or press Ctrl+C to cancel" };
    format!("  {} {} {:.0}s  ·  {hint}", FRAMES[s.frame % FRAMES.len()], s.words, secs.floor())
}

impl Term {
    /// Replace the status line in place (it is one line above the cursor).
    /// Save/restore keeps the cursor, and anything typed, where it was.
    fn overwrite_status(&self, out: &mut impl Write, text: &str) {
        let _ = write!(out, "\x1b7\x1b[1A\r\x1b[2K{text}\x1b8");
    }

    fn draw(&mut self, out: &mut impl Write) {
        let Some(s) = &self.status else { return };
        let text = status_text(s);
        if !self.tty {
            if !self.drawn {
                let _ = writeln!(out, "{text}");
                self.drawn = true;
            }
            return;
        }
        if self.drawn {
            self.overwrite_status(out, &text);
        } else {
            let _ = writeln!(out, "{text}");
            self.drawn = true;
        }
    }
}

/// Print one line, above the status line if one is showing.
pub fn line(text: &str) {
    let mut t = term().lock().unwrap();
    let mut out = std::io::stdout().lock();
    if t.tty && t.drawn {
        // Step onto the status line, write the text there, then draw the
        // status line again below it.
        let _ = write!(out, "\x1b[1A\r\x1b[2K{text}\n");
        t.drawn = false;
        t.draw(&mut out);
    } else {
        let _ = writeln!(out, "{text}");
    }
    let _ = out.flush();
}

/// The agent's state changed. Busy states start (or relabel) the status
/// line; anything else ends it with how long it took.
pub fn state(state: &str, stopped: bool) {
    let mut t = term().lock().unwrap();
    let mut out = std::io::stdout().lock();
    // Speaking inside a request keeps the status line going; speaking on
    // its own ("Handsfree is ready.") doesn't start one.
    if state == "speaking" && t.status.is_none() {
        return;
    }
    match busy_words(state) {
        Some(words) => match &mut t.status {
            Some(s) => {
                s.words = words;
                t.draw(&mut out);
            }
            None => {
                t.status = Some(Status { words, since: Instant::now(), frame: 0 });
                t.draw(&mut out);
            }
        },
        None => {
            if let Some(s) = t.status.take() {
                let secs = s.since.elapsed().as_secs_f64();
                let done = if stopped { format!("  ■ Stopped after {secs:.1}s") } else { format!("  ✓ Done in {secs:.1}s") };
                if t.tty && t.drawn {
                    t.overwrite_status(&mut out, &done);
                } else {
                    let _ = writeln!(out, "{done}");
                }
                t.drawn = false;
            }
        }
    }
    let _ = out.flush();
}

/// Advance the spinner one frame (call every [`TICK`]).
pub fn tick() {
    let mut t = term().lock().unwrap();
    if !t.tty {
        return;
    }
    if let Some(s) = &mut t.status {
        s.frame += 1;
    } else {
        return;
    }
    let mut out = std::io::stdout().lock();
    t.draw(&mut out);
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_states_have_words_and_idle_does_not() {
        for s in ["thinking", "working", "speaking", "confirm"] {
            assert!(busy_words(s).is_some(), "{s}");
        }
        for s in ["idle", "listening", "", "off"] {
            assert!(busy_words(s).is_none(), "{s}");
        }
    }

    #[test]
    fn status_text_names_the_way_to_stop() {
        let s = Status { words: "Thinking…", since: Instant::now(), frame: 3 };
        let t = status_text(&s);
        assert!(t.contains("Thinking… 0s") && t.contains("stop") && t.contains("Ctrl+C"), "{t}");
        let c = Status { words: "Waiting for your OK…", since: Instant::now(), frame: 0 };
        assert!(status_text(&c).contains("Enter"));
    }
}
