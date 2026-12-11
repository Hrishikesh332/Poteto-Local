//! Events the agent publishes. The toolkit, display, settings and glow
//! overlay all follow the same stream, so every spoken word also appears as
//! a caption and every action is visible on screen.

use hands::Tier;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::broadcast;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    /// idle | listening | thinking | working | confirm | speaking
    State { state: String },
    Heard { text: String },
    Say { text: String },
    Action { tool: String, args: Value, tier: Tier, ok: bool, result: String },
    Confirm { id: u64, prompt: String, tier: Tier, needs_key: bool },
    ConfirmDone { id: u64, approved: bool },
    PadDiagram { diagram: Value },
    PadStep { index: usize, text: String },
    PadCaption { text: String },
    PadClear,
    PadSnapshot { id: u64 },
    Error { text: String },
    /// "stop" (typed, spoken, Ctrl+C or the Stop button) cancelled the work.
    Stopped,
    Log { text: String },
    Config,
    /// The baby cam's vision model looked at a frame.
    Babycam { analysis: crate::babycam::Analysis },
    /// A new baby cam risk (medium or high).
    BabycamAlert { alert: crate::babycam::Alert },
    /// Watching started or stopped.
    BabycamWatch { on: bool, model: String },
    /// A look failed (the watcher retries).
    BabycamError { text: String },
}

#[derive(Clone)]
pub struct Bus {
    tx: broadcast::Sender<Event>,
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(512);
        Self { tx }
    }
    pub fn send(&self, e: Event) {
        let _ = self.tx.send(e);
    }
    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.tx.subscribe()
    }
    pub fn state(&self, s: &str) {
        self.send(Event::State { state: s.into() });
    }
}
