//! Starts and drives `handsfree-overlay`: the screen-edge glow, the floating
//! toolkit button and the display window (Windows and macOS alike).
//!
//! Glow modes: `off`, or anything else (`auto`, `builtin`) for the
//! overlay's built-in glow.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;

use tokio::io::AsyncWriteExt;

use crate::agent::Agent;
use crate::bus::Event;
use crate::config::UiCfg;

/// The `style` line for the glow: speed factor, intensity, motion, cursor halo.
pub fn style_line(ui: &UiCfg) -> String {
    format!("style {:.2} {:.2} {} {}", ui.speed_factor(), ui.intensity(), u8::from(ui.animations), u8::from(ui.cursor_halo))
}

pub fn binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let name = if cfg!(windows) { "handsfree-overlay.exe" } else { "handsfree-overlay" };
    let p = exe.parent()?.join(name);
    p.exists().then_some(p)
}

pub struct Started {
    pub toolkit: bool,
    pub glow: &'static str,
}

/// Start the overlay. `toolkit`: show the floating button; `glow`: glow mode.
pub fn start(agent: &Arc<Agent>, toolkit: bool, glow: &str) -> Option<Started> {
    let builtin_glow = glow.trim().to_lowercase() != "off";
    let glow_name = if builtin_glow { "built-in" } else { "off" };
    let bin = binary()?;
    let mut cmd = tokio::process::Command::new(&bin);
    if builtin_glow {
        // The starting look; later changes arrive as `style` lines.
        let ui = agent.config().ui;
        cmd.arg(format!("--style={}", style_line(&ui).trim_start_matches("style ").replace(' ', ",")));
    } else {
        cmd.arg("--no-glow");
    }
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true).spawn().ok()?;
    let mut stdin = child.stdin.take()?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    if toolkit {
        if let Some(url) = agent.web_url("/toolkit") {
            let _ = tx.send(format!("toolkit {url}"));
        }
    }
    *agent.overlay.write().unwrap() = Some(tx.clone());
    let mut events = agent.bus.subscribe();
    let a = agent.clone();
    tokio::spawn(async move {
        let _child = child;
        loop {
            let line = tokio::select! {
                Some(l) = rx.recv() => l,
                e = events.recv() => match e {
                    Ok(Event::State { state }) if builtin_glow => format!("state {state}"),
                    // Settings saved: apply the animation options at once.
                    Ok(Event::Config) if builtin_glow => style_line(&a.config().ui),
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                },
                else => break,
            };
            if stdin.write_all(format!("{line}\n").as_bytes()).await.is_err() {
                break;
            }
        }
        *a.overlay.write().unwrap() = None;
    });
    Some(Started { toolkit, glow: glow_name })
}
