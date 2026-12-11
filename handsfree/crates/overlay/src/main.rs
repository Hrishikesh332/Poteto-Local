//! `handsfree-overlay`: the assistant's only on-screen presence.
//!
//! * a soft glow around the screen edges showing what the assistant is doing
//!   (see-through, always on top, ignores the mouse), on whenever it runs;
//! * a glowing pointer with a halo in the same colours, drawn on the glow.
//!   On macOS it replaces the system arrow while it is on (`--system-cursor`
//!   keeps the arrow too, `--no-cursor` turns the glowing pointer off);
//! * the toolkit: one small floating button that opens a compact menu;
//! * a display window that opens only when there is something to show
//!   (a diagram, an explanation) and the settings sheet, on request.
//!
//! Built on tao + wry, so it looks and works the same on Windows (WebView2)
//! and macOS (WKWebView). The agent starts it and writes commands on stdin:
//!   state listening|thinking|working|speaking|confirm|idle
//!   toolkit <url>          show the floating toolkit
//!   open <kind> <url>      open or focus a window (kind: display | settings | babycam)
//!   quit
//! It exits when stdin closes, so it never outlives the agent.

use std::collections::HashMap;
use std::io::BufRead;

use tao::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use std::time::{Duration, Instant};

use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy, EventLoopWindowTarget};
use tao::window::{Window, WindowBuilder};
use wry::{WebView, WebViewBuilder};

const GLOW: &str = include_str!("glow.html");

enum Cmd {
    State(String),
    /// `style <speed> <intensity> <motion 0|1> <cursor 0|1>`: glow look.
    Style(String),
    Toolkit(String),
    Open { kind: String, url: String },
    Ipc { kind: String, msg: String },
    /// `probe <js>`: evaluate in the toolkit and print the result (debug only).
    Probe(String),
    Quit,
}

struct Pane {
    window: Window,
    view: WebView,
}

/// A glow window and the monitor it covers.
struct Glow {
    pane: Pane,
    origin: PhysicalPosition<i32>,
    size: PhysicalSize<u32>,
    scale: f64,
}

/// Hiding the system arrow, so the glowing pointer is the only one. macOS
/// only lets the frontmost app hide it, unless the connection is marked to set
/// the cursor in the background. The arrow comes back when this process exits,
/// even if it crashes.
#[cfg(target_os = "macos")]
mod system_pointer {
    use std::ffi::{c_char, c_void};

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGMainDisplayID() -> u32;
        fn CGDisplayHideCursor(display: u32) -> i32;
        fn CGDisplayShowCursor(display: u32) -> i32;
        fn _CGSDefaultConnection() -> i32;
        fn CGSSetConnectionProperty(cid: i32, target: i32, key: *const c_void, value: *const c_void) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: *const c_void;
        fn CFStringCreateWithCString(alloc: *const c_void, s: *const c_char, encoding: u32) -> *const c_void;
        fn CFRelease(p: *const c_void);
    }

    static mut HIDDEN: bool = false;

    /// Hide or show the system arrow. Returns whether it is now hidden.
    pub fn set_hidden(hide: bool) -> bool {
        // SAFETY: called only from the event-loop (main) thread.
        unsafe {
            if hide == HIDDEN {
                return HIDDEN;
            }
            if hide {
                let cid = _CGSDefaultConnection();
                let key = CFStringCreateWithCString(std::ptr::null(), c"SetsCursorInBackground".as_ptr(), 0x0800_0100);
                if !key.is_null() {
                    CGSSetConnectionProperty(cid, cid, key, kCFBooleanTrue);
                    CFRelease(key);
                }
                HIDDEN = CGDisplayHideCursor(CGMainDisplayID()) == 0;
            } else {
                CGDisplayShowCursor(CGMainDisplayID());
                HIDDEN = false;
            }
            HIDDEN
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod system_pointer {
    /// Other systems keep their arrow; the glowing pointer draws around it.
    pub fn set_hidden(_hide: bool) -> bool {
        false
    }
}

/// Whether a `setStyle` argument string turns the glowing pointer on.
fn style_cursor(a: &str) -> bool {
    !a.ends_with(",false")
}

/// How often the cursor halo follows the pointer.
const CURSOR_TICK: Duration = Duration::from_millis(16);

fn parse(line: &str) -> Option<Cmd> {
    let mut it = line.trim().splitn(3, ' ');
    match (it.next()?, it.next(), it.next()) {
        ("state", Some(s), _) => Some(Cmd::State(s.to_string())),
        ("style", Some(a), b) => Some(Cmd::Style(format!("{a} {}", b.unwrap_or("")))),
        ("toolkit", Some(u), _) => Some(Cmd::Toolkit(u.to_string())),
        ("open", Some(k), Some(u)) => Some(Cmd::Open { kind: k.to_string(), url: u.to_string() }),
        ("quit", _, _) => Some(Cmd::Quit),
        ("probe", Some(a), b) => Some(Cmd::Probe(format!("{a} {}", b.unwrap_or("")))),
        _ => None,
    }
}

/// The glow look from a `style` command's arguments, as the glow page's
/// `setStyle` arguments: `speed,intensity,motion,cursor`. Only numbers get
/// through, clamped to sane ranges.
fn style_args(args: &str) -> Option<String> {
    let v: Vec<f32> = args.split(|c: char| c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()).map(str::parse).collect::<Result<_, _>>().ok()?;
    let [speed, intensity, motion, cursor] = v.as_slice() else { return None };
    Some(format!("{:.2},{:.2},{},{}", speed.clamp(0.25, 4.0), intensity.clamp(0.1, 1.0), *motion != 0.0, *cursor != 0.0))
}

/// Only pages served by the agent on this machine may be shown.
fn local(url: &str) -> bool {
    url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:")
}

fn webview(window: &Window, url: Option<&str>, html: Option<&str>, transparent: bool, ipc: Option<(EventLoopProxy<Cmd>, String)>) -> wry::Result<WebView> {
    // macOS: the first click on the (inactive) toolkit acts at once instead
    // of only focusing the window.
    // Autoplay: the baby cam's live video starts on its own (muted, inline).
    let mut b = WebViewBuilder::new().with_transparent(transparent).with_accept_first_mouse(true).with_autoplay(true);
    if let Some(u) = url {
        b = b.with_url(u);
    }
    if let Some(h) = html {
        b = b.with_html(h);
    }
    if let Some((proxy, kind)) = ipc {
        b = b.with_ipc_handler(move |req: wry::http::Request<String>| {
            let _ = proxy.send_event(Cmd::Ipc { kind: kind.clone(), msg: req.body().clone() });
        });
    }
    b.build(window)
}

/// Resize keeping the bottom-right corner where it is, so the toolkit grows
/// up and to the left from its button, then keep it on screen.
fn resize_anchored(w: &Window, lw: f64, lh: f64) {
    let sf = w.scale_factor();
    let pos = w.outer_position().unwrap_or(PhysicalPosition::new(0, 0));
    let size = w.outer_size();
    let right = pos.x as f64 + size.width as f64;
    let bottom = pos.y as f64 + size.height as f64;
    let (nw, nh) = ((lw.clamp(40.0, 600.0) * sf).round(), (lh.clamp(40.0, 800.0) * sf).round());
    w.set_inner_size(PhysicalSize::new(nw as u32, nh as u32));
    let p = on_screen(w, PhysicalPosition::new((right - nw) as i32, (bottom - nh) as i32), (nw as i32, nh as i32));
    w.set_outer_position(p);
}

/// The nearest position at which a window of `size` fits on its monitor.
fn on_screen(w: &Window, p: PhysicalPosition<i32>, size: (i32, i32)) -> PhysicalPosition<i32> {
    // A window dragged fully off screen is on no monitor: bring it back to the main one.
    let Some(m) = w.current_monitor().or_else(|| w.primary_monitor()) else { return p };
    let (mp, ms) = (m.position(), m.size());
    let x = p.x.min(mp.x + ms.width as i32 - size.0).max(mp.x);
    let y = p.y.min(mp.y + ms.height as i32 - size.1).max(mp.y);
    PhysicalPosition::new(x, y)
}

fn glow_windows(target: &EventLoopWindowTarget<Cmd>, style: Option<&str>) -> Vec<Glow> {
    // The page applies its starting look from `data-style` once it loads.
    let html = match style {
        Some(a) => GLOW.replacen("<html>", &format!("<html data-style=\"{a}\">"), 1),
        None => GLOW.to_string(),
    };
    let mut out = Vec::new();
    for m in target.available_monitors() {
        #[allow(unused_mut)]
        let mut b = WindowBuilder::new()
            .with_title("handsfree glow")
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top(true)
            .with_resizable(false)
            .with_focused(false)
            .with_visible_on_all_workspaces(true)
            .with_position(m.position())
            .with_inner_size(m.size());
        #[cfg(target_os = "windows")]
        {
            use tao::platform::windows::WindowBuilderExtWindows;
            b = b.with_skip_taskbar(true).with_undecorated_shadow(false);
        }
        #[cfg(target_os = "macos")]
        {
            use tao::platform::macos::WindowBuilderExtMacOS;
            b = b.with_has_shadow(false);
        }
        let Ok(window) = b.build(target) else { continue };
        // Clicks and scrolls go straight through to the apps underneath.
        let _ = window.set_ignore_cursor_events(true);
        if let Ok(view) = webview(&window, None, Some(&html), true, None) {
            out.push(Glow { pane: Pane { window, view }, origin: m.position(), size: m.size(), scale: m.scale_factor() });
        }
    }
    out
}

fn toolkit_window(target: &EventLoopWindowTarget<Cmd>, url: &str, proxy: EventLoopProxy<Cmd>) -> Option<Pane> {
    let monitor = target.primary_monitor().or_else(|| target.available_monitors().next())?;
    let sf = monitor.scale_factor();
    // The orb (52) plus room for its shadow; the page resizes it to fit.
    let (w, h) = (84.0, 84.0);
    // Bottom-right, clear of the Dock / taskbar.
    let x = monitor.position().x as f64 + monitor.size().width as f64 - (w + 12.0) * sf;
    let y = monitor.position().y as f64 + monitor.size().height as f64 - (h + 84.0) * sf;
    #[allow(unused_mut)]
    let mut b = WindowBuilder::new()
        .with_title("Handsfree")
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top(true)
        .with_resizable(false)
        .with_focused(false)
        .with_visible_on_all_workspaces(true)
        .with_inner_size(LogicalSize::new(w, h))
        .with_position(PhysicalPosition::new(x as i32, y as i32));
    #[cfg(target_os = "windows")]
    {
        use tao::platform::windows::WindowBuilderExtWindows;
        b = b.with_skip_taskbar(true).with_undecorated_shadow(false);
    }
    #[cfg(target_os = "macos")]
    {
        use tao::platform::macos::WindowBuilderExtMacOS;
        b = b.with_has_shadow(false);
    }
    let window = b.build(target).ok()?;
    let view = webview(&window, Some(url), None, true, Some((proxy, "toolkit".into()))).ok()?;
    Some(Pane { window, view })
}

fn content_window(target: &EventLoopWindowTarget<Cmd>, kind: &str, url: &str, proxy: EventLoopProxy<Cmd>) -> Option<Pane> {
    let (title, w, h) = match kind {
        "settings" => ("Handsfree settings", 760.0, 820.0),
        "babycam" => ("Handsfree baby cam", 1280.0, 800.0),
        _ => ("Handsfree", 1100.0, 760.0),
    };
    let window = WindowBuilder::new()
        .with_title(title)
        .with_inner_size(LogicalSize::new(w, h))
        .with_min_inner_size(LogicalSize::new(420.0, 360.0))
        .build(target)
        .ok()?;
    if let Some(m) = window.current_monitor() {
        let size = window.outer_size();
        let x = m.position().x + (m.size().width as i32 - size.width as i32) / 2;
        let y = m.position().y + (m.size().height as i32 - size.height as i32) / 2;
        window.set_outer_position(PhysicalPosition::new(x, y.max(m.position().y)));
    }
    let view = webview(&window, Some(url), None, false, Some((proxy, kind.to_string()))).ok()?;
    Some(Pane { window, view })
}

fn main() {
    let glow_on = !std::env::args().any(|a| a == "--no-glow");
    let cursor_on = glow_on && !std::env::args().any(|a| a == "--no-cursor");
    let keep_arrow = std::env::args().any(|a| a == "--system-cursor");
    let debug = std::env::var_os("HANDSFREE_OVERLAY_DEBUG").is_some();
    let mut event_loop = EventLoopBuilder::<Cmd>::with_user_event().build();
    #[cfg(target_os = "macos")]
    {
        use tao::platform::macos::{ActivationPolicy, EventLoopExtMacOS};
        // No Dock icon; it is part of the assistant, not an app of its own.
        event_loop.set_activation_policy(ActivationPolicy::Accessory);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = &mut event_loop;

    let proxy = event_loop.create_proxy();
    let stdin_proxy = proxy.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if let Some(cmd) = parse(&line) {
                if stdin_proxy.send_event(cmd).is_err() {
                    return;
                }
            }
        }
        let _ = stdin_proxy.send_event(Cmd::Quit);
    });

    let style = std::env::args().find_map(|a| a.strip_prefix("--style=").and_then(style_args));
    let glows = if glow_on { glow_windows(&event_loop, style.as_deref()) } else { Vec::new() };
    let mut panes: HashMap<String, Pane> = HashMap::new();
    // Where the toolkit was when a drag of the orb began.
    let mut drag_origin: Option<PhysicalPosition<i32>> = None;
    // The last pointer position sent to the glow, and which screen had it.
    let mut last_cursor: Option<(i32, i32)> = None;
    // Ticks since the pointer was last sent; it is re-sent now and then so a
    // page that loaded late still draws it while the mouse is still.
    let mut idle_ticks = 0u32;
    let mut cursor_screen: Option<usize> = None;
    // The glowing pointer is the main one: the system arrow is hidden and the
    // page draws a glowing arrow in its place. Sent with every move.
    let main_wanted = cursor_on && !keep_arrow && !glows.is_empty();
    let mut main_pointer = main_wanted && system_pointer::set_hidden(style.as_deref().map_or(true, style_cursor));

    event_loop.run(move |event, target, flow| {
        *flow = if cursor_on && !glows.is_empty() { ControlFlow::WaitUntil(Instant::now() + CURSOR_TICK) } else { ControlFlow::Wait };
        match event {
            Event::MainEventsCleared if cursor_on => {
                let Ok(p) = target.cursor_position() else { return };
                let (px, py) = (p.x.round() as i32, p.y.round() as i32);
                idle_ticks += 1;
                if last_cursor == Some((px, py)) && idle_ticks < 30 {
                    return;
                }
                idle_ticks = 0;
                last_cursor = Some((px, py));
                let inside = glows.iter().position(|g| {
                    px >= g.origin.x && py >= g.origin.y && px < g.origin.x + g.size.width as i32 && py < g.origin.y + g.size.height as i32
                });
                // Hide the halo on the screen the pointer just left.
                if let Some(prev) = cursor_screen.filter(|&i| Some(i) != inside) {
                    let _ = glows[prev].pane.view.evaluate_script("cursorAt()");
                }
                cursor_screen = inside;
                if let Some(g) = inside.map(|i| &glows[i]) {
                    let x = (px - g.origin.x) as f64 / g.scale;
                    let y = (py - g.origin.y) as f64 / g.scale;
                    let _ = g.pane.view.evaluate_script(&format!("cursorAt({x:.1},{y:.1},{main_pointer})"));
                }
            }
            Event::UserEvent(Cmd::State(s)) => {
                let s: String = s.chars().filter(|c| c.is_ascii_alphabetic()).collect();
                for g in &glows {
                    let _ = g.pane.view.evaluate_script(&format!("setState('{s}')"));
                }
            }
            Event::UserEvent(Cmd::Style(args)) => {
                if let Some(a) = style_args(&args) {
                    for g in &glows {
                        let _ = g.pane.view.evaluate_script(&format!("setStyle({a})"));
                    }
                    if main_wanted {
                        main_pointer = system_pointer::set_hidden(style_cursor(&a));
                        last_cursor = None;
                    }
                }
            }
            Event::UserEvent(Cmd::Toolkit(url)) => {
                if local(&url) && !panes.contains_key("toolkit") {
                    if let Some(p) = toolkit_window(target, &url, proxy.clone()) {
                        panes.insert("toolkit".into(), p);
                    }
                }
            }
            Event::UserEvent(Cmd::Open { kind, url }) => {
                if !local(&url) || !["display", "settings", "babycam"].contains(&kind.as_str()) {
                    return;
                }
                if let Some(p) = panes.get(&kind) {
                    p.window.set_visible(true);
                    p.window.set_minimized(false);
                    p.window.set_focus();
                } else if let Some(p) = content_window(target, &kind, &url, proxy.clone()) {
                    p.window.set_focus();
                    panes.insert(kind, p);
                }
            }
            Event::UserEvent(Cmd::Ipc { kind, msg }) => {
                if debug {
                    eprintln!("ipc {kind}: {msg}");
                }
                let Some(p) = panes.get(&kind) else { return };
                let parts: Vec<&str> = msg.split_whitespace().collect();
                match parts.as_slice() {
                    ["size", w, h] if kind == "toolkit" => {
                        if let (Ok(w), Ok(h)) = (w.parse::<f64>(), h.parse::<f64>()) {
                            resize_anchored(&p.window, w, h);
                        }
                    }
                    // Dragging the orb: the page sends the pointer's total
                    // movement in CSS pixels since the drag began.
                    ["dragstart"] if kind == "toolkit" => drag_origin = p.window.outer_position().ok(),
                    ["drag", dx, dy] if kind == "toolkit" => {
                        if let (Some(o), Ok(dx), Ok(dy)) = (drag_origin, dx.parse::<f64>(), dy.parse::<f64>()) {
                            let sf = p.window.scale_factor();
                            p.window.set_outer_position(PhysicalPosition::new(o.x + (dx * sf) as i32, o.y + (dy * sf) as i32));
                        }
                    }
                    ["dragend"] if kind == "toolkit" => {
                        drag_origin = None;
                        if let Ok(pos) = p.window.outer_position() {
                            let size = p.window.outer_size();
                            p.window.set_outer_position(on_screen(&p.window, pos, (size.width as i32, size.height as i32)));
                        }
                    }
                    ["focus"] => p.window.set_focus(),
                    ["close"] if kind != "toolkit" => {
                        panes.remove(&kind);
                    }
                    _ => {}
                }
            }
            Event::UserEvent(Cmd::Probe(js)) if debug => {
                if let Some(p) = panes.get("toolkit") {
                    let _ = p.view.evaluate_script_with_callback(&js, |r| eprintln!("probe: {r}"));
                }
                for g in &glows {
                    let _ = g.pane.view.evaluate_script_with_callback(&js, |r| eprintln!("glow probe: {r}"));
                }
            }
            Event::UserEvent(Cmd::Probe(_)) => {}
            Event::UserEvent(Cmd::Quit) => {
                system_pointer::set_hidden(false);
                *flow = ControlFlow::Exit;
            }
            Event::WindowEvent { window_id, event: WindowEvent::CloseRequested, .. } => {
                // Closing the display or settings drops it (and its live
                // connection, so the agent knows it is gone).
                if let Some(k) = panes.iter().find(|(k, p)| p.window.id() == window_id && k.as_str() != "toolkit").map(|(k, _)| k.clone()) {
                    panes.remove(&k);
                }
            }
            _ => {}
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_args_clamps_and_rejects_non_numbers() {
        assert_eq!(style_args("1.75 0.50 1 0").as_deref(), Some("1.75,0.50,true,false"));
        assert_eq!(style_args("9,0,0,1").as_deref(), Some("4.00,0.10,false,true"));
        assert_eq!(style_args("1 1 1"), None);
        assert_eq!(style_args("1 1 1 alert(1)"), None);
    }

    #[test]
    fn parses_commands() {
        assert!(matches!(parse("state thinking"), Some(Cmd::State(s)) if s == "thinking"));
        assert!(matches!(parse("toolkit http://127.0.0.1:5/toolkit?t=x"), Some(Cmd::Toolkit(u)) if u.ends_with("t=x")));
        assert!(matches!(parse("open display http://127.0.0.1:5/pad"), Some(Cmd::Open { kind, .. }) if kind == "display"));
        assert!(matches!(parse("quit"), Some(Cmd::Quit)));
        assert!(parse("open display").is_none());
        assert!(parse("bogus").is_none());
    }

    #[test]
    fn only_local_pages() {
        assert!(local("http://127.0.0.1:4000/pad"));
        assert!(local("http://localhost:4000/"));
        assert!(!local("https://example.com/"));
        assert!(!local("http://127.0.0.1.evil.com:80/"));
        assert!(!local("file:///etc/passwd"));
    }
}
