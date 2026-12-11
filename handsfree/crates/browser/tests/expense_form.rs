//! Real-browser integration tests. They need Edge/Chrome installed, so they
//! are `#[ignore]`d; run with:
//!
//!     cargo test -p browser --test expense_form -- --ignored --nocapture --test-threads=1

use std::path::PathBuf;
use std::time::{Duration, Instant};

use browser::{file_url, Browser, ClickMethod, LaunchOptions};

fn fixture_url() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/expense.html");
    file_url(&p)
}

/// Fresh throwaway profile dir; never the user's real browser profile.
fn temp_profile(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("hf-browser-{tag}-{}-{nanos}", std::process::id()))
}

fn opts(profile_dir: PathBuf, headless: bool) -> LaunchOptions {
    LaunchOptions {
        profile_dir,
        headless,
        // Keep the test from touching the macOS keychain / OS password store.
        extra_args: vec![
            "--use-mock-keychain".into(),
            "--password-store=basic".into(),
        ],
        ..Default::default()
    }
}

struct Stats(Vec<f64>);

impl Stats {
    fn summary(&self) -> String {
        let mut v = self.0.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| v[((v.len() as f64 - 1.0) * p).round() as usize];
        format!(
            "n={:>2} median={:>6.2} ms  p95={:>6.2} ms  min={:>6.2}  max={:>6.2}",
            v.len(),
            pct(0.5),
            pct(0.95),
            v[0],
            v[v.len() - 1]
        )
    }
}

#[tokio::test]
#[ignore = "needs Edge or Chrome installed"]
async fn expense_form_end_to_end() {
    let profile = temp_profile("e2e");
    let t0 = Instant::now();
    let b = Browser::launch_or_attach(opts(profile.clone(), true))
        .await
        .expect("launch");
    let launch_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!b.was_attached());

    // A second launch_or_attach on the same profile must attach, not relaunch.
    let t1 = Instant::now();
    let b2 = Browser::launch_or_attach(opts(profile.clone(), true))
        .await
        .expect("attach");
    let attach_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(b2.was_attached());
    b2.disconnect();

    let nav = b.open(&fixture_url()).await.expect("open");
    assert!(nav.loaded, "{nav:?}");
    assert_eq!(nav.title, "Expense report");

    let snap = b.snapshot().await.expect("snapshot");
    println!(
        "--- snapshot ({} ms) ---\n{}",
        snap.elapsed_ms,
        snap.to_prompt()
    );
    // Hidden input and display:none button are excluded; disabled one is flagged.
    assert!(snap
        .elements
        .iter()
        .all(|e| e.name != "Invisible button" && e.kind != "input:hidden"));
    let del = snap
        .find_element("delete draft")
        .expect("disabled button listed");
    assert!(del.disabled);

    let amount = snap.find("amount").expect("amount field");
    let desc = snap.find("description").expect("description field");
    let category = snap.find("category").expect("category select");
    let billable = snap.find("billable").expect("billable checkbox");
    let save = snap.find("save expense").expect("submit button");
    assert_eq!(snap.get(amount).unwrap().kind, "input:number");
    assert_eq!(snap.get(category).unwrap().role, "combobox");
    assert_eq!(snap.get(billable).unwrap().checked, Some(false));
    // The wrapping label's name must not include the control's own value.
    assert_eq!(snap.get(desc).unwrap().name, "Description");
    // Voice-style lookup on a fresh snapshot.
    assert_eq!(b.find("Save").await.unwrap(), Some(save));

    // 20 verified fills of the amount field.
    let mut fill_rt = Vec::new();
    let mut fill_inner = Vec::new();
    for i in 0..20 {
        let val = format!("{}.{:02}", 10 + i, i);
        let t = Instant::now();
        let v = b.fill(amount, &val).await.expect("fill");
        fill_rt.push(t.elapsed().as_secs_f64() * 1000.0);
        fill_inner.push(v.elapsed_ms);
        assert!(v.ok, "{v:?}");
        assert_eq!(v.actual, val);
    }

    // Hostile text goes through as data, not code.
    let hostile = "Team lunch \"); window.pwned = 1; (\" `${1}` </script> \u{2028} ünïcødé";
    let v = b.fill(desc, hostile).await.expect("fill desc");
    assert!(v.ok, "{v:?}");
    assert_eq!(v.actual, hostile, "read back verbatim, never evaluated");

    let mut fill_desc = Vec::new();
    for i in 0..20 {
        let v = b.fill(desc, &format!("Client dinner #{i}")).await.unwrap();
        assert!(v.ok);
        fill_desc.push(v.elapsed_ms);
    }
    let v = b.fill(desc, "Client dinner").await.unwrap();
    assert!(v.ok);

    let mut select_ms = Vec::new();
    for opt in ["meals", "Office", "travel"] {
        let v = b.select(category, opt).await.expect("select");
        assert!(v.ok, "{v:?}");
        select_ms.push(v.elapsed_ms);
    }
    let v = b.select(category, "Travel").await.unwrap();
    assert_eq!(v.actual, "Travel");
    let err = b.select(category, "Spaceships").await.unwrap_err();
    assert!(format!("{err:#}").contains("Office supplies"), "{err:#}");

    let mut check_ms = Vec::new();
    for want in [true, false, true] {
        let v = b.check(billable, want).await.expect("check");
        assert!(v.ok, "{v:?}");
        check_ms.push(v.elapsed_ms);
    }

    // Writes are visible to a fresh snapshot.
    let snap2 = b.snapshot().await.unwrap();
    assert_eq!(snap2.get(amount).unwrap().value.as_deref(), Some("29.19"));
    assert_eq!(
        snap2.get(desc).unwrap().value.as_deref(),
        Some("Client dinner")
    );
    assert_eq!(
        snap2.get(category).unwrap().value.as_deref(),
        Some("Travel")
    );
    assert_eq!(snap2.get(billable).unwrap().checked, Some(true));
    assert_eq!(
        snap2.get(save),
        snap.get(save),
        "refs are stable across snapshots"
    );

    // Clicking a disabled or missing element is reported, not performed.
    let c = b.click(del.r#ref).await.unwrap();
    assert!(c.found && !c.enabled && !c.clicked);
    let c = b.click(999_999).await.unwrap();
    assert!(!c.found && !c.clicked);

    let c = b.click(save).await.expect("click save");
    assert!(c.found && c.enabled && c.clicked, "{c:?}");
    assert_eq!(c.method, ClickMethod::Mouse);

    let text = b.read_text().await.expect("read_text");
    println!("--- page text ({} ms) ---\n{}", text.elapsed_ms, text.text);
    assert!(
        text.text
            .contains("Expense saved: 29.19 USD, Client dinner, Travel, billable=true"),
        "{}",
        text.text
    );
    // Framework listeners saw input/change for every write.
    assert!(!text.text.contains("events=0/"), "{}", text.text);
    assert!(b
        .wait_for_text("saved", Duration::from_secs(1))
        .await
        .unwrap());

    // Keyboard: focus description, select all, replace, Enter submits the form.
    b.fill(desc, "x").await.unwrap();
    let mut key_ms = Vec::new();
    for k in ["End", "Backspace"] {
        key_ms.push(b.press(k).await.unwrap().elapsed_ms);
    }
    let s = b.snapshot().await.unwrap();
    assert_eq!(
        s.get(desc).unwrap().value,
        None,
        "Backspace removed the char"
    );
    b.fill(desc, "Taxi").await.unwrap();
    key_ms.push(b.press("Enter").await.unwrap().elapsed_ms);
    assert!(b
        .wait_for_text("29.19 USD, Taxi", Duration::from_secs(2))
        .await
        .unwrap());

    let mut click_ms = Vec::new();
    let mut snap_ms = Vec::new();
    let mut read_ms = Vec::new();
    for _ in 0..20 {
        click_ms.push(b.click(save).await.unwrap().elapsed_ms);
        snap_ms.push(b.snapshot().await.unwrap().elapsed_ms);
        read_ms.push(b.read_text().await.unwrap().elapsed_ms);
    }

    println!(
        "--- latency (headless {}, {}) ---",
        std::env::consts::OS,
        nav.url
    );
    println!(
        "launch          {launch_ms:.0} ms   attach {attach_ms:.0} ms   open {:.1} ms",
        nav.elapsed_ms
    );
    println!("fill (rt)       {}", Stats(fill_rt).summary());
    println!("fill (inner)    {}", Stats(fill_inner).summary());
    println!("fill text       {}", Stats(fill_desc).summary());
    println!("select          {}", Stats(select_ms).summary());
    println!("check           {}", Stats(check_ms).summary());
    println!("click           {}", Stats(click_ms).summary());
    println!("snapshot        {}", Stats(snap_ms).summary());
    println!("read_text       {}", Stats(read_ms).summary());
    println!("press           {}", Stats(key_ms).summary());

    b.close().await.expect("close");
    // Profile is no longer in use; the port file is gone or stale.
    let _ = std::fs::remove_dir_all(&profile);
}

#[tokio::test]
#[ignore = "needs Edge or Chrome installed; opens a visible window"]
async fn headful_smoke() {
    let profile = temp_profile("headful");
    let b = Browser::launch_or_attach(opts(profile.clone(), false))
        .await
        .expect("launch");
    let nav = b.open(&fixture_url()).await.expect("open");
    assert!(nav.loaded);
    let amount = b.find("amount").await.unwrap().expect("amount");
    let v = b.fill(amount, "42.00").await.unwrap();
    assert!(v.ok, "{v:?}");
    let save = b.find("save expense").await.unwrap().expect("save");
    let c = b.click(save).await.unwrap();
    assert!(c.clicked, "{c:?}");
    assert!(b
        .wait_for_text("Expense saved: 42.00", Duration::from_secs(2))
        .await
        .unwrap());
    println!(
        "headful: open {:.1} ms, fill {:.2} ms, click {:.2} ms ({:?})",
        nav.elapsed_ms, v.elapsed_ms, c.elapsed_ms, c.method
    );
    b.close().await.expect("close");
    let _ = std::fs::remove_dir_all(&profile);
}
