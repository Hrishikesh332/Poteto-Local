//! Warm script hosts: one long-lived `osascript` (macOS) or `powershell.exe`
//! (Windows) that runs many scripts, instead of one new process per action.
//!
//! Starting `osascript` costs ~130 ms and `powershell.exe` with the UI
//! Automation assemblies 0.5–1 s, on every action. A host pays that once.
//!
//! ## Protocol (one line each way, ASCII only)
//!
//! - host -> us, once: `HF-READY`
//! - us -> host: `<id> <payload>` where `<id>` is a fresh random 128-bit hex
//!   nonce and `<payload>` is base64 (so it holds no spaces or newlines).
//!   - PowerShell: base64 of the UTF-16LE source, as for `-EncodedCommand`.
//!   - AppleScript: base64 of UTF-8 JSON `{"s": source, "a": [args]}`.
//! - host -> us: `HF-RESP <id> <ok|err> <base64 of UTF-8 body>`
//!
//! The body is base64 and the id is a nonce the script never sees, so nothing
//! a script prints can end a reply early or forge one; any other line on
//! stdout is ignored.
//!
//! One request at a time per host. If a request times out the host is killed
//! (a hung script can't wedge later actions); if the host dies it is restarted
//! in the background on the next call. Whenever the host can't take a request
//! (not started yet, starting, busy with another script, failed recently) the
//! caller falls back to the old one-process-per-script path, so the host is
//! never slower than before. Set `HANDSFREE_SCRIPT_HOST=0` to always use the
//! old path.
//!
//! User text still never enters script source: the host runs exactly the
//! source it was given, and AppleScript args arrive through `on run argv`.

use std::collections::hash_map::RandomState;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use tokio::sync::mpsc;

use crate::script::{encode_powershell, friendly_error};

/// Environment variable: `0`, `off`, `false`, `no` or `spawn` turns the hosts off.
pub const ENV_SWITCH: &str = "HANDSFREE_SCRIPT_HOST";

/// After a host fails to start, don't try again for this long.
const RETRY_AFTER_FAILURE: Duration = Duration::from_secs(30);
/// Longest reply line accepted from a host.
const MAX_LINE: u64 = 64 * 1024 * 1024;
/// How long a request may take to be written to the host's stdin.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

/// Whether scripts go through the warm hosts (default) or one process each.
pub fn enabled() -> bool {
    switch_on(std::env::var(ENV_SWITCH).ok().as_deref())
}

fn switch_on(v: Option<&str>) -> bool {
    v.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no" | "spawn"))
}

/// Start this OS's script host in the background so the first action is
/// already warm. Call once at app start, inside a tokio runtime; it returns
/// at once and does nothing elsewhere or when the hosts are turned off.
pub fn prewarm() {
    if !enabled() {
        return;
    }
    if let Ok(rt) = tokio::runtime::Handle::try_current() {
        rt.spawn(prewarm_now());
    }
}

/// [`prewarm`], awaited: start the host and run one warm-up script on it.
pub(crate) async fn prewarm_now() {
    let (host, payload) = if cfg!(target_os = "macos") {
        // The first script run in a fresh AppleScript component is slow (~100+ ms).
        (apple(), apple_payload("on run argv\nreturn \"OK\"\nend run", &[]))
    } else if cfg!(target_os = "windows") {
        // Compile the shared C# helper and load UI Automation once.
        (powershell(), encode_powershell(&crate::windows::warmup()))
    } else {
        return;
    };
    match host.start().await {
        Ok(()) => {
            if let Err(HostError::Failed(e)) = host.request(&payload, Duration::from_secs(60)).await {
                tracing::warn!("{} host warm-up failed: {e:#}", host.inner.name);
            }
        }
        Err(e) => tracing::warn!("{} host did not start; using one process per action: {e:#}", host.inner.name),
    }
}

/// Run an AppleScript on the warm host. `None`: the host couldn't take it and
/// nothing ran, so the caller should use the one-process path.
pub(crate) async fn run_apple(source: &str, args: &[String], timeout: Duration) -> Option<Result<String>> {
    if !cfg!(target_os = "macos") || !enabled() {
        return None;
    }
    run_on(apple(), &apple_payload(source, args), timeout).await
}

/// Run a PowerShell script on the warm host; `None` as for [`run_apple`].
pub(crate) async fn run_powershell(source: &str, timeout: Duration) -> Option<Result<String>> {
    if !cfg!(target_os = "windows") || !enabled() {
        return None;
    }
    run_on(powershell(), &encode_powershell(source), timeout).await
}

/// Send one request and turn the reply into what `Script::run` returns.
async fn run_on(host: &Host, payload: &str, timeout: Duration) -> Option<Result<String>> {
    match host.request(payload, timeout).await {
        Ok(Reply { ok: true, body }) => Some(Ok(body.trim().to_string())),
        Ok(Reply { ok: false, body }) => Some(Err(anyhow!("{}", friendly_error(body.trim(), "")))),
        Err(HostError::Failed(e)) => Some(Err(e)),
        Err(HostError::Unavailable(why)) => {
            tracing::debug!("{} host unavailable ({why}); spawning a process instead", host.inner.name);
            None
        }
    }
}

/// The process-wide AppleScript host (started lazily).
pub(crate) fn apple() -> &'static Host {
    static H: OnceLock<Host> = OnceLock::new();
    H.get_or_init(|| Host::new("AppleScript", Duration::from_secs(15), apple_command))
}

/// The process-wide PowerShell host (started lazily).
pub(crate) fn powershell() -> &'static Host {
    static H: OnceLock<Host> = OnceLock::new();
    // Cold powershell.exe plus the UI Automation and Forms assemblies can be slow.
    H.get_or_init(|| Host::new("PowerShell", Duration::from_secs(45), powershell_command))
}

// ---------------------------------------------------------------------------
// The generic line-protocol worker
// ---------------------------------------------------------------------------

/// A reply from a host.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reply {
    pub ok: bool,
    pub body: String,
}

#[derive(Debug)]
pub(crate) enum HostError {
    /// The request was not delivered, so nothing ran: safe to run it another way.
    Unavailable(String),
    /// The request was delivered and then failed (timeout, host died): it may
    /// have run in part, so it must not be retried.
    Failed(anyhow::Error),
}

type CommandFn = dyn Fn() -> Command + Send + Sync;

#[derive(Clone)]
pub(crate) struct Host {
    inner: Arc<Inner>,
}

struct Inner {
    name: &'static str,
    command: Box<CommandFn>,
    ready_timeout: Duration,
    worker: tokio::sync::Mutex<Option<Worker>>,
    starting: AtomicBool,
    retry_after: StdMutex<Option<Instant>>,
}

/// Resets `starting` however `start` ends, even if its task is dropped.
struct StartingGuard<'a>(&'a AtomicBool);
impl Drop for StartingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Host {
    pub(crate) fn new(name: &'static str, ready_timeout: Duration, command: impl Fn() -> Command + Send + Sync + 'static) -> Self {
        Host {
            inner: Arc::new(Inner {
                name,
                command: Box::new(command),
                ready_timeout,
                worker: tokio::sync::Mutex::new(None),
                starting: AtomicBool::new(false),
                retry_after: StdMutex::new(None),
            }),
        }
    }

    /// Start the host process and wait until it says it is ready. Does
    /// nothing if it is already running; fails if another start is under way.
    pub(crate) async fn start(&self) -> Result<()> {
        let inner = &self.inner;
        if inner.starting.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            bail!("{} host is already starting", inner.name);
        }
        let _guard = StartingGuard(&inner.starting);
        {
            let mut slot = inner.worker.lock().await;
            if slot.as_mut().is_some_and(Worker::alive) {
                return Ok(());
            }
            *slot = None;
        }
        let result = self.spawn_ready().await;
        match result {
            Ok(w) => {
                *inner.retry_after.lock().unwrap() = None;
                *inner.worker.lock().await = Some(w);
                tracing::debug!("{} host ready", inner.name);
                Ok(())
            }
            Err(e) => {
                *inner.retry_after.lock().unwrap() = Some(Instant::now() + RETRY_AFTER_FAILURE);
                Err(e)
            }
        }
    }

    async fn spawn_ready(&self) -> Result<Worker> {
        let inner = &self.inner;
        let started = Instant::now();
        let mut w = Worker::spawn(inner.name, (inner.command)()).with_context(|| format!("start the {} host", inner.name))?;
        let deadline = tokio::time::Instant::now() + inner.ready_timeout;
        loop {
            match tokio::time::timeout_at(deadline, w.lines.recv()).await {
                Ok(Some(line)) if line.trim() == "HF-READY" => {
                    tracing::debug!("{} host started in {:?}", inner.name, started.elapsed());
                    return Ok(w);
                }
                Ok(Some(line)) => tracing::debug!("{} host: {}", inner.name, line.trim_end()),
                Ok(None) => bail!("the {} host exited while starting: {}", inner.name, w.stderr_tail()),
                Err(_) => bail!("the {} host did not start within {:?}: {}", inner.name, inner.ready_timeout, w.stderr_tail()),
            }
        }
    }

    /// Start in the background unless already starting or failed recently.
    fn start_in_background(&self) {
        if self.inner.starting.load(Ordering::Acquire) || self.in_backoff() {
            return;
        }
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        let h = self.clone();
        rt.spawn(async move {
            if let Err(e) = h.start().await {
                tracing::debug!("{e:#}");
            }
        });
    }

    fn in_backoff(&self) -> bool {
        self.inner.retry_after.lock().unwrap().is_some_and(|t| Instant::now() < t)
    }

    /// Run one request. Never waits for the host to start or for another
    /// request to finish: in those cases it returns `Unavailable` at once.
    pub(crate) async fn request(&self, payload: &str, timeout: Duration) -> Result<Reply, HostError> {
        debug_assert!(!payload.contains(['\n', '\r', ' ']), "payload must be one token");
        let inner = &self.inner;
        if inner.starting.load(Ordering::Acquire) {
            return Err(HostError::Unavailable("starting".into()));
        }
        let Ok(mut slot) = inner.worker.try_lock() else {
            return Err(HostError::Unavailable("busy with another script".into()));
        };
        if slot.as_mut().is_some_and(|w| !w.alive()) {
            tracing::debug!("{} host had exited; restarting", inner.name);
            *slot = None;
        }
        let Some(w) = slot.as_mut() else {
            drop(slot);
            self.start_in_background();
            return Err(HostError::Unavailable("not running".into()));
        };

        let deadline = tokio::time::Instant::now() + timeout;
        let id = new_request_id();
        let line = format!("{id} {payload}\n");
        let stdin = w.stdin.clone();
        let write = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
            let mut s = stdin.lock().unwrap_or_else(|e| e.into_inner());
            s.write_all(line.as_bytes())?;
            s.flush()
        });
        let written = match tokio::time::timeout(WRITE_TIMEOUT.min(timeout), write).await {
            Ok(Ok(Ok(()))) => Ok(()),
            Ok(Ok(Err(e))) => Err(format!("write failed: {e}")),
            Ok(Err(e)) => Err(format!("write task failed: {e}")),
            Err(_) => Err("host is not reading".into()),
        };
        if let Err(why) = written {
            // Not (fully) delivered, so it did not run.
            *slot = None;
            self.start_in_background();
            return Err(HostError::Unavailable(why));
        }

        loop {
            match tokio::time::timeout_at(deadline, w.lines.recv()).await {
                Ok(Some(line)) => match parse_reply(&line, &id) {
                    Some(r) => return r.map_err(HostError::Failed),
                    None => tracing::trace!("{} host: {}", inner.name, line.trim_end()),
                },
                Ok(None) => {
                    let tail = w.stderr_tail();
                    *slot = None;
                    return Err(HostError::Failed(anyhow!("the {} script host exited during the script: {tail}", inner.name)));
                }
                Err(_) => {
                    // Kill it: whatever it's stuck on must not block the next action.
                    *slot = None;
                    return Err(HostError::Failed(anyhow!("timed out after {timeout:?}")));
                }
            }
        }
    }

    #[cfg(test)]
    async fn pid(&self) -> Option<u32> {
        self.inner.worker.lock().await.as_ref().and_then(|w| w.child.as_ref().map(Child::id))
    }
}

/// `HF-RESP <id> <ok|err> <base64>` for our id -> the reply; any other line -> `None`.
pub(crate) fn parse_reply(line: &str, id: &str) -> Option<Result<Reply>> {
    let mut parts = line.trim_end_matches(['\r', '\n']).splitn(4, ' ');
    if parts.next() != Some("HF-RESP") || parts.next() != Some(id) {
        return None;
    }
    let ok = match parts.next() {
        Some("ok") => true,
        Some("err") => false,
        other => return Some(Err(anyhow!("bad reply status {other:?} from the script host"))),
    };
    let b64 = parts.next().unwrap_or("").trim();
    Some(
        B64.decode(b64)
            .map_err(|e| anyhow!("bad reply from the script host: {e}"))
            .map(|bytes| Reply { ok, body: String::from_utf8_lossy(&bytes).into_owned() }),
    )
}

/// A fresh 128-bit hex nonce, unguessable to the scripts that run.
pub(crate) fn new_request_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut words = [0u64; 2];
    for (i, w) in words.iter_mut().enumerate() {
        // RandomState is seeded from the OS's random source.
        let mut h = RandomState::new().build_hasher();
        h.write_u64(n);
        h.write_u128(nanos);
        h.write_usize(i);
        h.write_u32(std::process::id());
        *w = h.finish();
    }
    format!("{:016x}{:016x}", words[0], words[1])
}

/// A running host process. Its stdout and stderr are read by two threads, so
/// it works from any tokio runtime (or several, as in tests).
struct Worker {
    child: Option<Child>,
    stdin: Arc<StdMutex<ChildStdin>>,
    lines: mpsc::UnboundedReceiver<String>,
    stderr: Arc<StdMutex<VecDeque<String>>>,
}

impl Worker {
    fn spawn(name: &'static str, mut cmd: Command) -> Result<Worker> {
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            // CREATE_NO_WINDOW: no console window for a long-lived host.
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().context("no stdin")?;
        let stdout = child.stdout.take().context("no stdout")?;
        let stderr = child.stderr.take().context("no stderr")?;

        let (tx, rx) = mpsc::unbounded_channel();
        std::thread::Builder::new().name(format!("{name}-host-out")).spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match r.by_ref().take(MAX_LINE).read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if buf.last() != Some(&b'\n') && buf.len() as u64 >= MAX_LINE => {
                        tracing::warn!("{name} host wrote a line over {MAX_LINE} bytes; dropping the host");
                        break;
                    }
                    Ok(_) => {
                        if tx.send(String::from_utf8_lossy(&buf).into_owned()).is_err() {
                            break;
                        }
                    }
                }
            }
        })?;

        let tail = Arc::new(StdMutex::new(VecDeque::new()));
        let tail2 = tail.clone();
        std::thread::Builder::new().name(format!("{name}-host-err")).spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                tracing::debug!("{name} host stderr: {line}");
                let mut t = tail2.lock().unwrap_or_else(|e| e.into_inner());
                if t.len() == 20 {
                    t.pop_front();
                }
                t.push_back(line.chars().take(500).collect());
            }
        })?;

        Ok(Worker { child: Some(child), stdin: Arc::new(StdMutex::new(stdin)), lines: rx, stderr: tail })
    }

    fn alive(&mut self) -> bool {
        self.child.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    fn stderr_tail(&self) -> String {
        let t = self.stderr.lock().unwrap_or_else(|e| e.into_inner());
        let s = t.iter().cloned().collect::<Vec<_>>().join(" | ");
        if s.is_empty() {
            "(no error output)".into()
        } else {
            s
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            // Reap it off the async threads.
            let _ = std::thread::Builder::new().name("host-reaper".into()).spawn(move || {
                let _ = child.wait();
            });
        }
    }
}

// ---------------------------------------------------------------------------
// macOS: osascript running a JXA loop that runs AppleScript in-process
// ---------------------------------------------------------------------------

/// Compiled once inside the host. `hfload` compiles a script (as a script
/// object, so its `on run argv` handler is kept) and returns its index;
/// `hfrun` runs it with argv and catches its error message and number.
/// Errors come back as data, not through `NSDictionary **` out-params, which
/// the JXA bridge mishandles (it crashes or returns garbage).
const APPLESCRIPT_RUNNER: &str = r#"property compiled : {}
on hfload(src)
	try
		set end of compiled to (run script ("script" & linefeed & src & linefeed & "end script"))
		return {"ok", (count of compiled) as text}
	on error m number n
		return {"err", "syntax error: " & m & " (" & (n as text) & ")"}
	end try
end hfload
on hfrun(k, argv)
	set AppleScript's text item delimiters to ""
	try
		try
			set r to run script (item k of compiled) with parameters argv
		on error m number n
			if n is -2763 then return {"ok", ""}
			error m number n
		end try
		set AppleScript's text item delimiters to ""
		if r is missing value then return {"ok", ""}
		if class of r is list then
			set AppleScript's text item delimiters to ", "
			set t to r as text
			set AppleScript's text item delimiters to ""
			return {"ok", t}
		end if
		return {"ok", r as text}
	on error m number n
		set AppleScript's text item delimiters to ""
		return {"err", "execution error: " & m & " (" & (n as text) & ")"}
	end try
end hfrun"#;

/// The JXA loop; `RUNNER` is prepended as a JSON string literal.
const JXA_HOST: &str = r#"
ObjC.import('Foundation');
ObjC.import('OSAKit');
var UTF8 = $.NSUTF8StringEncoding;
var stdoutFH = $.NSFileHandle.fileHandleWithStandardOutput;
var stdinFH = $.NSFileHandle.fileHandleWithStandardInput;
function send(s) { stdoutFH.writeData($(s + '\n').dataUsingEncoding(UTF8)); }
function enc(s) { return $(String(s)).dataUsingEncoding(UTF8).base64EncodedStringWithOptions(0).js; }
function dec(s) {
  var d = $.NSData.alloc.initWithBase64EncodedStringOptions(s, 0);
  if (d.isNil()) throw new Error('bad base64 in request');
  return $.NSString.alloc.initWithDataEncoding(d, UTF8).js;
}
var runner = $.OSAScript.alloc.initWithSourceLanguage(RUNNER, $.OSALanguage.languageForName('AppleScript'));
if (!runner.compileAndReturnError(null)) throw new Error('the AppleScript runner did not compile');
function call(name, args) {
  var d = runner.executeHandlerWithNameArgumentsError(name, $(args), null);
  if (d.isNil()) throw new Error('the AppleScript runner failed in ' + name);
  var out = [];
  for (var i = 1; i <= d.numberOfItems; i++) out.push(ObjC.unwrap(d.descriptorAtIndex(i).stringValue) || '');
  return out;
}
var cache = {};
function handle(src, args) {
  var k = cache[src];
  if (!k) {
    var l = call('hfload', [src]);
    if (l[0] !== 'ok') return l;
    k = cache[src] = parseInt(l[1], 10);
  }
  return call('hfrun', [k, args]);
}
send('HF-READY');
var buf = '';
while (true) {
  var nl = buf.indexOf('\n');
  if (nl < 0) {
    var chunk = stdinFH.availableData;
    if (chunk.length == 0) break;
    buf += $.NSString.alloc.initWithDataEncoding(chunk, UTF8).js;
    continue;
  }
  var line = buf.slice(0, nl).trim();
  buf = buf.slice(nl + 1);
  if (!line) continue;
  var sp = line.indexOf(' ');
  if (sp < 1) continue;
  var id = line.slice(0, sp), st = 'err', body = '';
  try {
    var req = JSON.parse(dec(line.slice(sp + 1)));
    var r = handle(String(req.s), (req.a || []).map(String));
    st = r[0] === 'ok' ? 'ok' : 'err';
    body = r[1];
  } catch (e) {
    st = 'err';
    body = 'script host: ' + e;
  }
  send('HF-RESP ' + id + ' ' + st + ' ' + enc(body));
}
"#;

fn apple_host_source() -> String {
    format!("var RUNNER = {};\n{JXA_HOST}", serde_json::Value::String(APPLESCRIPT_RUNNER.into()))
}

fn apple_command() -> Command {
    let mut c = Command::new("osascript");
    c.args(["-l", "JavaScript", "-e"]).arg(apple_host_source());
    c
}

pub(crate) fn apple_payload(source: &str, args: &[String]) -> String {
    B64.encode(serde_json::json!({ "s": source, "a": args }).to_string())
}

// ---------------------------------------------------------------------------
// Windows: powershell.exe running a loop over a dedicated STA runspace
// ---------------------------------------------------------------------------

/// The PowerShell 5.1 host loop.
///
/// - Loads UIAutomationClient/Types, Windows.Forms and Drawing once.
/// - Runs each request with `PowerShell.AddScript(src, useLocalScope=$true)` on
///   one STA runspace (UI Automation and the clipboard need STA): each script
///   gets its own scope, so its variables don't leak into the next one, and an
///   `exit` in a script ends that script, not the host.
/// - Output is formatted with `Out-String` inside the runspace, as the console
///   would; errors come back as `err` with their messages; a terminating error
///   never stops the loop.
/// - Replies are base64 of UTF-8, so console code pages can't mangle text.
pub(crate) const POWERSHELL_HOST: &str = r#"
$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
try { [Console]::OutputEncoding = $utf8 } catch {}
try { [Console]::InputEncoding = $utf8 } catch {}
$OutputEncoding = $utf8
foreach ($a in @('UIAutomationClient', 'UIAutomationTypes', 'System.Windows.Forms', 'System.Drawing')) {
  try { Add-Type -AssemblyName $a } catch {}
}
function New-HfRunspace {
  $iss = [System.Management.Automation.Runspaces.InitialSessionState]::CreateDefault()
  try { $iss.ExecutionPolicy = [Microsoft.PowerShell.ExecutionPolicy]::Bypass } catch {}
  $r = [System.Management.Automation.Runspaces.RunspaceFactory]::CreateRunspace($iss)
  $r.ApartmentState = [System.Threading.ApartmentState]::STA
  $r.ThreadOptions = [System.Management.Automation.Runspaces.PSThreadOptions]::ReuseThread
  $r.Open()
  $r
}
function Get-HfMessage($ex) {
  if ($ex -is [System.Management.Automation.MethodInvocationException] -and $ex.InnerException) { $ex = $ex.InnerException }
  if ($ex -is [System.Management.Automation.IContainsErrorRecord] -and $ex.ErrorRecord) { return $ex.ErrorRecord.ToString() }
  $ex.Message
}
$rs = New-HfRunspace
$in = [Console]::In
$out = [Console]::Out
$out.WriteLine('HF-READY')
$out.Flush()
while ($true) {
  $line = $in.ReadLine()
  if ($null -eq $line) { break }
  $line = $line.Trim()
  $sp = $line.IndexOf(' ')
  if ($sp -lt 1) { continue }
  $id = $line.Substring(0, $sp)
  $status = 'ok'
  $body = ''
  $ps = $null
  try {
    if ($rs.RunspaceStateInfo.State -ne [System.Management.Automation.Runspaces.RunspaceState]::Opened) {
      try { $rs.Dispose() } catch {}
      $rs = New-HfRunspace
    }
    $src = [System.Text.Encoding]::Unicode.GetString([Convert]::FromBase64String($line.Substring($sp + 1)))
    $ps = [System.Management.Automation.PowerShell]::Create()
    $ps.Runspace = $rs
    [void]$ps.AddScript($src, $true).AddCommand('Out-String').AddParameter('Width', 4096)
    $res = $ps.Invoke()
    $body = (@($res) | ForEach-Object { [string]$_ }) -join ''
    if ($ps.HadErrors -and $body.Trim().Length -eq 0) {
      $errs = @($ps.Streams.Error | ForEach-Object { $_.ToString() })
      if ($errs.Count -gt 0) { $status = 'err'; $body = $errs -join "`n" }
    }
  } catch {
    $status = 'err'
    $body = Get-HfMessage $_.Exception
  } finally {
    if ($ps) { try { $ps.Dispose() } catch {} }
  }
  $out.WriteLine('HF-RESP ' + $id + ' ' + $status + ' ' + [Convert]::ToBase64String($utf8.GetBytes([string]$body)))
  $out.Flush()
}
"#;

fn powershell_command() -> Command {
    let mut c = Command::new("powershell.exe");
    c.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand"])
        .arg(encode_powershell(POWERSHELL_HOST));
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python() -> Option<&'static str> {
        ["python3", "python"].into_iter().find(|p| Command::new(p).arg("-c").arg("pass").output().is_ok_and(|o| o.status.success()))
    }

    /// A fake host in Python that speaks the protocol. Payload = base64 of a
    /// UTF-8 command (or, with `ps`, of UTF-16LE source like the PowerShell
    /// host): `echo:<text>`, `fail:<text>`, `noise:<text>` (prints junk and a
    /// forged reply first), `big:<n>`, `sleep:<secs>`, `crash`.
    const FAKE: &str = r#"
import sys, base64, time, os
ps = len(sys.argv) > 1 and sys.argv[1] == 'ps'
if len(sys.argv) > 2 and sys.argv[2] == 'never-ready':
    time.sleep(30)
if len(sys.argv) > 2 and sys.argv[2] == 'die':
    sys.stderr.write('host broke\n'); sys.exit(3)
def out(s):
    sys.stdout.write(s + '\n'); sys.stdout.flush()
def reply(i, st, body):
    out('HF-RESP %s %s %s' % (i, st, base64.b64encode(body.encode('utf-8')).decode()))
out('booting...')
out('HF-READY')
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    i, p = line.split(' ', 1)
    raw = base64.b64decode(p)
    cmd = raw.decode('utf-16-le') if ps else raw.decode('utf-8')
    if ps:
        if cmd.startswith('throw '): reply(i, 'err', cmd[6:])
        else: reply(i, 'ok', cmd + '\r\n')
        continue
    k, _, arg = cmd.partition(':')
    if k == 'echo': reply(i, 'ok', arg)
    elif k == 'fail': reply(i, 'err', arg)
    elif k == 'noise':
        out(arg); out('HF-RESP %s ok %s' % ('0' * 32, base64.b64encode(b'forged').decode())); out('x HF-RESP ' + i + ' ok Zm9yZ2Vk')
        reply(i, 'ok', 'real')
    elif k == 'big': reply(i, 'ok', 'x' * int(arg))
    elif k == 'sleep': time.sleep(float(arg)); reply(i, 'ok', 'slept')
    elif k == 'crash': os._exit(1)
"#;

    fn fake_host(mode: &'static str, extra: &'static str) -> Option<Host> {
        fake_host_with(mode, extra, Duration::from_secs(5))
    }

    fn fake_host_with(mode: &'static str, extra: &'static str, ready: Duration) -> Option<Host> {
        let py = python()?;
        Some(Host::new("Fake", ready, move || {
            let mut c = Command::new(py);
            c.arg("-c").arg(FAKE).arg(mode).arg(extra);
            c
        }))
    }

    fn cmd(s: &str) -> String {
        B64.encode(s)
    }

    #[test]
    fn reply_parsing() {
        let id = "abc";
        let ok = format!("HF-RESP abc ok {}", B64.encode("héllo\nworld"));
        assert_eq!(parse_reply(&ok, id).unwrap().unwrap(), Reply { ok: true, body: "héllo\nworld".into() });
        assert_eq!(parse_reply(&format!("{ok}\r\n"), id).unwrap().unwrap().body, "héllo\nworld");
        let err = format!("HF-RESP abc err {}", B64.encode("boom (-1728)"));
        assert_eq!(parse_reply(&err, id).unwrap().unwrap(), Reply { ok: false, body: "boom (-1728)".into() });
        assert_eq!(parse_reply("HF-RESP abc ok ", id).unwrap().unwrap(), Reply { ok: true, body: String::new() });
        assert_eq!(parse_reply("HF-RESP abc ok", id).unwrap().unwrap().body, "");
        // Other ids, other lines and prefixes of the id are not ours.
        assert!(parse_reply(&ok.replace("abc", "abd"), id).is_none());
        assert!(parse_reply(&ok.replace("abc", "abcd"), id).is_none());
        assert!(parse_reply("some output HF-RESP abc ok aGk=", id).is_none());
        assert!(parse_reply("HF-READY", id).is_none());
        assert!(parse_reply("HF-RESP abc maybe aGk=", id).unwrap().is_err());
        assert!(parse_reply("HF-RESP abc ok !!notbase64", id).unwrap().is_err());
    }

    #[test]
    fn request_ids_are_unique_hex() {
        let ids: std::collections::HashSet<String> = (0..1000).map(|_| new_request_id()).collect();
        assert_eq!(ids.len(), 1000);
        assert!(ids.iter().all(|i| i.len() == 32 && i.bytes().all(|b| b.is_ascii_hexdigit())));
    }

    #[test]
    fn switch() {
        // The variable itself is left alone so tests can run in parallel.
        for v in ["0", "off", "FALSE", " no ", "spawn"] {
            assert!(!switch_on(Some(v)), "{v}");
        }
        for v in [None, Some("1"), Some("on"), Some("")] {
            assert!(switch_on(v), "{v:?}");
        }
    }

    #[test]
    fn apple_payload_is_base64_json() {
        let p = apple_payload("on run argv\nreturn 1\nend run", &["a b".into(), "日本\n".into()]);
        assert!(!p.contains([' ', '\n']));
        let v: serde_json::Value = serde_json::from_slice(&B64.decode(p).unwrap()).unwrap();
        assert_eq!(v["s"], "on run argv\nreturn 1\nend run");
        assert_eq!(v["a"], serde_json::json!(["a b", "日本\n"]));
    }

    #[test]
    fn powershell_host_script() {
        let c = powershell_command();
        let args: Vec<String> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(c.get_program(), "powershell.exe");
        assert_eq!(&args[..5], ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand"]);
        // The encoded host decodes back to the host script and fits a Windows command line.
        let bytes = B64.decode(&args[5]).unwrap();
        let utf16: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(String::from_utf16(&utf16).unwrap(), POWERSHELL_HOST);
        assert!(args[5].len() < 30_000, "host command line is {} chars", args[5].len());
        for needle in [
            "'HF-READY'",
            "'HF-RESP ' + $id + ' ' + $status + ' '",
            "AddScript($src, $true)",
            "ApartmentState]::STA",
            "'UIAutomationClient', 'UIAutomationTypes', 'System.Windows.Forms'",
            "[System.Text.Encoding]::Unicode.GetString([Convert]::FromBase64String(",
            "[Convert]::ToBase64String($utf8.GetBytes(",
        ] {
            assert!(POWERSHELL_HOST.contains(needle), "host script lacks {needle}");
        }
        // The loop must survive a failing script: Invoke sits in try/catch.
        let t = POWERSHELL_HOST.find("try {\n    if ($rs.").unwrap();
        assert!(POWERSHELL_HOST[t..].find("$ps.Invoke()").unwrap() < POWERSHELL_HOST[t..].find("  } catch {\n    $status = 'err'").unwrap());
    }

    /// The PowerShell request/reply path end to end, against a fake host that
    /// decodes requests the way the real one does (base64 UTF-16LE).
    #[tokio::test]
    async fn powershell_encoding_round_trip() {
        let Some(h) = fake_host("ps", "") else { return };
        h.start().await.unwrap();
        let src = "$q = 'it''s 日本 ✓ \"x\" `t'\n$q";
        assert_eq!(run_on(&h, &encode_powershell(src), Duration::from_secs(5)).await.unwrap().unwrap(), src);
        let e = run_on(&h, &encode_powershell("throw Access denied"), Duration::from_secs(5)).await.unwrap().unwrap_err();
        assert_eq!(e.to_string(), "Access denied");
        let big = "x".repeat(300_000);
        assert_eq!(run_on(&h, &encode_powershell(&big), Duration::from_secs(5)).await.unwrap().unwrap(), big);
    }

    #[tokio::test]
    async fn framing_errors_and_noise() {
        let Some(h) = fake_host("utf8", "") else { return };
        // Not started: unavailable (and a background start begins).
        assert!(matches!(h.request(&cmd("echo:x"), Duration::from_secs(5)).await, Err(HostError::Unavailable(_))));
        for _ in 0..100 {
            if h.pid().await.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let t = Duration::from_secs(5);
        assert_eq!(h.request(&cmd("echo:héllo ✓"), t).await.unwrap(), Reply { ok: true, body: "héllo ✓".into() });
        assert_eq!(h.request(&cmd("fail:nope"), t).await.unwrap(), Reply { ok: false, body: "nope".into() });
        // Junk and a forged reply with another id are skipped.
        assert_eq!(h.request(&cmd("noise:HF-READY"), t).await.unwrap().body, "real");
        let n = 5 * 1024 * 1024;
        assert_eq!(h.request(&cmd(&format!("big:{n}")), t).await.unwrap().body.len(), n);
        // Same process throughout.
        let pid = h.pid().await;
        assert_eq!(h.request(&cmd("echo:again"), t).await.unwrap().body, "again");
        assert_eq!(h.pid().await, pid);
    }

    #[tokio::test]
    async fn timeout_kills_and_restarts() {
        let Some(h) = fake_host("utf8", "") else { return };
        h.start().await.unwrap();
        let pid = h.pid().await.unwrap();
        let e = h.request(&cmd("sleep:5"), Duration::from_millis(300)).await.unwrap_err();
        assert!(matches!(&e, HostError::Failed(e) if e.to_string().contains("timed out")), "{e:?}");
        assert!(h.pid().await.is_none(), "hung host is dropped");
        // Next call falls back and restarts it in the background.
        assert!(matches!(h.request(&cmd("echo:x"), Duration::from_secs(5)).await, Err(HostError::Unavailable(_))));
        h.start().await.ok();
        assert_ne!(h.pid().await.unwrap(), pid);
        assert_eq!(h.request(&cmd("echo:back"), Duration::from_secs(5)).await.unwrap().body, "back");
    }

    #[tokio::test]
    async fn crash_mid_request_is_an_error_not_a_retry() {
        let Some(h) = fake_host("utf8", "") else { return };
        h.start().await.unwrap();
        let e = h.request(&cmd("crash"), Duration::from_secs(5)).await.unwrap_err();
        assert!(matches!(&e, HostError::Failed(e) if e.to_string().contains("exited")), "{e:?}");
        h.start().await.unwrap();
        assert_eq!(h.request(&cmd("echo:ok"), Duration::from_secs(5)).await.unwrap().body, "ok");
    }

    #[tokio::test]
    async fn busy_host_does_not_queue() {
        let Some(h) = fake_host("utf8", "") else { return };
        h.start().await.unwrap();
        let h2 = h.clone();
        let slow = tokio::spawn(async move { h2.request(&cmd("sleep:0.5"), Duration::from_secs(5)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(matches!(h.request(&cmd("echo:x"), Duration::from_secs(5)).await, Err(HostError::Unavailable(_))));
        assert_eq!(slow.await.unwrap().unwrap().body, "slept");
    }

    #[tokio::test]
    async fn start_failures_back_off() {
        let missing = Host::new("Missing", Duration::from_secs(2), || Command::new("/nonexistent/hf-host"));
        assert!(missing.start().await.is_err());
        assert!(missing.in_backoff());
        assert!(matches!(missing.request("eA==", Duration::from_secs(1)).await, Err(HostError::Unavailable(_))));

        let Some(dies) = fake_host("utf8", "die") else { return };
        let e = dies.start().await.unwrap_err().to_string();
        assert!(e.contains("host broke"), "{e}");

        let Some(slow) = fake_host_with("utf8", "never-ready", Duration::from_millis(300)) else { return };
        assert!(slow.start().await.unwrap_err().to_string().contains("did not start"));
    }

    /// The real AppleScript host. Only scripts that need no Automation or
    /// Accessibility permission.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn applescript_host() {
        let h = Host::new("AppleScript", Duration::from_secs(15), apple_command);
        h.start().await.unwrap();
        let t = Duration::from_secs(10);
        let run = |src: &str, args: &[&str]| {
            let p = apple_payload(src, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            let h = h.clone();
            async move { run_on(&h, &p, t).await.unwrap() }
        };
        let bang = "on run argv\n return (item 1 of argv) & \"!\"\nend run";
        assert_eq!(run(bang, &["hi"]).await.unwrap(), "hi!");
        let tricky = "héllo ✓ 日本 \"q\" \\ & quit\nline2 HF-RESP 0 ok aGk=";
        assert_eq!(run(bang, &[tricky]).await.unwrap(), format!("{tricky}!"));
        assert_eq!(run("on run argv\n return (count of argv) as text\nend run", &[]).await.unwrap(), "0");
        assert_eq!(run("on run argv\n return count of argv\nend run", &["a", "b"]).await.unwrap(), "2");
        assert_eq!(run("return 6 * 7", &[]).await.unwrap(), "42");
        assert_eq!(run("on run argv\n return {1, \"b\"}\nend run", &[]).await.unwrap(), "1, b");
        assert_eq!(run("on run argv\n set x to 1\n set y to x\nend run", &[]).await.unwrap(), "1");
        // Text item delimiters set by one script don't leak into the next.
        assert_eq!(run("on run argv\n set AppleScript's text item delimiters to \"-\"\n return {\"a\",\"b\"} as text\nend run", &[]).await.unwrap(), "a-b");
        assert_eq!(run("on run argv\n return {\"a\",\"b\"} as text\nend run", &[]).await.unwrap(), "ab");
        // Errors keep their numbers, so friendly_error still maps them.
        let e = run("on run argv\n error \"boom\" number -1728\nend run", &[]).await.unwrap_err().to_string();
        assert_eq!(e, "not found: execution error: boom (-1728)");
        let e = run("on run argv\n error \"x\" number -1743\nend run", &[]).await.unwrap_err().to_string();
        assert!(e.starts_with("macOS blocked this"), "{e}");
        let e = run("on run argv\n retur \"x\"\nend run", &[]).await.unwrap_err().to_string();
        assert!(e.starts_with("syntax error:") && e.contains("(-2741)"), "{e}");
        // Big output.
        let big = run("on run argv\n set s to \"\"\n repeat 20000 times\n set s to s & \"abcdefghij\"\n end repeat\n return s\nend run", &[]).await.unwrap();
        assert_eq!(big.len(), 200_000);
        // A hung script times out, the host is killed, and comes back.
        let p = apple_payload("on run argv\n delay 5\nend run", &[]);
        let e = h.request(&p, Duration::from_millis(400)).await.unwrap_err();
        assert!(matches!(&e, HostError::Failed(e) if e.to_string().contains("timed out")), "{e:?}");
        h.start().await.unwrap();
        assert_eq!(run(bang, &["back"]).await.unwrap(), "back!");
    }

    #[cfg(target_os = "macos")]
    fn stats(mut v: Vec<Duration>) -> String {
        v.sort();
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let p95 = v[((v.len() as f64 * 0.95).ceil() as usize).min(v.len()) - 1];
        format!("median {:7.2} ms   p95 {:7.2} ms   min {:7.2} ms   max {:7.2} ms", ms(v[v.len() / 2]), ms(p95), ms(v[0]), ms(v[v.len() - 1]))
    }

    /// `cargo test -p hands --release -- --ignored --nocapture bench_applescript`
    #[cfg(target_os = "macos")]
    #[tokio::test]
    #[ignore]
    async fn bench_applescript_spawn_vs_host() {
        use crate::script::Script;
        const N: usize = 20;
        let s = Script::apple("on run argv\n return (item 1 of argv) & \"!\"\nend run", vec!["hi".into()]);
        let t = Duration::from_secs(10);
        let mut spawn = Vec::new();
        for _ in 0..N {
            let t0 = Instant::now();
            assert_eq!(s.run_spawned(t).await.unwrap(), "hi!");
            spawn.push(t0.elapsed());
        }
        let t0 = Instant::now();
        prewarm_now().await;
        let startup = t0.elapsed();
        let mut host = Vec::new();
        for _ in 0..N {
            let t0 = Instant::now();
            assert_eq!(s.run(t).await.unwrap(), "hi!");
            host.push(t0.elapsed());
        }
        println!("AppleScript, N={N}, trivial `on run argv` script");
        println!("  spawn osascript : {}", stats(spawn));
        println!("  warm host       : {}   (prewarm {:.1} ms, once)", stats(host), startup.as_secs_f64() * 1000.0);
    }
}
