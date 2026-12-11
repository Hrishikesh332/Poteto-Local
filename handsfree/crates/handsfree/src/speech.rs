//! Speaking: Lemonade's Kokoro voice when available, otherwise the voice
//! built into the OS (macOS `say`, Windows System.Speech). Speech can be
//! cut off at any moment ("stop"), and every sentence is also published as a
//! caption so nothing is audio-only.

use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use hands::script::ps_quote;
use hands::Os;
use lemonade::Lemonade;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

#[derive(Debug, Clone, PartialEq)]
pub enum Engine {
    Lemonade { model: String },
    System,
    Off,
}

#[derive(Clone)]
pub struct Speaker {
    inner: Arc<Inner>,
}

struct Inner {
    engine: std::sync::RwLock<Engine>,
    /// Engine and voice for German turns.
    german: std::sync::RwLock<(Engine, String)>,
    client: Lemonade,
    voice: std::sync::RwLock<(String, f32)>,
    child: Mutex<Option<Child>>,
    generation: AtomicU64,
    /// True while audio plays, so continuous listening ignores our own voice.
    pub speaking: Arc<AtomicBool>,
    serial: Mutex<()>,
}

impl Speaker {
    pub fn new(engine: Engine, client: Lemonade, voice: String, speed: f32) -> Self {
        Self {
            inner: Arc::new(Inner {
                engine: std::sync::RwLock::new(engine),
                german: std::sync::RwLock::new((Engine::System, String::new())),
                client,
                voice: std::sync::RwLock::new((voice, speed)),
                child: Mutex::new(None),
                generation: AtomicU64::new(0),
                speaking: Arc::new(AtomicBool::new(false)),
                serial: Mutex::new(()),
            }),
        }
    }

    pub fn speaking_flag(&self) -> Arc<AtomicBool> {
        self.inner.speaking.clone()
    }

    pub fn engine(&self) -> Engine {
        self.inner.engine.read().unwrap().clone()
    }

    pub fn set_engine(&self, e: Engine) {
        *self.inner.engine.write().unwrap() = e;
    }

    /// How German replies are spoken: a Lemonade model (e.g. `MOSS-TTS-Local`)
    /// with an optional voice description, or the system's German voice.
    pub fn set_german(&self, engine: Engine, voice: &str) {
        *self.inner.german.write().unwrap() = (engine, voice.to_string());
    }

    pub fn set_voice(&self, voice: &str, speed: f32) {
        *self.inner.voice.write().unwrap() = (voice.to_string(), speed.clamp(0.5, 2.0));
    }

    /// Stop talking now, and drop anything queued.
    pub async fn stop(&self) {
        self.inner.generation.fetch_add(1, Ordering::SeqCst);
        if let Some(mut c) = self.inner.child.lock().await.take() {
            let _ = c.kill().await;
        }
        self.inner.speaking.store(false, Ordering::SeqCst);
    }

    /// Speak and wait until done (or stopped). Returns false if stopped.
    pub async fn say(&self, text: &str) -> bool {
        self.say_in(text, false).await
    }

    /// Like [`Speaker::say`], with the German voice when `german` is true.
    pub async fn say_in(&self, text: &str, german: bool) -> bool {
        let text = speakable(text);
        if text.is_empty() {
            return true;
        }
        let gen = self.inner.generation.load(Ordering::SeqCst);
        let _turn = self.inner.serial.lock().await;
        if self.inner.generation.load(Ordering::SeqCst) != gen {
            return false;
        }
        let (engine, voice) = if german {
            let main = self.engine();
            let (e, v) = self.inner.german.read().unwrap().clone();
            (if main == Engine::Off { Engine::Off } else { e }, Some(v))
        } else {
            (self.engine(), None)
        };
        let result = match &engine {
            Engine::Off => Ok(()),
            Engine::Lemonade { model } => match self.lemonade(model, &text, voice.as_deref(), gen).await {
                Ok(()) => Ok(()),
                Err(e) => {
                    tracing::warn!("Lemonade speech failed, using the system voice: {e:#}");
                    self.system(&text, german, gen).await
                }
            },
            Engine::System => self.system(&text, german, gen).await,
        };
        if let Err(e) = result {
            tracing::warn!("speech failed: {e:#}");
        }
        self.inner.generation.load(Ordering::SeqCst) == gen
    }

    async fn lemonade(&self, model: &str, text: &str, voice_override: Option<&str>, gen: u64) -> Result<()> {
        let (mut voice, speed) = self.inner.voice.read().unwrap().clone();
        if let Some(v) = voice_override {
            voice = v.to_string();
        }
        let wav = self.inner.client.speech(model, text, &voice, speed).await?;
        if self.inner.generation.load(Ordering::SeqCst) != gen {
            return Ok(());
        }
        let path = std::env::temp_dir().join(format!("handsfree-say-{}-{gen}.wav", std::process::id()));
        tokio::fs::write(&path, wav).await?;
        let p = path.display().to_string();
        let cmd = match Os::current() {
            Os::MacOs => {
                let mut c = Command::new("afplay");
                c.arg(&p);
                c
            }
            Os::Windows => {
                let mut c = Command::new("powershell.exe");
                c.args(["-NoProfile", "-NonInteractive", "-Command"])
                    .arg(format!("(New-Object System.Media.SoundPlayer {}).PlaySync()", ps_quote(&p)));
                c
            }
            Os::Other => {
                let mut c = Command::new("aplay");
                c.arg("-q").arg(&p);
                c
            }
        };
        let r = self.play(cmd).await;
        let _ = tokio::fs::remove_file(&path).await;
        r
    }

    async fn system(&self, text: &str, german: bool, _gen: u64) -> Result<()> {
        let (_, speed) = self.inner.voice.read().unwrap().clone();
        let cmd = match Os::current() {
            Os::MacOs => {
                let mut c = Command::new("say");
                if german {
                    c.arg("-v").arg("Anna");
                }
                c.arg("-r").arg(((185.0 * speed) as u32).to_string()).arg("--").arg(text);
                c
            }
            Os::Windows => {
                // System.Speech rate runs from -10 to 10.
                let rate = (((speed - 1.0) * 10.0).round() as i32).clamp(-10, 10);
                // A German voice when one is installed (Windows ships "Hedda"
                // with the German language pack); otherwise the default voice.
                let pick = if german {
                    "try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet, [System.Speech.Synthesis.VoiceAge]::NotSet, 0, [System.Globalization.CultureInfo]'de-DE') } catch {}; "
                } else {
                    ""
                };
                let mut c = Command::new("powershell.exe");
                c.args(["-NoProfile", "-NonInteractive", "-Command"]).arg(format!(
                    "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; {pick}$s.Rate = {rate}; $s.Speak({})",
                    ps_quote(text)
                ));
                c
            }
            Os::Other => {
                let mut c = Command::new("spd-say");
                c.arg("-w").arg(text);
                c
            }
        };
        self.play(cmd).await
    }

    async fn play(&self, mut cmd: Command) -> Result<()> {
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
        let child = cmd.spawn()?;
        self.inner.speaking.store(true, Ordering::SeqCst);
        *self.inner.child.lock().await = Some(child);
        // Poll so `stop()` can take and kill the child while we wait.
        loop {
            let mut guard = self.inner.child.lock().await;
            match guard.as_mut() {
                None => break,
                Some(c) => {
                    if c.try_wait()?.is_some() {
                        guard.take();
                        break;
                    }
                }
            }
            drop(guard);
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        }
        // A short tail so the microphone doesn't catch the echo.
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        self.inner.speaking.store(false, Ordering::SeqCst);
        Ok(())
    }
}

/// Make model text sound right: no markdown, no code fences, sane length.
pub fn speakable(text: &str) -> String {
    let mut out = String::new();
    let mut in_code = false;
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        let l = l.trim_start_matches(['#', '>', '-', '*', '•']).trim();
        let l = l.replace("**", "").replace('`', "").replace("__", "");
        if !l.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&l);
        }
    }
    if out.chars().count() > 1500 {
        out = out.chars().take(1500).collect();
        if let Some(i) = out.rfind(['.', '!', '?']) {
            out.truncate(i + 1);
        }
    }
    out
}

/// The first sentence or two, for "brief" verbosity.
pub fn brief(text: &str) -> String {
    let mut end = text.len();
    let mut count = 0;
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?') {
            count += 1;
            if count == 1 {
                end = i + 1;
                break;
            }
        }
    }
    text[..end].trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_markdown() {
        assert_eq!(speakable("# Title\n- **bold** item\n```\ncode\n```\nDone."), "Title bold item Done.");
        assert_eq!(brief("First. Second."), "First.");
    }
}
