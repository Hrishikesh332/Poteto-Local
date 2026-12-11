//! Microphone capture with a simple energy voice detector. Audio stays on
//! the machine: each finished utterance becomes a 16 kHz WAV that goes only
//! to the local Lemonade server for transcription.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

pub enum Heard {
    Audio(Vec<u8>),
    /// Push-to-talk was armed but nobody spoke.
    Timeout,
}

#[derive(Clone)]
pub struct ListenOptions {
    pub silence_ms: u32,
    pub sensitivity: f32,
}

pub struct Controls {
    /// Listening on (continuous mode keeps it on; push-to-talk turns it on per command).
    pub armed: Arc<AtomicBool>,
    /// Set while the assistant speaks, so it doesn't hear itself.
    pub speaking: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    /// Push-to-talk: stop listening after one utterance (off = always listening).
    pub one_shot: Arc<AtomicBool>,
    /// The talk key is held: record everything, pauses included, and end
    /// the utterance only when it is released (not on silence). Also
    /// outranks `speaking`, so nothing the user says while holding is lost.
    pub held: Arc<AtomicBool>,
    /// Set together with releasing `held` to throw the held recording away
    /// (the key turned out to be part of a shortcut).
    pub discard: Arc<AtomicBool>,
}

pub fn input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let default = host.default_input_device().and_then(|d| d.name().ok());
    host.input_devices()
        .map(|it| {
            it.filter_map(|d| d.name().ok())
                .map(|n| if Some(&n) == default.as_ref() { format!("{n} (default)") } else { n })
                .collect()
        })
        .unwrap_or_default()
}

/// Start listening on the default microphone in a background thread.
pub fn start(
    opts: ListenOptions,
    controls: Controls,
    out: tokio::sync::mpsc::Sender<Heard>,
) -> Result<std::thread::JoinHandle<()>> {
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
    let handle = std::thread::Builder::new().name("handsfree-mic".into()).spawn(move || {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
        let setup = || -> Result<(cpal::Stream, u32)> {
            let host = cpal::default_host();
            let device = host.default_input_device().ok_or_else(|| anyhow!("no microphone found"))?;
            let supported = device.default_input_config()?;
            let rate = supported.sample_rate().0;
            let channels = supported.channels() as usize;
            let format = supported.sample_format();
            let config: cpal::StreamConfig = supported.into();
            let err = |e| tracing::warn!("microphone error: {e}");
            fn mono<T: Copy>(data: &[T], ch: usize, f: impl Fn(T) -> f32) -> Vec<f32> {
                data.chunks(ch.max(1)).map(|fr| fr.iter().map(|&s| f(s)).sum::<f32>() / fr.len() as f32).collect()
            }
            let stream = match format {
                cpal::SampleFormat::F32 => {
                    let tx = tx.clone();
                    device.build_input_stream(&config, move |d: &[f32], _: &_| { let _ = tx.send(mono(d, channels, |s| s)); }, err, None)?
                }
                cpal::SampleFormat::I16 => {
                    let tx = tx.clone();
                    device.build_input_stream(&config, move |d: &[i16], _: &_| { let _ = tx.send(mono(d, channels, |s| s as f32 / 32768.0)); }, err, None)?
                }
                cpal::SampleFormat::U16 => {
                    let tx = tx.clone();
                    device.build_input_stream(&config, move |d: &[u16], _: &_| { let _ = tx.send(mono(d, channels, |s| (s as f32 - 32768.0) / 32768.0)); }, err, None)?
                }
                other => bail!("unsupported microphone sample format {other:?}"),
            };
            stream.play()?;
            Ok((stream, rate))
        };
        let (stream, rate) = match setup() {
            Ok(v) => {
                let _ = ready_tx.send(Ok(()));
                v
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        detect(rx, rate, &opts, &controls, &out);
        drop(stream);
    })?;
    match ready_rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(e)) => Err(e),
        Err(_) => bail!("the microphone did not start (on macOS, allow Microphone access for your terminal app)"),
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
}

/// Frames (20 ms each) kept from before speech starts.
const PREROLL: usize = 15;
/// Longest utterance, in seconds.
const MAX_SECS: usize = 30;

fn detect(
    rx: std::sync::mpsc::Receiver<Vec<f32>>,
    rate: u32,
    opts: &ListenOptions,
    c: &Controls,
    out: &tokio::sync::mpsc::Sender<Heard>,
) {
    let mut d = Detector::new(rate, opts);
    let mut pending: Vec<f32> = Vec::new();
    while !c.stop.load(Ordering::SeqCst) {
        let Ok(chunk) = rx.recv_timeout(Duration::from_millis(200)) else { continue };
        pending.extend(chunk);
        while pending.len() >= d.frame {
            let f: Vec<f32> = pending.drain(..d.frame).collect();
            if let Some(h) = d.step(f, c, Instant::now()) {
                let _ = out.blocking_send(h);
            }
        }
    }
}

/// The energy voice detector, one 20 ms frame at a time.
struct Detector {
    rate: u32,
    frame: usize,
    silence_frames: usize,
    sens: f32,
    floor: f32,
    /// Audio from just before the mic was armed. The talk key fires only
    /// after a short hold, so this keeps the start of the first word.
    idle: std::collections::VecDeque<Vec<f32>>,
    preroll: std::collections::VecDeque<Vec<f32>>,
    speech: Vec<f32>,
    loud_run: usize,
    quiet_run: usize,
    in_speech: bool,
    armed_at: Option<Instant>,
    /// Recording while the talk key is held.
    holding: bool,
    /// Voice was heard during this hold.
    hold_voiced: bool,
}

impl Detector {
    fn new(rate: u32, opts: &ListenOptions) -> Self {
        Self {
            rate,
            frame: (rate / 50).max(1) as usize, // 20 ms
            silence_frames: (opts.silence_ms / 20).max(10) as usize,
            sens: opts.sensitivity.clamp(0.2, 5.0),
            floor: 0.003,
            idle: Default::default(),
            preroll: Default::default(),
            speech: Vec::new(),
            loud_run: 0,
            quiet_run: 0,
            in_speech: false,
            armed_at: None,
            holding: false,
            hold_voiced: false,
        }
    }

    fn step(&mut self, f: Vec<f32>, c: &Controls, now: Instant) -> Option<Heard> {
        let held = c.held.load(Ordering::SeqCst);
        let armed = c.armed.load(Ordering::SeqCst);
        // Holding the talk key means the user wants to speak now.
        let speaking = c.speaking.load(Ordering::SeqCst) && !held;
        if !armed || speaking {
            if speaking {
                self.idle.clear();
            } else {
                self.floor = 0.97 * self.floor + 0.03 * rms(&f).min(0.05);
                self.idle.push_back(f);
                if self.idle.len() > PREROLL {
                    self.idle.pop_front();
                }
            }
            self.in_speech = false;
            self.speech.clear();
            self.preroll.clear();
            self.loud_run = 0;
            self.armed_at = None;
            self.holding = false;
            return None;
        }
        let started = *self.armed_at.get_or_insert(now);
        let level = rms(&f);
        let threshold = (self.floor * 3.0).max(0.006) / self.sens;
        if held && !self.holding {
            self.holding = true;
            self.hold_voiced = self.in_speech;
            if !self.in_speech {
                self.in_speech = true;
                self.quiet_run = 0;
                self.speech = self.idle.drain(..).chain(self.preroll.drain(..)).flatten().collect();
            }
        }
        self.idle.clear();
        if self.holding {
            return self.held_frame(&f, level, threshold, held, c);
        }
        if !self.in_speech {
            self.preroll.push_back(f.clone());
            if self.preroll.len() > PREROLL {
                self.preroll.pop_front();
            }
            if level > threshold {
                self.loud_run += 1;
                if self.loud_run >= 3 {
                    self.in_speech = true;
                    self.quiet_run = 0;
                    self.speech = self.preroll.drain(..).flatten().collect();
                }
            } else {
                self.loud_run = 0;
                self.floor = 0.98 * self.floor + 0.02 * level.min(0.05);
                if c.one_shot.load(Ordering::SeqCst) && now.duration_since(started) > Duration::from_secs(8) {
                    c.armed.store(false, Ordering::SeqCst);
                    return Some(Heard::Timeout);
                }
            }
            return None;
        }
        self.speech.extend_from_slice(&f);
        if level > threshold * 0.7 {
            self.quiet_run = 0;
        } else {
            self.quiet_run += 1;
        }
        let too_long = self.speech.len() > self.rate as usize * MAX_SECS;
        if self.quiet_run >= self.silence_frames || too_long {
            self.in_speech = false;
            self.loud_run = 0;
            let voiced = self.speech.len().saturating_sub(self.quiet_run * self.frame);
            let audio = std::mem::take(&mut self.speech);
            if voiced > self.rate as usize / 4 {
                if c.one_shot.load(Ordering::SeqCst) {
                    c.armed.store(false, Ordering::SeqCst);
                }
                self.armed_at = None;
                if let Ok(wav) = to_wav_16k(&audio, self.rate) {
                    return Some(Heard::Audio(wav));
                }
            }
        }
        None
    }

    /// Talk key held: keep every frame (pauses too) until it is released.
    fn held_frame(&mut self, f: &[f32], level: f32, threshold: f32, held: bool, c: &Controls) -> Option<Heard> {
        self.speech.extend_from_slice(f);
        if level > threshold {
            self.loud_run += 1;
            if self.loud_run >= 3 {
                self.hold_voiced = true;
            }
        } else {
            self.loud_run = 0;
        }
        if held && self.speech.len() <= self.rate as usize * MAX_SECS {
            return None;
        }
        self.holding = false;
        self.in_speech = false;
        self.loud_run = 0;
        self.quiet_run = 0;
        self.armed_at = None;
        let audio = std::mem::take(&mut self.speech);
        let discard = c.discard.swap(false, Ordering::SeqCst);
        let one_shot = c.one_shot.load(Ordering::SeqCst);
        if one_shot {
            c.armed.store(false, Ordering::SeqCst);
        }
        if self.hold_voiced && !discard {
            if let Ok(wav) = to_wav_16k(&audio, self.rate) {
                return Some(Heard::Audio(wav));
            }
        }
        // Nothing to send: tell push-to-talk to go back to idle.
        one_shot.then_some(Heard::Timeout)
    }
}

/// Resample to 16 kHz mono and encode as 16-bit PCM WAV.
pub fn to_wav_16k(samples: &[f32], rate: u32) -> Result<Vec<u8>> {
    let target = 16_000u32;
    let resampled: Vec<f32> = if rate == target {
        samples.to_vec()
    } else {
        let ratio = rate as f64 / target as f64;
        let n = (samples.len() as f64 / ratio) as usize;
        (0..n)
            .map(|i| {
                let pos = i as f64 * ratio;
                let j = pos as usize;
                let frac = (pos - j as f64) as f32;
                let a = samples[j.min(samples.len() - 1)];
                let b = samples[(j + 1).min(samples.len() - 1)];
                a + (b - a) * frac
            })
            .collect()
    };
    let spec = hound::WavSpec { channels: 1, sample_rate: target, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut cur = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec)?;
        for s in resampled {
            w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
        }
        w.finalize()?;
    }
    Ok(cur.into_inner())
}

/// Whisper sometimes "hears" these in silence or noise.
pub fn is_noise(text: &str) -> bool {
    let t = text.trim().trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    t.is_empty()
        || t.chars().count() < 2
        || ["blank_audio", "blank audio", "music", "silence", "thank you", "thanks for watching", "you", "bye"].contains(&t.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls(one_shot: bool) -> Controls {
        let f = |v| Arc::new(AtomicBool::new(v));
        Controls { armed: f(false), speaking: f(false), stop: f(false), one_shot: f(one_shot), held: f(false), discard: f(false) }
    }

    /// 20 ms frames at 16 kHz: a tone (speech) or near silence.
    fn tone() -> Vec<f32> {
        (0..320).map(|i| (i as f32 * 0.3).sin() * 0.2).collect()
    }
    fn hush() -> Vec<f32> {
        vec![0.0005; 320]
    }

    fn heard_len(h: Option<Heard>) -> usize {
        match h {
            Some(Heard::Audio(wav)) => hound::WavReader::new(std::io::Cursor::new(wav)).unwrap().len() as usize,
            Some(Heard::Timeout) => panic!("timeout, expected audio"),
            None => panic!("nothing heard, expected audio"),
        }
    }

    #[test]
    fn holding_keeps_long_pauses_and_ends_on_release() {
        let opts = ListenOptions { silence_ms: 400, sensitivity: 1.0 };
        let c = controls(true);
        let mut d = Detector::new(16_000, &opts);
        let t0 = Instant::now();
        let mut ms = 0u64;
        let mut feed = |d: &mut Detector, f: Vec<f32>| {
            ms += 20;
            d.step(f, &c, t0 + Duration::from_millis(ms))
        };
        // Idle room noise before the key fires (kept as pre-roll).
        for _ in 0..5 {
            assert!(feed(&mut d, hush()).is_none());
        }
        c.held.store(true, Ordering::SeqCst);
        c.armed.store(true, Ordering::SeqCst);
        // Speech, a 2 s pause (far beyond silence_ms), more speech, still held.
        for f in std::iter::repeat_n(tone(), 20).chain(std::iter::repeat_n(hush(), 100)).chain(std::iter::repeat_n(tone(), 20)) {
            assert!(feed(&mut d, f).is_none(), "a pause must not end a held utterance");
        }
        // The assistant starting to speak doesn't drop a held recording either.
        c.speaking.store(true, Ordering::SeqCst);
        assert!(feed(&mut d, tone()).is_none());
        c.speaking.store(false, Ordering::SeqCst);
        c.held.store(false, Ordering::SeqCst);
        // Released: 5 pre-roll + 141 held frames + the release frame.
        assert_eq!(heard_len(feed(&mut d, hush())), (5 + 141 + 1) * 320);
        assert!(!c.armed.load(Ordering::SeqCst), "push-to-talk disarms after the utterance");
    }

    #[test]
    fn silent_or_cancelled_holds_send_nothing() {
        let opts = ListenOptions { silence_ms: 900, sensitivity: 1.0 };
        let c = controls(true);
        let mut d = Detector::new(16_000, &opts);
        let now = Instant::now();
        c.held.store(true, Ordering::SeqCst);
        c.armed.store(true, Ordering::SeqCst);
        for _ in 0..30 {
            assert!(d.step(hush(), &c, now).is_none());
        }
        c.held.store(false, Ordering::SeqCst);
        assert!(matches!(d.step(hush(), &c, now), Some(Heard::Timeout)));

        c.held.store(true, Ordering::SeqCst);
        c.armed.store(true, Ordering::SeqCst);
        for _ in 0..30 {
            assert!(d.step(tone(), &c, now).is_none());
        }
        c.discard.store(true, Ordering::SeqCst);
        c.held.store(false, Ordering::SeqCst);
        assert!(matches!(d.step(tone(), &c, now), Some(Heard::Timeout)));
        assert!(!c.discard.load(Ordering::SeqCst));
    }

    #[test]
    fn without_the_key_silence_still_ends_the_utterance() {
        let opts = ListenOptions { silence_ms: 400, sensitivity: 1.0 };
        let c = controls(true);
        c.armed.store(true, Ordering::SeqCst);
        let mut d = Detector::new(16_000, &opts);
        let now = Instant::now();
        let mut got = None;
        for f in std::iter::repeat_n(tone(), 20).chain(std::iter::repeat_n(hush(), 40)) {
            if let Some(h) = d.step(f, &c, now) {
                got = Some(h);
                break;
            }
        }
        assert!(heard_len(got) > 0);
        assert!(!c.armed.load(Ordering::SeqCst));
    }

    #[test]
    fn wav_is_16k_mono() {
        let tone: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let wav = to_wav_16k(&tone, 48_000).unwrap();
        let r = hound::WavReader::new(std::io::Cursor::new(wav)).unwrap();
        assert_eq!(r.spec().sample_rate, 16_000);
        assert_eq!(r.spec().channels, 1);
        assert_eq!(r.len(), 16_000);
        assert!(is_noise("[BLANK_AUDIO]"));
        assert!(!is_noise("open notes"));
    }
}
