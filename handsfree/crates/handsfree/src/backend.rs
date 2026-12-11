//! Finding the AI server, choosing the model profile, and keeping the
//! always-on models resident.
//!
//! Order: the configured URL, else the installed Lemonade on its default
//! port, else Ollama. The
//! profile follows from what answers: Lemonade listing `-FLM` models means a
//! Ryzen AI NPU, so speech, embeddings and the router go there and the planner
//! stays on the iGPU, as the NPU rules require.

use anyhow::Result;
use lemonade::npu::{lint, Finding, Level, ModelSet, Profile};
use lemonade::{Lemonade, ServerFlavor, ServerInfo};
use serde::Serialize;

use crate::config::Config;

#[derive(Debug, Clone, Serialize, Default)]
pub struct Available {
    pub asr: bool,
    pub embed: bool,
    pub decision: bool,
    pub router_llm: bool,
    pub planner: bool,
    pub vision: bool,
    pub tts: bool,
}

pub struct Backend {
    pub client: Lemonade,
    pub info: Option<ServerInfo>,
    pub profile: Profile,
    pub models: ModelSet,
    pub available: Available,
    pub findings: Vec<Finding>,
    pub error: Option<String>,
    /// The vision model found after startup: Lemonade was still starting, or
    /// the model was downloaded while handsfree ran.
    vision_late: std::sync::RwLock<Option<String>>,
}

#[derive(Serialize)]
pub struct Status<'a> {
    pub server: &'a str,
    pub flavor: Option<&'static str>,
    pub version: Option<&'a str>,
    pub profile: &'static str,
    pub models: &'a ModelSet,
    pub available: &'a Available,
    pub loaded: Vec<&'a str>,
    pub findings: Vec<String>,
    pub error: Option<&'a str>,
}

fn api_key(cfg: &Config) -> Option<String> {
    if cfg.server.api_key_env.is_empty() {
        return None;
    }
    std::env::var(&cfg.server.api_key_env).ok().filter(|k| !k.is_empty())
}

/// True when `url` points at this machine. A Lemonade elsewhere (the AMD
/// box over the tailnet) is never the Mac profile, whatever this machine is.
fn is_local_url(url: &str) -> bool {
    match reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_owned)) {
        Some(h) => {
            let h = h.trim_start_matches('[').trim_end_matches(']');
            h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
        }
        None => true,
    }
}

fn pick_profile(cfg: &Config, url: &str, info: Option<&ServerInfo>) -> Profile {
    if let Some(p) = Profile::parse(&cfg.profile) {
        return p;
    }
    match info {
        Some(i) if matches!(i.flavor, ServerFlavor::Lemonade) => {
            if i.models.iter().any(|m| m.id.ends_with("-FLM")) {
                Profile::AmdNpu
            } else if cfg!(target_os = "macos") && is_local_url(url) {
                Profile::MacLemonade
            } else {
                Profile::AmdGpu
            }
        }
        Some(_) => Profile::OllamaDev,
        None => {
            if cfg!(target_os = "macos") {
                Profile::OllamaDev
            } else {
                Profile::AmdNpu
            }
        }
    }
}

impl Backend {
    pub async fn connect(cfg: &Config) -> Backend {
        let mut error = None;
        let mut candidates: Vec<(String, Option<String>)> = Vec::new();
        let key = api_key(cfg);
        if !cfg.server.base_url.is_empty() {
            candidates.push((cfg.server.base_url.clone(), key));
        } else if let Some(p) = Profile::parse(&cfg.profile) {
            candidates.push((p.default_base_url().to_string(), key));
        } else {
            candidates.push((Profile::AmdNpu.default_base_url().to_string(), key.clone()));
            candidates.push((Profile::OllamaDev.default_base_url().to_string(), key));
        }

        let mut chosen: Option<(Lemonade, ServerInfo)> = None;
        let mut last_err = None;
        for (url, key) in &candidates {
            let c = Lemonade::new(url.clone(), key.clone());
            match c.probe().await {
                Ok(info) => {
                    chosen = Some((c, info));
                    break;
                }
                Err(e) => last_err = Some(format!("{url}: {e:#}")),
            }
        }
        let (client, info) = match chosen {
            Some((c, i)) => (c, Some(i)),
            None => {
                if error.is_none() {
                    error = Some(format!(
                        "no AI server answered ({}). Simple commands still work; for the rest start Lemonade (or Ollama).",
                        last_err.unwrap_or_default()
                    ));
                }
                (Lemonade::new(candidates[0].0.clone(), candidates[0].1.clone()), None)
            }
        };

        let profile = pick_profile(cfg, client.base_url(), info.as_ref());
        let models = cfg.model_set(profile);
        let has = |m: &Option<String>| match (m, &info) {
            (Some(id), Some(i)) => i.has_model(id),
            _ => false,
        };
        let is_lemonade = matches!(info.as_ref().map(|i| &i.flavor), Some(ServerFlavor::Lemonade));
        let available = Available {
            asr: has(&models.asr),
            embed: has(&models.embed),
            decision: is_lemonade && has(&models.decision),
            router_llm: has(&models.router_llm),
            planner: has(&Some(models.planner.clone())),
            vision: has(&models.vision),
            tts: is_lemonade && has(&models.tts),
        };
        let findings = lint(profile, &models);
        Backend { client, info, profile, models, available, findings, error, vision_late: Default::default() }
    }

    /// The vision model to use: `wanted` (e.g. `[babycam] model`), else the
    /// profile's. The startup check is only a first answer: when it found no
    /// vision model, the server is asked again, so a Lemonade that came up
    /// late or a model downloaded since works without restarting handsfree.
    pub async fn vision_model(&self, cfg: &Config, wanted: Option<&str>) -> Result<String> {
        let wanted = wanted.map(str::trim).filter(|w| !w.is_empty());
        if wanted.is_none() {
            if self.available.vision {
                if let Some(m) = &self.models.vision {
                    return Ok(m.clone());
                }
            }
            if let Some(m) = self.vision_late.read().unwrap().clone() {
                return Ok(m);
            }
        } else if let (Some(w), Some(i)) = (wanted, &self.info) {
            if i.has_model(w) {
                return Ok(w.to_string());
            }
        }
        let info = self.client.probe().await.map_err(|_| {
            anyhow::anyhow!("the vision model runs in Lemonade, and no AI server is answering at {}. Start Lemonade and try again", self.client.base_url())
        })?;
        let server = if matches!(info.flavor, ServerFlavor::Lemonade) { "Lemonade" } else { "the AI server" };
        if let Some(w) = wanted {
            return if info.has_model(w) {
                Ok(w.to_string())
            } else {
                anyhow::bail!("{server} doesn't have the vision model {w}. Run handsfree setup, or choose another under Settings, Models")
            };
        }
        // The startup choice first, then the one for the profile this server
        // calls for (startup may have guessed the profile with no server up).
        let fresh = cfg.model_set(pick_profile(cfg, self.client.base_url(), Some(&info))).vision;
        let names: Vec<String> = [self.models.vision.clone(), fresh].into_iter().flatten().collect();
        match names.iter().find(|m| info.has_model(m)) {
            Some(m) => {
                *self.vision_late.write().unwrap() = Some(m.clone());
                Ok(m.clone())
            }
            None => match names.first() {
                Some(m) => anyhow::bail!("{server} doesn't have the vision model {m}. Run handsfree setup, or choose another under Settings, Models"),
                None => anyhow::bail!("there is no vision model. Pick one under Settings, Models (Lemonade: Gemma-4-26B-A4B-it-GGUF or Qwen3.5-9B-GGUF)"),
            },
        }
    }

    pub fn is_lemonade(&self) -> bool {
        matches!(self.info.as_ref().map(|i| &i.flavor), Some(ServerFlavor::Lemonade))
    }

    /// Load and pin the always-on models so they never get swapped out
    /// mid-sentence. Only models already downloaded are loaded: nothing is
    /// downloaded without the user asking.
    pub async fn pin_models(&self) -> Vec<String> {
        let mut notes = Vec::new();
        if !self.is_lemonade() {
            return notes;
        }
        let Some(info) = &self.info else { return notes };
        for m in &self.models.pin {
            let downloaded = info.models.iter().find(|x| &x.id == m).and_then(|x| x.downloaded).unwrap_or(false);
            if !downloaded {
                notes.push(format!("{m} is not downloaded; run `handsfree setup` to download it"));
                continue;
            }
            match self.client.load(m, true).await {
                Ok(()) => notes.push(format!("{m} loaded and pinned")),
                Err(e) => notes.push(format!("{m}: {e:#}")),
            }
        }
        notes
    }

    pub fn status(&self) -> Status<'_> {
        Status {
            server: self.client.base_url(),
            flavor: self.info.as_ref().map(|i| match i.flavor {
                ServerFlavor::Lemonade => "lemonade",
                ServerFlavor::OpenAiCompatible => "openai-compatible",
            }),
            version: self.info.as_ref().and_then(|i| i.version.as_deref()),
            profile: self.profile.name(),
            models: &self.models,
            available: &self.available,
            loaded: self.info.as_ref().map(|i| i.loaded.iter().map(String::as_str).collect()).unwrap_or_default(),
            findings: self
                .findings
                .iter()
                .map(|f| format!("{}: {}", match f.level { Level::Error => "error", Level::Warning => "warning", Level::Info => "info" }, f.message))
                .collect(),
            error: self.error.as_deref(),
        }
    }

    /// Text embeddings (cached in memory by the caller).
    pub async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let model = self.models.embed.as_deref().ok_or_else(|| anyhow::anyhow!("no embedding model"))?;
        self.client.embed(model, inputs).await
    }
}

#[cfg(test)]
mod remote_tests {
    use super::is_local_url;

    #[test]
    fn local_and_remote_urls() {
        assert!(is_local_url("http://localhost:13305/v1"));
        assert!(is_local_url("http://127.0.0.1:13305/v1"));
        assert!(is_local_url("http://[::1]:13305/v1"));
        assert!(!is_local_url("http://100.101.141.69:13305/v1"));
        assert!(!is_local_url("https://amd-admin-dell-pro-max-16-mc16255.tailfe1be8.ts.net/v1"));
    }
}
