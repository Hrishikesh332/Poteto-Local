//! Hardware profiles and the AMD NPU placement rules.
//!
//! The rules come from Lemonade v2026.50.10 (FastFlowLM v1.0.15):
//!
//! * `flm`, `whispercpp` and `ryzenai-llm` are mutually exclusive on the NPU.
//!   Loading a model from one evicts NPU models from the others.
//! * `flm` can hold 1 ASR model, 1 LLM and 1 embedding model on the NPU at once.
//! * `ryzenai-llm` (`*-NPU` models) and `whispercpp` on the NPU each take the whole NPU.
//! * The NPU is good for short, always-on work (speech, embeddings, routing)
//!   and poor for long agent prompts (a 31K-token prompt took 67 s), so the
//!   planner belongs on the iGPU (llama.cpp Vulkan/ROCm) or a dGPU.
//! * FLM embedding requests should carry one input each.
//! * A named `tool_choice` is treated as `auto` by llama.cpp models.

use serde::{Deserialize, Serialize};

/// Which engine Lemonade will use for a model, inferred from its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// FastFlowLM on the XDNA2 NPU (`*-FLM`).
    Flm,
    /// Ryzen AI OGA NPU engine (`*-NPU`); takes the whole NPU.
    RyzenAiLlm,
    /// whisper.cpp (`Whisper-*`); on the NPU it takes the whole NPU.
    WhisperCpp,
    /// Kokoro TTS (CPU on Windows/Linux, Metal on macOS).
    Kokoro,
    /// llama.cpp and the other GPU/CPU engines.
    Gpu,
    /// A non-Lemonade server (Ollama tags such as `llama3.1:8b`).
    External,
}

pub fn engine_of(model: &str) -> Engine {
    let m = model.trim();
    if m.ends_with("-FLM") {
        Engine::Flm
    } else if m.ends_with("-NPU") {
        Engine::RyzenAiLlm
    } else if m.starts_with("Whisper-") {
        Engine::WhisperCpp
    } else if m.starts_with("kokoro") {
        Engine::Kokoro
    } else if m.contains(':') {
        Engine::External
    } else {
        Engine::Gpu
    }
}

/// FastFlowLM embedding models get one input per request.
pub fn embed_one_at_a_time(model: &str) -> bool {
    engine_of(model) == Engine::Flm
}

/// Hardware profiles. Each maps the agent's jobs to Lemonade model names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    /// Ryzen AI 300/400/Max with an XDNA2 NPU (Windows or Linux).
    /// NPU: speech, embeddings, decision router. iGPU: planner. CPU: Kokoro.
    AmdNpu,
    /// AMD (or other) GPU without a usable NPU, 16–32 GB RAM.
    AmdGpu,
    /// Lemonade on an Apple Silicon Mac (llama.cpp and whisper.cpp on Metal).
    MacLemonade,
    /// Development without Lemonade: Ollama's OpenAI-compatible API.
    /// No speech recognition; speech output uses the OS voice.
    OllamaDev,
}

impl Profile {
    pub fn all() -> &'static [Profile] {
        &[Profile::AmdNpu, Profile::AmdGpu, Profile::MacLemonade, Profile::OllamaDev]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Profile::AmdNpu => "amd-npu",
            Profile::AmdGpu => "amd-gpu",
            Profile::MacLemonade => "mac-lemonade",
            Profile::OllamaDev => "ollama-dev",
        }
    }

    pub fn parse(s: &str) -> Option<Profile> {
        Self::all().iter().copied().find(|p| p.name() == s)
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Profile::OllamaDev => "http://localhost:11434/v1",
            // Lemonade's global service default. Embeddable Lemonade uses the
            // port handsfree starts it on instead.
            _ => "http://localhost:13305/v1",
        }
    }

    pub fn models(&self) -> ModelSet {
        match self {
            Profile::AmdNpu => ModelSet {
                asr: Some("whisper-v3-turbo-FLM".into()),
                embed: Some("embed-gemma-300m-FLM".into()),
                decision: Some("d3-lite-FLM".into()),
                router_llm: None,
                planner: "Gemma-4-26B-A4B-it-GGUF".into(),
                vision: Some("Gemma-4-26B-A4B-it-GGUF".into()),
                tts: Some("kokoro-v1".into()),
                pin: vec![
                    "whisper-v3-turbo-FLM".into(),
                    "embed-gemma-300m-FLM".into(),
                    "d3-lite-FLM".into(),
                ],
            },
            Profile::AmdGpu | Profile::MacLemonade => ModelSet {
                asr: Some("Whisper-Large-v3-Turbo".into()),
                embed: Some("Qwen3-Embedding-0.6B-GGUF".into()),
                decision: Some("Laya-GGUF".into()),
                router_llm: None,
                planner: "Qwen3.5-9B-GGUF".into(),
                vision: Some("Qwen3.5-9B-GGUF".into()),
                tts: Some("kokoro-v1".into()),
                pin: vec!["Qwen3-Embedding-0.6B-GGUF".into()],
            },
            Profile::OllamaDev => ModelSet {
                asr: None,
                embed: Some("nomic-embed-text".into()),
                decision: None,
                router_llm: None,
                planner: "llama3.1:8b".into(),
                vision: Some("qwen2.5vl:3b".into()),
                tts: None,
                pin: vec![],
            },
        }
    }
}

/// The model for each job. `None` turns that job off.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelSet {
    /// Speech-to-text.
    pub asr: Option<String>,
    /// Text embeddings for tool, macro and memory lookup.
    pub embed: Option<String>,
    /// Decision model for the router (`/v1/systemone`).
    pub decision: Option<String>,
    /// Small generative router, used when there is no decision model.
    pub router_llm: Option<String>,
    /// Planner for multi-step requests (tool calling).
    pub planner: String,
    /// Model that can read screenshots and drawings.
    pub vision: Option<String>,
    /// Text-to-speech.
    pub tts: Option<String>,
    /// Models to load and pin at startup so they are never evicted.
    #[serde(default)]
    pub pin: Vec<String>,
}

impl ModelSet {
    fn named(&self) -> Vec<(&'static str, &str)> {
        let mut v = vec![("planner", self.planner.as_str())];
        for (job, m) in [
            ("asr", &self.asr),
            ("embed", &self.embed),
            ("decision", &self.decision),
            ("router_llm", &self.router_llm),
            ("vision", &self.vision),
            ("tts", &self.tts),
        ] {
            if let Some(m) = m {
                v.push((job, m.as_str()));
            }
        }
        v
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum Level {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct Finding {
    pub level: Level,
    pub message: String,
}

fn finding(level: Level, message: impl Into<String>) -> Finding {
    Finding { level, message: message.into() }
}

/// Check a model set against the NPU rules.
pub fn lint(profile: Profile, models: &ModelSet) -> Vec<Finding> {
    let named = models.named();
    let mut out = Vec::new();
    let flm: Vec<_> = named.iter().filter(|(_, m)| engine_of(m) == Engine::Flm).collect();
    let rai: Vec<_> = named.iter().filter(|(_, m)| engine_of(m) == Engine::RyzenAiLlm).collect();

    if !rai.is_empty() && !flm.is_empty() {
        out.push(finding(
            Level::Error,
            format!(
                "{} is a ryzenai-llm model: it takes the whole NPU and evicts the FastFlowLM models ({}). Use a -FLM model or a GPU model instead.",
                rai[0].1,
                flm.iter().map(|(_, m)| *m).collect::<Vec<_>>().join(", ")
            ),
        ));
    }
    if profile == Profile::AmdNpu {
        if let Some(asr) = &models.asr {
            if engine_of(asr) == Engine::WhisperCpp && !flm.is_empty() {
                out.push(finding(
                    Level::Error,
                    format!("{asr} runs on whisper.cpp, which takes the whole NPU and evicts the FastFlowLM models. Use whisper-v3-turbo-FLM."),
                ));
            }
        }
        for (job, m) in [("asr", &models.asr), ("embed", &models.embed), ("decision", &models.decision)] {
            match m {
                Some(m) if engine_of(m) != Engine::Flm => out.push(finding(
                    Level::Info,
                    format!("{job} model {m} is not a FastFlowLM model, so it will not run on the NPU."),
                )),
                None => out.push(finding(Level::Info, format!("no {job} model: that job is off."))),
                _ => {}
            }
        }
    }
    let flm_llms = [&models.decision, &models.router_llm]
        .iter()
        .filter(|m| m.as_deref().map(|m| engine_of(m) == Engine::Flm).unwrap_or(false))
        .count()
        + usize::from(engine_of(&models.planner) == Engine::Flm);
    if flm_llms > 1 {
        out.push(finding(
            Level::Warning,
            "more than one FastFlowLM language model (decision, router or planner): FLM keeps 1 ASR + 1 LLM + 1 embedding model on the NPU, so they may evict each other.",
        ));
    }
    if engine_of(&models.planner) == Engine::Flm {
        out.push(finding(
            Level::Warning,
            format!(
                "planner {} runs on the NPU. Long agent prompts are slow there (67 s for a 31K-token prompt in AMD's GAIA tests); put the planner on the iGPU with a llama.cpp model.",
                models.planner
            ),
        ));
    }
    if models.vision.is_none() {
        out.push(finding(Level::Info, "no vision model: \"describe my screen\" and \"explain this drawing\" are off."));
    }
    if models.asr.is_none() {
        out.push(finding(Level::Info, "no speech-to-text model: use text input, or switch to a Lemonade profile."));
    }
    out.sort_by(|a, b| b.level.cmp(&a.level));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines() {
        assert_eq!(engine_of("whisper-v3-turbo-FLM"), Engine::Flm);
        assert_eq!(engine_of("Whisper-Large-v3-Turbo"), Engine::WhisperCpp);
        assert_eq!(engine_of("Gemma-4-E4B-it-NPU"), Engine::RyzenAiLlm);
        assert_eq!(engine_of("Gemma-4-26B-A4B-it-GGUF"), Engine::Gpu);
        assert_eq!(engine_of("llama3.1:8b"), Engine::External);
        assert!(embed_one_at_a_time("embed-gemma-300m-FLM"));
        assert!(!embed_one_at_a_time("Qwen3-Embedding-0.6B-GGUF"));
    }

    #[test]
    fn default_npu_profile_has_no_errors() {
        let f = lint(Profile::AmdNpu, &Profile::AmdNpu.models());
        assert!(f.iter().all(|x| x.level < Level::Warning), "{f:?}");
    }

    #[test]
    fn whispercpp_with_flm_is_an_error() {
        let mut m = Profile::AmdNpu.models();
        m.asr = Some("Whisper-Large-v3-Turbo".into());
        assert!(lint(Profile::AmdNpu, &m).iter().any(|x| x.level == Level::Error));
    }

    #[test]
    fn ryzenai_with_flm_is_an_error() {
        let mut m = Profile::AmdNpu.models();
        m.planner = "Gemma-4-E4B-it-NPU".into();
        assert!(lint(Profile::AmdNpu, &m).iter().any(|x| x.level == Level::Error));
    }

    #[test]
    fn planner_on_npu_warns() {
        let mut m = Profile::AmdNpu.models();
        m.decision = None;
        m.planner = "qwen3.5-4b-FLM".into();
        let f = lint(Profile::AmdNpu, &m);
        assert!(f.iter().any(|x| x.level == Level::Warning && x.message.contains("planner")));
    }
}
