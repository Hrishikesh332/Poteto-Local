//! HTTP client for Lemonade (and other OpenAI-compatible servers).

use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::npu;
use crate::types::*;

/// Which kind of server answered the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ServerFlavor {
    /// Lemonade: has `/v1/health`, labels, `/v1/systemone`, pinning, ASR, TTS.
    Lemonade,
    /// Any other OpenAI-compatible server (Ollama, LM Studio, llama-server).
    OpenAiCompatible,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ServerInfo {
    pub flavor: ServerFlavor,
    pub version: Option<String>,
    pub loaded: Vec<String>,
    pub models: Vec<ModelInfo>,
}

impl ServerInfo {
    pub fn has_model(&self, id: &str) -> bool {
        self.models.iter().any(|m| m.id == id || m.id.trim_end_matches(":latest") == id)
    }
}

#[derive(Clone)]
pub struct Lemonade {
    base: String,
    api_key: Option<String>,
    admin_key: Option<String>,
    http: reqwest::Client,
}

impl std::fmt::Debug for Lemonade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lemonade").field("base", &self.base).finish_non_exhaustive()
    }
}

impl Lemonade {
    /// `base_url` should end in `/v1`, e.g. `http://localhost:13305/v1`.
    /// Never hard-code the port: Lemonade's default changed between versions,
    /// and Embeddable Lemonade runs on whatever port your app chooses.
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let base = base_url.into().trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            // Model loads can take minutes on first use.
            .timeout(Duration::from_secs(600))
            .build()
            .expect("reqwest client");
        Self { base, api_key, admin_key: None, http }
    }

    /// Key for `/internal/*` routes when `LEMONADE_ADMIN_API_KEY` is set.
    pub fn with_admin_key(mut self, key: Option<String>) -> Self {
        self.admin_key = key;
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    /// Server root without the trailing `/v1` (for `/internal/*`).
    fn root(&self) -> &str {
        self.base.strip_suffix("/v1").unwrap_or(&self.base)
    }

    fn auth(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(k) => rb.bearer_auth(k),
            None => rb,
        }
    }

    async fn check(resp: reqwest::Response, what: &str) -> Result<reqwest::Response> {
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let body = resp.text().await.unwrap_or_default();
        let hint = match status.as_u16() {
            401 => " (wrong or missing API key)",
            404 if body.contains("model_not_supported") => " (model is filtered out on this hardware, e.g. an NPU model without an NPU)",
            404 => " (model or route not found: run `handsfree doctor`)",
            409 if body.contains("router_residency_conflict") => " (NPU slot conflict: a router needs the NPU)",
            409 if body.contains("slots_pinned_error") => " (every slot of this model type is pinned)",
            501 => " (this model cannot serve this endpoint)",
            _ => "",
        };
        bail!("{what} failed: HTTP {status}{hint}: {}", truncate(&body, 400))
    }

    /// Discover the server type and its models.
    pub async fn probe(&self) -> Result<ServerInfo> {
        let mut flavor = ServerFlavor::OpenAiCompatible;
        let mut version = None;
        let mut loaded = Vec::new();
        if let Ok(resp) = self
            .auth(self.http.get(format!("{}/health", self.base)))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<Value>().await {
                    if v.get("status").is_some() {
                        flavor = ServerFlavor::Lemonade;
                        version = v.get("version").and_then(|s| s.as_str()).map(String::from);
                        if let Some(all) = v.get("all_models_loaded").and_then(|a| a.as_array()) {
                            loaded = all
                                .iter()
                                .filter_map(|m| m.get("model_name").and_then(|n| n.as_str()))
                                .map(String::from)
                                .collect();
                        }
                    }
                }
            }
        }
        let resp = self
            .auth(self.http.get(format!("{}/models", self.base)))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .with_context(|| format!("cannot reach the model server at {}", self.base))?;
        let resp = Self::check(resp, "list models").await?;
        let v: Value = resp.json().await?;
        let models: Vec<ModelInfo> = serde_json::from_value(v.get("data").cloned().unwrap_or(json!([])))
            .unwrap_or_default();
        Ok(ServerInfo { flavor, version, loaded, models })
    }

    pub async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let resp = self
            .auth(self.http.post(format!("{}/chat/completions", self.base)))
            .json(req)
            .send()
            .await
            .context("chat request")?;
        let resp = Self::check(resp, &format!("chat with {}", req.model)).await?;
        resp.json().await.context("chat response JSON")
    }

    /// Embed texts. FastFlowLM (`*-FLM`) embedding models are sent one input
    /// per request, because Lemonade's own tests mark FLM batch embeddings as
    /// unsupported; llama.cpp and other servers get a single batched request.
    pub async fn embed(&self, model: &str, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        if npu::embed_one_at_a_time(model) {
            let mut out = Vec::with_capacity(inputs.len());
            for text in inputs {
                out.extend(self.embed_request(model, json!(text)).await?);
            }
            Ok(out)
        } else {
            self.embed_request(model, json!(inputs)).await
        }
    }

    async fn embed_request(&self, model: &str, input: Value) -> Result<Vec<Vec<f32>>> {
        let body = json!({"model": model, "input": input, "encoding_format": "float"});
        let resp = self
            .auth(self.http.post(format!("{}/embeddings", self.base)))
            .json(&body)
            .send()
            .await
            .context("embeddings request")?;
        let resp = Self::check(resp, &format!("embed with {model}")).await?;
        let v: Value = resp.json().await?;
        let mut rows: Vec<(usize, Vec<f32>)> = v
            .get("data")
            .and_then(|d| d.as_array())
            .ok_or_else(|| anyhow!("embeddings response has no data"))?
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let idx = item.get("index").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(i);
                let vec = item
                    .get("embedding")
                    .and_then(|e| e.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect())
                    .unwrap_or_default();
                (idx, vec)
            })
            .collect();
        rows.sort_by_key(|(i, _)| *i);
        Ok(rows.into_iter().map(|(_, v)| v).collect())
    }

    /// Speech-to-text from 16 kHz mono WAV bytes.
    pub async fn transcribe(&self, model: &str, wav: Vec<u8>, language: Option<&str>) -> Result<String> {
        let part = reqwest::multipart::Part::bytes(wav).file_name("speech.wav").mime_str("audio/wav")?;
        let mut form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("model", model.to_string())
            .text("response_format", "json");
        if let Some(lang) = language {
            form = form.text("language", lang.to_string());
        }
        let resp = self
            .auth(self.http.post(format!("{}/audio/transcriptions", self.base)))
            .multipart(form)
            .send()
            .await
            .context("transcription request")?;
        let resp = Self::check(resp, &format!("transcribe with {model}")).await?;
        let v: Value = resp.json().await?;
        Ok(v.get("text").and_then(|t| t.as_str()).unwrap_or_default().trim().to_string())
    }

    /// Text-to-speech. Returns WAV bytes.
    pub async fn speech(&self, model: &str, text: &str, voice: &str, speed: f32) -> Result<Vec<u8>> {
        let mut body = json!({"model": model, "input": text, "response_format": "wav", "speed": speed});
        if !voice.is_empty() {
            body["voice"] = json!(voice);
        }
        let resp = self
            .auth(self.http.post(format!("{}/audio/speech", self.base)))
            .json(&body)
            .send()
            .await
            .context("speech request")?;
        let resp = Self::check(resp, &format!("speak with {model}")).await?;
        Ok(resp.bytes().await?.to_vec())
    }

    /// Ask a decision model typed questions (`choice`, `score`, `noul`)
    /// about `state`, without generating text. Experimental in Lemonade.
    pub async fn systemone(&self, model: &str, state: &str, questions: Value) -> Result<SystemOneResponse> {
        let body = json!({"model": model, "state": state, "questions": questions});
        let resp = self
            .auth(self.http.post(format!("{}/systemone", self.base)))
            .json(&body)
            .send()
            .await
            .context("systemone request")?;
        let resp = Self::check(resp, &format!("decide with {model}")).await?;
        resp.json().await.context("systemone response JSON")
    }

    /// Load a model, optionally pinning it so LRU eviction skips it.
    pub async fn load(&self, model: &str, pinned: bool) -> Result<()> {
        let resp = self
            .auth(self.http.post(format!("{}/load", self.base)))
            .json(&json!({"model_name": model, "pinned": pinned}))
            .send()
            .await
            .context("load request")?;
        Self::check(resp, &format!("load {model}")).await.map(|_| ())
    }

    /// Every model this Lemonade can install, downloaded or not
    /// (`GET /v1/models?show_all=true`).
    pub async fn catalog(&self) -> Result<Vec<ModelInfo>> {
        let resp = self
            .auth(self.http.get(format!("{}/models", self.base)).query(&[("show_all", "true")]))
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .with_context(|| format!("cannot reach the model server at {}", self.base))?;
        let resp = Self::check(resp, "list the model catalog").await?;
        let v: Value = resp.json().await?;
        Ok(serde_json::from_value(v.get("data").cloned().unwrap_or(json!([]))).unwrap_or_default())
    }

    /// Download a model from Lemonade's registry (`POST /v1/pull`), calling
    /// `on_progress` for each streamed progress event. Returns once the
    /// download is complete. Dropping the future cancels the download.
    pub async fn pull(&self, model: &str, mut on_progress: impl FnMut(&PullProgress)) -> Result<()> {
        use futures::StreamExt;
        let resp = self
            .auth(self.http.post(format!("{}/pull", self.base)))
            .json(&json!({"model_name": model, "stream": true}))
            // Downloads run to many gigabytes: allow far longer than the
            // client's usual limit.
            .timeout(Duration::from_secs(24 * 3600))
            .send()
            .await
            .context("pull request")?;
        let resp = Self::check(resp, &format!("download {model}")).await?;
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk.context("download stream")?));
            while let Some((block, rest)) = split_sse_block(&buf) {
                let (event, data) = parse_sse_block(&block);
                buf = rest;
                match event.as_str() {
                    "progress" => {
                        if let Ok(p) = serde_json::from_str::<PullProgress>(&data) {
                            on_progress(&p);
                        }
                    }
                    "complete" => return Ok(()),
                    "error" => {
                        let msg = serde_json::from_str::<Value>(&data)
                            .ok()
                            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
                            .unwrap_or(data);
                        bail!("download {model} failed: {msg}");
                    }
                    _ => {}
                }
            }
        }
        bail!("download {model} ended before it completed")
    }

    /// Pin or unpin an already loaded model (`/internal/pin`).
    pub async fn pin(&self, model: &str, pinned: bool) -> Result<()> {
        let mut rb = self.http.post(format!("{}/internal/pin", self.root()));
        rb = match self.admin_key.as_ref().or(self.api_key.as_ref()) {
            Some(k) => rb.bearer_auth(k),
            None => rb,
        };
        let resp = rb.json(&json!({"model_name": model, "pinned": pinned})).send().await?;
        Self::check(resp, &format!("pin {model}")).await.map(|_| ())
    }
}

/// Take the first complete server-sent-events block (ended by a blank line)
/// off `buf`, returning it and the rest.
fn split_sse_block(buf: &str) -> Option<(String, String)> {
    let normalized = buf.replace("\r\n", "\n");
    let end = normalized.find("\n\n")?;
    Some((normalized[..end].to_string(), normalized[end + 2..].to_string()))
}

/// The `event:` name (default `message`) and joined `data:` lines of one block.
fn parse_sse_block(block: &str) -> (String, String) {
    let mut event = "message".to_string();
    let mut data = Vec::new();
    for line in block.lines() {
        if let Some(v) = line.strip_prefix("event:") {
            event = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("data:") {
            data.push(v.strip_prefix(' ').unwrap_or(v).to_string());
        }
    }
    (event, data.join("\n"))
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_blocks_split_and_parse() {
        let raw = "event: progress\r\ndata: {\"file\": \"a.gguf\", \"percent\": 50}\r\n\r\nevent: complete\ndata: {}\n\npartial";
        let (b1, rest) = split_sse_block(raw).unwrap();
        let (e1, d1) = parse_sse_block(&b1);
        assert_eq!(e1, "progress");
        let p: PullProgress = serde_json::from_str(&d1).unwrap();
        assert_eq!(p.file, "a.gguf");
        assert_eq!(p.percent, 50.0);
        let (b2, rest) = split_sse_block(&rest).unwrap();
        assert_eq!(parse_sse_block(&b2).0, "complete");
        assert_eq!(rest, "partial");
        assert!(split_sse_block(&rest).is_none());
    }

    #[test]
    fn sse_error_event() {
        let (e, d) = parse_sse_block("event: error\ndata: {\"error\": \"no space\"}");
        assert_eq!(e, "error");
        assert!(d.contains("no space"));
    }
}
