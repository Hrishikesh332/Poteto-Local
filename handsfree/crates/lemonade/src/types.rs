//! OpenAI wire types, trimmed to what the agent uses.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatMessage {
    pub role: String,
    /// A string, or an array of content parts (text and `image_url`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self { role: "system".into(), content: Some(Value::String(text.into())), ..Default::default() }
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self { role: "user".into(), content: Some(Value::String(text.into())), ..Default::default() }
    }
    pub fn assistant(text: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: Some(Value::String(text.into())), ..Default::default() }
    }
    /// A user turn with text plus one image (PNG/JPEG bytes as a data URL).
    pub fn user_with_image(text: impl Into<String>, data_url: impl Into<String>) -> Self {
        let parts = serde_json::json!([
            {"type": "text", "text": text.into()},
            {"type": "image_url", "image_url": {"url": data_url.into()}}
        ]);
        Self { role: "user".into(), content: Some(parts), ..Default::default() }
    }
    pub fn tool_result(call_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(Value::String(text.into())),
            tool_call_id: Some(call_id.into()),
            ..Default::default()
        }
    }
    /// The message text, if the content is a plain string.
    pub fn text(&self) -> Option<&str> {
        self.content.as_ref().and_then(|v| v.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_fn")]
    pub kind: String,
    pub function: FunctionCall,
}

fn default_fn() -> String {
    "function".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON text, as OpenAI sends it. Some servers send an object instead;
    /// [`FunctionCall::args`] accepts both.
    #[serde(default)]
    pub arguments: Value,
}

impl FunctionCall {
    pub fn args(&self) -> serde_json::Result<Value> {
        match &self.arguments {
            Value::String(s) if s.trim().is_empty() => Ok(Value::Object(Default::default())),
            Value::String(s) => serde_json::from_str(s),
            Value::Null => Ok(Value::Object(Default::default())),
            other => Ok(other.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    /// `auto`, `none` or `required`. Never a named function: Lemonade's
    /// llama.cpp models treat a named `tool_choice` as `auto`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Lemonade extension: `false` turns off reasoning for thinking models,
    /// which keeps voice replies fast.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    pub stream: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatResponse {
    #[serde(default)]
    pub choices: Vec<Choice>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Choice {
    pub message: ChatMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

impl ChatResponse {
    pub fn first(&self) -> Option<&ChatMessage> {
        self.choices.first().map(|c| &c.message)
    }
}

/// An entry from `GET /v1/models`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub recipe: Option<String>,
    #[serde(default)]
    pub downloaded: Option<bool>,
    /// Download size in GB, when Lemonade knows it.
    #[serde(default)]
    pub size: Option<f64>,
}

/// One `progress` event from a streamed `POST /v1/pull`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct PullProgress {
    pub file: String,
    pub file_index: u64,
    pub total_files: u64,
    pub bytes_downloaded: u64,
    pub bytes_total: u64,
    pub total_download_size: u64,
    pub percent: f64,
}

/// One answer from a decision model on `/v1/systemone`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DecisionAnswer {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub choice: Option<String>,
    #[serde(default)]
    pub probabilities: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    pub confidence: Option<f64>,
    /// For `noul` questions: probability the answer is true.
    #[serde(default)]
    pub noul: Option<f64>,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemOneResponse {
    #[serde(default)]
    pub model: String,
    pub answers: std::collections::BTreeMap<String, DecisionAnswer>,
}
