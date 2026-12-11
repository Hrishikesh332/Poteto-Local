//! MCP server for the hands, so AMD GAIA (or any MCP client) can use them.
//!
//! Tools above `max_tier` are not listed and are refused if called: an MCP
//! client cannot run the voice read-back and on-screen confirmation that the
//! handsfree agent applies to T2/T3 actions, so they stay off by default.

use std::sync::Arc;

use base64::Engine as _;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler};

use crate::{catalog, Hands, Tier};

#[derive(Clone)]
pub struct HandsServer {
    pub hands: Arc<Hands>,
    pub max_tier: Tier,
}

impl HandsServer {
    pub fn new(hands: Hands, max_tier: Tier) -> Self {
        Self { hands: Arc::new(hands), max_tier }
    }

    pub fn tools(&self) -> Vec<Tool> {
        catalog()
            .into_iter()
            .filter(|t| t.tier <= self.max_tier)
            .map(|t| {
                let schema = t.params.as_object().cloned().unwrap_or_default();
                Tool::new(t.name, format!("{} [risk {:?}]", t.description, t.tier), Arc::new(schema))
            })
            .collect()
    }
}

impl ServerHandler for HandsServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("handsfree-hands", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Typed actions that control this computer (apps, keys, buttons, files, volume). \
                 Prefer these over screenshots. Risky actions are not exposed here.",
            )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult { tools: self.tools(), ..Default::default() })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = request.name.to_string();
        let Some(spec) = catalog::find(&name) else {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!("unknown tool {name}"))]).into());
        };
        if spec.tier > self.max_tier {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "{name} is risk {:?} and needs the user's confirmation; it is not allowed over MCP",
                spec.tier
            ))])
            .into());
        }
        let args = serde_json::Value::Object(request.arguments.unwrap_or_default());
        match self.hands.call(&name, &args).await {
            Ok(out) => {
                let mut content = vec![ContentBlock::text(out.text)];
                if let Some(path) = out.image {
                    if let Ok(bytes) = std::fs::read(&path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                        content.push(ContentBlock::image(b64, "image/png"));
                    }
                }
                Ok(CallToolResult::success(content).into())
            }
            Err(e) => Ok(CallToolResult::error(vec![ContentBlock::text(e.to_string())]).into()),
        }
    }
}
