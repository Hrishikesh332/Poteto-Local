//! `handsfree-hands`: the hands as an MCP server over stdio.
//!
//! Add it to AMD GAIA (or any MCP client) as a stdio server:
//!     command: handsfree-hands   args: ["--max-tier", "T1"]

use anyhow::Result;
use hands::mcp::HandsServer;
use hands::{Hands, Tier};
use rmcp::ServiceExt;

#[tokio::main]
async fn main() -> Result<()> {
    // Logs go to stderr: stdout carries the MCP protocol.
    tracing_subscriber::fmt().with_writer(std::io::stderr).with_env_filter("info").init();
    let mut max_tier = Tier::T1;
    let mut hands = Hands::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max-tier" => {
                let v = args.next().unwrap_or_default();
                max_tier = Tier::parse(&v).ok_or_else(|| anyhow::anyhow!("--max-tier must be T0, T1, T2 or T3"))?;
            }
            "--dry-run" => hands.dry_run = true,
            "--list" => {
                for t in HandsServer::new(Hands::default(), max_tier).tools() {
                    println!("{}\t{}", t.name, t.description.as_deref().unwrap_or(""));
                }
                return Ok(());
            }
            "-h" | "--help" => {
                println!("handsfree-hands [--max-tier T0|T1|T2|T3] [--dry-run] [--list]\nServes the handsfree hands over MCP on stdio.");
                return Ok(());
            }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    if !hands.dry_run {
        hands::host::prewarm();
    }
    tracing::info!("handsfree-hands MCP server on stdio, max tier {:?}", max_tier);
    let service = HandsServer::new(hands, max_tier).serve(rmcp::transport::stdio()).await?;
    service.waiting().await?;
    Ok(())
}
