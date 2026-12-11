//! handsfree: a local voice agent that controls the computer.
//!
//! Ears (`voice`) -> Brain (`agent`: grammar, router, planner, policy,
//! `memory`) -> Hands (the `hands` crate, also served over MCP) -> Mouth
//! (`speech`), with the toolkit, display and settings pages in `web` and the edge
//! glow and floating button in `overlay`. Models run in AMD Lemonade (`backend`).
pub mod agent;
pub mod babycam;
pub mod backend;
pub mod bus;
pub mod config;
pub mod explain;
pub mod browse;
pub mod gate;
pub mod overlay;
pub mod grammar;
pub mod lang;
pub mod receipt;
pub mod workspace;
pub mod memory;
pub mod speech;
pub mod talkkey;
pub mod term;
pub mod tools;
pub mod voice;
pub mod web;
