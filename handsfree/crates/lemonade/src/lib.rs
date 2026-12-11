//! A small Rust client for AMD's Lemonade local AI server.
//!
//! Lemonade serves OpenAI-compatible endpoints on top of several engines
//! (llama.cpp, FastFlowLM for the XDNA2 NPU, whisper.cpp, Kokoro). This crate
//! covers what a voice agent needs:
//!
//! * chat completions with tools and images ([`Lemonade::chat`])
//! * embeddings, honouring FastFlowLM's one-input-per-request limit ([`Lemonade::embed`])
//! * speech-to-text and text-to-speech ([`Lemonade::transcribe`], [`Lemonade::speech`])
//! * decision models through `/v1/systemone` ([`Lemonade::systemone`])
//! * model downloads with progress ([`Lemonade::catalog`], [`Lemonade::pull`])
//! * model loading and pinning ([`Lemonade::load`], [`Lemonade::pin`])
//!
//! [`npu`] encodes the NPU placement rules (which engines can share the NPU)
//! as hardware profiles plus a linter.
//!
//! Because everything is plain OpenAI wire format, the same client also talks
//! to Ollama or any other OpenAI-compatible server for development.

pub mod client;
pub mod npu;
pub mod types;

pub use client::{Lemonade, ServerFlavor, ServerInfo};
pub use types::*;
