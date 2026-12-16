//! Local llama.cpp server lifecycle manager, /props & /metrics prober, and streaming SSE client.

pub mod client;
pub mod job;
pub mod manager;
pub mod props;
pub mod schema_sanitizer;
pub mod tooltext;

pub use client::{
    ChatMessage, ChatRequestOptions, ChatToolCall, ChatToolDef, CompletionResult, LlamaClient,
    OpenAiFunctionCall, OpenAiToolCall, StreamAction,
};
pub use job::KillOnCloseJob;
pub use manager::{LlamaManager, build_server_args};
pub use props::{parse_prometheus_metrics, parse_props_json, parse_slots_json};
pub use schema_sanitizer::sanitize_schema;
pub use tooltext::{StreamingTagHoldback, format_tooltext_instructions, parse_text_tool_calls};
