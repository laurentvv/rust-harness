//! Local robigusd inference server lifecycle manager, catalog & status prober, and streaming SSE client.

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
pub use props::{apply_status_metrics, parse_models_json};
pub use schema_sanitizer::sanitize_schema;
pub use tooltext::{StreamingTagHoldback, format_tooltext_instructions, parse_text_tool_calls};
