//! Shared domain types, configuration, events, telemetry, and UI bridge contracts.

pub mod config;
pub mod events;
pub mod fsutil;
pub mod telemetry;
pub mod ui_bridge;

pub use config::*;
pub use events::*;
pub use telemetry::*;
pub use ui_bridge::*;
