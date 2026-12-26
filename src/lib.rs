//! `oms-provider-dialects` — Streaming non-native text tool-calling dialect scanners, prompt
//! adapters, provider wrappers, and runtime thinking capability probing for OMS (Slot 1,
//! RFC-0001 §4.3, §4.4 Slot 1, `R9..R11`, `R19`, `B4`, `B5`, `CS-29`, `CS-34`–`CS-37`).
//!
//! # Supported Dialects
//! - [`DialectKind::Hermes`] (`<tool_call>{"name":...,"arguments":{...}}</tool_call>`)
//! - [`DialectKind::DeepSeek`] (`<｜tool▁calls▁begin｜>...` native tokens and `<｜DSML｜tool_calls>...` / `<|DSML|tool_calls>...` DSML)
//! - [`DialectKind::Qwen`] (Qwen3 JSON `<tool_call>`, Qwen-Coder `<function=...><parameter=...>`, and `<tool_calls>` XML)
//! - [`DialectKind::Kimi`] (`<|tool_calls_section_begin|><|tool_call_begin|>functions.name:0<|tool_call_argument_begin|>...`)
//! - [`DialectKind::Glm`] (`<tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`)
//! - [`DialectKind::Harmony`] (`<|start|>assistant<|channel|>commentary to=functions.name<|message|>...<|call|>`)
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]` across the entire crate.
//! - Zero dependency on `oms-engine` or sibling provider crates (`CS-29`).
//! - Strictly bounded lookahead, header, and tool-body buffers with checked arithmetic (`CS-36`, `CS-37`).
//! - Multi-byte UTF-8 and arbitrary chunk-boundary safety (`feed` & `feed_bytes`).
//! - Checked non-wrapping [`oms_contracts::LogicalCallId`] allocation and fail-closed rejection of
//!   unterminated, duplicate, malformed, or fabricated tool-call batches (`R9..R11`, `B4`, `CS-34`).
//! - Runtime thinking capability probing via [`oms_sdk::Provider`] and DNS-pinned
//!   [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with hardcoded
//!   [`oms_contracts::RedirectPolicy::DenyAll`] and bounded response/timeout caps (`R19`, `B5`).

#![forbid(unsafe_code)]

pub mod dialect;
pub mod error;
pub mod prompt;
pub mod provider;
pub mod scanner;
pub mod schema;
pub mod thinking_probe;

pub use dialect::{
    DEEPSEEK_FORMAT_GUIDE, DialectKind, GLM_FORMAT_GUIDE, HARMONY_FORMAT_GUIDE,
    HERMES_FORMAT_GUIDE, KIMI_FORMAT_GUIDE, QWEN_FORMAT_GUIDE, QwenRenderStyle,
    SHARED_TOOL_PROMPT_HEADER, SHARED_TOOL_PROMPT_MID,
};
pub use error::{DialectError, ProbeError};
pub use prompt::{AdaptedRequestPlan, DialectPromptAdapter, DialectRenderer};
pub use provider::DialectProviderAdapter;
pub use scanner::{
    DEFAULT_MAX_ARGS_PER_CALL, DEFAULT_MAX_CALLS_PER_TURN, DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_JSON_DEPTH, DEFAULT_MAX_JSON_NODES, DEFAULT_MAX_LOOKAHEAD_BYTES,
    DEFAULT_MAX_TOOL_BODY_BYTES, DialectScanEvent, DialectStreamScanner, HARD_MAX_ARGS_PER_CALL,
    HARD_MAX_CALLS_PER_TURN, HARD_MAX_HEADER_BYTES, HARD_MAX_JSON_DEPTH, HARD_MAX_JSON_NODES,
    HARD_MAX_LOOKAHEAD_BYTES, HARD_MAX_TOOL_BODY_BYTES, InbandScanEvent, ScannerConfig,
};
pub use schema::{
    JsonParseLimits, MAX_TOOL_NAME_BYTES, ParameterTypeHint, ParsedJsonCallEnvelope, ToolArgHints,
    ToolSchemaHints, coerce_text_argument, parse_hermes_json_envelope,
    parse_strict_arguments_object, parse_strict_json_value, validate_tool_name,
};
pub use thinking_probe::{
    DEFAULT_DISABLE_MAX_OUTPUT_TOKENS, DEFAULT_ENABLE_MAX_OUTPUT_TOKENS, DEFAULT_MAX_CACHE_ENTRIES,
    DEFAULT_MAX_CONCURRENT_PROBES, DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_PROBE_TIMEOUT_MS,
    DEFAULT_THINKING_PROBE_PROMPT, HARD_MAX_CACHE_ENTRIES, HARD_MAX_CONCURRENT_PROBES,
    HARD_MAX_PROBE_TIMEOUT_MS, HARD_MAX_RESPONSE_BYTES, PinnedHttpProbeTarget, ProbeApiFamily,
    ProbeCacheKey, ProbedThinkingCapability, ProviderProbeTarget, ThinkingCapabilityProber,
    ThinkingDisableAttempt, ThinkingDisableCapability, ThinkingDisableMode,
    ThinkingEnableCapability, ThinkingProbeAttempt, ThinkingProbeConfig, ThinkingProbeFormat,
    ThinkingProber, detect_observed_reasoning,
};
