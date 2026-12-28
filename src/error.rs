//! Typed error enums for dialect scanning, prompt adaptation, and runtime thinking probes.

use std::net::SocketAddr;

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::LogicalCallIdsExhausted;
use oms_sdk::SdkError;
use thiserror::Error;

use crate::dialect::DialectKind;

/// Error returned while configuring, scanning, or validating non-native tool-calling dialects.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DialectError {
    /// Scanner or adapter configuration failed validation.
    #[error("invalid dialect configuration for `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    /// Raw input bytes did not form valid UTF-8.
    #[error("invalid UTF-8 in dialect stream: {detail}")]
    InvalidUtf8 { detail: String },

    /// A lookahead, header, or tool-body buffer exceeded its configured byte cap.
    #[error("{dialect} {context} buffer limit exceeded: {actual} bytes exceeds cap of {limit}")]
    BufferLimitExceeded {
        dialect: DialectKind,
        context: &'static str,
        limit: usize,
        actual: usize,
    },

    /// A turn attempted to emit more tool calls than the configured per-turn cap.
    #[error("{dialect} batch call limit exceeded: {actual} exceeds cap of {limit}")]
    BatchLimitExceeded {
        dialect: DialectKind,
        limit: usize,
        actual: usize,
    },

    /// A tag-based tool call supplied more arguments than the configured per-call cap.
    #[error("{dialect} tool `{tool_name}` argument count {actual} exceeds cap of {limit}")]
    ArgumentLimitExceeded {
        dialect: DialectKind,
        tool_name: String,
        limit: usize,
        actual: usize,
    },

    /// JSON argument parsing exceeded its nesting depth or node count bound.
    #[error("{dialect} JSON {context} limit exceeded (cap {limit})")]
    JsonLimitExceeded {
        dialect: DialectKind,
        context: &'static str,
        limit: usize,
    },

    /// Checked monotonic `LogicalCallId` allocator reached `u64::MAX`.
    #[error(transparent)]
    LogicalCallIdExhausted(#[from] LogicalCallIdsExhausted),

    /// Tool call name was empty, oversized, or contained illegal characters.
    #[error("{dialect} invalid tool name `{name}`: {reason}")]
    InvalidToolName {
        dialect: DialectKind,
        name: String,
        reason: &'static str,
    },

    /// Tool call targeted a function name absent from the configured tool allow-list.
    #[error("{dialect} unknown tool `{name}` not present in active tool catalog")]
    UnknownTool { dialect: DialectKind, name: String },

    /// Native provider call identifier failed `ProviderCallId` contract validation.
    #[error("{dialect} invalid native call id `{native_id}`: {source}")]
    InvalidNativeCallId {
        dialect: DialectKind,
        native_id: String,
        #[source]
        source: ContractError,
    },

    /// Two tool calls in the same turn batch claimed the same native call identifier.
    #[error(
        "{dialect} duplicate native call id `{native_id}` between {first_logical_id} and {duplicate_logical_id}"
    )]
    DuplicateNativeCallId {
        dialect: DialectKind,
        native_id: String,
        first_logical_id: LogicalCallId,
        duplicate_logical_id: LogicalCallId,
    },

    /// Stream ended before a tool or channel header terminated.
    #[error("{dialect} unterminated header at end of stream: {detail}")]
    UnterminatedHeader {
        dialect: DialectKind,
        detail: &'static str,
    },

    /// Stream ended with an open tool-call envelope that never closed.
    #[error("{dialect} unterminated tool call at end of stream: {detail}")]
    UnterminatedToolCall {
        dialect: DialectKind,
        detail: &'static str,
    },

    /// A closing markup tag appeared outside any matching open envelope.
    #[error("{dialect} unexpected closing tag `{tag}` outside open tool call")]
    UnexpectedClosingTag { dialect: DialectKind, tag: String },

    /// Tool-call syntax or envelope structure was malformed.
    #[error("{dialect} malformed tool call: {detail}")]
    MalformedToolCall {
        dialect: DialectKind,
        detail: String,
    },

    /// Tool-call argument payload could not be decoded into a valid JSON object.
    #[error("{dialect} malformed arguments for tool `{tool_name}`: {detail}")]
    MalformedToolArguments {
        dialect: DialectKind,
        tool_name: String,
        detail: String,
    },

    /// Tool call or batch was ambiguous (duplicate keys, trailing tokens, illegal nesting).
    #[error("{dialect} ambiguous tool call: {detail}")]
    AmbiguousToolCall {
        dialect: DialectKind,
        detail: String,
    },

    /// Model attempted to emit a fabricated tool-response marker in assistant output.
    #[error("{dialect} fabricated tool result marker `{marker}` detected in assistant output")]
    FabricatedToolResult {
        dialect: DialectKind,
        marker: String,
    },

    /// Upstream provider emitted both native tool calls and in-band dialect calls in one turn.
    #[error("{dialect} ambiguous turn mixed native and in-band tool calls")]
    AmbiguousMixedToolChannels { dialect: DialectKind },

    /// Scanner already failed closed earlier in the stream and refuses further input.
    #[error("{dialect} scanner is poisoned after a prior fail-closed error")]
    ScannerPoisoned { dialect: DialectKind },

    /// Checked integer arithmetic overflowed while updating scanner counters.
    #[error("checked arithmetic overflow in {context}")]
    ArithmeticOverflow { context: &'static str },
}

impl From<DialectError> for SdkError {
    fn from(error: DialectError) -> Self {
        match error {
            DialectError::LogicalCallIdExhausted(inner) => Self::Internal(inner.to_string()),
            other => Self::InvalidArgument(other.to_string()),
        }
    }
}

/// Error returned while configuring or executing a runtime thinking capability probe.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProbeError {
    /// Probe configuration failed validation.
    #[error("invalid thinking probe configuration for `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    /// Endpoint URL was malformed, lacked a host, or embedded credentials.
    #[error("invalid thinking probe endpoint `{url}`: {reason}")]
    InvalidEndpoint { url: String, reason: String },

    /// DNS-pinned HTTP probe was invoked without any pre-validated socket addresses.
    #[error("thinking probe endpoint `{url}` requires at least one pinned socket address")]
    MissingPinnedAddresses { url: String },

    /// A pinned socket address violated SSRF / IP routing boundaries.
    #[error("thinking probe endpoint `{url}` disallowed pinned address {addr}: {reason}")]
    DisallowedPinnedAddress {
        url: String,
        addr: SocketAddr,
        reason: &'static str,
    },

    /// Non-loopback endpoint attempted to use plaintext HTTP instead of HTTPS.
    #[error("thinking probe endpoint `{url}` must use https for non-loopback hosts")]
    InsecureEndpoint { url: String },

    /// Extra HTTP header attempted to inject a forbidden credential or control character.
    #[error("forbidden thinking probe header `{header}`: {reason}")]
    ForbiddenHeader {
        header: String,
        reason: &'static str,
    },

    /// Broker response reported a redirect despite `RedirectPolicy::DenyAll`.
    #[error("thinking probe endpoint `{url}` redirected {redirect_count} time(s) under DenyAll")]
    RedirectObserved { url: String, redirect_count: u8 },

    /// Probe HTTP response body or provider output exceeded its configured byte ceiling.
    #[error("thinking probe response size {actual} bytes exceeds cap of {limit} bytes")]
    ResponseTooLarge { limit: usize, actual: usize },

    /// Probe attempt exceeded its configured deadline.
    #[error("thinking probe timed out after {timeout_ms} ms")]
    Timeout { timeout_ms: u64 },

    /// Serializing the JSON probe payload failed.
    #[error("failed to serialize thinking probe payload: {0}")]
    SerializeRequest(String),

    /// Response body was not valid bounded JSON.
    #[error("thinking probe returned invalid JSON response: {detail}")]
    InvalidResponseJson { detail: String },

    /// Underlying HTTP credential broker or provider trait call failed.
    #[error("thinking probe transport failure: {0}")]
    BrokerFailure(#[from] SdkError),

    /// Checked arithmetic overflowed while updating probe counters.
    #[error("checked arithmetic overflow in {context}")]
    ArithmeticOverflow { context: &'static str },
}

impl From<ProbeError> for SdkError {
    fn from(error: ProbeError) -> Self {
        match error {
            ProbeError::BrokerFailure(sdk_error) => sdk_error,
            ProbeError::Timeout { timeout_ms } => {
                Self::TimedOut(format!("thinking probe timed out after {timeout_ms} ms"))
            }
            ProbeError::MissingPinnedAddresses { .. }
            | ProbeError::DisallowedPinnedAddress { .. }
            | ProbeError::InsecureEndpoint { .. }
            | ProbeError::ForbiddenHeader { .. }
            | ProbeError::RedirectObserved { .. } => Self::CapabilityDenied(error.to_string()),
            other => Self::InvalidArgument(other.to_string()),
        }
    }
}
