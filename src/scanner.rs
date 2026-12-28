//! Unified bounded-lookahead, UTF-8-safe streaming scanner across all six tool-calling dialects
//! (`R9..R11`, `B4`, `CS-34`, `CS-35`, `CS-36`, `CS-37`).

mod deepseek;
mod glm;
mod harmony;
mod hermes;
mod incremental;
mod kimi;
#[cfg(test)]
mod linear_work_tests;
mod qwen;
mod util;

use std::{collections::BTreeMap, sync::Arc};

use oms_contracts::{LogicalCallId, ProviderCallId, ToolCallSpec, ToolDescriptor};
use oms_provider_support::LogicalCallIdAllocator;

#[cfg(test)]
use self::incremental::ScanWorkStats;
use self::{
    deepseek::DeepSeekScanner, glm::GlmScanner, harmony::HarmonyScanner, hermes::HermesScanner,
    kimi::KimiScanner, qwen::QwenScanner,
};
pub(crate) use self::{
    deepseek::{
        DEEPSEEK_ASSISTANT, DEEPSEEK_BOS, DEEPSEEK_EOS, DEEPSEEK_TOOL_CALL_BEGIN,
        DEEPSEEK_TOOL_CALL_END, DEEPSEEK_TOOL_CALLS_BEGIN, DEEPSEEK_TOOL_CALLS_END,
        DEEPSEEK_TOOL_OUTPUT_BEGIN, DEEPSEEK_TOOL_OUTPUT_END, DEEPSEEK_TOOL_SEPARATOR,
        DEEPSEEK_USER,
    },
    harmony::{HARMONY_CALL, HARMONY_CHANNEL, HARMONY_END, HARMONY_MESSAGE, HARMONY_START},
    kimi::{KIMI_ARG_BEGIN, KIMI_CALL_BEGIN, KIMI_CALL_END, KIMI_SECTION_BEGIN, KIMI_SECTION_END},
};
use crate::{
    dialect::DialectKind,
    error::DialectError,
    schema::{JsonParseLimits, ToolSchemaHints, validate_tool_name},
};

/// Default outside-of-tool-call lookahead holdback cap in bytes (`CS-37`).
pub const DEFAULT_MAX_LOOKAHEAD_BYTES: usize = 256;
/// Hard upper bound for lookahead holdback cap in bytes (`CS-37`).
pub const HARD_MAX_LOOKAHEAD_BYTES: usize = 4_096;
/// Default byte cap for a single tool call body (`CS-37`).
pub const DEFAULT_MAX_TOOL_BODY_BYTES: usize = 262_144;
/// Hard upper bound for a single tool call body in bytes (`CS-37`).
pub const HARD_MAX_TOOL_BODY_BYTES: usize = 4_194_304;
/// Default byte cap for a single tool/channel header (`CS-37`).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 1_024;
/// Hard upper bound for a single tool/channel header in bytes (`CS-37`).
pub const HARD_MAX_HEADER_BYTES: usize = 8_192;
/// Default maximum number of tool calls permitted in a single turn batch (`CS-37`).
pub const DEFAULT_MAX_CALLS_PER_TURN: usize = 64;
/// Hard upper bound for tool calls per turn (`CS-37`).
pub const HARD_MAX_CALLS_PER_TURN: usize = 512;
/// Default maximum parameters per XML/GLM/DSML tool call (`CS-37`).
pub const DEFAULT_MAX_ARGS_PER_CALL: usize = 128;
/// Hard upper bound for parameters per call (`CS-37`).
pub const HARD_MAX_ARGS_PER_CALL: usize = 1_024;
/// Default maximum JSON nesting depth for parsed arguments (`CS-37`).
pub const DEFAULT_MAX_JSON_DEPTH: usize = 32;
/// Hard upper bound for JSON nesting depth (`CS-37`).
pub const HARD_MAX_JSON_DEPTH: usize = 64;
/// Default maximum JSON nodes parsed in one tool call (`CS-37`).
pub const DEFAULT_MAX_JSON_NODES: usize = 4_096;
/// Hard upper bound for JSON nodes per call (`CS-37`).
pub const HARD_MAX_JSON_NODES: usize = 65_536;

/// Bounded per-step ingest slice ceiling when feeding large chunks (`CS-37`).
const MAX_INGEST_STEP_BYTES: usize = 4_096;

/// Streaming event emitted by [`DialectStreamScanner::feed`], [`DialectStreamScanner::feed_bytes`],
/// and [`DialectStreamScanner::finish`].
#[derive(Debug, Clone, PartialEq)]
pub enum DialectScanEvent {
    /// User-visible assistant prose outside tool-call and reasoning markup.
    TextDelta(String),
    /// Reasoning/thinking text extracted from `<think>...</think>` or Harmony `analysis`.
    ReasoningDelta(String),
    /// Emitted once a tool call's complete validated name has been observed.
    ToolCallStarted {
        logical_call_id: LogicalCallId,
        provider_call_id: Option<ProviderCallId>,
        tool_name: String,
    },
    /// Streaming parameter value delta emitted by tag-based dialects (`DeepSeek` DSML, `Glm`).
    ToolArgumentDelta {
        logical_call_id: LogicalCallId,
        tool_name: String,
        key: String,
        delta: String,
    },
    /// Emitted when a tool call closes and passes schema, correlation, and JSON validation.
    ToolCallCompleted {
        call: ToolCallSpec,
        raw_block: String,
    },
}

/// Type alias matching the `InbandScanEvent` naming convention.
pub type InbandScanEvent = DialectScanEvent;

/// Configuration and explicit resource bounds for [`DialectStreamScanner`] (`CS-37`).
#[derive(Debug, Clone)]
pub struct ScannerConfig {
    /// Extract inline `<think>...</think>` / Harmony `analysis` blocks as
    /// [`DialectScanEvent::ReasoningDelta`]. Defaults to `true`.
    pub parse_thinking: bool,
    /// Maximum bytes held back in the outside-of-tool lookahead buffer.
    pub max_lookahead_bytes: usize,
    /// Maximum bytes buffered for a single tool call payload.
    pub max_tool_body_bytes: usize,
    /// Maximum bytes buffered for a single tool/channel header.
    pub max_header_bytes: usize,
    /// Maximum number of tool calls permitted in a single turn.
    pub max_calls_per_turn: usize,
    /// Maximum number of parameters permitted in a single tag-based tool call.
    pub max_args_per_call: usize,
    /// Maximum JSON nesting depth permitted in parsed arguments.
    pub max_json_depth: usize,
    /// Maximum JSON nodes permitted in parsed arguments.
    pub max_json_nodes: usize,
    /// Schema hints and optional known-tool allow-list derived from active [`ToolDescriptor`]s.
    pub tool_hints: ToolSchemaHints,
    /// When `true` and `tool_hints` is non-empty, reject tool names outside `tool_hints` fail closed.
    pub enforce_known_tools: bool,
    /// Checked monotonic [`LogicalCallIdAllocator`] shared across calls (`B4`).
    pub call_id_allocator: Arc<LogicalCallIdAllocator>,
}

impl Default for ScannerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ScannerConfig {
    /// Create a default [`ScannerConfig`] with strict fail-closed bounds.
    pub fn new() -> Self {
        Self {
            parse_thinking: true,
            max_lookahead_bytes: DEFAULT_MAX_LOOKAHEAD_BYTES,
            max_tool_body_bytes: DEFAULT_MAX_TOOL_BODY_BYTES,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_calls_per_turn: DEFAULT_MAX_CALLS_PER_TURN,
            max_args_per_call: DEFAULT_MAX_ARGS_PER_CALL,
            max_json_depth: DEFAULT_MAX_JSON_DEPTH,
            max_json_nodes: DEFAULT_MAX_JSON_NODES,
            tool_hints: ToolSchemaHints::new(),
            enforce_known_tools: true,
            call_id_allocator: Arc::new(LogicalCallIdAllocator::default()),
        }
    }

    /// Enable or disable inline thinking extraction.
    pub const fn with_parse_thinking(mut self, enabled: bool) -> Self {
        self.parse_thinking = enabled;
        self
    }

    /// Configure the outside-of-tool lookahead byte ceiling.
    pub const fn with_max_lookahead_bytes(mut self, limit: usize) -> Self {
        self.max_lookahead_bytes = limit;
        self
    }

    /// Configure the per-tool-call body byte ceiling.
    pub const fn with_max_tool_body_bytes(mut self, limit: usize) -> Self {
        self.max_tool_body_bytes = limit;
        self
    }

    /// Configure the per-tool/channel header byte ceiling.
    pub const fn with_max_header_bytes(mut self, limit: usize) -> Self {
        self.max_header_bytes = limit;
        self
    }

    /// Configure the maximum tool calls permitted per turn batch.
    pub const fn with_max_calls_per_turn(mut self, limit: usize) -> Self {
        self.max_calls_per_turn = limit;
        self
    }

    /// Configure the maximum parameters per tag-based tool call.
    pub const fn with_max_args_per_call(mut self, limit: usize) -> Self {
        self.max_args_per_call = limit;
        self
    }

    /// Configure JSON nesting depth and node limits.
    pub const fn with_json_limits(mut self, max_depth: usize, max_nodes: usize) -> Self {
        self.max_json_depth = max_depth;
        self.max_json_nodes = max_nodes;
        self
    }

    /// Attach tool descriptors for parameter type coercion and known-tool allow-listing.
    pub fn with_tools(mut self, tools: &[ToolDescriptor]) -> Self {
        self.tool_hints = ToolSchemaHints::from_descriptors(tools);
        self
    }

    /// Attach pre-built [`ToolSchemaHints`].
    pub fn with_tool_hints(mut self, hints: ToolSchemaHints) -> Self {
        self.tool_hints = hints;
        self
    }

    /// Control whether tool names absent from non-empty `tool_hints` fail closed.
    pub const fn with_enforce_known_tools(mut self, enforce: bool) -> Self {
        self.enforce_known_tools = enforce;
        self
    }

    /// Supply a shared [`LogicalCallIdAllocator`] so IDs stay strictly monotonic across turns.
    pub fn with_call_id_allocator(mut self, allocator: Arc<LogicalCallIdAllocator>) -> Self {
        self.call_id_allocator = allocator;
        self
    }

    /// Validate all numeric bounds against compile-time ceilings and `dialect` requirements.
    pub fn validate(&self, dialect: DialectKind) -> Result<(), DialectError> {
        let min_lookahead = dialect.min_lookahead_bytes();
        if self.max_lookahead_bytes < min_lookahead
            || self.max_lookahead_bytes > HARD_MAX_LOOKAHEAD_BYTES
        {
            return Err(DialectError::InvalidConfig {
                field: "max_lookahead_bytes",
                reason: format!(
                    "must be in {min_lookahead}..={HARD_MAX_LOOKAHEAD_BYTES} for {dialect}, got {}",
                    self.max_lookahead_bytes
                ),
            });
        }
        if self.max_tool_body_bytes == 0 || self.max_tool_body_bytes > HARD_MAX_TOOL_BODY_BYTES {
            return Err(DialectError::InvalidConfig {
                field: "max_tool_body_bytes",
                reason: format!(
                    "must be in 1..={HARD_MAX_TOOL_BODY_BYTES}, got {}",
                    self.max_tool_body_bytes
                ),
            });
        }
        if self.max_header_bytes == 0 || self.max_header_bytes > HARD_MAX_HEADER_BYTES {
            return Err(DialectError::InvalidConfig {
                field: "max_header_bytes",
                reason: format!(
                    "must be in 1..={HARD_MAX_HEADER_BYTES}, got {}",
                    self.max_header_bytes
                ),
            });
        }
        if self.max_calls_per_turn == 0 || self.max_calls_per_turn > HARD_MAX_CALLS_PER_TURN {
            return Err(DialectError::InvalidConfig {
                field: "max_calls_per_turn",
                reason: format!(
                    "must be in 1..={HARD_MAX_CALLS_PER_TURN}, got {}",
                    self.max_calls_per_turn
                ),
            });
        }
        if self.max_args_per_call == 0 || self.max_args_per_call > HARD_MAX_ARGS_PER_CALL {
            return Err(DialectError::InvalidConfig {
                field: "max_args_per_call",
                reason: format!(
                    "must be in 1..={HARD_MAX_ARGS_PER_CALL}, got {}",
                    self.max_args_per_call
                ),
            });
        }
        if self.max_json_depth == 0 || self.max_json_depth > HARD_MAX_JSON_DEPTH {
            return Err(DialectError::InvalidConfig {
                field: "max_json_depth",
                reason: format!(
                    "must be in 1..={HARD_MAX_JSON_DEPTH}, got {}",
                    self.max_json_depth
                ),
            });
        }
        if self.max_json_nodes == 0 || self.max_json_nodes > HARD_MAX_JSON_NODES {
            return Err(DialectError::InvalidConfig {
                field: "max_json_nodes",
                reason: format!(
                    "must be in 1..={HARD_MAX_JSON_NODES}, got {}",
                    self.max_json_nodes
                ),
            });
        }
        Ok(())
    }
}

/// Internal per-turn state shared across all six dialect state machines.
#[derive(Debug)]
pub(super) struct ScannerContext {
    dialect: DialectKind,
    config: ScannerConfig,
    allocated_calls: usize,
    seen_native_ids: BTreeMap<String, LogicalCallId>,
    completed_calls: Vec<ToolCallSpec>,
    #[cfg(test)]
    work_stats: ScanWorkStats,
}

impl ScannerContext {
    const fn new(dialect: DialectKind, config: ScannerConfig) -> Self {
        Self {
            dialect,
            config,
            allocated_calls: 0,
            seen_native_ids: BTreeMap::new(),
            completed_calls: Vec::new(),
            #[cfg(test)]
            work_stats: ScanWorkStats {
                bytes_scanned: 0,
                bytes_copied: 0,
            },
        }
    }

    pub(super) const fn record_scanned(&mut self, bytes: usize) {
        #[cfg(test)]
        {
            self.work_stats.bytes_scanned = self.work_stats.bytes_scanned.saturating_add(bytes);
        }
        #[cfg(not(test))]
        {
            let _ = (self.dialect, bytes);
        }
    }

    pub(super) const fn record_copied(&mut self, bytes: usize) {
        #[cfg(test)]
        {
            self.work_stats.bytes_copied = self.work_stats.bytes_copied.saturating_add(bytes);
        }
        #[cfg(not(test))]
        {
            let _ = (self.dialect, bytes);
        }
    }

    pub(super) const fn parse_thinking(&self) -> bool {
        self.config.parse_thinking
    }

    pub(super) const fn max_lookahead_bytes(&self) -> usize {
        self.config.max_lookahead_bytes
    }

    pub(super) const fn max_tool_body_bytes(&self) -> usize {
        self.config.max_tool_body_bytes
    }

    pub(super) const fn max_header_bytes(&self) -> usize {
        self.config.max_header_bytes
    }

    pub(super) const fn max_args_per_call(&self) -> usize {
        self.config.max_args_per_call
    }

    pub(super) const fn json_limits(&self) -> JsonParseLimits {
        JsonParseLimits {
            max_depth: self.config.max_json_depth,
            max_nodes: self.config.max_json_nodes,
        }
    }

    pub(super) const fn hints(&self) -> &ToolSchemaHints {
        &self.config.tool_hints
    }

    pub(super) const fn enforce_known_tools(&self) -> bool {
        self.config.enforce_known_tools
    }

    pub(super) fn validate_tool_name(&self, raw: &str) -> Result<String, DialectError> {
        validate_tool_name(
            self.dialect,
            raw,
            &self.config.tool_hints,
            self.config.enforce_known_tools,
        )
    }

    pub(super) fn allocate_call_id(&mut self) -> Result<LogicalCallId, DialectError> {
        let next_count =
            self.allocated_calls
                .checked_add(1)
                .ok_or(DialectError::ArithmeticOverflow {
                    context: "batch_call_count",
                })?;
        if next_count > self.config.max_calls_per_turn {
            return Err(DialectError::BatchLimitExceeded {
                dialect: self.dialect,
                limit: self.config.max_calls_per_turn,
                actual: next_count,
            });
        }
        let id = self.config.call_id_allocator.allocate()?;
        self.allocated_calls = next_count;
        Ok(id)
    }

    pub(super) fn register_native_call_id(
        &mut self,
        logical_call_id: LogicalCallId,
        raw_native_id: &str,
    ) -> Result<ProviderCallId, DialectError> {
        let trimmed = raw_native_id.trim();
        let parsed =
            ProviderCallId::new(trimmed).map_err(|source| DialectError::InvalidNativeCallId {
                dialect: self.dialect,
                native_id: trimmed.to_owned(),
                source,
            })?;
        if let Some(&first_logical_id) = self.seen_native_ids.get(parsed.as_str()) {
            return Err(DialectError::DuplicateNativeCallId {
                dialect: self.dialect,
                native_id: parsed.as_str().to_owned(),
                first_logical_id,
                duplicate_logical_id: logical_call_id,
            });
        }
        self.seen_native_ids
            .insert(parsed.as_str().to_owned(), logical_call_id);
        Ok(parsed)
    }

    pub(super) fn record_completed_call(
        &mut self,
        call: ToolCallSpec,
        raw_block: String,
        events: &mut Vec<DialectScanEvent>,
    ) {
        self.completed_calls.push(call.clone());
        events.push(DialectScanEvent::ToolCallCompleted { call, raw_block });
    }
}

#[derive(Debug)]
enum DialectMachine {
    Hermes(HermesScanner),
    DeepSeek(DeepSeekScanner),
    Qwen(QwenScanner),
    Kimi(KimiScanner),
    Glm(GlmScanner),
    Harmony(HarmonyScanner),
}

impl DialectMachine {
    const fn new(dialect: DialectKind) -> Self {
        match dialect {
            DialectKind::Hermes => Self::Hermes(HermesScanner::new()),
            DialectKind::DeepSeek => Self::DeepSeek(DeepSeekScanner::new()),
            DialectKind::Qwen => Self::Qwen(QwenScanner::new()),
            DialectKind::Kimi => Self::Kimi(KimiScanner::new()),
            DialectKind::Glm => Self::Glm(GlmScanner::new()),
            DialectKind::Harmony => Self::Harmony(HarmonyScanner::new()),
        }
    }

    fn buffered_len(&self) -> usize {
        match self {
            Self::Hermes(scanner) => scanner.buffered_len(),
            Self::DeepSeek(scanner) => scanner.buffered_len(),
            Self::Qwen(scanner) => scanner.buffered_len(),
            Self::Kimi(scanner) => scanner.buffered_len(),
            Self::Glm(scanner) => scanner.buffered_len(),
            Self::Harmony(scanner) => scanner.buffered_len(),
        }
    }

    const fn is_inside_tool_call(&self) -> bool {
        match self {
            Self::Hermes(scanner) => scanner.is_inside_tool_call(),
            Self::DeepSeek(scanner) => scanner.is_inside_tool_call(),
            Self::Qwen(scanner) => scanner.is_inside_tool_call(),
            Self::Kimi(scanner) => scanner.is_inside_tool_call(),
            Self::Glm(scanner) => scanner.is_inside_tool_call(),
            Self::Harmony(scanner) => scanner.is_inside_tool_call(),
        }
    }

    fn feed(
        &mut self,
        chunk: &str,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        ctx.record_copied(chunk.len());
        match self {
            Self::Hermes(scanner) => scanner.feed(chunk, ctx, events),
            Self::DeepSeek(scanner) => scanner.feed(chunk, ctx, events),
            Self::Qwen(scanner) => scanner.feed(chunk, ctx, events),
            Self::Kimi(scanner) => scanner.feed(chunk, ctx, events),
            Self::Glm(scanner) => scanner.feed(chunk, ctx, events),
            Self::Harmony(scanner) => scanner.feed(chunk, ctx, events),
        }
    }

    fn finish(
        &mut self,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        match self {
            Self::Hermes(scanner) => scanner.finish(ctx, events),
            Self::DeepSeek(scanner) => scanner.finish(ctx, events),
            Self::Qwen(scanner) => scanner.finish(ctx, events),
            Self::Kimi(scanner) => scanner.finish(ctx, events),
            Self::Glm(scanner) => scanner.finish(ctx, events),
            Self::Harmony(scanner) => scanner.finish(ctx, events),
        }
    }
}

/// Unified streaming non-native text tool-calling scanner covering all six dialects.
///
/// Guarantees:
/// - Bounded lookahead buffer (`CS-37`) outside tool calls and bounded header/body caps inside tool calls.
/// - Streaming partial-tag safety and UTF-8 multi-byte boundary safety (`feed` & `feed_bytes`).
/// - Checked monotonic [`LogicalCallId`] allocation and unique native call ID validation (`R9..R11`, `B4`).
/// - Fail-closed poisoning upon any malformed, unterminated, duplicate, or fabricated batch (`CS-34`).
#[derive(Debug)]
pub struct DialectStreamScanner {
    ctx: ScannerContext,
    machine: DialectMachine,
    utf8_pending: [u8; 4],
    utf8_pending_len: usize,
    failed: bool,
}

impl DialectStreamScanner {
    /// Construct a validated [`DialectStreamScanner`] for `dialect`.
    pub fn new(dialect: DialectKind, config: ScannerConfig) -> Result<Self, DialectError> {
        config.validate(dialect)?;
        Ok(Self {
            ctx: ScannerContext::new(dialect, config),
            machine: DialectMachine::new(dialect),
            utf8_pending: [0; 4],
            utf8_pending_len: 0,
            failed: false,
        })
    }

    /// Construct a [`DialectStreamScanner`] with validated default [`ScannerConfig`].
    pub fn with_defaults(dialect: DialectKind) -> Self {
        Self {
            ctx: ScannerContext::new(dialect, ScannerConfig::new()),
            machine: DialectMachine::new(dialect),
            utf8_pending: [0; 4],
            utf8_pending_len: 0,
            failed: false,
        }
    }

    /// Dialect parsed by this scanner.
    pub const fn dialect(&self) -> DialectKind {
        self.ctx.dialect
    }

    /// Current byte count held in internal lookahead / active tool buffers (plus any pending
    /// incomplete UTF-8 sequence bytes).
    pub fn buffered_len(&self) -> usize {
        self.machine
            .buffered_len()
            .saturating_add(self.utf8_pending_len)
    }

    /// Configured outside-of-tool lookahead byte ceiling.
    pub const fn max_lookahead_bytes(&self) -> usize {
        self.ctx.max_lookahead_bytes()
    }

    /// Returns `true` while currently buffering an open tool call or channel header.
    pub const fn is_inside_tool_call(&self) -> bool {
        self.machine.is_inside_tool_call()
    }

    /// Returns `true` if the scanner has failed closed and poisoned itself.
    pub const fn is_failed(&self) -> bool {
        self.failed
    }

    /// Validated host-owned tool calls completed so far in this turn batch.
    pub fn completed_calls(&self) -> &[ToolCallSpec] {
        &self.ctx.completed_calls
    }

    #[cfg(test)]
    const fn work_stats(&self) -> ScanWorkStats {
        self.ctx.work_stats
    }

    /// Feed a UTF-8 text chunk and emit all provably classified streaming events.
    pub fn feed(&mut self, chunk: &str) -> Result<Vec<DialectScanEvent>, DialectError> {
        if self.failed {
            return Err(DialectError::ScannerPoisoned {
                dialect: self.ctx.dialect,
            });
        }
        if self.utf8_pending_len > 0 {
            self.failed = true;
            return Err(DialectError::InvalidUtf8 {
                detail: "incomplete multi-byte UTF-8 sequence pending before string feed"
                    .to_owned(),
            });
        }
        let mut events = Vec::new();
        if let Err(err) = self.feed_str_bounded(chunk, &mut events) {
            self.failed = true;
            return Err(err);
        }
        Ok(events)
    }

    /// Feed raw UTF-8 bytes (safely reassembling multi-byte characters split across arbitrary
    /// chunk boundaries such as 1-byte chunks) and fail closed on invalid UTF-8.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<Vec<DialectScanEvent>, DialectError> {
        if self.failed {
            return Err(DialectError::ScannerPoisoned {
                dialect: self.ctx.dialect,
            });
        }
        let mut events = Vec::new();
        if let Err(err) = self.feed_bytes_inner(bytes, &mut events) {
            self.failed = true;
            return Err(err);
        }
        Ok(events)
    }

    /// Flush all remaining buffered text at stream EOF and fail closed on any incomplete UTF-8
    /// sequence, unterminated header, or unterminated tool call.
    pub fn finish(&mut self) -> Result<Vec<DialectScanEvent>, DialectError> {
        if self.failed {
            return Err(DialectError::ScannerPoisoned {
                dialect: self.ctx.dialect,
            });
        }
        if self.utf8_pending_len > 0 {
            self.failed = true;
            return Err(DialectError::InvalidUtf8 {
                detail: format!(
                    "truncated {}-byte UTF-8 sequence at end of stream",
                    self.utf8_pending_len
                ),
            });
        }
        let mut events = Vec::new();
        if let Err(err) = self.machine.finish(&mut self.ctx, &mut events) {
            self.failed = true;
            return Err(err);
        }
        Ok(events)
    }

    fn feed_str_bounded(
        &mut self,
        chunk: &str,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        if chunk.is_empty() {
            return Ok(());
        }
        let step_cap = self
            .ctx
            .max_lookahead_bytes()
            .clamp(64, MAX_INGEST_STEP_BYTES);
        let mut offset: usize = 0;
        while offset < chunk.len() {
            let Some(remaining) = chunk.get(offset..) else {
                break;
            };
            let take = if remaining.len() <= step_cap {
                remaining.len()
            } else {
                let mut cut = step_cap.min(remaining.len());
                while cut > 0 && !remaining.is_char_boundary(cut) {
                    cut = cut.saturating_sub(1);
                }
                if cut > 0 {
                    cut
                } else {
                    remaining.chars().next().map_or(0, char::len_utf8)
                }
            };
            if take == 0 {
                break;
            }
            let Some(piece) = remaining.get(..take) else {
                break;
            };
            self.machine.feed(piece, &mut self.ctx, events)?;
            offset = offset
                .checked_add(take)
                .ok_or(DialectError::ArithmeticOverflow {
                    context: "scanner_ingest_offset",
                })?;
        }
        Ok(())
    }

    fn feed_bytes_inner(
        &mut self,
        bytes: &[u8],
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut cursor = bytes;

        if self.utf8_pending_len > 0 {
            while !cursor.is_empty() && self.utf8_pending_len < 4 {
                let Some((&first, rest)) = cursor.split_first() else {
                    break;
                };
                if let Some(slot) = self.utf8_pending.get_mut(self.utf8_pending_len) {
                    *slot = first;
                }
                self.utf8_pending_len = self.utf8_pending_len.checked_add(1).ok_or(
                    DialectError::ArithmeticOverflow {
                        context: "utf8_pending_len",
                    },
                )?;
                cursor = rest;

                let slice = self
                    .utf8_pending
                    .get(..self.utf8_pending_len)
                    .unwrap_or_default();
                match std::str::from_utf8(slice) {
                    Ok(valid) => {
                        let owned = valid.to_owned();
                        self.utf8_pending_len = 0;
                        self.feed_str_bounded(&owned, events)?;
                        break;
                    }
                    Err(err) => {
                        if err.error_len().is_some() {
                            return Err(DialectError::InvalidUtf8 {
                                detail: err.to_string(),
                            });
                        }
                    }
                }
            }
        }

        if !cursor.is_empty() {
            match std::str::from_utf8(cursor) {
                Ok(valid) => {
                    self.feed_str_bounded(valid, events)?;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Some(valid_bytes) = cursor.get(..valid_up_to) {
                            let valid_str =
                                std::str::from_utf8(valid_bytes).map_err(|utf8_err| {
                                    DialectError::InvalidUtf8 {
                                        detail: utf8_err.to_string(),
                                    }
                                })?;
                            self.feed_str_bounded(valid_str, events)?;
                        }
                    }
                    if err.error_len().is_some() {
                        return Err(DialectError::InvalidUtf8 {
                            detail: err.to_string(),
                        });
                    }
                    let trailing = cursor.get(valid_up_to..).unwrap_or_default();
                    if trailing.len() > 3 {
                        return Err(DialectError::InvalidUtf8 {
                            detail: "invalid trailing UTF-8 sequence longer than 3 bytes"
                                .to_owned(),
                        });
                    }
                    self.utf8_pending_len = 0;
                    for &byte in trailing {
                        if let Some(slot) = self.utf8_pending.get_mut(self.utf8_pending_len) {
                            *slot = byte;
                            self.utf8_pending_len = self.utf8_pending_len.saturating_add(1);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
