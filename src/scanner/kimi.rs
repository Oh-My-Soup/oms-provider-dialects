//! Streaming scanner for [`DialectKind::Kimi`] (`<|tool_calls_section_begin|>...`).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, ToolCallSpec};

use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        incremental::{JsonCloseTagScanner, ScanStep},
        util::{
            drain_prefix, drop_prefix, ensure_buffer_within, find_earliest_token,
            normalize_kimi_function_name, partial_suffix_overlap, partial_suffix_overlap_any,
            push_prefix_bounded,
        },
    },
    schema::parse_strict_arguments_object,
};

/// Kimi section opener token.
pub(crate) const KIMI_SECTION_BEGIN: &str = "<|tool_calls_section_begin|>";
/// Kimi section closer token.
pub(crate) const KIMI_SECTION_END: &str = "<|tool_calls_section_end|>";
/// Kimi individual call opener token.
pub(crate) const KIMI_CALL_BEGIN: &str = "<|tool_call_begin|>";
/// Kimi individual call closer token.
pub(crate) const KIMI_CALL_END: &str = "<|tool_call_end|>";
/// Kimi argument delimiter token.
pub(crate) const KIMI_ARG_BEGIN: &str = "<|tool_call_argument_begin|>";
const KIMI_FABRICATED_SYSTEM: &str = "<|im_system|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

const OUTSIDE_TAGS_WITH_THINK: &[&str] = &[
    KIMI_SECTION_BEGIN,
    KIMI_SECTION_END,
    KIMI_CALL_BEGIN,
    KIMI_CALL_END,
    KIMI_ARG_BEGIN,
    KIMI_FABRICATED_SYSTEM,
    THINK_OPEN,
];
const OUTSIDE_TAGS_NO_THINK: &[&str] = &[
    KIMI_SECTION_BEGIN,
    KIMI_SECTION_END,
    KIMI_CALL_BEGIN,
    KIMI_CALL_END,
    KIMI_ARG_BEGIN,
    KIMI_FABRICATED_SYSTEM,
];
const SECTION_TOKENS: &[&str] = &[KIMI_SECTION_END, KIMI_CALL_BEGIN];

#[derive(Debug)]
enum KimiState {
    Outside,
    InThinking,
    InSection,
    InHeader {
        header: String,
    },
    InArgs {
        logical_call_id: LogicalCallId,
        provider_call_id: ProviderCallId,
        tool_name: String,
        raw_prefix: String,
        args_buf: String,
        close_scanner: JsonCloseTagScanner,
    },
}

/// Streaming state machine for Kimi in-band tool calls.
#[derive(Debug)]
pub(super) struct KimiScanner {
    buf: String,
    state: KimiState,
}

impl KimiScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: KimiState::Outside,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            KimiState::Outside | KimiState::InThinking | KimiState::InSection => 0,
            KimiState::InHeader { header } => header.len(),
            KimiState::InArgs {
                raw_prefix,
                args_buf,
                ..
            } => raw_prefix.len().saturating_add(args_buf.len()),
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        matches!(
            self.state,
            KimiState::InSection | KimiState::InHeader { .. } | KimiState::InArgs { .. }
        )
    }

    pub(super) fn feed(
        &mut self,
        chunk: &str,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        if chunk.is_empty() {
            return Ok(());
        }
        self.buf.push_str(chunk);
        self.consume(false, ctx, events)
    }

    pub(super) fn finish(
        &mut self,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        self.consume(true, ctx, events)?;
        match &self.state {
            KimiState::Outside => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                Ok(())
            }
            KimiState::InThinking => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = KimiState::Outside;
                Ok(())
            }
            KimiState::InSection => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Kimi,
                detail: "missing <|tool_calls_section_end|> closing token",
            }),
            KimiState::InHeader { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::Kimi,
                detail: "missing <|tool_call_argument_begin|> delimiter",
            }),
            KimiState::InArgs { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Kimi,
                detail: "missing <|tool_call_end|> closing token",
            }),
        }
    }

    fn consume(
        &mut self,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        while !self.buf.is_empty() {
            match &mut self.state {
                KimiState::Outside => {
                    ctx.record_scanned(self.buf.len());
                    let tags = if ctx.parse_thinking() {
                        OUTSIDE_TAGS_WITH_THINK
                    } else {
                        OUTSIDE_TAGS_NO_THINK
                    };
                    if let Some((found_at, token)) = find_earliest_token(&self.buf, tags) {
                        if found_at > 0 {
                            let text = drain_prefix(&mut self.buf, found_at);
                            if !text.is_empty() {
                                events.push(DialectScanEvent::TextDelta(text));
                            }
                        }
                        drop_prefix(&mut self.buf, token.len());
                        match token {
                            KIMI_SECTION_BEGIN => {
                                self.state = KimiState::InSection;
                            }
                            THINK_OPEN => {
                                self.state = KimiState::InThinking;
                            }
                            KIMI_FABRICATED_SYSTEM => {
                                return Err(DialectError::FabricatedToolResult {
                                    dialect: DialectKind::Kimi,
                                    marker: KIMI_FABRICATED_SYSTEM.to_owned(),
                                });
                            }
                            KIMI_SECTION_END | KIMI_CALL_END => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Kimi,
                                    tag: token.to_owned(),
                                });
                            }
                            KIMI_CALL_BEGIN | KIMI_ARG_BEGIN => {
                                return Err(DialectError::MalformedToolCall {
                                    dialect: DialectKind::Kimi,
                                    detail: format!(
                                        "unexpected `{token}` outside <|tool_calls_section_begin|>"
                                    ),
                                });
                            }
                            _ => {}
                        }
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap_any(&self.buf, tags)
                        };
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 {
                            let text = drain_prefix(&mut self.buf, emit_len);
                            if !text.is_empty() {
                                events.push(DialectScanEvent::TextDelta(text));
                            }
                        }
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Kimi,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                KimiState::InThinking => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(THINK_CLOSE) {
                        if close_at > 0 {
                            let thought = drain_prefix(&mut self.buf, close_at);
                            if !thought.is_empty() {
                                events.push(DialectScanEvent::ReasoningDelta(thought));
                            }
                        }
                        drop_prefix(&mut self.buf, THINK_CLOSE.len());
                        self.state = KimiState::Outside;
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap(&self.buf, THINK_CLOSE)
                        };
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 {
                            let thought = drain_prefix(&mut self.buf, emit_len);
                            if !thought.is_empty() {
                                events.push(DialectScanEvent::ReasoningDelta(thought));
                            }
                        }
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Kimi,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                KimiState::InSection => {
                    let trimmed_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
                    if trimmed_len > 0 {
                        drop_prefix(&mut self.buf, trimmed_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.buf.starts_with(KIMI_SECTION_END) {
                        drop_prefix(&mut self.buf, KIMI_SECTION_END.len());
                        self.state = KimiState::Outside;
                        continue;
                    }
                    if self.buf.starts_with(KIMI_CALL_BEGIN) {
                        drop_prefix(&mut self.buf, KIMI_CALL_BEGIN.len());
                        self.state = KimiState::InHeader {
                            header: String::new(),
                        };
                        continue;
                    }
                    if !is_final
                        && partial_suffix_overlap_any(&self.buf, SECTION_TOKENS) == self.buf.len()
                    {
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Kimi,
                            "lookahead",
                        )?;
                        break;
                    }
                    return Err(DialectError::AmbiguousToolCall {
                        dialect: DialectKind::Kimi,
                        detail: "unexpected text inside Kimi tool-calls section".to_owned(),
                    });
                }
                KimiState::InHeader { header } => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(sep_at) = self.buf.find(KIMI_ARG_BEGIN) {
                        push_prefix_bounded(
                            &mut self.buf,
                            sep_at,
                            header,
                            ctx.max_header_bytes(),
                            DialectKind::Kimi,
                            "header",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, KIMI_ARG_BEGIN.len());
                        let trimmed_id = header.trim();
                        let logical_call_id = ctx.allocate_call_id()?;
                        let provider_call_id =
                            ctx.register_native_call_id(logical_call_id, trimmed_id)?;
                        let raw_func_name = normalize_kimi_function_name(provider_call_id.as_str());
                        let tool_name = ctx.validate_tool_name(raw_func_name)?;
                        events.push(DialectScanEvent::ToolCallStarted {
                            logical_call_id,
                            provider_call_id: Some(provider_call_id.clone()),
                            tool_name: tool_name.clone(),
                        });
                        let raw_prefix = format!("{KIMI_CALL_BEGIN}{header}{KIMI_ARG_BEGIN}");
                        ctx.record_copied(raw_prefix.len());
                        self.state = KimiState::InArgs {
                            logical_call_id,
                            provider_call_id,
                            tool_name,
                            raw_prefix,
                            args_buf: String::new(),
                            close_scanner: JsonCloseTagScanner::json_or_plain(),
                        };
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap(&self.buf, KIMI_ARG_BEGIN)
                        };
                        let commit_len = self.buf.len().saturating_sub(hold);
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            header,
                            ctx.max_header_bytes(),
                            DialectKind::Kimi,
                            "header",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Kimi,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                KimiState::InArgs {
                    logical_call_id,
                    provider_call_id,
                    tool_name,
                    raw_prefix,
                    args_buf,
                    close_scanner,
                } => match close_scanner.scan(&self.buf, &[KIMI_CALL_END], is_final, ctx) {
                    ScanStep::Found { index, token } => {
                        push_prefix_bounded(
                            &mut self.buf,
                            index,
                            args_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Kimi,
                            "tool_body",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, token.len());
                        let arguments = parse_strict_arguments_object(
                            DialectKind::Kimi,
                            tool_name,
                            args_buf,
                            ctx.json_limits(),
                        )?;
                        let spec = ToolCallSpec {
                            logical_call_id: *logical_call_id,
                            provider_call_id: Some(provider_call_id.clone()),
                            provider_item_id: None,
                            execution_owner: ExecutionOwner::Host,
                            tool_name: tool_name.clone(),
                            arguments_json: arguments,
                        };
                        let raw_block = format!("{raw_prefix}{args_buf}{KIMI_CALL_END}");
                        ctx.record_copied(raw_block.len());
                        ctx.record_completed_call(spec, raw_block, events);
                        self.state = KimiState::InSection;
                    }
                    ScanStep::Commit { commit_len } => {
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            args_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Kimi,
                            "tool_body",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Kimi,
                            "lookahead",
                        )?;
                        break;
                    }
                },
            }
        }
        Ok(())
    }
}
