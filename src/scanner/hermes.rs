//! Streaming scanner for [`DialectKind::Hermes`] (`<tool_call>...</tool_call>` JSON format).

use oms_contracts::{ExecutionOwner, LogicalCallId, ToolCallSpec};

use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        incremental::{JsonCloseTagScanner, JsonToolNameProbe, ScanStep},
        util::{
            drain_prefix, drop_prefix, ensure_buffer_within, find_earliest_token,
            partial_suffix_overlap, partial_suffix_overlap_any, push_prefix_bounded,
        },
    },
    schema::parse_hermes_json_envelope,
};

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const RESPONSE_OPEN: &str = "<tool_response>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

const OUTSIDE_TAGS_WITH_THINK: &[&str] = &[TOOL_OPEN, TOOL_CLOSE, RESPONSE_OPEN, THINK_OPEN];
const OUTSIDE_TAGS_NO_THINK: &[&str] = &[TOOL_OPEN, TOOL_CLOSE, RESPONSE_OPEN];

#[derive(Debug)]
enum HermesState {
    Outside,
    InThinking,
    InTool {
        body: String,
        close_scanner: JsonCloseTagScanner,
        name_probe: JsonToolNameProbe,
        logical_call_id: Option<LogicalCallId>,
    },
}

/// Streaming state machine for the Hermes `<tool_call>` dialect.
#[derive(Debug)]
pub(super) struct HermesScanner {
    buf: String,
    state: HermesState,
}

impl HermesScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: HermesState::Outside,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            HermesState::Outside | HermesState::InThinking => 0,
            HermesState::InTool { body, .. } => body.len(),
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        matches!(self.state, HermesState::InTool { .. })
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
            HermesState::Outside => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                Ok(())
            }
            HermesState::InThinking => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = HermesState::Outside;
                Ok(())
            }
            HermesState::InTool { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Hermes,
                detail: "missing </tool_call> closing tag",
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
                HermesState::Outside => {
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
                            TOOL_OPEN => {
                                self.state = HermesState::InTool {
                                    body: String::new(),
                                    close_scanner: JsonCloseTagScanner::json_or_plain(),
                                    name_probe: JsonToolNameProbe::new(),
                                    logical_call_id: None,
                                };
                            }
                            THINK_OPEN => {
                                self.state = HermesState::InThinking;
                            }
                            TOOL_CLOSE => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Hermes,
                                    tag: TOOL_CLOSE.to_owned(),
                                });
                            }
                            RESPONSE_OPEN => {
                                return Err(DialectError::FabricatedToolResult {
                                    dialect: DialectKind::Hermes,
                                    marker: RESPONSE_OPEN.to_owned(),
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
                            DialectKind::Hermes,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                HermesState::InThinking => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(THINK_CLOSE) {
                        if close_at > 0 {
                            let thought = drain_prefix(&mut self.buf, close_at);
                            if !thought.is_empty() {
                                events.push(DialectScanEvent::ReasoningDelta(thought));
                            }
                        }
                        drop_prefix(&mut self.buf, THINK_CLOSE.len());
                        self.state = HermesState::Outside;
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
                            DialectKind::Hermes,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                HermesState::InTool {
                    body,
                    close_scanner,
                    name_probe,
                    logical_call_id,
                } => match close_scanner.scan(&self.buf, &[TOOL_CLOSE], is_final, ctx) {
                    ScanStep::Found { index, token } => {
                        push_prefix_bounded(
                            &mut self.buf,
                            index,
                            body,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Hermes,
                            "tool_body",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, token.len());
                        let parsed = parse_hermes_json_envelope(
                            DialectKind::Hermes,
                            body,
                            ctx.hints(),
                            ctx.enforce_known_tools(),
                            ctx.json_limits(),
                        )?;

                        let allocated_id = if let Some(existing) = *logical_call_id {
                            existing
                        } else {
                            let new_id = ctx.allocate_call_id()?;
                            events.push(DialectScanEvent::ToolCallStarted {
                                logical_call_id: new_id,
                                provider_call_id: parsed.native_call_id.clone(),
                                tool_name: parsed.tool_name.clone(),
                            });
                            new_id
                        };
                        let provider_call_id = match parsed.native_call_id {
                            Some(raw_native) => Some(
                                ctx.register_native_call_id(allocated_id, raw_native.as_str())?,
                            ),
                            None => None,
                        };
                        let spec = ToolCallSpec {
                            logical_call_id: allocated_id,
                            provider_call_id,
                            provider_item_id: None,
                            execution_owner: ExecutionOwner::Host,
                            tool_name: parsed.tool_name,
                            arguments_json: parsed.arguments,
                        };
                        let raw_block = format!("{TOOL_OPEN}{body}{TOOL_CLOSE}");
                        ctx.record_copied(raw_block.len());
                        ctx.record_completed_call(spec, raw_block, events);
                        self.state = HermesState::Outside;
                    }
                    ScanStep::Commit { commit_len } => {
                        let prev_len = body.len();
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            body,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Hermes,
                            "tool_body",
                            ctx,
                        )?;
                        if logical_call_id.is_none() && body.len() > prev_len {
                            if let Some(raw_name) = name_probe.advance(body, prev_len, ctx) {
                                let validated = ctx.validate_tool_name(&raw_name)?;
                                let new_id = ctx.allocate_call_id()?;
                                *logical_call_id = Some(new_id);
                                events.push(DialectScanEvent::ToolCallStarted {
                                    logical_call_id: new_id,
                                    provider_call_id: None,
                                    tool_name: validated,
                                });
                            }
                        }
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Hermes,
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
