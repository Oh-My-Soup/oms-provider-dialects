//! Streaming scanner for [`DialectKind::Glm`]
//! (`<tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`).

use oms_contracts::{ExecutionOwner, LogicalCallId, ToolCallSpec};
use serde_json::{Map, Value};

use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        util::{
            checked_push_bounded, drain_prefix, drop_prefix, ensure_buffer_within,
            find_earliest_token, partial_suffix_overlap, partial_suffix_overlap_any,
            push_prefix_bounded,
        },
    },
    schema::coerce_text_argument,
};

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const ARG_KEY_OPEN: &str = "<arg_key>";
const ARG_KEY_CLOSE: &str = "</arg_key>";
const ARG_VALUE_OPEN: &str = "<arg_value>";
const ARG_VALUE_CLOSE: &str = "</arg_value>";
const RESPONSE_OPEN: &str = "<tool_response>";
const OBSERVATION_OPEN: &str = "<observation>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

const OUTSIDE_TAGS_WITH_THINK: &[&str] = &[
    TOOL_OPEN,
    TOOL_CLOSE,
    ARG_KEY_OPEN,
    ARG_KEY_CLOSE,
    ARG_VALUE_OPEN,
    ARG_VALUE_CLOSE,
    RESPONSE_OPEN,
    OBSERVATION_OPEN,
    THINK_OPEN,
];
const OUTSIDE_TAGS_NO_THINK: &[&str] = &[
    TOOL_OPEN,
    TOOL_CLOSE,
    ARG_KEY_OPEN,
    ARG_KEY_CLOSE,
    ARG_VALUE_OPEN,
    ARG_VALUE_CLOSE,
    RESPONSE_OPEN,
    OBSERVATION_OPEN,
];
const BODY_TAGS: &[&str] = &[ARG_KEY_OPEN, TOOL_CLOSE];
const NAME_DELIMITERS: &[&str] = &["\n", ARG_KEY_OPEN, TOOL_CLOSE];

#[derive(Debug)]
struct OpenGlmCall {
    logical_call_id: LogicalCallId,
    tool_name: String,
    arguments: Map<String, Value>,
    raw_block: String,
}

#[derive(Debug)]
enum GlmState {
    Outside,
    InThinking,
    InName {
        name_buf: String,
    },
    InBody {
        call: OpenGlmCall,
    },
    InKey {
        call: OpenGlmCall,
        key_buf: String,
    },
    AfterKey {
        call: OpenGlmCall,
        key: String,
    },
    InValue {
        call: OpenGlmCall,
        key: String,
        value_buf: String,
    },
}

/// Streaming state machine for GLM `<tool_call>` / `<arg_key>` / `<arg_value>` tool calls.
#[derive(Debug)]
pub(super) struct GlmScanner {
    buf: String,
    state: GlmState,
}

impl GlmScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: GlmState::Outside,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            GlmState::Outside | GlmState::InThinking => 0,
            GlmState::InName { name_buf } => name_buf.len(),
            GlmState::InBody { call } | GlmState::AfterKey { call, .. } => call.raw_block.len(),
            GlmState::InKey { call, key_buf } => call.raw_block.len().saturating_add(key_buf.len()),
            GlmState::InValue {
                call, value_buf, ..
            } => call.raw_block.len().saturating_add(value_buf.len()),
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        !matches!(self.state, GlmState::Outside | GlmState::InThinking)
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
            GlmState::Outside => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                Ok(())
            }
            GlmState::InThinking => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = GlmState::Outside;
                Ok(())
            }
            GlmState::InName { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::Glm,
                detail: "unterminated GLM tool name before </tool_call>",
            }),
            GlmState::InBody { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Glm,
                detail: "missing </tool_call> closing tag",
            }),
            GlmState::InKey { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::Glm,
                detail: "missing </arg_key> closing tag",
            }),
            GlmState::AfterKey { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Glm,
                detail: "missing <arg_value> after </arg_key>",
            }),
            GlmState::InValue { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Glm,
                detail: "missing </arg_value> closing tag",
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
            let current = std::mem::replace(&mut self.state, GlmState::Outside);
            match current {
                GlmState::Outside => {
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
                                self.state = GlmState::InName {
                                    name_buf: String::new(),
                                };
                            }
                            THINK_OPEN => {
                                self.state = GlmState::InThinking;
                            }
                            RESPONSE_OPEN | OBSERVATION_OPEN => {
                                return Err(DialectError::FabricatedToolResult {
                                    dialect: DialectKind::Glm,
                                    marker: token.to_owned(),
                                });
                            }
                            TOOL_CLOSE | ARG_KEY_CLOSE | ARG_VALUE_CLOSE => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Glm,
                                    tag: token.to_owned(),
                                });
                            }
                            ARG_KEY_OPEN | ARG_VALUE_OPEN => {
                                return Err(DialectError::MalformedToolCall {
                                    dialect: DialectKind::Glm,
                                    detail: format!("unexpected `{token}` outside <tool_call>"),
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
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                GlmState::InThinking => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(THINK_CLOSE) {
                        if close_at > 0 {
                            let thought = drain_prefix(&mut self.buf, close_at);
                            if !thought.is_empty() {
                                events.push(DialectScanEvent::ReasoningDelta(thought));
                            }
                        }
                        drop_prefix(&mut self.buf, THINK_CLOSE.len());
                        self.state = GlmState::Outside;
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
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::InThinking;
                        break;
                    }
                }
                GlmState::InName { mut name_buf } => {
                    ctx.record_scanned(self.buf.len());
                    if let Some((delim_at, delim)) = find_earliest_token(&self.buf, NAME_DELIMITERS)
                    {
                        push_prefix_bounded(
                            &mut self.buf,
                            delim_at,
                            &mut name_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Glm,
                            "header",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, delim.len());
                        let tool_name = ctx.validate_tool_name(&name_buf)?;
                        let logical_call_id = ctx.allocate_call_id()?;
                        events.push(DialectScanEvent::ToolCallStarted {
                            logical_call_id,
                            provider_call_id: None,
                            tool_name: tool_name.clone(),
                        });
                        let mut raw_block = String::new();
                        checked_push_bounded(
                            &mut raw_block,
                            TOOL_OPEN,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        checked_push_bounded(
                            &mut raw_block,
                            &name_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        checked_push_bounded(
                            &mut raw_block,
                            delim,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        ctx.record_copied(raw_block.len());
                        let call = OpenGlmCall {
                            logical_call_id,
                            tool_name,
                            arguments: Map::new(),
                            raw_block,
                        };
                        match delim {
                            "\n" => {
                                self.state = GlmState::InBody { call };
                            }
                            ARG_KEY_OPEN => {
                                self.state = GlmState::InKey {
                                    call,
                                    key_buf: String::new(),
                                };
                            }
                            TOOL_CLOSE => {
                                finalize_glm_call(call, ctx, events);
                                self.state = GlmState::Outside;
                            }
                            _ => {
                                self.state = GlmState::InBody { call };
                            }
                        }
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap_any(&self.buf, NAME_DELIMITERS)
                        };
                        let commit_len = self.buf.len().saturating_sub(hold);
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            &mut name_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Glm,
                            "header",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::InName { name_buf };
                        break;
                    }
                }
                GlmState::InBody { mut call } => {
                    let ws_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
                    if ws_len > 0 {
                        let ws = drain_prefix(&mut self.buf, ws_len);
                        checked_push_bounded(
                            &mut call.raw_block,
                            &ws,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                    }
                    if self.buf.is_empty() {
                        self.state = GlmState::InBody { call };
                        break;
                    }
                    if self.buf.starts_with(ARG_KEY_OPEN) {
                        drop_prefix(&mut self.buf, ARG_KEY_OPEN.len());
                        checked_push_bounded(
                            &mut call.raw_block,
                            ARG_KEY_OPEN,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        self.state = GlmState::InKey {
                            call,
                            key_buf: String::new(),
                        };
                        continue;
                    }
                    if self.buf.starts_with(TOOL_CLOSE) {
                        drop_prefix(&mut self.buf, TOOL_CLOSE.len());
                        checked_push_bounded(
                            &mut call.raw_block,
                            TOOL_CLOSE,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        finalize_glm_call(call, ctx, events);
                        self.state = GlmState::Outside;
                        continue;
                    }
                    if !is_final
                        && partial_suffix_overlap_any(&self.buf, BODY_TAGS) == self.buf.len()
                    {
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::InBody { call };
                        break;
                    }
                    return Err(DialectError::MalformedToolCall {
                        dialect: DialectKind::Glm,
                        detail: format!(
                            "unexpected content inside GLM <tool_call> `{}` body",
                            call.tool_name
                        ),
                    });
                }
                GlmState::InKey {
                    mut call,
                    mut key_buf,
                } => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(ARG_KEY_CLOSE) {
                        push_prefix_bounded(
                            &mut self.buf,
                            close_at,
                            &mut key_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Glm,
                            "header",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, ARG_KEY_CLOSE.len());
                        let trimmed_key = key_buf.trim();
                        if trimmed_key.is_empty() {
                            return Err(DialectError::MalformedToolCall {
                                dialect: DialectKind::Glm,
                                detail: format!("empty <arg_key> in GLM tool `{}`", call.tool_name),
                            });
                        }
                        if call.arguments.contains_key(trimmed_key) {
                            return Err(DialectError::AmbiguousToolCall {
                                dialect: DialectKind::Glm,
                                detail: format!(
                                    "duplicate <arg_key> `{trimmed_key}` in GLM tool `{}`",
                                    call.tool_name
                                ),
                            });
                        }
                        let next_arg_count = call.arguments.len().checked_add(1).ok_or(
                            DialectError::ArithmeticOverflow {
                                context: "glm_arg_count",
                            },
                        )?;
                        if next_arg_count > ctx.max_args_per_call() {
                            return Err(DialectError::ArgumentLimitExceeded {
                                dialect: DialectKind::Glm,
                                tool_name: call.tool_name,
                                limit: ctx.max_args_per_call(),
                                actual: next_arg_count,
                            });
                        }
                        checked_push_bounded(
                            &mut call.raw_block,
                            &key_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        checked_push_bounded(
                            &mut call.raw_block,
                            ARG_KEY_CLOSE,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        ctx.record_copied(key_buf.len().saturating_add(ARG_KEY_CLOSE.len()));
                        self.state = GlmState::AfterKey {
                            call,
                            key: trimmed_key.to_owned(),
                        };
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap(&self.buf, ARG_KEY_CLOSE)
                        };
                        let commit_len = self.buf.len().saturating_sub(hold);
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            &mut key_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Glm,
                            "header",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::InKey { call, key_buf };
                        break;
                    }
                }
                GlmState::AfterKey { mut call, key } => {
                    let ws_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
                    if ws_len > 0 {
                        let ws = drain_prefix(&mut self.buf, ws_len);
                        checked_push_bounded(
                            &mut call.raw_block,
                            &ws,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                    }
                    if self.buf.is_empty() {
                        self.state = GlmState::AfterKey { call, key };
                        break;
                    }
                    if self.buf.starts_with(ARG_VALUE_OPEN) {
                        drop_prefix(&mut self.buf, ARG_VALUE_OPEN.len());
                        checked_push_bounded(
                            &mut call.raw_block,
                            ARG_VALUE_OPEN,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        self.state = GlmState::InValue {
                            call,
                            key,
                            value_buf: String::new(),
                        };
                        continue;
                    }
                    if !is_final && ARG_VALUE_OPEN.starts_with(self.buf.as_str()) {
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::AfterKey { call, key };
                        break;
                    }
                    return Err(DialectError::MalformedToolCall {
                        dialect: DialectKind::Glm,
                        detail: format!(
                            "expected <arg_value> after </arg_key> for `{key}` in `{}`",
                            call.tool_name
                        ),
                    });
                }
                GlmState::InValue {
                    mut call,
                    key,
                    mut value_buf,
                } => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(ARG_VALUE_CLOSE) {
                        if close_at > 0 {
                            let piece = drain_prefix(&mut self.buf, close_at);
                            stream_glm_value_chunk(
                                &mut call,
                                &key,
                                &mut value_buf,
                                &piece,
                                ctx,
                                events,
                            )?;
                        }
                        drop_prefix(&mut self.buf, ARG_VALUE_CLOSE.len());
                        checked_push_bounded(
                            &mut call.raw_block,
                            ARG_VALUE_CLOSE,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Glm,
                            "tool_body",
                        )?;
                        let hint = ctx.hints().parameter_hint(&call.tool_name, &key);
                        let coerced = coerce_text_argument(
                            DialectKind::Glm,
                            &call.tool_name,
                            &key,
                            &value_buf,
                            hint,
                            ctx.json_limits(),
                        )?;
                        call.arguments.insert(key, coerced);
                        self.state = GlmState::InBody { call };
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap(&self.buf, ARG_VALUE_CLOSE)
                        };
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 {
                            let piece = drain_prefix(&mut self.buf, emit_len);
                            stream_glm_value_chunk(
                                &mut call,
                                &key,
                                &mut value_buf,
                                &piece,
                                ctx,
                                events,
                            )?;
                        }
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Glm,
                            "lookahead",
                        )?;
                        self.state = GlmState::InValue {
                            call,
                            key,
                            value_buf,
                        };
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

fn stream_glm_value_chunk(
    call: &mut OpenGlmCall,
    key: &str,
    value_buf: &mut String,
    piece: &str,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<(), DialectError> {
    if piece.is_empty() {
        return Ok(());
    }
    checked_push_bounded(
        value_buf,
        piece,
        ctx.max_tool_body_bytes(),
        DialectKind::Glm,
        "tool_body",
    )?;
    checked_push_bounded(
        &mut call.raw_block,
        piece,
        ctx.max_tool_body_bytes(),
        DialectKind::Glm,
        "tool_body",
    )?;
    ctx.record_copied(piece.len().saturating_mul(2));
    events.push(DialectScanEvent::ToolArgumentDelta {
        logical_call_id: call.logical_call_id,
        tool_name: call.tool_name.clone(),
        key: key.to_owned(),
        delta: piece.to_owned(),
    });
    Ok(())
}

fn finalize_glm_call(
    call: OpenGlmCall,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) {
    let spec = ToolCallSpec {
        logical_call_id: call.logical_call_id,
        provider_call_id: None,
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: call.tool_name,
        arguments_json: Value::Object(call.arguments),
    };
    ctx.record_completed_call(spec, call.raw_block, events);
}
