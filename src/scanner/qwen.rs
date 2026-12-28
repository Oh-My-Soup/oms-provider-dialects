//! Streaming scanner for [`DialectKind::Qwen`] supporting Qwen3 JSON `<tool_call>`,
//! Qwen-Coder `<function=...><parameter=...>` blocks, and `<tool_calls>` XML elements.

use oms_contracts::{ExecutionOwner, LogicalCallId, ToolCallSpec};
use serde_json::{Map, Value};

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
    schema::{coerce_text_argument, parse_hermes_json_envelope},
};

const PLURAL_OPEN: &str = "<tool_calls>";
const PLURAL_CLOSE: &str = "</tool_calls>";
const SINGULAR_OPEN: &str = "<tool_call>";
const SINGULAR_CLOSE: &str = "</tool_call>";
const RESPONSE_OPEN: &str = "<tool_response>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const FUNCTION_PREFIX: &str = "<function=";
const FUNCTION_CLOSE_PREFIX: &str = "</function";
const PARAMETER_PREFIX: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

const OUTSIDE_TAGS_WITH_THINK: &[&str] = &[
    PLURAL_OPEN,
    PLURAL_CLOSE,
    SINGULAR_OPEN,
    SINGULAR_CLOSE,
    RESPONSE_OPEN,
    THINK_OPEN,
];
const OUTSIDE_TAGS_NO_THINK: &[&str] = &[
    PLURAL_OPEN,
    PLURAL_CLOSE,
    SINGULAR_OPEN,
    SINGULAR_CLOSE,
    RESPONSE_OPEN,
];

#[derive(Debug)]
enum QwenState {
    Outside,
    InThinking,
    InTool {
        plural: bool,
        body: String,
        close_scanner: JsonCloseTagScanner,
        name_probe: JsonToolNameProbe,
        logical_call_id: Option<LogicalCallId>,
    },
}

/// Streaming state machine for Qwen JSON and Qwen XML tool-calling formats.
#[derive(Debug)]
pub(super) struct QwenScanner {
    buf: String,
    state: QwenState,
}

impl QwenScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: QwenState::Outside,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            QwenState::Outside | QwenState::InThinking => 0,
            QwenState::InTool { body, .. } => body.len(),
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        matches!(self.state, QwenState::InTool { .. })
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
            QwenState::Outside => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                Ok(())
            }
            QwenState::InThinking => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = QwenState::Outside;
                Ok(())
            }
            QwenState::InTool { plural, .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Qwen,
                detail: if *plural {
                    "missing </tool_calls> closing tag"
                } else {
                    "missing </tool_call> closing tag"
                },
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
                QwenState::Outside => {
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
                            PLURAL_OPEN => {
                                self.state = QwenState::InTool {
                                    plural: true,
                                    body: String::new(),
                                    close_scanner: JsonCloseTagScanner::plain(),
                                    name_probe: JsonToolNameProbe::new(),
                                    logical_call_id: None,
                                };
                            }
                            SINGULAR_OPEN => {
                                self.state = QwenState::InTool {
                                    plural: false,
                                    body: String::new(),
                                    close_scanner: JsonCloseTagScanner::json_or_plain(),
                                    name_probe: JsonToolNameProbe::new(),
                                    logical_call_id: None,
                                };
                            }
                            THINK_OPEN => {
                                self.state = QwenState::InThinking;
                            }
                            PLURAL_CLOSE | SINGULAR_CLOSE => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Qwen,
                                    tag: token.to_owned(),
                                });
                            }
                            RESPONSE_OPEN => {
                                return Err(DialectError::FabricatedToolResult {
                                    dialect: DialectKind::Qwen,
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
                            DialectKind::Qwen,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                QwenState::InThinking => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(close_at) = self.buf.find(THINK_CLOSE) {
                        if close_at > 0 {
                            let thought = drain_prefix(&mut self.buf, close_at);
                            if !thought.is_empty() {
                                events.push(DialectScanEvent::ReasoningDelta(thought));
                            }
                        }
                        drop_prefix(&mut self.buf, THINK_CLOSE.len());
                        self.state = QwenState::Outside;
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
                            DialectKind::Qwen,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                QwenState::InTool {
                    plural,
                    body,
                    close_scanner,
                    name_probe,
                    logical_call_id,
                } => {
                    let is_plural = *plural;
                    let close_tag = if is_plural {
                        PLURAL_CLOSE
                    } else {
                        SINGULAR_CLOSE
                    };
                    match close_scanner.scan(&self.buf, &[close_tag], is_final, ctx) {
                        ScanStep::Found { index, token } => {
                            push_prefix_bounded(
                                &mut self.buf,
                                index,
                                body,
                                ctx.max_tool_body_bytes(),
                                DialectKind::Qwen,
                                "tool_body",
                                ctx,
                            )?;
                            drop_prefix(&mut self.buf, token.len());
                            let existing_id = *logical_call_id;
                            parse_qwen_section(is_plural, body, existing_id, ctx, events)?;
                            self.state = QwenState::Outside;
                        }
                        ScanStep::Commit { commit_len } => {
                            let prev_len = body.len();
                            push_prefix_bounded(
                                &mut self.buf,
                                commit_len,
                                body,
                                ctx.max_tool_body_bytes(),
                                DialectKind::Qwen,
                                "tool_body",
                                ctx,
                            )?;
                            if !is_plural && logical_call_id.is_none() && body.len() > prev_len {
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
                                DialectKind::Qwen,
                                "lookahead",
                            )?;
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn parse_qwen_section(
    plural: bool,
    section: &str,
    existing_logical_id: Option<LogicalCallId>,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<(), DialectError> {
    let trimmed = section.trim();
    if trimmed.is_empty() {
        return Err(DialectError::MalformedToolCall {
            dialect: DialectKind::Qwen,
            detail: "empty tool_call section".to_owned(),
        });
    }

    if !plural && trimmed.starts_with('{') {
        let parsed = parse_hermes_json_envelope(
            DialectKind::Qwen,
            section,
            ctx.hints(),
            ctx.enforce_known_tools(),
            ctx.json_limits(),
        )?;
        let logical_call_id = if let Some(id) = existing_logical_id {
            id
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
            Some(raw_native) => {
                Some(ctx.register_native_call_id(logical_call_id, raw_native.as_str())?)
            }
            None => None,
        };
        let spec = ToolCallSpec {
            logical_call_id,
            provider_call_id,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: parsed.tool_name,
            arguments_json: parsed.arguments,
        };
        let raw_block = format!("{SINGULAR_OPEN}{section}{SINGULAR_CLOSE}");
        ctx.record_copied(raw_block.len());
        ctx.record_completed_call(spec, raw_block, events);
        return Ok(());
    }

    if trimmed.starts_with(FUNCTION_PREFIX) {
        return parse_qwen_function_blocks(trimmed, ctx, events);
    }

    if plural && trimmed.starts_with('<') {
        return parse_qwen_self_closing_elements(trimmed, ctx, events);
    }

    Err(DialectError::MalformedToolCall {
        dialect: DialectKind::Qwen,
        detail: "unrecognized Qwen tool_call payload format".to_owned(),
    })
}

fn parse_qwen_function_blocks(
    section: &str,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<(), DialectError> {
    let mut rest = section.trim();
    let mut count: usize = 0;

    while !rest.is_empty() {
        let Some(after_prefix) = rest.strip_prefix(FUNCTION_PREFIX) else {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Qwen,
                detail: "unexpected content between <function=...> blocks".to_owned(),
            });
        };
        let Some(open_end) = after_prefix.find('>') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: "unterminated <function=...> opening tag".to_owned(),
            });
        };
        let raw_name = after_prefix.get(..open_end).unwrap_or_default();
        if raw_name.contains(['<', '=', ' ', '\t', '\r', '\n']) {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("malformed function tag name `{raw_name}`"),
            });
        }
        let tool_name = ctx.validate_tool_name(raw_name)?;
        let body_start = open_end
            .checked_add(1)
            .and_then(|offset| after_prefix.get(offset..))
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_function_open",
            })?;

        let Some(close_pos) = body_start.find(FUNCTION_CLOSE_PREFIX) else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("missing </function> closer for `{tool_name}`"),
            });
        };
        let inner_body = body_start.get(..close_pos).unwrap_or_default();
        let close_tail = body_start.get(close_pos..).unwrap_or_default();
        let Some(close_gt) = close_tail.find('>') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("unterminated </function> tag for `{tool_name}`"),
            });
        };
        let close_tag = close_tail
            .get(..close_gt.saturating_add(1))
            .unwrap_or_default();
        let close_suffix = close_tail
            .get(FUNCTION_CLOSE_PREFIX.len()..close_gt)
            .unwrap_or_default();
        if !close_suffix.is_empty() {
            let Some(spelled_name) = close_suffix.strip_prefix('=') else {
                return Err(DialectError::MalformedToolCall {
                    dialect: DialectKind::Qwen,
                    detail: format!("invalid closing function tag `{close_tag}`"),
                });
            };
            if spelled_name.trim() != tool_name {
                return Err(DialectError::AmbiguousToolCall {
                    dialect: DialectKind::Qwen,
                    detail: format!(
                        "mismatched closing tag `</function={spelled_name}>` for `{tool_name}`"
                    ),
                });
            }
        }

        let arguments = parse_qwen_parameters(&tool_name, inner_body, ctx)?;
        let logical_call_id = ctx.allocate_call_id()?;
        events.push(DialectScanEvent::ToolCallStarted {
            logical_call_id,
            provider_call_id: None,
            tool_name: tool_name.clone(),
        });
        let spec = ToolCallSpec {
            logical_call_id,
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: tool_name.clone(),
            arguments_json: Value::Object(arguments),
        };
        let raw_block = format!("{FUNCTION_PREFIX}{raw_name}>{inner_body}{close_tag}");
        ctx.record_copied(raw_block.len());
        ctx.record_completed_call(spec, raw_block, events);
        count = count
            .checked_add(1)
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_function_count",
            })?;

        rest = close_tail
            .get(close_gt.saturating_add(1)..)
            .unwrap_or_default()
            .trim();
    }

    if count == 0 {
        return Err(DialectError::MalformedToolCall {
            dialect: DialectKind::Qwen,
            detail: "no valid <function=...> calls found".to_owned(),
        });
    }
    Ok(())
}

fn parse_qwen_parameters(
    tool_name: &str,
    body: &str,
    ctx: &ScannerContext,
) -> Result<Map<String, Value>, DialectError> {
    let mut args = Map::new();
    let mut rest = body.trim();
    let mut param_count: usize = 0;

    while !rest.is_empty() {
        let Some(after_prefix) = rest.strip_prefix(PARAMETER_PREFIX) else {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("unexpected content inside <function={tool_name}> body"),
            });
        };
        let Some(open_end) = after_prefix.find('>') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("unterminated <parameter=...> tag in `{tool_name}`"),
            });
        };
        let key = after_prefix.get(..open_end).unwrap_or_default().trim();
        if key.is_empty() || key.contains(['<', '>', '=', ' ', '\t', '\r', '\n']) {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("invalid parameter name `{key}` in `{tool_name}`"),
            });
        }
        if args.contains_key(key) {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("duplicate parameter `{key}` in `{tool_name}`"),
            });
        }
        let next_count = param_count
            .checked_add(1)
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_param_count",
            })?;
        if next_count > ctx.max_args_per_call() {
            return Err(DialectError::ArgumentLimitExceeded {
                dialect: DialectKind::Qwen,
                tool_name: tool_name.to_owned(),
                limit: ctx.max_args_per_call(),
                actual: next_count,
            });
        }
        param_count = next_count;

        let after_open = after_prefix
            .get(open_end.saturating_add(1)..)
            .unwrap_or_default();
        let Some((raw_val, after_close)) = after_open.split_once(PARAMETER_CLOSE) else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("missing </parameter> closing tag for `{key}` in `{tool_name}`"),
            });
        };
        let stripped = strip_single_boundary_newlines(raw_val);
        let hint = ctx.hints().parameter_hint(tool_name, key);
        let coerced = coerce_text_argument(
            DialectKind::Qwen,
            tool_name,
            key,
            stripped,
            hint,
            ctx.json_limits(),
        )?;
        args.insert(key.to_owned(), coerced);
        rest = after_close.trim();
    }
    Ok(args)
}

fn strip_single_boundary_newlines(raw: &str) -> &str {
    let without_leading = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    without_leading
        .strip_suffix("\r\n")
        .or_else(|| without_leading.strip_suffix('\n'))
        .unwrap_or(without_leading)
}

fn parse_qwen_self_closing_elements(
    section: &str,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<(), DialectError> {
    let mut rest = section.trim();
    let mut count: usize = 0;

    while !rest.is_empty() {
        let Some(after_lt) = rest.strip_prefix('<') else {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Qwen,
                detail: "unexpected non-element text inside <tool_calls>".to_owned(),
            });
        };
        let (element_body, after_element) = split_self_closing_element(after_lt)?;
        let (raw_name, attr_slice) = split_element_name_and_attrs(element_body);
        let tool_name = ctx.validate_tool_name(raw_name)?;
        let arguments = parse_xml_attributes(&tool_name, attr_slice, ctx)?;
        let logical_call_id = ctx.allocate_call_id()?;
        events.push(DialectScanEvent::ToolCallStarted {
            logical_call_id,
            provider_call_id: None,
            tool_name: tool_name.clone(),
        });
        let spec = ToolCallSpec {
            logical_call_id,
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name,
            arguments_json: Value::Object(arguments),
        };
        let raw_block = format!("<{element_body}/>");
        ctx.record_copied(raw_block.len());
        ctx.record_completed_call(spec, raw_block, events);
        count = count
            .checked_add(1)
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_xml_element_count",
            })?;
        rest = after_element.trim();
    }

    if count == 0 {
        return Err(DialectError::MalformedToolCall {
            dialect: DialectKind::Qwen,
            detail: "no self-closing tool elements found inside <tool_calls>".to_owned(),
        });
    }
    Ok(())
}

fn split_self_closing_element(after_lt: &str) -> Result<(&str, &str), DialectError> {
    let mut in_quote: Option<char> = None;
    let mut cursor: usize = 0;
    while let Some(rest) = after_lt.get(cursor..) {
        if rest.is_empty() {
            break;
        }
        if let Some(quote) = in_quote {
            let Some(ch) = rest.chars().next() else {
                break;
            };
            if ch == quote {
                in_quote = None;
            }
            cursor = cursor
                .checked_add(ch.len_utf8())
                .ok_or(DialectError::ArithmeticOverflow {
                    context: "qwen_xml_scan",
                })?;
            continue;
        }
        if rest.starts_with("/>") {
            let body = after_lt.get(..cursor).unwrap_or_default();
            let tail = after_lt.get(cursor.saturating_add(2)..).unwrap_or_default();
            return Ok((body, tail));
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
        } else if ch == '<' || ch == '>' {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: "expected self-closing <tool ... /> element inside <tool_calls>".to_owned(),
            });
        }
        cursor = cursor
            .checked_add(ch.len_utf8())
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_xml_scan",
            })?;
    }
    Err(DialectError::MalformedToolCall {
        dialect: DialectKind::Qwen,
        detail: "unterminated self-closing element inside <tool_calls>".to_owned(),
    })
}

fn split_element_name_and_attrs(element_body: &str) -> (&str, &str) {
    let trimmed = element_body.trim();
    let name_end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let name = trimmed.get(..name_end).unwrap_or_default();
    let attrs = trimmed.get(name_end..).unwrap_or_default().trim();
    (name, attrs)
}

fn parse_xml_attributes(
    tool_name: &str,
    raw_attrs: &str,
    ctx: &ScannerContext,
) -> Result<Map<String, Value>, DialectError> {
    let mut args = Map::new();
    let mut rest = raw_attrs.trim();
    let mut attr_count: usize = 0;

    while !rest.is_empty() {
        let Some(eq_pos) = rest.find('=') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("malformed attribute in <{tool_name} ... />"),
            });
        };
        let key = rest.get(..eq_pos).unwrap_or_default().trim();
        if key.is_empty()
            || !key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
        {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("invalid attribute name `{key}` in `{tool_name}`"),
            });
        }
        if args.contains_key(key) {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("duplicate attribute `{key}` in `{tool_name}`"),
            });
        }
        let next_count = attr_count
            .checked_add(1)
            .ok_or(DialectError::ArithmeticOverflow {
                context: "qwen_attr_count",
            })?;
        if next_count > ctx.max_args_per_call() {
            return Err(DialectError::ArgumentLimitExceeded {
                dialect: DialectKind::Qwen,
                tool_name: tool_name.to_owned(),
                limit: ctx.max_args_per_call(),
                actual: next_count,
            });
        }
        attr_count = next_count;

        let after_eq = rest
            .get(eq_pos.saturating_add(1)..)
            .unwrap_or_default()
            .trim_start();
        let Some(quote) = after_eq
            .chars()
            .next()
            .filter(|ch| *ch == '"' || *ch == '\'')
        else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("attribute `{key}` in `{tool_name}` must be quoted"),
            });
        };
        let after_quote = after_eq.get(quote.len_utf8()..).unwrap_or_default();
        let Some((raw_value, remaining)) = after_quote.split_once(quote) else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::Qwen,
                detail: format!("unterminated attribute value for `{key}` in `{tool_name}`"),
            });
        };
        let hint = ctx.hints().parameter_hint(tool_name, key);
        let coerced = coerce_text_argument(
            DialectKind::Qwen,
            tool_name,
            key,
            raw_value,
            hint,
            ctx.json_limits(),
        )?;
        args.insert(key.to_owned(), coerced);
        rest = remaining.trim_start();
    }
    Ok(args)
}
