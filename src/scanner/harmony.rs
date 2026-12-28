//! Streaming scanner for [`DialectKind::Harmony`]
//! (`<|start|>assistant<|channel|>commentary to=functions.name<|message|>{...}<|call|>`).

use oms_contracts::{ExecutionOwner, LogicalCallId, ToolCallSpec};

use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        incremental::{JsonCloseTagScanner, ScanStep},
        util::{
            drain_prefix, drop_prefix, ensure_buffer_within, find_earliest_token,
            partial_suffix_overlap, partial_suffix_overlap_any, push_prefix_bounded,
        },
    },
    schema::parse_strict_arguments_object,
};

pub(crate) const HARMONY_START: &str = "<|start|>";
pub(crate) const HARMONY_END: &str = "<|end|>";
pub(crate) const HARMONY_MESSAGE: &str = "<|message|>";
pub(crate) const HARMONY_CHANNEL: &str = "<|channel|>";
pub(crate) const HARMONY_CONSTRAIN: &str = "<|constrain|>";
pub(crate) const HARMONY_RETURN: &str = "<|return|>";
pub(crate) const HARMONY_CALL: &str = "<|call|>";

const ALL_TOKENS: &[&str] = &[
    HARMONY_START,
    HARMONY_END,
    HARMONY_MESSAGE,
    HARMONY_CHANNEL,
    HARMONY_CONSTRAIN,
    HARMONY_RETURN,
    HARMONY_CALL,
];
const BODY_TOKENS: &[&str] = &[
    HARMONY_END,
    HARMONY_CALL,
    HARMONY_RETURN,
    HARMONY_START,
    HARMONY_CHANNEL,
    HARMONY_MESSAGE,
    HARMONY_CONSTRAIN,
];
const TOOL_TERMINATORS: &[&str] = &[
    HARMONY_CALL,
    HARMONY_END,
    HARMONY_RETURN,
    HARMONY_START,
    HARMONY_CHANNEL,
];

#[derive(Debug)]
enum HarmonyBodyMode {
    Text,
    Thinking,
    Tool {
        logical_call_id: LogicalCallId,
        tool_name: String,
        raw_prefix: String,
        args_buf: String,
        close_scanner: JsonCloseTagScanner,
    },
}

#[derive(Debug)]
enum HarmonyState {
    Outside,
    InHeader {
        started_with_channel: bool,
        header_buf: String,
    },
    InBody {
        mode: HarmonyBodyMode,
    },
}

#[derive(Debug, Clone, Copy)]
struct ParsedHarmonyHeader<'hdr> {
    role: &'hdr str,
    channel: &'hdr str,
    recipient: &'hdr str,
}

/// Streaming state machine for Harmony channel & tool-call markup.
#[derive(Debug)]
pub(super) struct HarmonyScanner {
    buf: String,
    state: HarmonyState,
}

impl HarmonyScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: HarmonyState::Outside,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            HarmonyState::InHeader { header_buf, .. } => header_buf.len(),
            HarmonyState::InBody {
                mode:
                    HarmonyBodyMode::Tool {
                        raw_prefix,
                        args_buf,
                        ..
                    },
            } => raw_prefix.len().saturating_add(args_buf.len()),
            HarmonyState::Outside
            | HarmonyState::InBody {
                mode: HarmonyBodyMode::Text | HarmonyBodyMode::Thinking,
            } => 0,
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        matches!(
            self.state,
            HarmonyState::InHeader { .. }
                | HarmonyState::InBody {
                    mode: HarmonyBodyMode::Tool { .. }
                }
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
            HarmonyState::Outside => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                Ok(())
            }
            HarmonyState::InHeader { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::Harmony,
                detail: "missing <|message|> after Harmony header",
            }),
            HarmonyState::InBody {
                mode: HarmonyBodyMode::Text,
            } => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
                self.state = HarmonyState::Outside;
                Ok(())
            }
            HarmonyState::InBody {
                mode: HarmonyBodyMode::Thinking,
            } => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = HarmonyState::Outside;
                Ok(())
            }
            HarmonyState::InBody {
                mode: HarmonyBodyMode::Tool { .. },
            } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::Harmony,
                detail: "missing <|call|> closing token for Harmony tool call",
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
            let current = std::mem::replace(&mut self.state, HarmonyState::Outside);
            match current {
                HarmonyState::Outside => {
                    ctx.record_scanned(self.buf.len());
                    if let Some((found_at, token)) = find_earliest_token(&self.buf, ALL_TOKENS) {
                        if found_at > 0 {
                            let text = drain_prefix(&mut self.buf, found_at);
                            if !text.is_empty() {
                                events.push(DialectScanEvent::TextDelta(text));
                            }
                        }
                        drop_prefix(&mut self.buf, token.len());
                        match token {
                            HARMONY_START => {
                                self.state = HarmonyState::InHeader {
                                    started_with_channel: false,
                                    header_buf: String::new(),
                                };
                            }
                            HARMONY_CHANNEL => {
                                self.state = HarmonyState::InHeader {
                                    started_with_channel: true,
                                    header_buf: String::new(),
                                };
                            }
                            HARMONY_END | HARMONY_RETURN => {
                                self.state = HarmonyState::Outside;
                            }
                            HARMONY_CALL | HARMONY_MESSAGE | HARMONY_CONSTRAIN => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Harmony,
                                    tag: token.to_owned(),
                                });
                            }
                            _ => {}
                        }
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap_any(&self.buf, ALL_TOKENS)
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
                            DialectKind::Harmony,
                            "lookahead",
                        )?;
                        break;
                    }
                }
                HarmonyState::InHeader {
                    started_with_channel,
                    mut header_buf,
                } => {
                    ctx.record_scanned(self.buf.len());
                    if let Some(msg_at) = self.buf.find(HARMONY_MESSAGE) {
                        push_prefix_bounded(
                            &mut self.buf,
                            msg_at,
                            &mut header_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Harmony,
                            "header",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, HARMONY_MESSAGE.len());
                        let parsed = parse_harmony_header(&header_buf, started_with_channel)?;
                        let raw_prefix = if started_with_channel {
                            format!("{HARMONY_CHANNEL}{header_buf}{HARMONY_MESSAGE}")
                        } else {
                            format!("{HARMONY_START}{header_buf}{HARMONY_MESSAGE}")
                        };
                        ctx.record_copied(raw_prefix.len());
                        let mode = enter_harmony_body(parsed, raw_prefix, ctx, events)?;
                        self.state = HarmonyState::InBody { mode };
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap(&self.buf, HARMONY_MESSAGE)
                        };
                        let commit_len = self.buf.len().saturating_sub(hold);
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            &mut header_buf,
                            ctx.max_header_bytes(),
                            DialectKind::Harmony,
                            "header",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Harmony,
                            "lookahead",
                        )?;
                        self.state = HarmonyState::InHeader {
                            started_with_channel,
                            header_buf,
                        };
                        break;
                    }
                }
                HarmonyState::InBody {
                    mode:
                        HarmonyBodyMode::Tool {
                            logical_call_id,
                            tool_name,
                            raw_prefix,
                            mut args_buf,
                            mut close_scanner,
                        },
                } => match close_scanner.scan(&self.buf, TOOL_TERMINATORS, is_final, ctx) {
                    ScanStep::Found { index, token } => {
                        if token == HARMONY_START || token == HARMONY_CHANNEL {
                            return Err(DialectError::UnterminatedToolCall {
                                dialect: DialectKind::Harmony,
                                detail: "new Harmony header opened before <|call|> closed active tool call",
                            });
                        }
                        push_prefix_bounded(
                            &mut self.buf,
                            index,
                            &mut args_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Harmony,
                            "tool_body",
                            ctx,
                        )?;
                        drop_prefix(&mut self.buf, token.len());
                        let arguments = parse_strict_arguments_object(
                            DialectKind::Harmony,
                            &tool_name,
                            &args_buf,
                            ctx.json_limits(),
                        )?;
                        let spec = ToolCallSpec {
                            logical_call_id,
                            provider_call_id: None,
                            provider_item_id: None,
                            execution_owner: ExecutionOwner::Host,
                            tool_name,
                            arguments_json: arguments,
                        };
                        let raw_block = format!("{raw_prefix}{args_buf}{token}");
                        ctx.record_copied(raw_block.len());
                        ctx.record_completed_call(spec, raw_block, events);
                        self.state = HarmonyState::Outside;
                    }
                    ScanStep::Commit { commit_len } => {
                        push_prefix_bounded(
                            &mut self.buf,
                            commit_len,
                            &mut args_buf,
                            ctx.max_tool_body_bytes(),
                            DialectKind::Harmony,
                            "tool_body",
                            ctx,
                        )?;
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Harmony,
                            "lookahead",
                        )?;
                        self.state = HarmonyState::InBody {
                            mode: HarmonyBodyMode::Tool {
                                logical_call_id,
                                tool_name,
                                raw_prefix,
                                args_buf,
                                close_scanner,
                            },
                        };
                        break;
                    }
                },
                HarmonyState::InBody { mode } => {
                    ctx.record_scanned(self.buf.len());
                    let is_thinking = matches!(mode, HarmonyBodyMode::Thinking);
                    if let Some((found_at, token)) = find_earliest_token(&self.buf, BODY_TOKENS) {
                        if found_at > 0 {
                            let piece = drain_prefix(&mut self.buf, found_at);
                            if !piece.is_empty() {
                                if is_thinking {
                                    events.push(DialectScanEvent::ReasoningDelta(piece));
                                } else {
                                    events.push(DialectScanEvent::TextDelta(piece));
                                }
                            }
                        }
                        drop_prefix(&mut self.buf, token.len());
                        match token {
                            HARMONY_END | HARMONY_RETURN => {
                                self.state = HarmonyState::Outside;
                            }
                            HARMONY_START => {
                                self.state = HarmonyState::InHeader {
                                    started_with_channel: false,
                                    header_buf: String::new(),
                                };
                            }
                            HARMONY_CHANNEL => {
                                self.state = HarmonyState::InHeader {
                                    started_with_channel: true,
                                    header_buf: String::new(),
                                };
                            }
                            HARMONY_CALL | HARMONY_MESSAGE | HARMONY_CONSTRAIN => {
                                return Err(DialectError::UnexpectedClosingTag {
                                    dialect: DialectKind::Harmony,
                                    tag: token.to_owned(),
                                });
                            }
                            _ => {}
                        }
                    } else {
                        let hold = if is_final {
                            0
                        } else {
                            partial_suffix_overlap_any(&self.buf, BODY_TOKENS)
                        };
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 {
                            let piece = drain_prefix(&mut self.buf, emit_len);
                            if !piece.is_empty() {
                                if is_thinking {
                                    events.push(DialectScanEvent::ReasoningDelta(piece));
                                } else {
                                    events.push(DialectScanEvent::TextDelta(piece));
                                }
                            }
                        }
                        ensure_buffer_within(
                            self.buf.len(),
                            ctx.max_lookahead_bytes(),
                            DialectKind::Harmony,
                            "lookahead",
                        )?;
                        self.state = HarmonyState::InBody { mode };
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

fn enter_harmony_body(
    header: ParsedHarmonyHeader<'_>,
    raw_prefix: String,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<HarmonyBodyMode, DialectError> {
    if header.role.starts_with("functions.") {
        return Err(DialectError::FabricatedToolResult {
            dialect: DialectKind::Harmony,
            marker: format!("{HARMONY_START}{}", header.role),
        });
    }
    if !header.role.is_empty() && header.role != "assistant" {
        return Err(DialectError::MalformedToolCall {
            dialect: DialectKind::Harmony,
            detail: format!("unexpected non-assistant Harmony role `{}`", header.role),
        });
    }

    if !header.recipient.is_empty() && header.recipient != "assistant" {
        if !header.channel.is_empty() && header.channel != "commentary" {
            return Err(DialectError::AmbiguousToolCall {
                dialect: DialectKind::Harmony,
                detail: format!(
                    "tool calls are only permitted on the Harmony `commentary` channel, got `{}`",
                    header.channel
                ),
            });
        }
        let raw_tool_name = header
            .recipient
            .strip_prefix("functions.")
            .unwrap_or(header.recipient);
        let tool_name = ctx.validate_tool_name(raw_tool_name)?;
        let logical_call_id = ctx.allocate_call_id()?;
        events.push(DialectScanEvent::ToolCallStarted {
            logical_call_id,
            provider_call_id: None,
            tool_name: tool_name.clone(),
        });
        return Ok(HarmonyBodyMode::Tool {
            logical_call_id,
            tool_name,
            raw_prefix,
            args_buf: String::new(),
            close_scanner: JsonCloseTagScanner::json_or_plain(),
        });
    }

    if header.channel == "analysis" && ctx.parse_thinking() {
        Ok(HarmonyBodyMode::Thinking)
    } else {
        Ok(HarmonyBodyMode::Text)
    }
}

fn parse_harmony_header(
    raw_header: &str,
    started_with_channel: bool,
) -> Result<ParsedHarmonyHeader<'_>, DialectError> {
    let (role_part, channel_part) = if started_with_channel {
        ("", raw_header)
    } else if let Some(ch_pos) = raw_header.find(HARMONY_CHANNEL) {
        let pre = raw_header.get(..ch_pos).unwrap_or_default();
        let post = raw_header
            .get(ch_pos.saturating_add(HARMONY_CHANNEL.len())..)
            .unwrap_or_default();
        (pre, post)
    } else {
        (raw_header, "")
    };

    let first_role_token = first_word(role_part);
    let role = if first_role_token.starts_with("to=") {
        ""
    } else {
        first_role_token
    };
    let channel = first_word(channel_part);
    let recipient = find_recipient(raw_header)?;
    Ok(ParsedHarmonyHeader {
        role,
        channel,
        recipient,
    })
}

fn first_word(text: &str) -> &str {
    let trimmed = text.trim_start();
    let end = trimmed
        .find(|ch: char| ch == '<' || ch.is_whitespace())
        .unwrap_or(trimmed.len());
    trimmed.get(..end).unwrap_or_default()
}

fn find_recipient(header: &str) -> Result<&str, DialectError> {
    let mut found: Option<&str> = None;
    for token in header.split_whitespace() {
        if let Some(after_eq) = token.strip_prefix("to=") {
            let clean = after_eq.split('<').next().unwrap_or_default();
            if clean.is_empty() {
                return Err(DialectError::MalformedToolCall {
                    dialect: DialectKind::Harmony,
                    detail: "empty `to=` recipient in Harmony header".to_owned(),
                });
            }
            if found.is_some() {
                return Err(DialectError::AmbiguousToolCall {
                    dialect: DialectKind::Harmony,
                    detail: "duplicate `to=` recipient in Harmony header".to_owned(),
                });
            }
            found = Some(clean);
        }
    }
    Ok(found.unwrap_or(""))
}
