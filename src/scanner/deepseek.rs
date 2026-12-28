//! Streaming scanner for [`DialectKind::DeepSeek`] supporting both `DeepSeek` native template
//! tokens (`<｜tool▁calls▁begin｜>...`) and `DeepSeek` DSML (`<｜DSML｜tool_calls>...` /
//! `<|DSML|tool_calls>...`, `<｜DSML｜function_calls>...`).

mod dsml;
mod tokens;

use oms_contracts::{ExecutionOwner, LogicalCallId, ToolCallSpec};
use serde_json::{Map, Value};

use self::tokens::{
    CODE_FENCE, DEEPSEEK_EOT, DEEPSEEK_PAD, DEEPSEEK_TOOL_OUTPUTS_BEGIN, DEEPSEEK_TOOL_OUTPUTS_END,
    DSML_FUNC_CALLS_CLOSE_ASCII, DSML_FUNC_CALLS_CLOSE_FW, DSML_FUNC_CALLS_OPEN_ASCII,
    DSML_FUNC_CALLS_OPEN_FW, DSML_INVOKE_CLOSE_ASCII, DSML_INVOKE_CLOSE_FW, DSML_INVOKE_OPEN_ASCII,
    DSML_INVOKE_OPEN_FW, DSML_PARAM_CLOSE_ASCII, DSML_PARAM_CLOSE_FW, DSML_PARAM_OPEN_ASCII,
    DSML_PARAM_OPEN_FW, DSML_TOOL_CALLS_CLOSE_ASCII, DSML_TOOL_CALLS_CLOSE_FW,
    DSML_TOOL_CALLS_OPEN_ASCII, DSML_TOOL_CALLS_OPEN_FW, DsmlEnvelope, LEGACY_JSON_FENCE,
    LEGACY_TOOL_TYPE, MarkdownCodeTracker, OUTSIDE_LITERALS_NO_THINK, OUTSIDE_LITERALS_WITH_THINK,
    THINK_CLOSE, THINK_OPEN, find_earliest_outside_token, find_native_args_terminator_incremental,
    find_template_token, template_token_at_start, template_token_partial_len,
};
pub(crate) use self::tokens::{
    DEEPSEEK_ASSISTANT, DEEPSEEK_BOS, DEEPSEEK_EOS, DEEPSEEK_TOOL_CALL_BEGIN,
    DEEPSEEK_TOOL_CALL_END, DEEPSEEK_TOOL_CALLS_BEGIN, DEEPSEEK_TOOL_CALLS_END,
    DEEPSEEK_TOOL_OUTPUT_BEGIN, DEEPSEEK_TOOL_OUTPUT_END, DEEPSEEK_TOOL_SEPARATOR, DEEPSEEK_USER,
};
use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        incremental::IncrementalJsonDepthTracker,
        util::{
            checked_push_bounded, drain_prefix, drop_prefix, ensure_buffer_within,
            partial_suffix_overlap, partial_suffix_overlap_any, push_prefix_bounded,
        },
    },
    schema::parse_strict_arguments_object,
};

#[derive(Debug)]
struct OpenDsmlInvoke {
    envelope: DsmlEnvelope,
    logical_call_id: LogicalCallId,
    tool_name: String,
    arguments: Map<String, Value>,
    raw_block: String,
}

#[derive(Debug)]
struct OpenDsmlParam {
    invoke: OpenDsmlInvoke,
    param_name: String,
    string_attr: Option<bool>,
    param_buf: String,
}

#[derive(Debug)]
struct OpenNativeArgs {
    in_section: bool,
    legacy: bool,
    logical_call_id: LogicalCallId,
    tool_name: String,
    raw_prefix: String,
    args_buf: String,
    json_tracker: IncrementalJsonDepthTracker,
}

#[derive(Debug)]
enum DeepSeekState {
    Outside,
    InThinking,
    NativeSection,
    NativeHeader {
        in_section: bool,
        raw_prefix: String,
        header_buf: String,
    },
    NativeLegacyName {
        in_section: bool,
        raw_prefix: String,
        name_buf: String,
    },
    NativeArgs(OpenNativeArgs),
    DsmlSection {
        envelope: DsmlEnvelope,
    },
    DsmlInvokeOpenTag {
        envelope: DsmlEnvelope,
        tag_buf: String,
    },
    DsmlInvoke {
        invoke: OpenDsmlInvoke,
    },
    DsmlParamOpenTag {
        invoke: OpenDsmlInvoke,
        tag_buf: String,
    },
    DsmlParam(OpenDsmlParam),
}

enum DsmlInvokeStep {
    Transitioned,
    NeedMore(OpenDsmlInvoke),
}

/// Streaming state machine for `DeepSeek` native template and DSML tool-calling formats.
#[derive(Debug)]
pub(super) struct DeepSeekScanner {
    buf: String,
    state: DeepSeekState,
    code: MarkdownCodeTracker,
    strip_leading_ws: bool,
}

impl DeepSeekScanner {
    pub(super) const fn new() -> Self {
        Self {
            buf: String::new(),
            state: DeepSeekState::Outside,
            code: MarkdownCodeTracker::new(),
            strip_leading_ws: false,
        }
    }

    pub(super) fn buffered_len(&self) -> usize {
        let state_bytes = match &self.state {
            DeepSeekState::Outside
            | DeepSeekState::InThinking
            | DeepSeekState::NativeSection
            | DeepSeekState::DsmlSection { .. } => 0,
            DeepSeekState::NativeHeader {
                raw_prefix,
                header_buf,
                ..
            } => raw_prefix.len().saturating_add(header_buf.len()),
            DeepSeekState::NativeLegacyName {
                raw_prefix,
                name_buf,
                ..
            } => raw_prefix.len().saturating_add(name_buf.len()),
            DeepSeekState::NativeArgs(open) => {
                open.raw_prefix.len().saturating_add(open.args_buf.len())
            }
            DeepSeekState::DsmlInvokeOpenTag { tag_buf, .. } => tag_buf.len(),
            DeepSeekState::DsmlInvoke { invoke } => invoke.raw_block.len(),
            DeepSeekState::DsmlParamOpenTag { invoke, tag_buf } => {
                invoke.raw_block.len().saturating_add(tag_buf.len())
            }
            DeepSeekState::DsmlParam(open) => open
                .invoke
                .raw_block
                .len()
                .saturating_add(open.param_buf.len()),
        };
        self.buf.len().saturating_add(state_bytes)
    }

    pub(super) const fn is_inside_tool_call(&self) -> bool {
        !matches!(
            self.state,
            DeepSeekState::Outside | DeepSeekState::InThinking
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
            DeepSeekState::Outside => {
                if !self.buf.is_empty() {
                    let tail = std::mem::take(&mut self.buf);
                    self.emit_text(&tail, events);
                }
                Ok(())
            }
            DeepSeekState::InThinking => {
                if !self.buf.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.state = DeepSeekState::Outside;
                Ok(())
            }
            DeepSeekState::NativeSection => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: "missing <｜tool▁calls▁end｜> closing token",
            }),
            DeepSeekState::NativeHeader { .. } | DeepSeekState::NativeLegacyName { .. } => {
                Err(DialectError::UnterminatedHeader {
                    dialect: DialectKind::DeepSeek,
                    detail: "unterminated DeepSeek tool call header",
                })
            }
            DeepSeekState::NativeArgs(_) => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: "missing <｜tool▁call▁end｜> closing token",
            }),
            DeepSeekState::DsmlSection { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: "missing DSML tool_calls/function_calls closing tag",
            }),
            DeepSeekState::DsmlInvokeOpenTag { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::DeepSeek,
                detail: "unterminated DSML invoke opening tag",
            }),
            DeepSeekState::DsmlInvoke { .. } => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: "missing DSML </｜DSML｜invoke> closing tag",
            }),
            DeepSeekState::DsmlParamOpenTag { .. } => Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::DeepSeek,
                detail: "unterminated DSML parameter opening tag",
            }),
            DeepSeekState::DsmlParam(_) => Err(DialectError::UnterminatedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: "missing DSML </｜DSML｜parameter> closing tag",
            }),
        }
    }

    fn emit_text(&mut self, text: &str, events: &mut Vec<DialectScanEvent>) {
        if text.is_empty() {
            return;
        }
        self.code.advance(text);
        events.push(DialectScanEvent::TextDelta(text.to_owned()));
    }

    fn consume(
        &mut self,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<(), DialectError> {
        while !self.buf.is_empty() {
            let current = std::mem::replace(&mut self.state, DeepSeekState::Outside);
            match current {
                DeepSeekState::Outside => {
                    if !self.consume_outside(is_final, ctx, events)? {
                        break;
                    }
                }
                DeepSeekState::InThinking => {
                    if !self.consume_thinking(is_final, ctx, events)? {
                        self.state = DeepSeekState::InThinking;
                        break;
                    }
                }
                DeepSeekState::NativeSection => {
                    if !self.consume_native_section(is_final, ctx)? {
                        self.state = DeepSeekState::NativeSection;
                        break;
                    }
                }
                DeepSeekState::NativeHeader {
                    in_section,
                    raw_prefix,
                    header_buf,
                } => {
                    if !self.consume_native_header(
                        in_section, raw_prefix, header_buf, is_final, ctx, events,
                    )? {
                        break;
                    }
                }
                DeepSeekState::NativeLegacyName {
                    in_section,
                    raw_prefix,
                    name_buf,
                } => {
                    if !self.consume_native_legacy_name(
                        in_section, raw_prefix, name_buf, is_final, ctx, events,
                    )? {
                        break;
                    }
                }
                DeepSeekState::NativeArgs(open) => {
                    if !self.consume_native_args(open, is_final, ctx, events)? {
                        break;
                    }
                }
                DeepSeekState::DsmlSection { envelope } => {
                    if !self.consume_dsml_section(envelope, is_final, ctx)? {
                        self.state = DeepSeekState::DsmlSection { envelope };
                        break;
                    }
                }
                DeepSeekState::DsmlInvokeOpenTag { envelope, tag_buf } => {
                    if !self
                        .consume_dsml_invoke_open_tag(envelope, tag_buf, is_final, ctx, events)?
                    {
                        break;
                    }
                }
                DeepSeekState::DsmlInvoke { invoke } => {
                    match self.consume_dsml_invoke(invoke, is_final, ctx, events)? {
                        DsmlInvokeStep::Transitioned => {}
                        DsmlInvokeStep::NeedMore(kept) => {
                            self.state = DeepSeekState::DsmlInvoke { invoke: kept };
                            break;
                        }
                    }
                }
                DeepSeekState::DsmlParamOpenTag { invoke, tag_buf } => {
                    if !self.consume_dsml_param_open_tag(invoke, tag_buf, is_final, ctx)? {
                        break;
                    }
                }
                DeepSeekState::DsmlParam(open) => {
                    if !self.consume_dsml_param(open, is_final, ctx, events)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn consume_thinking(
        &mut self,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        if let Some(close_at) = self.buf.find(THINK_CLOSE) {
            if close_at > 0 {
                let thought = drain_prefix(&mut self.buf, close_at);
                if !thought.is_empty() {
                    events.push(DialectScanEvent::ReasoningDelta(thought));
                }
            }
            drop_prefix(&mut self.buf, THINK_CLOSE.len());
            self.state = DeepSeekState::Outside;
            return Ok(true);
        }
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
            DialectKind::DeepSeek,
            "lookahead",
        )?;
        Ok(false)
    }

    fn consume_native_header(
        &mut self,
        in_section: bool,
        mut raw_prefix: String,
        mut header_buf: String,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        let Some(sep) = find_template_token(&self.buf, &[DEEPSEEK_TOOL_SEPARATOR], 0) else {
            let hold = if is_final {
                0
            } else {
                template_token_partial_len(&self.buf)
            };
            let commit_len = self.buf.len().saturating_sub(hold);
            push_prefix_bounded(
                &mut self.buf,
                commit_len,
                &mut header_buf,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
                ctx,
            )?;
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            self.state = DeepSeekState::NativeHeader {
                in_section,
                raw_prefix,
                header_buf,
            };
            return Ok(false);
        };
        push_prefix_bounded(
            &mut self.buf,
            sep.index,
            &mut header_buf,
            ctx.max_header_bytes(),
            DialectKind::DeepSeek,
            "header",
            ctx,
        )?;
        let raw_sep = drain_prefix(&mut self.buf, sep.raw_len);
        checked_push_bounded(
            &mut raw_prefix,
            &header_buf,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
        )?;
        checked_push_bounded(
            &mut raw_prefix,
            &raw_sep,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
        )?;
        ctx.record_copied(header_buf.len().saturating_add(raw_sep.len()));
        let head = header_buf.trim();
        if head == LEGACY_TOOL_TYPE {
            self.state = DeepSeekState::NativeLegacyName {
                in_section,
                raw_prefix,
                name_buf: String::new(),
            };
        } else {
            let tool_name = ctx.validate_tool_name(head)?;
            let logical_call_id = ctx.allocate_call_id()?;
            events.push(DialectScanEvent::ToolCallStarted {
                logical_call_id,
                provider_call_id: None,
                tool_name: tool_name.clone(),
            });
            self.state = DeepSeekState::NativeArgs(OpenNativeArgs {
                in_section,
                legacy: false,
                logical_call_id,
                tool_name,
                raw_prefix,
                args_buf: String::new(),
                json_tracker: IncrementalJsonDepthTracker::new(),
            });
        }
        Ok(true)
    }

    fn consume_native_legacy_name(
        &mut self,
        in_section: bool,
        mut raw_prefix: String,
        mut name_buf: String,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        let Some(fence_at) = self.buf.find(LEGACY_JSON_FENCE) else {
            let hold = if is_final {
                0
            } else {
                partial_suffix_overlap(&self.buf, LEGACY_JSON_FENCE)
            };
            let commit_len = self.buf.len().saturating_sub(hold);
            push_prefix_bounded(
                &mut self.buf,
                commit_len,
                &mut name_buf,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
                ctx,
            )?;
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            self.state = DeepSeekState::NativeLegacyName {
                in_section,
                raw_prefix,
                name_buf,
            };
            return Ok(false);
        };
        push_prefix_bounded(
            &mut self.buf,
            fence_at,
            &mut name_buf,
            ctx.max_header_bytes(),
            DialectKind::DeepSeek,
            "header",
            ctx,
        )?;
        drop_prefix(&mut self.buf, LEGACY_JSON_FENCE.len());
        let tool_name = ctx.validate_tool_name(&name_buf)?;
        let logical_call_id = ctx.allocate_call_id()?;
        events.push(DialectScanEvent::ToolCallStarted {
            logical_call_id,
            provider_call_id: None,
            tool_name: tool_name.clone(),
        });
        let stripped_nl = if self.buf.starts_with("\r\n") {
            drop_prefix(&mut self.buf, 2);
            "\r\n"
        } else if self.buf.starts_with('\n') {
            drop_prefix(&mut self.buf, 1);
            "\n"
        } else {
            ""
        };
        checked_push_bounded(
            &mut raw_prefix,
            &name_buf,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
        )?;
        checked_push_bounded(
            &mut raw_prefix,
            LEGACY_JSON_FENCE,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
        )?;
        checked_push_bounded(
            &mut raw_prefix,
            stripped_nl,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
        )?;
        ctx.record_copied(
            name_buf
                .len()
                .saturating_add(LEGACY_JSON_FENCE.len())
                .saturating_add(stripped_nl.len()),
        );
        self.state = DeepSeekState::NativeArgs(OpenNativeArgs {
            in_section,
            legacy: true,
            logical_call_id,
            tool_name,
            raw_prefix,
            args_buf: String::new(),
            json_tracker: IncrementalJsonDepthTracker::new(),
        });
        Ok(true)
    }

    fn consume_native_args(
        &mut self,
        mut open: OpenNativeArgs,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        let Some(end_match) =
            find_native_args_terminator_incremental(&self.buf, open.legacy, open.json_tracker)
        else {
            let hold = if is_final {
                0
            } else {
                template_token_partial_len(&self.buf)
            };
            let commit_len = self.buf.len().saturating_sub(hold);
            let prev_len = open.args_buf.len();
            push_prefix_bounded(
                &mut self.buf,
                commit_len,
                &mut open.args_buf,
                ctx.max_tool_body_bytes(),
                DialectKind::DeepSeek,
                "tool_body",
                ctx,
            )?;
            if open.args_buf.len() > prev_len {
                open.json_tracker.advance(
                    open.args_buf.get(prev_len..).unwrap_or_default(),
                    open.legacy,
                );
            }
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            self.state = DeepSeekState::NativeArgs(open);
            return Ok(false);
        };
        push_prefix_bounded(
            &mut self.buf,
            end_match.index,
            &mut open.args_buf,
            ctx.max_tool_body_bytes(),
            DialectKind::DeepSeek,
            "tool_body",
            ctx,
        )?;
        let raw_end = drain_prefix(&mut self.buf, end_match.raw_len);
        let mut raw_args = open.args_buf.as_str();
        if open.legacy {
            if let Some(fence_pos) = raw_args.rfind(CODE_FENCE) {
                raw_args = raw_args.get(..fence_pos).unwrap_or(raw_args);
            }
        }
        let arguments = parse_strict_arguments_object(
            DialectKind::DeepSeek,
            &open.tool_name,
            raw_args,
            ctx.json_limits(),
        )?;
        let spec = ToolCallSpec {
            logical_call_id: open.logical_call_id,
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: open.tool_name,
            arguments_json: arguments,
        };
        let raw_block = format!("{}{}{raw_end}", open.raw_prefix, open.args_buf);
        ctx.record_copied(raw_block.len());
        ctx.record_completed_call(spec, raw_block, events);
        self.state = if open.in_section {
            DeepSeekState::NativeSection
        } else {
            DeepSeekState::Outside
        };
        Ok(true)
    }

    fn consume_outside(
        &mut self,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        if self.strip_leading_ws {
            let trimmed_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
            if trimmed_len > 0 {
                drop_prefix(&mut self.buf, trimmed_len);
            }
            if self.buf.is_empty() {
                return Ok(false);
            }
            self.strip_leading_ws = false;
        }

        ctx.record_scanned(self.buf.len());
        if !self.buf.contains('<') {
            let text = std::mem::take(&mut self.buf);
            self.emit_text(&text, events);
            return Ok(false);
        }

        let literals = if ctx.parse_thinking() {
            OUTSIDE_LITERALS_WITH_THINK
        } else {
            OUTSIDE_LITERALS_NO_THINK
        };

        let Some(matched) = find_earliest_outside_token(&self.buf, literals, self.code) else {
            let hold = if is_final {
                0
            } else {
                partial_suffix_overlap_any(&self.buf, literals)
                    .max(template_token_partial_len(&self.buf))
            };
            let emit_len = self.buf.len().saturating_sub(hold);
            if emit_len > 0 {
                let text = drain_prefix(&mut self.buf, emit_len);
                self.emit_text(&text, events);
            }
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            return Ok(false);
        };

        if matched.index > 0 {
            let text = drain_prefix(&mut self.buf, matched.index);
            self.emit_text(&text, events);
        }
        let raw_token = drain_prefix(&mut self.buf, matched.raw_len);
        match matched.canonical {
            DEEPSEEK_TOOL_CALLS_BEGIN => {
                self.state = DeepSeekState::NativeSection;
                Ok(true)
            }
            DEEPSEEK_TOOL_CALL_BEGIN => {
                self.state = DeepSeekState::NativeHeader {
                    in_section: false,
                    raw_prefix: raw_token,
                    header_buf: String::new(),
                };
                Ok(true)
            }
            THINK_OPEN => {
                self.state = DeepSeekState::InThinking;
                Ok(true)
            }
            DSML_TOOL_CALLS_OPEN_FW | DSML_TOOL_CALLS_OPEN_ASCII => {
                self.state = DeepSeekState::DsmlSection {
                    envelope: DsmlEnvelope::ToolCalls,
                };
                Ok(true)
            }
            DSML_FUNC_CALLS_OPEN_FW | DSML_FUNC_CALLS_OPEN_ASCII => {
                self.state = DeepSeekState::DsmlSection {
                    envelope: DsmlEnvelope::FunctionCalls,
                };
                Ok(true)
            }
            DEEPSEEK_TOOL_OUTPUT_BEGIN | DEEPSEEK_TOOL_OUTPUTS_BEGIN => {
                Err(DialectError::FabricatedToolResult {
                    dialect: DialectKind::DeepSeek,
                    marker: raw_token,
                })
            }
            DEEPSEEK_TOOL_CALL_END
            | DEEPSEEK_TOOL_CALLS_END
            | DEEPSEEK_TOOL_OUTPUT_END
            | DEEPSEEK_TOOL_OUTPUTS_END
            | DSML_TOOL_CALLS_CLOSE_FW
            | DSML_TOOL_CALLS_CLOSE_ASCII
            | DSML_FUNC_CALLS_CLOSE_FW
            | DSML_FUNC_CALLS_CLOSE_ASCII
            | DSML_INVOKE_CLOSE_FW
            | DSML_INVOKE_CLOSE_ASCII
            | DSML_PARAM_CLOSE_FW
            | DSML_PARAM_CLOSE_ASCII => Err(DialectError::UnexpectedClosingTag {
                dialect: DialectKind::DeepSeek,
                tag: raw_token,
            }),
            DSML_INVOKE_OPEN_FW
            | DSML_INVOKE_OPEN_ASCII
            | DSML_PARAM_OPEN_FW
            | DSML_PARAM_OPEN_ASCII => Err(DialectError::MalformedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: format!("bare DSML tag `{raw_token}` outside DSML wrapper"),
            }),
            DEEPSEEK_BOS | DEEPSEEK_EOS | DEEPSEEK_USER | DEEPSEEK_ASSISTANT | DEEPSEEK_PAD
            | DEEPSEEK_EOT => {
                self.strip_leading_ws = true;
                self.state = DeepSeekState::Outside;
                Ok(true)
            }
            _ => {
                self.state = DeepSeekState::Outside;
                Ok(true)
            }
        }
    }

    fn consume_native_section(
        &mut self,
        is_final: bool,
        ctx: &mut ScannerContext,
    ) -> Result<bool, DialectError> {
        let ws_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
        if ws_len > 0 {
            drop_prefix(&mut self.buf, ws_len);
        }
        if self.buf.is_empty() {
            return Ok(false);
        }
        ctx.record_scanned(self.buf.len());
        if let Some(lead) = template_token_at_start(&self.buf) {
            let raw = drain_prefix(&mut self.buf, lead.raw_len);
            match lead.canonical {
                DEEPSEEK_TOOL_CALLS_END => {
                    self.state = DeepSeekState::Outside;
                    return Ok(true);
                }
                DEEPSEEK_TOOL_CALL_BEGIN => {
                    self.state = DeepSeekState::NativeHeader {
                        in_section: true,
                        raw_prefix: raw,
                        header_buf: String::new(),
                    };
                    return Ok(true);
                }
                _ => {
                    return Err(DialectError::AmbiguousToolCall {
                        dialect: DialectKind::DeepSeek,
                        detail: format!(
                            "unexpected template token `{raw}` inside tool_calls section"
                        ),
                    });
                }
            }
        }
        if !is_final && template_token_partial_len(&self.buf) == self.buf.len() {
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            return Ok(false);
        }
        Err(DialectError::AmbiguousToolCall {
            dialect: DialectKind::DeepSeek,
            detail: "unexpected non-call content inside DeepSeek tool_calls section".to_owned(),
        })
    }
}
