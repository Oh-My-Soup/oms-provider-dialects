//! `DeepSeek` DSML (`<｜DSML｜tool_calls>`, `<|DSML|function_calls>`) section, invoke, and
//! parameter state transitions.

use oms_contracts::{ExecutionOwner, ToolCallSpec};
use serde_json::{Map, Value};

use super::{
    DeepSeekScanner, DeepSeekState, DsmlInvokeStep, OpenDsmlInvoke, OpenDsmlParam,
    tokens::{
        DSML_INVOKE_CLOSE_ASCII, DSML_INVOKE_CLOSE_FW, DSML_INVOKE_OPEN_ASCII, DSML_INVOKE_OPEN_FW,
        DSML_PARAM_CLOSERS, DSML_PARAM_OPEN_ASCII, DSML_PARAM_OPEN_FW, DsmlEnvelope,
        parse_dsml_open_tag,
    },
};
use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{
        DialectScanEvent, ScannerContext,
        util::{
            checked_push_bounded, drain_prefix, drop_prefix, ensure_buffer_within,
            find_earliest_token, partial_suffix_overlap_any, push_prefix_bounded,
        },
    },
    schema::{ParameterTypeHint, coerce_text_argument},
};

impl DeepSeekScanner {
    pub(super) fn consume_dsml_section(
        &mut self,
        envelope: DsmlEnvelope,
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
        let closers = envelope.close_tokens();
        for closer in closers {
            if self.buf.starts_with(closer) {
                drop_prefix(&mut self.buf, closer.len());
                self.state = DeepSeekState::Outside;
                return Ok(true);
            }
        }
        let invoke_prefix_len = if self.buf.starts_with(DSML_INVOKE_OPEN_FW) {
            Some(DSML_INVOKE_OPEN_FW.len())
        } else if self.buf.starts_with(DSML_INVOKE_OPEN_ASCII) {
            Some(DSML_INVOKE_OPEN_ASCII.len())
        } else {
            None
        };
        if let Some(prefix_len) = invoke_prefix_len {
            ensure_buffer_within(
                prefix_len,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
            )?;
            let tag_buf = drain_prefix(&mut self.buf, prefix_len);
            ctx.record_copied(tag_buf.len());
            self.state = DeepSeekState::DsmlInvokeOpenTag { envelope, tag_buf };
            return Ok(true);
        }

        let section_watch: [&str; 4] = [
            closers[0],
            closers[1],
            DSML_INVOKE_OPEN_FW,
            DSML_INVOKE_OPEN_ASCII,
        ];
        if !is_final && partial_suffix_overlap_any(&self.buf, &section_watch) == self.buf.len() {
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            return Ok(false);
        }
        Err(DialectError::MalformedToolCall {
            dialect: DialectKind::DeepSeek,
            detail: "unexpected content inside DSML tool_calls wrapper".to_owned(),
        })
    }

    pub(super) fn consume_dsml_invoke_open_tag(
        &mut self,
        envelope: DsmlEnvelope,
        mut tag_buf: String,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        if let Some(gt_pos) = self.buf.find('>') {
            let take_len = gt_pos
                .checked_add(1)
                .ok_or(DialectError::ArithmeticOverflow {
                    context: "dsml_invoke_tag",
                })?;
            push_prefix_bounded(
                &mut self.buf,
                take_len,
                &mut tag_buf,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
                ctx,
            )?;
            let parsed = parse_dsml_open_tag(&tag_buf, "invoke")?;
            let tool_name = ctx.validate_tool_name(&parsed.name)?;
            let logical_call_id = ctx.allocate_call_id()?;
            events.push(DialectScanEvent::ToolCallStarted {
                logical_call_id,
                provider_call_id: None,
                tool_name: tool_name.clone(),
            });
            self.state = DeepSeekState::DsmlInvoke {
                invoke: OpenDsmlInvoke {
                    envelope,
                    logical_call_id,
                    tool_name,
                    arguments: Map::new(),
                    raw_block: tag_buf,
                },
            };
            return Ok(true);
        }
        let take_len = self.buf.len();
        push_prefix_bounded(
            &mut self.buf,
            take_len,
            &mut tag_buf,
            ctx.max_header_bytes(),
            DialectKind::DeepSeek,
            "header",
            ctx,
        )?;
        if is_final {
            return Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::DeepSeek,
                detail: "unterminated DSML invoke opening tag",
            });
        }
        self.state = DeepSeekState::DsmlInvokeOpenTag { envelope, tag_buf };
        Ok(false)
    }

    pub(super) fn consume_dsml_invoke(
        &mut self,
        mut invoke: OpenDsmlInvoke,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<DsmlInvokeStep, DialectError> {
        let ws_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
        if ws_len > 0 {
            let ws = drain_prefix(&mut self.buf, ws_len);
            checked_push_bounded(
                &mut invoke.raw_block,
                &ws,
                ctx.max_tool_body_bytes(),
                DialectKind::DeepSeek,
                "tool_body",
            )?;
        }
        if self.buf.is_empty() {
            return Ok(DsmlInvokeStep::NeedMore(invoke));
        }
        ctx.record_scanned(self.buf.len());

        for closer in [DSML_INVOKE_CLOSE_FW, DSML_INVOKE_CLOSE_ASCII] {
            if self.buf.starts_with(closer) {
                drop_prefix(&mut self.buf, closer.len());
                checked_push_bounded(
                    &mut invoke.raw_block,
                    closer,
                    ctx.max_tool_body_bytes(),
                    DialectKind::DeepSeek,
                    "tool_body",
                )?;
                ctx.record_copied(closer.len());
                let envelope = invoke.envelope;
                let spec = ToolCallSpec {
                    logical_call_id: invoke.logical_call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: invoke.tool_name,
                    arguments_json: Value::Object(invoke.arguments),
                };
                ctx.record_completed_call(spec, invoke.raw_block, events);
                self.state = DeepSeekState::DsmlSection { envelope };
                return Ok(DsmlInvokeStep::Transitioned);
            }
        }

        let param_prefix_len = if self.buf.starts_with(DSML_PARAM_OPEN_FW) {
            Some(DSML_PARAM_OPEN_FW.len())
        } else if self.buf.starts_with(DSML_PARAM_OPEN_ASCII) {
            Some(DSML_PARAM_OPEN_ASCII.len())
        } else {
            None
        };
        if let Some(prefix_len) = param_prefix_len {
            ensure_buffer_within(
                prefix_len,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
            )?;
            let tag_buf = drain_prefix(&mut self.buf, prefix_len);
            ctx.record_copied(tag_buf.len());
            self.state = DeepSeekState::DsmlParamOpenTag { invoke, tag_buf };
            return Ok(DsmlInvokeStep::Transitioned);
        }

        let invoke_watch: [&str; 4] = [
            DSML_INVOKE_CLOSE_FW,
            DSML_INVOKE_CLOSE_ASCII,
            DSML_PARAM_OPEN_FW,
            DSML_PARAM_OPEN_ASCII,
        ];
        if !is_final && partial_suffix_overlap_any(&self.buf, &invoke_watch) == self.buf.len() {
            ensure_buffer_within(
                self.buf.len(),
                ctx.max_lookahead_bytes(),
                DialectKind::DeepSeek,
                "lookahead",
            )?;
            return Ok(DsmlInvokeStep::NeedMore(invoke));
        }

        Err(DialectError::MalformedToolCall {
            dialect: DialectKind::DeepSeek,
            detail: format!(
                "unexpected content inside DSML invoke `{}`",
                invoke.tool_name
            ),
        })
    }

    pub(super) fn consume_dsml_param_open_tag(
        &mut self,
        mut invoke: OpenDsmlInvoke,
        mut tag_buf: String,
        is_final: bool,
        ctx: &mut ScannerContext,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        if let Some(gt_pos) = self.buf.find('>') {
            let take_len = gt_pos
                .checked_add(1)
                .ok_or(DialectError::ArithmeticOverflow {
                    context: "dsml_param_tag",
                })?;
            push_prefix_bounded(
                &mut self.buf,
                take_len,
                &mut tag_buf,
                ctx.max_header_bytes(),
                DialectKind::DeepSeek,
                "header",
                ctx,
            )?;
            let parsed = parse_dsml_open_tag(&tag_buf, "parameter")?;
            if invoke.arguments.contains_key(&parsed.name) {
                return Err(DialectError::AmbiguousToolCall {
                    dialect: DialectKind::DeepSeek,
                    detail: format!(
                        "duplicate DSML parameter `{}` in `{}`",
                        parsed.name, invoke.tool_name
                    ),
                });
            }
            let next_count =
                invoke
                    .arguments
                    .len()
                    .checked_add(1)
                    .ok_or(DialectError::ArithmeticOverflow {
                        context: "dsml_param_count",
                    })?;
            if next_count > ctx.max_args_per_call() {
                return Err(DialectError::ArgumentLimitExceeded {
                    dialect: DialectKind::DeepSeek,
                    tool_name: invoke.tool_name,
                    limit: ctx.max_args_per_call(),
                    actual: next_count,
                });
            }
            checked_push_bounded(
                &mut invoke.raw_block,
                &tag_buf,
                ctx.max_tool_body_bytes(),
                DialectKind::DeepSeek,
                "tool_body",
            )?;
            ctx.record_copied(tag_buf.len());
            self.state = DeepSeekState::DsmlParam(OpenDsmlParam {
                invoke,
                param_name: parsed.name,
                string_attr: parsed.string_attr,
                param_buf: String::new(),
            });
            return Ok(true);
        }
        let take_len = self.buf.len();
        push_prefix_bounded(
            &mut self.buf,
            take_len,
            &mut tag_buf,
            ctx.max_header_bytes(),
            DialectKind::DeepSeek,
            "header",
            ctx,
        )?;
        if is_final {
            return Err(DialectError::UnterminatedHeader {
                dialect: DialectKind::DeepSeek,
                detail: "unterminated DSML parameter opening tag",
            });
        }
        self.state = DeepSeekState::DsmlParamOpenTag { invoke, tag_buf };
        Ok(false)
    }

    pub(super) fn consume_dsml_param(
        &mut self,
        mut open: OpenDsmlParam,
        is_final: bool,
        ctx: &mut ScannerContext,
        events: &mut Vec<DialectScanEvent>,
    ) -> Result<bool, DialectError> {
        ctx.record_scanned(self.buf.len());
        if let Some((close_at, close_tok)) = find_earliest_token(&self.buf, DSML_PARAM_CLOSERS) {
            if close_at > 0 {
                let piece = drain_prefix(&mut self.buf, close_at);
                stream_dsml_param_chunk(
                    &mut open.invoke,
                    &open.param_name,
                    &mut open.param_buf,
                    &piece,
                    ctx,
                    events,
                )?;
            }
            drop_prefix(&mut self.buf, close_tok.len());
            checked_push_bounded(
                &mut open.invoke.raw_block,
                close_tok,
                ctx.max_tool_body_bytes(),
                DialectKind::DeepSeek,
                "tool_body",
            )?;
            ctx.record_copied(close_tok.len());
            let hint = match open.string_attr {
                Some(true) => ParameterTypeHint::StringOnly,
                Some(false) => ParameterTypeHint::StrictJson,
                None => ctx
                    .hints()
                    .parameter_hint(&open.invoke.tool_name, &open.param_name),
            };
            let coerced = coerce_text_argument(
                DialectKind::DeepSeek,
                &open.invoke.tool_name,
                &open.param_name,
                &open.param_buf,
                hint,
                ctx.json_limits(),
            )?;
            open.invoke.arguments.insert(open.param_name, coerced);
            self.state = DeepSeekState::DsmlInvoke {
                invoke: open.invoke,
            };
            return Ok(true);
        }
        let hold = if is_final {
            0
        } else {
            partial_suffix_overlap_any(&self.buf, DSML_PARAM_CLOSERS)
        };
        let emit_len = self.buf.len().saturating_sub(hold);
        if emit_len > 0 {
            let piece = drain_prefix(&mut self.buf, emit_len);
            stream_dsml_param_chunk(
                &mut open.invoke,
                &open.param_name,
                &mut open.param_buf,
                &piece,
                ctx,
                events,
            )?;
        }
        ensure_buffer_within(
            self.buf.len(),
            ctx.max_lookahead_bytes(),
            DialectKind::DeepSeek,
            "lookahead",
        )?;
        self.state = DeepSeekState::DsmlParam(open);
        Ok(false)
    }
}

fn stream_dsml_param_chunk(
    invoke: &mut OpenDsmlInvoke,
    param_name: &str,
    param_buf: &mut String,
    piece: &str,
    ctx: &mut ScannerContext,
    events: &mut Vec<DialectScanEvent>,
) -> Result<(), DialectError> {
    if piece.is_empty() {
        return Ok(());
    }
    checked_push_bounded(
        param_buf,
        piece,
        ctx.max_tool_body_bytes(),
        DialectKind::DeepSeek,
        "tool_body",
    )?;
    checked_push_bounded(
        &mut invoke.raw_block,
        piece,
        ctx.max_tool_body_bytes(),
        DialectKind::DeepSeek,
        "tool_body",
    )?;
    ctx.record_copied(piece.len().saturating_mul(2));
    events.push(DialectScanEvent::ToolArgumentDelta {
        logical_call_id: invoke.logical_call_id,
        tool_name: invoke.tool_name.clone(),
        key: param_name.to_owned(),
        delta: piece.to_owned(),
    });
    Ok(())
}
