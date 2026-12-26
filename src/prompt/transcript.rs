//! Full dialect text transcript rendering across `ChatML`, `DeepSeek`, Kimi, GLM, and Harmony.

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, MessageRole, ToolCallSpec, ToolResultBlock,
};

use super::{DialectPromptAdapter, push_fmt, render_tool_response_blocks};
use crate::{
    scanner::{
        DEEPSEEK_ASSISTANT, DEEPSEEK_BOS, DEEPSEEK_EOS, DEEPSEEK_USER, HARMONY_CHANNEL,
        HARMONY_END, HARMONY_MESSAGE, HARMONY_START,
    },
    schema::ToolSchemaHints,
};

struct AssistantParts<'msg> {
    thinking: String,
    text: String,
    calls: Vec<&'msg ToolCallSpec>,
}

fn split_assistant_parts(message: &CanonicalMessage) -> AssistantParts<'_> {
    let mut thinking = Vec::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    for block in &message.content {
        match block {
            ContentBlock::Text { text: segment } => text.push_str(segment),
            ContentBlock::Reasoning { text: segment, .. } => thinking.push(segment.as_str()),
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                calls.push(spec);
            }
            ContentBlock::ImageRef { media_type, .. } => {
                push_fmt(&mut text, format_args!("[Image: {media_type}]"));
            }
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                push_fmt(
                    &mut text,
                    format_args!("[Artifact: {display} ({media_type})]"),
                );
            }
            ContentBlock::Redacted { reason, .. } => {
                push_fmt(&mut text, format_args!("[Redacted: {reason}]"));
            }
            ContentBlock::ToolCall(_) | ContentBlock::ToolResult(_) => {}
        }
    }
    AssistantParts {
        thinking: thinking.join("\n"),
        text,
        calls,
    }
}

fn plain_message_text(message: &CanonicalMessage) -> String {
    let mut out = String::new();
    for block in &message.content {
        match block {
            ContentBlock::Text { text } => out.push_str(text),
            ContentBlock::ImageRef { media_type, .. } => {
                push_fmt(&mut out, format_args!("[Image: {media_type}]"));
            }
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                push_fmt(
                    &mut out,
                    format_args!("[Artifact: {display} ({media_type})]"),
                );
            }
            ContentBlock::Redacted { reason, .. } => {
                push_fmt(&mut out, format_args!("[Redacted: {reason}]"));
            }
            ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {}
        }
    }
    out
}

fn collect_tool_results(
    messages: &[CanonicalMessage],
    start: usize,
) -> (Vec<ToolResultBlock>, usize) {
    let mut results = Vec::new();
    let mut cursor = start;
    while let Some(msg) = messages.get(cursor) {
        if msg.role != MessageRole::Tool {
            break;
        }
        for block in &msg.content {
            if let ContentBlock::ToolResult(result) = block {
                results.push(result.clone());
            }
        }
        cursor = cursor.saturating_add(1);
    }
    (results, cursor)
}

fn owned_calls(calls: &[&ToolCallSpec]) -> Vec<ToolCallSpec> {
    calls.iter().map(|spec| (*spec).clone()).collect()
}

pub(super) fn render_chatml_transcript(
    adapter: DialectPromptAdapter,
    messages: &[CanonicalMessage],
    hints: &ToolSchemaHints,
    tool_result_role: &str,
) -> String {
    let mut out = String::new();
    let mut cursor: usize = 0;
    while let Some(msg) = messages.get(cursor) {
        match msg.role {
            MessageRole::Assistant => {
                let parts = split_assistant_parts(msg);
                let body = format!(
                    "{}{}{}",
                    adapter.render_thinking(&parts.thinking),
                    parts.text,
                    adapter.render_assistant_tool_calls(&owned_calls(&parts.calls), hints)
                );
                push_fmt(
                    &mut out,
                    format_args!("<|im_start|>assistant\n{body}<|im_end|>\n"),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Tool => {
                let (results, next) = collect_tool_results(messages, cursor);
                let body = adapter.render_tool_results(&results);
                push_fmt(
                    &mut out,
                    format_args!("<|im_start|>{tool_result_role}\n{body}<|im_end|>\n"),
                );
                cursor = next;
            }
            MessageRole::System | MessageRole::Developer => {
                let body = plain_message_text(msg);
                push_fmt(
                    &mut out,
                    format_args!("<|im_start|>system\n{body}<|im_end|>\n"),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::User => {
                let body = plain_message_text(msg);
                push_fmt(
                    &mut out,
                    format_args!("<|im_start|>user\n{body}<|im_end|>\n"),
                );
                cursor = cursor.saturating_add(1);
            }
        }
    }
    out
}

pub(super) fn render_deepseek_transcript(
    adapter: DialectPromptAdapter,
    messages: &[CanonicalMessage],
    hints: &ToolSchemaHints,
) -> String {
    let mut out = String::from(DEEPSEEK_BOS);
    let mut cursor: usize = 0;
    while let Some(msg) = messages.get(cursor) {
        match msg.role {
            MessageRole::Assistant => {
                let parts = split_assistant_parts(msg);
                push_fmt(
                    &mut out,
                    format_args!(
                        "{DEEPSEEK_ASSISTANT}{}{}{}{DEEPSEEK_EOS}",
                        adapter.render_thinking(&parts.thinking),
                        parts.text,
                        adapter.render_assistant_tool_calls(&owned_calls(&parts.calls), hints)
                    ),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Tool => {
                let (results, next) = collect_tool_results(messages, cursor);
                out.push_str(&adapter.render_tool_results(&results));
                cursor = next;
            }
            MessageRole::System | MessageRole::Developer => {
                out.push_str(&plain_message_text(msg));
                cursor = cursor.saturating_add(1);
            }
            MessageRole::User => {
                out.push_str(DEEPSEEK_USER);
                out.push_str(&plain_message_text(msg));
                cursor = cursor.saturating_add(1);
            }
        }
    }
    out
}

pub(super) fn render_kimi_transcript(
    adapter: DialectPromptAdapter,
    messages: &[CanonicalMessage],
    hints: &ToolSchemaHints,
) -> String {
    let mut out = String::new();
    let mut cursor: usize = 0;
    while let Some(msg) = messages.get(cursor) {
        match msg.role {
            MessageRole::Assistant => {
                let parts = split_assistant_parts(msg);
                let body = format!(
                    "{}{}{}",
                    adapter.render_thinking(&parts.thinking),
                    parts.text,
                    adapter.render_assistant_tool_calls(&owned_calls(&parts.calls), hints)
                );
                push_fmt(
                    &mut out,
                    format_args!("<|im_assistant|>assistant<|im_middle|>{body}<|im_end|>"),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Tool => {
                let (results, next) = collect_tool_results(messages, cursor);
                out.push_str(&adapter.render_tool_results(&results));
                cursor = next;
            }
            MessageRole::System | MessageRole::Developer => {
                let body = plain_message_text(msg);
                push_fmt(
                    &mut out,
                    format_args!("<|im_system|>system<|im_middle|>{body}<|im_end|>"),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::User => {
                let body = plain_message_text(msg);
                push_fmt(
                    &mut out,
                    format_args!("<|im_user|>user<|im_middle|>{body}<|im_end|>"),
                );
                cursor = cursor.saturating_add(1);
            }
        }
    }
    out
}

pub(super) fn render_glm_transcript(
    adapter: DialectPromptAdapter,
    messages: &[CanonicalMessage],
    hints: &ToolSchemaHints,
) -> String {
    let mut out = String::from("[gMASK]<sop>");
    let mut cursor: usize = 0;
    while let Some(msg) = messages.get(cursor) {
        match msg.role {
            MessageRole::Assistant => {
                let parts = split_assistant_parts(msg);
                let thinking = if parts.thinking.is_empty() {
                    String::new()
                } else {
                    format!("\n{}", adapter.render_thinking(&parts.thinking))
                };
                push_fmt(
                    &mut out,
                    format_args!(
                        "<|assistant|>\n{thinking}{}{}",
                        parts.text,
                        adapter.render_assistant_tool_calls(&owned_calls(&parts.calls), hints)
                    ),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Tool => {
                let (results, next) = collect_tool_results(messages, cursor);
                push_fmt(
                    &mut out,
                    format_args!("<|observation|>\n{}", render_tool_response_blocks(&results)),
                );
                cursor = next;
            }
            MessageRole::System | MessageRole::Developer => {
                push_fmt(
                    &mut out,
                    format_args!("<|system|>\n{}", plain_message_text(msg)),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::User => {
                push_fmt(
                    &mut out,
                    format_args!("<|user|>\n{}", plain_message_text(msg)),
                );
                cursor = cursor.saturating_add(1);
            }
        }
    }
    out
}

pub(super) fn render_harmony_transcript(
    adapter: DialectPromptAdapter,
    messages: &[CanonicalMessage],
    hints: &ToolSchemaHints,
) -> String {
    let mut out = String::new();
    let mut cursor: usize = 0;
    while let Some(msg) = messages.get(cursor) {
        match msg.role {
            MessageRole::Assistant => {
                let parts = split_assistant_parts(msg);
                let mut emitted = false;
                if !parts.thinking.is_empty() {
                    out.push_str(&adapter.render_thinking(&parts.thinking));
                    emitted = true;
                }
                if !parts.text.is_empty() {
                    push_fmt(
                        &mut out,
                        format_args!(
                            "{HARMONY_START}assistant{HARMONY_CHANNEL}final{HARMONY_MESSAGE}{}{HARMONY_END}",
                            parts.text
                        ),
                    );
                    emitted = true;
                }
                if !parts.calls.is_empty() {
                    out.push_str(
                        &adapter.render_assistant_tool_calls(&owned_calls(&parts.calls), hints),
                    );
                    emitted = true;
                }
                if !emitted {
                    push_fmt(
                        &mut out,
                        format_args!(
                            "{HARMONY_START}assistant{HARMONY_CHANNEL}final{HARMONY_MESSAGE}{HARMONY_END}"
                        ),
                    );
                }
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Tool => {
                let (results, next) = collect_tool_results(messages, cursor);
                out.push_str(&adapter.render_tool_results(&results));
                cursor = next;
            }
            MessageRole::System => {
                push_fmt(
                    &mut out,
                    format_args!(
                        "{HARMONY_START}system{HARMONY_MESSAGE}{}{HARMONY_END}",
                        plain_message_text(msg)
                    ),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::Developer => {
                push_fmt(
                    &mut out,
                    format_args!(
                        "{HARMONY_START}developer{HARMONY_MESSAGE}{}{HARMONY_END}",
                        plain_message_text(msg)
                    ),
                );
                cursor = cursor.saturating_add(1);
            }
            MessageRole::User => {
                push_fmt(
                    &mut out,
                    format_args!(
                        "{HARMONY_START}user{HARMONY_MESSAGE}{}{HARMONY_END}",
                        plain_message_text(msg)
                    ),
                );
                cursor = cursor.saturating_add(1);
            }
        }
    }
    out
}
