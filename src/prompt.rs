//! Prompt catalog rendering, tool-call/result/thinking serialization, full dialect transcript
//! rendering, and canonical [`ProviderRequestPlan`] adaptation for all six dialects.

mod transcript;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, MessageRole,
    ProviderRequestPlan, ToolCallSpec, ToolDescriptor, ToolResultBlock,
};
use oms_provider_support::encode_tool_outcome;
use serde_json::{Value, json};

use self::transcript::{
    render_chatml_transcript, render_deepseek_transcript, render_glm_transcript,
    render_harmony_transcript, render_kimi_transcript,
};
use crate::{
    dialect::{DialectKind, QwenRenderStyle, SHARED_TOOL_PROMPT_HEADER, SHARED_TOOL_PROMPT_MID},
    scanner::{
        DEEPSEEK_TOOL_CALL_BEGIN, DEEPSEEK_TOOL_CALL_END, DEEPSEEK_TOOL_CALLS_BEGIN,
        DEEPSEEK_TOOL_CALLS_END, DEEPSEEK_TOOL_OUTPUT_BEGIN, DEEPSEEK_TOOL_OUTPUT_END,
        DEEPSEEK_TOOL_SEPARATOR, HARMONY_CALL, HARMONY_CHANNEL, HARMONY_END, HARMONY_MESSAGE,
        HARMONY_START, KIMI_ARG_BEGIN, KIMI_CALL_BEGIN, KIMI_CALL_END, KIMI_SECTION_BEGIN,
        KIMI_SECTION_END,
    },
    schema::{ParameterTypeHint, ToolSchemaHints},
};

/// Result of adapting a canonical [`ProviderRequestPlan`] for non-native text tool calling.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptedRequestPlan {
    /// Adapted request plan with native `tools` removed, dialect tool instructions injected into
    /// system instructions, and historical tool calls/results rewritten into dialect text.
    pub plan: ProviderRequestPlan,
    /// Schema hints derived from the original `plan.tools` for configuring
    /// [`crate::DialectStreamScanner`].
    pub tool_hints: ToolSchemaHints,
    /// Rendered system-prompt tool catalog & dialect guide (empty when the plan declared no tools).
    pub system_prompt_appendix: String,
}

/// Prompt renderer and history adapter for non-native text tool-calling dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DialectPromptAdapter {
    dialect: DialectKind,
    qwen_style: QwenRenderStyle,
}

/// Type alias matching the `DialectRenderer` naming convention.
pub type DialectRenderer = DialectPromptAdapter;

impl DialectPromptAdapter {
    /// Create a [`DialectPromptAdapter`] targeting `dialect`.
    pub const fn new(dialect: DialectKind) -> Self {
        Self {
            dialect,
            qwen_style: QwenRenderStyle::Json,
        }
    }

    /// Configure the rendering style used when `self.dialect == DialectKind::Qwen`.
    pub const fn with_qwen_render_style(mut self, style: QwenRenderStyle) -> Self {
        self.qwen_style = style;
        self
    }

    /// Dialect targeted by this adapter.
    pub const fn dialect(self) -> DialectKind {
        self.dialect
    }

    /// Format guide snippet for the configured dialect.
    pub const fn format_guide(self) -> &'static str {
        self.dialect.format_guide()
    }

    /// Render tool descriptors as one compact JSON function object per line.
    pub fn render_tool_catalog(self, tools: &[ToolDescriptor]) -> String {
        let mut lines = Vec::with_capacity(tools.len());
        for tool in tools {
            let entry = json!({
                "type": "function",
                "function": {
                    "name": tool.tool_id,
                    "description": tool.description,
                    "parameters": tool.input_schema_json,
                },
            });
            lines.push(entry.to_string());
        }
        lines.join("\n")
    }

    /// Render the complete system prompt appendix containing `<tools>...</tools>` and the
    /// dialect-specific format guide.
    pub fn render_system_tool_prompt(self, tools: &[ToolDescriptor]) -> String {
        let catalog = self.render_tool_catalog(tools);
        let guide = self.dialect.format_guide().trim();
        format!("{SHARED_TOOL_PROMPT_HEADER}\n{catalog}\n{SHARED_TOOL_PROMPT_MID}\n\n{guide}")
    }

    /// Render a single tool call invocation (without parallel-batch envelope wrappers).
    pub fn render_tool_call(self, call: &ToolCallSpec, hints: &ToolSchemaHints) -> String {
        self.render_tool_call_at(call, 0, hints)
    }

    /// Render a parallel batch of assistant tool calls including any dialect envelope wrapper.
    pub fn render_assistant_tool_calls(
        self,
        calls: &[ToolCallSpec],
        hints: &ToolSchemaHints,
    ) -> String {
        if calls.is_empty() {
            return String::new();
        }
        match self.dialect {
            DialectKind::Hermes | DialectKind::Glm | DialectKind::Qwen => calls
                .iter()
                .enumerate()
                .map(|(index, call)| self.render_tool_call_at(call, index, hints))
                .collect::<Vec<_>>()
                .join("\n"),
            DialectKind::DeepSeek => {
                let mut out = String::from(DEEPSEEK_TOOL_CALLS_BEGIN);
                for (index, call) in calls.iter().enumerate() {
                    out.push_str(&self.render_tool_call_at(call, index, hints));
                }
                out.push_str(DEEPSEEK_TOOL_CALLS_END);
                out
            }
            DialectKind::Kimi => {
                let mut out = String::from(KIMI_SECTION_BEGIN);
                for (index, call) in calls.iter().enumerate() {
                    out.push_str(&self.render_tool_call_at(call, index, hints));
                }
                out.push_str(KIMI_SECTION_END);
                out
            }
            DialectKind::Harmony => {
                let mut out = String::new();
                for (index, call) in calls.iter().enumerate() {
                    out.push_str(&self.render_tool_call_at(call, index, hints));
                }
                out
            }
        }
    }

    /// Render a batch of canonical [`ToolResultBlock`]s in the dialect's tool-response framing.
    pub fn render_tool_results(self, results: &[ToolResultBlock]) -> String {
        if results.is_empty() {
            return String::new();
        }
        match self.dialect {
            DialectKind::Hermes | DialectKind::Qwen => render_tool_response_blocks(results),
            DialectKind::DeepSeek => results
                .iter()
                .map(|result| {
                    let body = encode_tool_outcome(&result.outcome);
                    format!("{DEEPSEEK_TOOL_OUTPUT_BEGIN}{body}{DEEPSEEK_TOOL_OUTPUT_END}")
                })
                .collect::<Vec<_>>()
                .join("\n"),
            DialectKind::Kimi => {
                let mut out = String::new();
                for (index, result) in results.iter().enumerate() {
                    let call_id = kimi_call_id(
                        &result.tool_name,
                        result
                            .provider_call_id
                            .as_ref()
                            .map(oms_contracts::ProviderCallId::as_str),
                        index,
                    );
                    let body = encode_tool_outcome(&result.outcome);
                    push_fmt(
                        &mut out,
                        format_args!(
                            "<|im_system|>{}<|im_middle|>## Return of {call_id}\n{body}<|im_end|>",
                            result.tool_name
                        ),
                    );
                }
                out
            }
            DialectKind::Glm => {
                format!(
                    "<observation>\n{}\n</observation>",
                    render_tool_response_blocks(results)
                )
            }
            DialectKind::Harmony => {
                let mut out = String::new();
                for result in results {
                    let recipient = harmony_recipient(&result.tool_name);
                    let body = encode_tool_outcome(&result.outcome);
                    push_fmt(
                        &mut out,
                        format_args!(
                            "{HARMONY_START}{recipient} to=assistant{HARMONY_CHANNEL}commentary{HARMONY_MESSAGE}{body}{HARMONY_END}"
                        ),
                    );
                }
                out
            }
        }
    }

    /// Render reasoning text in the dialect's native text-transport thinking syntax.
    pub fn render_thinking(self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        match self.dialect {
            DialectKind::Harmony => {
                format!(
                    "{HARMONY_START}assistant{HARMONY_CHANNEL}analysis{HARMONY_MESSAGE}{text}{HARMONY_END}"
                )
            }
            DialectKind::Hermes
            | DialectKind::DeepSeek
            | DialectKind::Qwen
            | DialectKind::Kimi
            | DialectKind::Glm => format!("<think>\n{text}\n</think>"),
        }
    }

    /// Render prior-turn reasoning safely for demotion into structured native conversation
    /// history (avoiding raw Harmony control tokens inside structured messages).
    pub fn render_demoted_thinking(self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        match self.dialect {
            DialectKind::Harmony => format!("<think>\n{text}\n</think>"),
            _ => self.render_thinking(text),
        }
    }

    /// Render a complete sequence of canonical messages into a single dialect text transcript.
    pub fn render_transcript(
        self,
        messages: &[CanonicalMessage],
        tools: &[ToolDescriptor],
    ) -> String {
        if messages.is_empty() {
            return String::new();
        }
        let hints = ToolSchemaHints::from_descriptors(tools);
        match self.dialect {
            DialectKind::Hermes => render_chatml_transcript(self, messages, &hints, "tool"),
            DialectKind::Qwen => render_chatml_transcript(self, messages, &hints, "user"),
            DialectKind::DeepSeek => render_deepseek_transcript(self, messages, &hints),
            DialectKind::Kimi => render_kimi_transcript(self, messages, &hints),
            DialectKind::Glm => render_glm_transcript(self, messages, &hints),
            DialectKind::Harmony => render_harmony_transcript(self, messages, &hints),
        }
    }

    /// Rewrite canonical transcript messages so historical assistant tool calls and tool result
    /// turns are encoded as in-band dialect text.
    pub fn adapt_messages(
        self,
        messages: &[CanonicalMessage],
        tools: &[ToolDescriptor],
    ) -> Vec<CanonicalMessage> {
        let hints = ToolSchemaHints::from_descriptors(tools);
        let mut out = Vec::with_capacity(messages.len());
        let mut cursor: usize = 0;

        while let Some(message) = messages.get(cursor) {
            if message.role == MessageRole::Assistant {
                out.push(self.adapt_assistant_message(message, &hints));
                cursor = cursor.saturating_add(1);
                continue;
            }
            if message.role == MessageRole::Tool {
                let mut result_blocks = Vec::new();
                let mut trailing_non_result = Vec::new();
                let first_entry_id = message.entry_id;
                let first_parent = message.parent_entry_id;
                let first_turn = message.turn_id;
                let first_created = message.created_at_unix_ms;
                let mut receipts = Vec::new();

                while let Some(candidate) = messages.get(cursor) {
                    if candidate.role != MessageRole::Tool {
                        break;
                    }
                    receipts.extend(candidate.injection_receipts.iter().cloned());
                    for block in &candidate.content {
                        match block {
                            ContentBlock::ToolResult(result) => {
                                result_blocks.push(result.clone());
                            }
                            other => trailing_non_result.push(other.clone()),
                        }
                    }
                    cursor = cursor.saturating_add(1);
                }

                let mut content = Vec::new();
                if !result_blocks.is_empty() {
                    content.push(ContentBlock::Text {
                        text: self.render_tool_results(&result_blocks),
                    });
                }
                content.extend(trailing_non_result);
                out.push(CanonicalMessage {
                    entry_id: first_entry_id,
                    parent_entry_id: first_parent,
                    turn_id: first_turn,
                    role: MessageRole::User,
                    content,
                    created_at_unix_ms: first_created,
                    injection_receipts: receipts,
                });
                continue;
            }
            out.push(message.clone());
            cursor = cursor.saturating_add(1);
        }
        out
    }

    /// Adapt a frozen [`ProviderRequestPlan`] for non-native text tool calling.
    ///
    /// - Extracts [`ToolSchemaHints`] from `plan.tools`.
    /// - Rewrites historical tool calls and tool results into dialect text.
    /// - Injects the tool catalog & dialect guide into system instructions when `!plan.tools.is_empty()`.
    /// - Clears `plan.tools` and ephemeral `plan.continuation` so the upstream provider sends a
    ///   clean text-only prompt without native tool schemas.
    /// - Recomputes `plan.plan_digest` deterministically over the adapted plan.
    pub fn adapt_request_plan(self, plan: &ProviderRequestPlan) -> AdaptedRequestPlan {
        let tool_hints = ToolSchemaHints::from_descriptors(&plan.tools);
        let mut adapted_messages = self.adapt_messages(&plan.messages, &plan.tools);
        let system_prompt_appendix = if plan.tools.is_empty() {
            String::new()
        } else {
            let prompt_text = self.render_system_tool_prompt(&plan.tools);
            if let Some(first_msg) = adapted_messages
                .first_mut()
                .filter(|msg| msg.role == MessageRole::System)
            {
                first_msg.content.push(ContentBlock::Text {
                    text: format!("\n\n{prompt_text}"),
                });
            } else {
                adapted_messages.insert(
                    0,
                    CanonicalMessage {
                        entry_id: 0,
                        parent_entry_id: None,
                        turn_id: plan.turn_id,
                        role: MessageRole::System,
                        content: vec![ContentBlock::Text {
                            text: prompt_text.clone(),
                        }],
                        created_at_unix_ms: 0,
                        injection_receipts: Vec::new(),
                    },
                );
            }
            prompt_text
        };

        let mut adapted = plan.clone();
        adapted.messages = adapted_messages;
        adapted.tools.clear();
        adapted.continuation = None;
        let digest_payload = json!({
            "dialect": self.dialect.as_str(),
            "model": adapted.model,
            "messages": adapted.messages,
            "rendered_contributions": adapted.rendered_contributions,
            "original_plan_digest": plan.plan_digest.as_hex(),
        });
        let digest_bytes = serde_json::to_vec(&digest_payload).unwrap_or_default();
        adapted.plan_digest = ContentDigest::sha256_of(&digest_bytes);

        AdaptedRequestPlan {
            plan: adapted,
            tool_hints,
            system_prompt_appendix,
        }
    }

    fn adapt_assistant_message(
        self,
        message: &CanonicalMessage,
        hints: &ToolSchemaHints,
    ) -> CanonicalMessage {
        let host_calls: Vec<ToolCallSpec> = message
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                    Some(spec.clone())
                }
                _ => None,
            })
            .collect();
        if host_calls.is_empty() {
            return message.clone();
        }

        let mut prose_parts = Vec::new();
        let mut preserved_blocks = Vec::new();
        for block in &message.content {
            match block {
                ContentBlock::Text { text } => prose_parts.push(text.as_str()),
                ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {}
                other => preserved_blocks.push(other.clone()),
            }
        }
        let prose = prose_parts.join("\n");
        let rendered_calls = self.render_assistant_tool_calls(&host_calls, hints);
        let combined_text = if prose.trim().is_empty() {
            rendered_calls
        } else {
            format!("{}\n{rendered_calls}", prose.trim_end())
        };

        let mut content = preserved_blocks;
        content.push(ContentBlock::Text {
            text: combined_text,
        });

        let mut adapted = message.clone();
        adapted.content = content;
        adapted
    }

    fn render_tool_call_at(
        self,
        call: &ToolCallSpec,
        index: usize,
        hints: &ToolSchemaHints,
    ) -> String {
        match self.dialect {
            DialectKind::Hermes => render_hermes_call(call),
            DialectKind::Qwen => match self.qwen_style {
                QwenRenderStyle::Json => render_hermes_call(call),
                QwenRenderStyle::XmlFunction => render_qwen_xml_function_call(call, hints),
            },
            DialectKind::DeepSeek => {
                let args_json = stringify_args(&call.arguments_json);
                format!(
                    "{DEEPSEEK_TOOL_CALL_BEGIN}{}{DEEPSEEK_TOOL_SEPARATOR}{args_json}{DEEPSEEK_TOOL_CALL_END}",
                    call.tool_name
                )
            }
            DialectKind::Kimi => {
                let id = kimi_call_id(
                    &call.tool_name,
                    call.provider_call_id
                        .as_ref()
                        .map(oms_contracts::ProviderCallId::as_str),
                    index,
                );
                let args_json = stringify_args(&call.arguments_json);
                format!("{KIMI_CALL_BEGIN}{id}{KIMI_ARG_BEGIN}{args_json}{KIMI_CALL_END}")
            }
            DialectKind::Glm => render_glm_call(call, hints),
            DialectKind::Harmony => {
                let recipient = harmony_recipient(&call.tool_name);
                let args_json = stringify_args(&call.arguments_json);
                format!(
                    "{HARMONY_START}assistant{HARMONY_CHANNEL}commentary to={recipient}{HARMONY_MESSAGE}{args_json}{HARMONY_CALL}"
                )
            }
        }
    }
}

fn render_hermes_call(call: &ToolCallSpec) -> String {
    let payload = json!({
        "name": call.tool_name,
        "arguments": call.arguments_json,
    });
    format!("<tool_call>\n{payload}\n</tool_call>")
}

fn render_qwen_xml_function_call(call: &ToolCallSpec, hints: &ToolSchemaHints) -> String {
    let mut out = format!("<tool_call>\n<function={}>\n", call.tool_name);
    if let Some(map) = call.arguments_json.as_object() {
        for (key, value) in map {
            let rendered = render_unquoted_arg_value(&call.tool_name, key, value, hints);
            push_fmt(
                &mut out,
                format_args!("<parameter={key}>\n{rendered}\n</parameter>\n"),
            );
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

fn render_glm_call(call: &ToolCallSpec, hints: &ToolSchemaHints) -> String {
    let mut out = format!("<tool_call>{}", call.tool_name);
    if let Some(map) = call.arguments_json.as_object() {
        for (key, value) in map {
            let rendered = render_unquoted_arg_value(&call.tool_name, key, value, hints);
            push_fmt(
                &mut out,
                format_args!("\n<arg_key>{key}</arg_key>\n<arg_value>{rendered}</arg_value>"),
            );
        }
    }
    out.push_str("\n</tool_call>");
    out
}

fn render_unquoted_arg_value(
    tool_name: &str,
    key: &str,
    value: &Value,
    hints: &ToolSchemaHints,
) -> String {
    if let Value::String(text) = value {
        if hints.parameter_hint(tool_name, key) == ParameterTypeHint::StringOnly || hints.is_empty()
        {
            return text.clone();
        }
    }
    value.to_string()
}

fn stringify_args(value: &Value) -> String {
    if value.is_object() {
        value.to_string()
    } else {
        "{}".to_owned()
    }
}

pub(super) fn render_tool_response_blocks(results: &[ToolResultBlock]) -> String {
    results
        .iter()
        .map(|result| {
            let body = encode_tool_outcome(&result.outcome);
            format!("<tool_response>\n{body}\n</tool_response>")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn kimi_call_id(tool_name: &str, native_id: Option<&str>, index: usize) -> String {
    if let Some(trimmed) = native_id.map(str::trim).filter(|val| !val.is_empty()) {
        if trimmed.starts_with("functions.") {
            return trimmed.to_owned();
        }
    }
    format!("functions.{tool_name}:{index}")
}

fn harmony_recipient(tool_name: &str) -> String {
    if tool_name.starts_with("functions.") {
        tool_name.to_owned()
    } else {
        format!("functions.{tool_name}")
    }
}

pub(super) fn push_fmt(target: &mut String, args: std::fmt::Arguments<'_>) {
    if std::fmt::Write::write_fmt(target, args).is_err() {
        // Writing into an in-memory String cannot fail.
    }
}
