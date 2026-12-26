//! [`oms_sdk::Provider`] adapter wrapping an inner provider with non-native text tool-calling
//! prompt adaptation and fail-closed streaming dialect scanning (`R9..R11`, `B4`, `CS-34`).

use std::collections::BTreeSet;

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, ExecutionOwner, LogicalCallId, ProjectionConstraints, ProviderEvent,
    ProviderFinishReason, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult,
    ToolCallSpec,
};
use oms_provider_support::{NativeCall, NativeCallIdFault, check_native_call_ids};
use oms_sdk::{Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    dialect::DialectKind,
    error::DialectError,
    prompt::DialectPromptAdapter,
    scanner::{DialectScanEvent, DialectStreamScanner, ScannerConfig},
    schema::{ToolSchemaHints, validate_tool_name},
};

const INNER_EVENT_CHANNEL_CAPACITY: usize = 64;

/// Adapter implementing [`oms_sdk::Provider`] on top of any inner provider to add in-band text
/// tool calling for a selected [`DialectKind`].
#[derive(Debug)]
pub struct DialectProviderAdapter<P> {
    inner: P,
    adapter: DialectPromptAdapter,
    scanner_config: ScannerConfig,
    provider_id: String,
}

impl<P: Provider> DialectProviderAdapter<P> {
    /// Wrap `inner` using default [`ScannerConfig`] for `dialect`.
    pub fn new(inner: P, dialect: DialectKind) -> Self {
        let provider_id = format!("{}[dialect:{}]", inner.provider_id(), dialect.as_str());
        Self {
            inner,
            adapter: DialectPromptAdapter::new(dialect),
            scanner_config: ScannerConfig::new(),
            provider_id,
        }
    }

    /// Wrap `inner` with explicit [`DialectPromptAdapter`] and validated [`ScannerConfig`].
    pub fn with_config(
        inner: P,
        adapter: DialectPromptAdapter,
        scanner_config: ScannerConfig,
    ) -> Result<Self, DialectError> {
        scanner_config.validate(adapter.dialect())?;
        let provider_id = format!(
            "{}[dialect:{}]",
            inner.provider_id(),
            adapter.dialect().as_str()
        );
        Ok(Self {
            inner,
            adapter,
            scanner_config,
            provider_id,
        })
    }

    /// Borrow the underlying wrapped provider.
    pub const fn inner(&self) -> &P {
        &self.inner
    }

    /// Dialect active on this adapter.
    pub const fn dialect(&self) -> DialectKind {
        self.adapter.dialect()
    }

    /// Borrow the prompt adapter used to rewrite outgoing plans.
    pub const fn prompt_adapter(&self) -> &DialectPromptAdapter {
        &self.adapter
    }

    async fn run_adapted_turn(
        &self,
        envelope: ProviderRequestEnvelope,
        use_options_dispatch: bool,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        envelope.validate()?;
        let adapted = self.adapter.adapt_request_plan(&envelope.plan);
        let plan_tool_hints = adapted.tool_hints.clone();
        let mut scanner_cfg = self.scanner_config.clone();
        scanner_cfg.tool_hints = adapted.tool_hints;
        scanner_cfg.enforce_known_tools = true;
        let mut scanner = DialectStreamScanner::new(self.adapter.dialect(), scanner_cfg)
            .map_err(SdkError::from)?;

        let adapted_envelope = ProviderRequestEnvelope::new(adapted.plan, envelope.options);
        let (inner_tx, mut inner_rx) = mpsc::channel(INNER_EVENT_CHANNEL_CAPACITY);

        let inner_future = async {
            if use_options_dispatch {
                self.inner
                    .stream_turn_with_options(adapted_envelope, inner_tx)
                    .await
            } else {
                self.inner
                    .stream_turn(adapted_envelope.plan, inner_tx)
                    .await
            }
        };

        let consume_future = async {
            let mut state = StreamAccumulator::new();
            while let Some(event) = inner_rx.recv().await {
                match event {
                    ProviderEvent::TextDelta { delta } => {
                        state.saw_text_delta = true;
                        if state.scan_error.is_none() {
                            match scanner.feed(&delta) {
                                Ok(scan_events) => {
                                    state.ingest_scan_events(scan_events, &event_tx).await;
                                }
                                Err(err) => {
                                    state.scan_error = Some(err);
                                }
                            }
                        }
                    }
                    ProviderEvent::ReasoningDelta { delta } => {
                        state.reasoning_text.push_str(&delta);
                        let _send_res =
                            event_tx.send(ProviderEvent::ReasoningDelta { delta }).await;
                    }
                    ProviderEvent::ToolCallProposed(spec) => {
                        state.native_calls.push(spec);
                    }
                    ProviderEvent::ToolCallArgumentsDelta { .. } | ProviderEvent::Completed(_) => {}
                    passthrough @ (ProviderEvent::RequestAcknowledged { .. }
                    | ProviderEvent::UsageUpdate(_)
                    | ProviderEvent::ReplayAttachmentProduced(_)
                    | ProviderEvent::ContinuationUpdated(_)
                    | ProviderEvent::RefusalDiagnostic { .. }) => {
                        let _send_res = event_tx.send(passthrough).await;
                    }
                }
            }
            (scanner, state)
        };

        let (inner_outcome, (mut scanner, mut state)) = tokio::join!(inner_future, consume_future);
        let inner_result = inner_outcome?;

        if matches!(
            inner_result.finish_reason,
            ProviderFinishReason::Refusal | ProviderFinishReason::ContentFilter
        ) {
            let isolated = ProviderTurnResult {
                response_id: inner_result.response_id,
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason: inner_result.finish_reason,
                usage: inner_result.usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            let _send_res = event_tx
                .send(ProviderEvent::Completed(isolated.clone()))
                .await;
            return Ok(isolated);
        }

        if let Some(err) = state.scan_error.take() {
            return Err(SdkError::from(err));
        }

        if !state.saw_text_delta {
            for block in &inner_result.assistant_content {
                if let ContentBlock::Text { text } = block {
                    let scan_events = scanner.feed(text).map_err(SdkError::from)?;
                    state.ingest_scan_events(scan_events, &event_tx).await;
                }
            }
        }

        let tail_events = scanner.finish().map_err(SdkError::from)?;
        state.ingest_scan_events(tail_events, &event_tx).await;

        let inband_calls = scanner.completed_calls().to_vec();
        let mut native_calls = state.native_calls;
        if native_calls.is_empty() && !inner_result.tool_calls.is_empty() {
            native_calls = inner_result.tool_calls.clone();
        }
        if !inband_calls.is_empty() && !native_calls.is_empty() {
            return Err(SdkError::from(DialectError::AmbiguousMixedToolChannels {
                dialect: self.adapter.dialect(),
            }));
        }

        if inband_calls.is_empty() && !native_calls.is_empty() {
            validate_native_fallback_batch(
                self.adapter.dialect(),
                &native_calls,
                &plan_tool_hints,
                self.scanner_config.max_calls_per_turn,
            )
            .map_err(SdkError::from)?;
        }

        let final_tool_calls = if inband_calls.is_empty() {
            native_calls
        } else {
            inband_calls
        };

        let mut assistant_content = Vec::new();
        if state.reasoning_text.is_empty() {
            for block in &inner_result.assistant_content {
                if matches!(block, ContentBlock::Reasoning { .. }) {
                    assistant_content.push(block.clone());
                }
            }
        } else {
            assistant_content.push(ContentBlock::Reasoning {
                text: state.reasoning_text,
                signature: None,
            });
        }
        if !state.visible_text.is_empty() {
            assistant_content.push(ContentBlock::Text {
                text: state.visible_text,
            });
        }
        for block in &inner_result.assistant_content {
            if matches!(
                block,
                ContentBlock::ImageRef { .. }
                    | ContentBlock::ArtifactRef { .. }
                    | ContentBlock::Redacted { .. }
            ) {
                assistant_content.push(block.clone());
            }
        }
        for call in &final_tool_calls {
            assistant_content.push(ContentBlock::ToolCall(call.clone()));
            let _send_res = event_tx
                .send(ProviderEvent::ToolCallProposed(call.clone()))
                .await;
        }

        let finish_reason = if !final_tool_calls.is_empty()
            && inner_result.finish_reason == ProviderFinishReason::Stop
        {
            ProviderFinishReason::ToolCalls
        } else {
            inner_result.finish_reason
        };

        let turn_result = ProviderTurnResult {
            response_id: inner_result.response_id,
            assistant_content,
            tool_calls: final_tool_calls,
            finish_reason,
            usage: inner_result.usage,
            replay_attachments: inner_result.replay_attachments,
            continuation: inner_result.continuation,
        };
        let _send_res = event_tx
            .send(ProviderEvent::Completed(turn_result.clone()))
            .await;
        Ok(turn_result)
    }
}

fn validate_native_fallback_batch(
    dialect: DialectKind,
    calls: &[ToolCallSpec],
    hints: &ToolSchemaHints,
    max_calls_per_turn: usize,
) -> Result<(), DialectError> {
    if calls.len() > max_calls_per_turn {
        return Err(DialectError::BatchLimitExceeded {
            dialect,
            limit: max_calls_per_turn,
            actual: calls.len(),
        });
    }
    let mut seen_logical_ids = BTreeSet::new();
    let mut native_correlation = Vec::new();
    for call in calls {
        if !seen_logical_ids.insert(call.logical_call_id) {
            return Err(DialectError::AmbiguousToolCall {
                dialect,
                detail: format!(
                    "duplicate logical_call_id {} in native tool-call batch",
                    call.logical_call_id
                ),
            });
        }
        if call.execution_owner != ExecutionOwner::Host {
            continue;
        }
        let _validated_name = validate_tool_name(dialect, &call.tool_name, hints, true)?;
        if !call.arguments_json.is_object() {
            return Err(DialectError::MalformedToolArguments {
                dialect,
                tool_name: call.tool_name.clone(),
                detail: "native tool call arguments must be a JSON object".to_owned(),
            });
        }
        native_correlation.push(NativeCall {
            logical_call_id: call.logical_call_id,
            native_call_id: call
                .provider_call_id
                .as_ref()
                .map(oms_contracts::ProviderCallId::as_str),
            tool_name: &call.tool_name,
        });
    }
    if let Err(fault) = check_native_call_ids(native_correlation) {
        return Err(match fault {
            NativeCallIdFault::MissingOrEmpty { call } => DialectError::MalformedToolCall {
                dialect,
                detail: format!(
                    "native host tool call `{}` ({}) missing native call id",
                    call.tool_name, call.logical_call_id
                ),
            },
            NativeCallIdFault::Invalid {
                native_call_id,
                error,
                ..
            } => DialectError::InvalidNativeCallId {
                dialect,
                native_id: native_call_id.to_owned(),
                source: error,
            },
            NativeCallIdFault::Duplicate {
                native_call_id,
                logical_call_ids,
            } => {
                let first_logical_id = logical_call_ids
                    .first()
                    .copied()
                    .unwrap_or_else(LogicalCallId::initial);
                let duplicate_logical_id =
                    logical_call_ids.get(1).copied().unwrap_or(first_logical_id);
                DialectError::DuplicateNativeCallId {
                    dialect,
                    native_id: native_call_id.to_owned(),
                    first_logical_id,
                    duplicate_logical_id,
                }
            }
        });
    }
    Ok(())
}

struct StreamAccumulator {
    visible_text: String,
    reasoning_text: String,
    native_calls: Vec<ToolCallSpec>,
    saw_text_delta: bool,
    scan_error: Option<DialectError>,
}

impl StreamAccumulator {
    const fn new() -> Self {
        Self {
            visible_text: String::new(),
            reasoning_text: String::new(),
            native_calls: Vec::new(),
            saw_text_delta: false,
            scan_error: None,
        }
    }

    async fn ingest_scan_events(
        &mut self,
        scan_events: Vec<DialectScanEvent>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) {
        for scan_event in scan_events {
            match scan_event {
                DialectScanEvent::TextDelta(delta) => {
                    self.visible_text.push_str(&delta);
                    let _send_res = event_tx.send(ProviderEvent::TextDelta { delta }).await;
                }
                DialectScanEvent::ReasoningDelta(delta) => {
                    self.reasoning_text.push_str(&delta);
                    let _send_res = event_tx.send(ProviderEvent::ReasoningDelta { delta }).await;
                }
                DialectScanEvent::ToolCallStarted { .. }
                | DialectScanEvent::ToolArgumentDelta { .. }
                | DialectScanEvent::ToolCallCompleted { .. } => {}
            }
        }
    }
}

#[async_trait]
impl<P: Provider> Provider for DialectProviderAdapter<P> {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        self.inner.projection_constraints(plan).await
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.run_adapted_turn(ProviderRequestEnvelope::from_plan(plan), false, event_tx)
            .await
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.run_adapted_turn(envelope, true, event_tx).await
    }
}
