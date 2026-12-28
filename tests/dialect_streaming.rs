//! Streaming chunk-split, UTF-8 boundary, roundtrip prompt rendering, and provider-adapter
//! integration tests across all six supported dialects.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ContentBlock,
    ContentDigest, ExecutionOwner, LogicalCallId, MessageRole, MountMode, ProjectionConstraints,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult,
    RunId, SchedulingClass, SessionId, SpeculationClass, TokenUsage, ToolCallSpec, ToolDescriptor,
    ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_dialects::{
    DialectError, DialectKind, DialectPromptAdapter, DialectProviderAdapter, DialectScanEvent,
    DialectStreamScanner, QwenRenderStyle, ScannerConfig, ToolSchemaHints,
};
use oms_sdk::{Provider, SdkError};
use serde_json::json;
use tokio::sync::mpsc;

fn sample_tools() -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            tool_id: "read_file".to_owned(),
            description: "Read a UTF-8 text file".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "limit": { "type": "integer" },
                    "raw_code": { "type": "string" }
                },
                "required": ["path"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::default(),
            mount_mode: MountMode::default(),
            required_capabilities: Vec::new(),
        },
        ToolDescriptor {
            tool_id: "get_weather".to_owned(),
            description: "Get weather forecast".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" },
                    "days": { "type": "integer" },
                    "metric": { "type": "boolean" }
                },
                "required": ["location"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::default(),
            mount_mode: MountMode::default(),
            required_capabilities: Vec::new(),
        },
        ToolDescriptor {
            tool_id: "ping".to_owned(),
            description: "Zero-argument health check".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "properties": {}
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::default(),
            mount_mode: MountMode::default(),
            required_capabilities: Vec::new(),
        },
    ]
}

fn scan_with_byte_chunks(
    dialect: DialectKind,
    input: &str,
    chunk_size: usize,
    tools: &[ToolDescriptor],
) -> (String, String, Vec<ToolCallSpec>, Vec<(String, String)>) {
    let config = ScannerConfig::new().with_tools(tools);
    let mut scanner = DialectStreamScanner::new(dialect, config).unwrap();
    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut arg_deltas = Vec::new();
    let mut completed = Vec::new();

    for piece in input.as_bytes().chunks(chunk_size) {
        let events = scanner.feed_bytes(piece).unwrap();
        if !scanner.is_inside_tool_call() {
            assert!(
                scanner.buffered_len() <= scanner.max_lookahead_bytes().saturating_add(4),
                "lookahead exceeded bound for {dialect} at chunk size {chunk_size}: {}",
                scanner.buffered_len()
            );
        }
        collect_events(
            events,
            &mut visible,
            &mut reasoning,
            &mut arg_deltas,
            &mut completed,
        );
    }
    let tail = scanner.finish().unwrap();
    collect_events(
        tail,
        &mut visible,
        &mut reasoning,
        &mut arg_deltas,
        &mut completed,
    );
    assert_eq!(completed, scanner.completed_calls());
    (visible, reasoning, completed, arg_deltas)
}

fn collect_events(
    events: Vec<DialectScanEvent>,
    visible: &mut String,
    reasoning: &mut String,
    arg_deltas: &mut Vec<(String, String)>,
    completed: &mut Vec<ToolCallSpec>,
) {
    for event in events {
        match event {
            DialectScanEvent::TextDelta(text) => visible.push_str(&text),
            DialectScanEvent::ReasoningDelta(thought) => reasoning.push_str(&thought),
            DialectScanEvent::ToolArgumentDelta { key, delta, .. } => {
                arg_deltas.push((key, delta));
            }
            DialectScanEvent::ToolCallCompleted { call, .. } => completed.push(call),
            DialectScanEvent::ToolCallStarted { .. } => {}
        }
    }
}

#[test]
fn hermes_streams_consistently_across_arbitrary_utf8_byte_splits() {
    let tools = sample_tools();
    let payload = concat!(
        "<think>Checking 日本語 & 🦀 files</think>",
        "Let me read two files.\n",
        "<tool_call>\n",
        "{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/lib.rs\",\"raw_code\":\"contains </tool_call> literal\"}}\n",
        "</tool_call>\n",
        "<tool_call>\n",
        "{\"name\":\"ping\",\"arguments\":{}}\n",
        "</tool_call>",
        "Done."
    );

    for chunk_size in [1, 2, 3, 5, 13, payload.len()] {
        let (visible, reasoning, calls, _) =
            scan_with_byte_chunks(DialectKind::Hermes, payload, chunk_size, &tools);
        assert_eq!(reasoning, "Checking 日本語 & 🦀 files");
        assert_eq!(visible, "Let me read two files.\n\nDone.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "read_file");
        assert_eq!(calls[0].logical_call_id, LogicalCallId::new(1));
        assert_eq!(
            calls[0].arguments_json,
            json!({
                "path": "src/lib.rs",
                "raw_code": "contains </tool_call> literal"
            })
        );
        assert_eq!(calls[1].tool_name, "ping");
        assert_eq!(calls[1].logical_call_id, LogicalCallId::new(2));
        assert_eq!(calls[1].arguments_json, json!({}));
    }
}

#[test]
fn deepseek_native_and_dsml_stream_consistently_across_multibyte_splits() {
    let tools = sample_tools();

    // Native template tokens with 3-byte fullwidth bar `｜` and `▁`, plus legacy fence call.
    let native_payload = concat!(
        "<｜Assistant｜><think>Plan carefully</think>Running lookup.",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"location\":\"東京\",\"days\":3}<｜tool▁call▁end｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{\"path\":\"README.md\",\"limit\":10}\n```<｜tool▁call▁end｜>",
        "<｜tool▁calls▁end｜>",
        "Quoted `<｜tool_calls_begin｜>` stays prose."
    );

    for chunk_size in [1, 2, 3, 7, native_payload.len()] {
        let (visible, reasoning, calls, _) =
            scan_with_byte_chunks(DialectKind::DeepSeek, native_payload, chunk_size, &tools);
        assert_eq!(reasoning, "Plan carefully");
        assert_eq!(
            visible,
            "Running lookup.Quoted `<｜tool_calls_begin｜>` stays prose."
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "get_weather");
        assert_eq!(
            calls[0].arguments_json,
            json!({"location": "東京", "days": 3})
        );
        assert_eq!(calls[1].tool_name, "read_file");
        assert_eq!(
            calls[1].arguments_json,
            json!({"path": "README.md", "limit": 10})
        );
    }

    // DSML fullwidth and ASCII forms.
    let dsml_payload = concat!(
        "Calling DSML:\n",
        "<｜DSML｜tool_calls>\n",
        "<｜DSML｜invoke name=\"get_weather\">\n",
        "<｜DSML｜parameter name=\"location\" string=\"true\">123 Main & Co</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"days\" string=\"false\">5</｜DSML｜parameter>\n",
        "<｜DSML｜parameter name=\"metric\" string=\"false\">true</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n",
        "</｜DSML｜tool_calls>",
        "<|DSML|function_calls><|DSML|invoke name=\"ping\"></|DSML|invoke></|DSML|function_calls>"
    );

    for chunk_size in [1, 2, 4, 11, dsml_payload.len()] {
        let (visible, _, calls, arg_deltas) =
            scan_with_byte_chunks(DialectKind::DeepSeek, dsml_payload, chunk_size, &tools);
        assert_eq!(visible, "Calling DSML:\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "get_weather");
        assert_eq!(
            calls[0].arguments_json,
            json!({"location": "123 Main & Co", "days": 5, "metric": true})
        );
        assert_eq!(calls[1].tool_name, "ping");
        assert_eq!(calls[1].arguments_json, json!({}));
        assert_ne!(arg_deltas.len(), 0, "expected streaming argument deltas");
    }
}

#[test]
fn qwen_parses_json_coder_function_and_self_closing_xml_across_byte_splits() {
    let tools = sample_tools();
    let payload = concat!(
        "<think>Selecting tools</think>",
        "One ",
        "<tool_call>\n{\"name\":\"ping\",\"arguments\":{}}\n</tool_call>",
        " Two ",
        "<tool_call>\n<function=read_file>\n<parameter=path>\n123.txt\n</parameter>\n<parameter=limit>\n42\n</parameter>\n</function=read_file>\n</tool_call>",
        " Three ",
        "<tool_calls><get_weather location=\"Osaka\" days=\"2\" metric=\"true\" /></tool_calls>"
    );

    for chunk_size in [1, 2, 3, 9, payload.len()] {
        let (visible, reasoning, calls, _) =
            scan_with_byte_chunks(DialectKind::Qwen, payload, chunk_size, &tools);
        assert_eq!(reasoning, "Selecting tools");
        assert_eq!(visible, "One  Two  Three ");
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].tool_name, "ping");
        assert_eq!(calls[0].arguments_json, json!({}));
        assert_eq!(calls[1].tool_name, "read_file");
        assert_eq!(
            calls[1].arguments_json,
            json!({"path": "123.txt", "limit": 42})
        );
        assert_eq!(calls[2].tool_name, "get_weather");
        assert_eq!(
            calls[2].arguments_json,
            json!({"location": "Osaka", "days": 2, "metric": true})
        );
    }
}

#[test]
fn kimi_extracts_native_call_ids_and_normalized_names_across_byte_splits() {
    let tools = sample_tools();
    let payload = concat!(
        "<think>Need two calls</think>",
        "Dispatching.",
        "<|tool_calls_section_begin|>",
        "<|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{\"path\":\"Cargo.toml\"}<|tool_call_end|>",
        "<|tool_call_begin|>functions.tools.get_weather:1<|tool_call_argument_begin|>{\"location\":\"Kyoto\",\"days\":1}<|tool_call_end|>",
        "<|tool_calls_section_end|>"
    );

    for chunk_size in [1, 2, 5, 11, payload.len()] {
        let (visible, reasoning, calls, _) =
            scan_with_byte_chunks(DialectKind::Kimi, payload, chunk_size, &tools);
        assert_eq!(reasoning, "Need two calls");
        assert_eq!(visible, "Dispatching.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "read_file");
        assert_eq!(
            calls[0].provider_call_id,
            Some(ProviderCallId::new("functions.read_file:0").unwrap())
        );
        assert_eq!(calls[0].logical_call_id, LogicalCallId::new(1));
        assert_eq!(calls[1].tool_name, "get_weather");
        assert_eq!(
            calls[1].provider_call_id,
            Some(ProviderCallId::new("functions.tools.get_weather:1").unwrap())
        );
        assert_eq!(calls[1].logical_call_id, LogicalCallId::new(2));
    }
}

#[test]
fn glm_streams_key_value_arguments_and_zero_arg_calls_across_byte_splits() {
    let tools = sample_tools();
    let payload = concat!(
        "<think>GLM reasoning</think>",
        "Before ",
        "<tool_call>get_weather\n",
        "<arg_key>location</arg_key>\n",
        "<arg_value>北京 & 上海</arg_value>\n",
        "<arg_key>days</arg_key>\n",
        "<arg_value>4</arg_value>\n",
        "</tool_call>",
        "<tool_call>ping</tool_call>",
        " After"
    );

    for chunk_size in [1, 2, 3, 6, payload.len()] {
        let (visible, reasoning, calls, arg_deltas) =
            scan_with_byte_chunks(DialectKind::Glm, payload, chunk_size, &tools);
        assert_eq!(reasoning, "GLM reasoning");
        assert_eq!(visible, "Before  After");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "get_weather");
        assert_eq!(
            calls[0].arguments_json,
            json!({"location": "北京 & 上海", "days": 4})
        );
        assert_eq!(calls[1].tool_name, "ping");
        assert_eq!(calls[1].arguments_json, json!({}));
        assert_ne!(arg_deltas.len(), 0, "expected streaming argument deltas");
    }
}

#[test]
fn harmony_routes_analysis_final_and_commentary_tool_calls_across_byte_splits() {
    let tools = sample_tools();
    let payload = concat!(
        "<|start|>assistant<|channel|>analysis<|message|>Checking weather first.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>One moment.<|end|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>{\"location\":\"Zurich\",\"days\":2}<|call|>",
        "<|channel|>commentary to=functions.ping<|message|>{}<|call|>"
    );

    for chunk_size in [1, 2, 4, 10, payload.len()] {
        let (visible, reasoning, calls, _) =
            scan_with_byte_chunks(DialectKind::Harmony, payload, chunk_size, &tools);
        assert_eq!(reasoning, "Checking weather first.");
        assert_eq!(visible, "One moment.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool_name, "get_weather");
        assert_eq!(
            calls[0].arguments_json,
            json!({"location": "Zurich", "days": 2})
        );
        assert_eq!(calls[1].tool_name, "ping");
        assert_eq!(calls[1].arguments_json, json!({}));
    }
}

#[test]
fn prompt_adapter_roundtrips_rendered_tool_calls_through_every_dialect_scanner() {
    let tools = sample_tools();
    let hints = ToolSchemaHints::from_descriptors(&tools);
    let batch = vec![
        ToolCallSpec {
            logical_call_id: LogicalCallId::new(10),
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "get_weather".to_owned(),
            arguments_json: json!({"location": "Berlin & Munich", "days": 3}),
        },
        ToolCallSpec {
            logical_call_id: LogicalCallId::new(11),
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "ping".to_owned(),
            arguments_json: json!({}),
        },
    ];

    for &dialect in DialectKind::ALL {
        let adapter = DialectPromptAdapter::new(dialect);
        let prompt = adapter.render_system_tool_prompt(&tools);
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains(dialect.format_guide().trim()));

        let rendered_calls = adapter.render_assistant_tool_calls(&batch, &hints);
        let (_, _, parsed, _) = scan_with_byte_chunks(dialect, &rendered_calls, 3, &tools);
        assert_eq!(parsed.len(), 2, "roundtrip count mismatch for {dialect}");
        assert_eq!(parsed[0].tool_name, "get_weather");
        assert_eq!(parsed[0].arguments_json, batch[0].arguments_json);
        assert_eq!(parsed[1].tool_name, "ping");
        assert_eq!(parsed[1].arguments_json, json!({}));

        // Verify thinking and demoted thinking rendering.
        let demoted = adapter.render_demoted_thinking("internal note");
        assert!(!demoted.contains("<|channel|>analysis"));
        assert!(demoted.contains("internal note"));
    }

    // Also verify Qwen XML function style roundtrips cleanly.
    let qwen_xml = DialectPromptAdapter::new(DialectKind::Qwen)
        .with_qwen_render_style(QwenRenderStyle::XmlFunction);
    let rendered_xml = qwen_xml.render_assistant_tool_calls(&batch, &hints);
    assert!(rendered_xml.contains("<function=get_weather>"));
    let (_, _, parsed_xml, _) = scan_with_byte_chunks(DialectKind::Qwen, &rendered_xml, 4, &tools);
    assert_eq!(parsed_xml.len(), 2);
    assert_eq!(parsed_xml[0].arguments_json, batch[0].arguments_json);
}

#[test]
fn prompt_adapter_renders_transcripts_and_tool_outcomes_for_all_dialects() {
    let tools = sample_tools();
    let messages = vec![
        CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::System,
            content: vec![ContentBlock::Text {
                text: "Be concise.".to_owned(),
            }],
            created_at_unix_ms: 1,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: "Weather?".to_owned(),
            }],
            created_at_unix_ms: 2,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 3,
            parent_entry_id: Some(2),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![
                ContentBlock::Reasoning {
                    text: "Need forecast".to_owned(),
                    signature: None,
                },
                ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: None,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "get_weather".to_owned(),
                    arguments_json: json!({"location": "Rome"}),
                }),
            ],
            created_at_unix_ms: 3,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 4,
            parent_entry_id: Some(3),
            turn_id: TurnId::new(1),
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(1),
                provider_call_id: None,
                provider_item_id: None,
                tool_name: "get_weather".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("Sunny 24C"),
                },
            })],
            created_at_unix_ms: 4,
            injection_receipts: Vec::new(),
        },
    ];

    for &dialect in DialectKind::ALL {
        let adapter = DialectPromptAdapter::new(dialect);
        let transcript = adapter.render_transcript(&messages, &tools);
        assert!(transcript.contains("Be concise."), "{dialect}");
        assert!(transcript.contains("Weather?"), "{dialect}");
        assert!(transcript.contains("Need forecast"), "{dialect}");
        assert!(transcript.contains("Sunny 24C"), "{dialect}");
    }
}

struct MockInnerProvider {
    chunks: Vec<String>,
    also_emit_native: bool,
    finish_reason: ProviderFinishReason,
    captured_plans: Arc<Mutex<Vec<ProviderRequestPlan>>>,
}

#[async_trait]
impl Provider for MockInnerProvider {
    fn provider_id(&self) -> &'static str {
        "mock-text-provider"
    }

    async fn projection_constraints(
        &self,
        _plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(ProjectionConstraints::default())
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.captured_plans.lock().unwrap().push(plan);
        let _send = event_tx
            .send(ProviderEvent::RequestAcknowledged {
                response_id: Some("resp-1".to_owned()),
                acknowledged_at_unix_ms: 100,
            })
            .await;
        for chunk in &self.chunks {
            let _send = event_tx
                .send(ProviderEvent::TextDelta {
                    delta: chunk.clone(),
                })
                .await;
        }
        let mut native_calls = Vec::new();
        if self.also_emit_native {
            let native = ToolCallSpec {
                logical_call_id: LogicalCallId::new(99),
                provider_call_id: Some(ProviderCallId::new("native_1").unwrap()),
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: "ping".to_owned(),
                arguments_json: json!({}),
            };
            let _send = event_tx
                .send(ProviderEvent::ToolCallProposed(native.clone()))
                .await;
            native_calls.push(native);
        }
        Ok(ProviderTurnResult {
            response_id: Some("resp-1".to_owned()),
            assistant_content: vec![ContentBlock::Text {
                text: self.chunks.concat(),
            }],
            tool_calls: native_calls,
            finish_reason: self.finish_reason,
            usage: TokenUsage {
                input_tokens: 12,
                output_tokens: 34,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        })
    }
}

fn sample_plan(tools: Vec<ToolDescriptor>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::initial(),
        attempt_id: AttemptId::initial(),
        model: "qwen3-32b".to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::initial(),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: "Check ping".to_owned(),
            }],
            created_at_unix_ms: 10,
            injection_receipts: Vec::new(),
        }],
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"orig-plan"),
    }
}

#[tokio::test]
async fn provider_adapter_injects_prompt_strips_native_tools_and_parses_streamed_calls() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let inner = MockInnerProvider {
        chunks: vec![
            "<think>Thinking".to_owned(),
            " hard</think>Calling ".to_owned(),
            "<tool_ca".to_owned(),
            "ll>\n{\"name\":\"ping\",\"arguments\":{}}\n</tool_call>".to_owned(),
        ],
        also_emit_native: false,
        finish_reason: ProviderFinishReason::Stop,
        captured_plans: Arc::clone(&captured),
    };
    let adapter = DialectProviderAdapter::new(inner, DialectKind::Hermes);
    assert_eq!(adapter.provider_id(), "mock-text-provider[dialect:hermes]");

    let (tx, mut rx) = mpsc::channel(32);
    let result = adapter
        .stream_turn(sample_plan(sample_tools()), tx)
        .await
        .unwrap();

    // Inner provider received adapted plan with zero native tools and injected system guide.
    let plans = captured.lock().unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].tools.len(), 0);
    assert_eq!(plans[0].messages[0].role, MessageRole::System);
    assert_ne!(plans[0].plan_digest, ContentDigest::sha256_of(b"orig-plan"));

    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].tool_name, "ping");
    assert_eq!(result.tool_calls[0].logical_call_id, LogicalCallId::new(1));

    let mut saw_reasoning = String::new();
    let mut saw_text = String::new();
    let mut saw_proposed = 0usize;
    while let Ok(event) = rx.try_recv() {
        match event {
            ProviderEvent::ReasoningDelta { delta } => saw_reasoning.push_str(&delta),
            ProviderEvent::TextDelta { delta } => saw_text.push_str(&delta),
            ProviderEvent::ToolCallProposed(_) => saw_proposed += 1,
            _ => {}
        }
    }
    assert_eq!(saw_reasoning, "Thinking hard");
    assert_eq!(saw_text, "Calling ");
    assert_eq!(saw_proposed, 1);
}

#[tokio::test]
async fn provider_adapter_rejects_ambiguous_mixed_native_and_inband_tool_calls() {
    let inner = MockInnerProvider {
        chunks: vec!["<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>".to_owned()],
        also_emit_native: true,
        finish_reason: ProviderFinishReason::ToolCalls,
        captured_plans: Arc::new(Mutex::new(Vec::new())),
    };
    let adapter = DialectProviderAdapter::new(inner, DialectKind::Hermes);
    let (tx, _rx) = mpsc::channel(32);
    let err = adapter
        .stream_turn(sample_plan(sample_tools()), tx)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SdkError::InvalidArgument(ref msg) if msg.contains("mixed native and in-band")),
        "expected mixed-channel fail-closed error, got {err:?}"
    );
}

#[tokio::test]
async fn provider_adapter_isolates_refusal_turns_without_emitting_tool_calls() {
    let inner = MockInnerProvider {
        chunks: vec!["<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>".to_owned()],
        also_emit_native: false,
        finish_reason: ProviderFinishReason::Refusal,
        captured_plans: Arc::new(Mutex::new(Vec::new())),
    };
    let adapter = DialectProviderAdapter::new(inner, DialectKind::Hermes);
    let (tx, _rx) = mpsc::channel(32);
    let result = adapter
        .stream_turn(sample_plan(sample_tools()), tx)
        .await
        .unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(result.tool_calls.len(), 0);
    assert_eq!(result.assistant_content.len(), 0);
}

#[test]
fn dialect_kind_parses_all_canonical_and_alias_names_and_rejects_unknown() {
    assert_eq!(
        "hermes".parse::<DialectKind>().unwrap(),
        DialectKind::Hermes
    );
    assert_eq!(
        "deepseek".parse::<DialectKind>().unwrap(),
        DialectKind::DeepSeek
    );
    assert_eq!(
        "dsml".parse::<DialectKind>().unwrap(),
        DialectKind::DeepSeek
    );
    assert_eq!("qwen".parse::<DialectKind>().unwrap(), DialectKind::Qwen);
    assert_eq!("qwen3".parse::<DialectKind>().unwrap(), DialectKind::Qwen);
    assert_eq!(
        "qwen-xml".parse::<DialectKind>().unwrap(),
        DialectKind::Qwen
    );
    assert_eq!("kimi".parse::<DialectKind>().unwrap(), DialectKind::Kimi);
    assert_eq!("glm".parse::<DialectKind>().unwrap(), DialectKind::Glm);
    assert_eq!(
        "harmony".parse::<DialectKind>().unwrap(),
        DialectKind::Harmony
    );
    assert!(matches!(
        "unknown-dialect".parse::<DialectKind>(),
        Err(DialectError::InvalidConfig {
            field: "dialect",
            ..
        })
    ));
}

struct NativeFallbackProvider {
    native_calls: Vec<ToolCallSpec>,
}

#[async_trait]
impl Provider for NativeFallbackProvider {
    fn provider_id(&self) -> &'static str {
        "mock-native-fallback"
    }

    async fn projection_constraints(
        &self,
        _plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(ProjectionConstraints::default())
    }

    async fn stream_turn(
        &self,
        _plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        for call in &self.native_calls {
            let _send = event_tx
                .send(ProviderEvent::ToolCallProposed(call.clone()))
                .await;
        }
        Ok(ProviderTurnResult {
            response_id: Some("resp-native".to_owned()),
            assistant_content: Vec::new(),
            tool_calls: self.native_calls.clone(),
            finish_reason: ProviderFinishReason::ToolCalls,
            usage: TokenUsage {
                input_tokens: 4,
                output_tokens: 4,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        })
    }
}

#[tokio::test]
async fn provider_adapter_rejects_inband_and_native_tool_calls_when_plan_has_zero_tools() {
    // 1. Prompt-injected in-band tool call on a zero-tool plan must fail closed.
    let inband_inner = MockInnerProvider {
        chunks: vec!["<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>".to_owned()],
        also_emit_native: false,
        finish_reason: ProviderFinishReason::Stop,
        captured_plans: Arc::new(Mutex::new(Vec::new())),
    };
    let inband_adapter = DialectProviderAdapter::new(inband_inner, DialectKind::Hermes);
    let (tx, _rx) = mpsc::channel(16);
    let err = inband_adapter
        .stream_turn(sample_plan(Vec::new()), tx)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SdkError::InvalidArgument(ref msg) if msg.contains("unknown tool `ping`")),
        "expected unknown-tool fail-closed error on zero-tool plan, got {err:?}"
    );

    // 2. Unexpected native fallback tool call on a zero-tool plan must also fail closed.
    let native_inner = MockInnerProvider {
        chunks: vec!["ok".to_owned()],
        also_emit_native: true,
        finish_reason: ProviderFinishReason::ToolCalls,
        captured_plans: Arc::new(Mutex::new(Vec::new())),
    };
    let native_adapter = DialectProviderAdapter::new(native_inner, DialectKind::Hermes);
    let (tx2, _rx2) = mpsc::channel(16);
    let err2 = native_adapter
        .stream_turn(sample_plan(Vec::new()), tx2)
        .await
        .unwrap_err();
    assert!(
        matches!(err2, SdkError::InvalidArgument(ref msg) if msg.contains("unknown tool `ping`")),
        "expected native-fallback unknown-tool rejection on zero-tool plan, got {err2:?}"
    );
}

#[tokio::test]
async fn provider_adapter_validates_native_fallback_batch_fail_closed() {
    let make_call = |logical_id: u64, provider_id: Option<&str>, name: &str, args| ToolCallSpec {
        logical_call_id: LogicalCallId::new(logical_id),
        provider_call_id: provider_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: name.to_owned(),
        arguments_json: args,
    };

    // Valid native fallback batch succeeds cleanly.
    let valid_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![make_call(1, Some("native_ok_1"), "ping", json!({}))],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    let ok = valid_adapter
        .stream_turn(sample_plan(sample_tools()), tx)
        .await
        .unwrap();
    assert_eq!(ok.tool_calls.len(), 1);

    // Unknown tool name fails closed.
    let unknown_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![make_call(1, Some("native_1"), "shell_exec", json!({}))],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        unknown_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    // Missing provider_call_id fails closed via check_native_call_ids.
    let missing_id_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![make_call(1, None, "ping", json!({}))],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        missing_id_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    // Duplicate provider_call_id fails closed.
    let dup_provider_id_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![
                make_call(1, Some("call_dup"), "ping", json!({})),
                make_call(2, Some("call_dup"), "ping", json!({})),
            ],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        dup_provider_id_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    // Duplicate logical_call_id fails closed.
    let dup_logical_id_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![
                make_call(7, Some("call_1"), "ping", json!({})),
                make_call(7, Some("call_2"), "ping", json!({})),
            ],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        dup_logical_id_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    // Non-object arguments_json fails closed.
    let non_object_args_adapter = DialectProviderAdapter::new(
        NativeFallbackProvider {
            native_calls: vec![make_call(1, Some("call_1"), "ping", json!(["bad"]))],
        },
        DialectKind::Hermes,
    );
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        non_object_args_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    // Batch count exceeding max_calls_per_turn fails closed.
    let capped_adapter = DialectProviderAdapter::with_config(
        NativeFallbackProvider {
            native_calls: vec![
                make_call(1, Some("call_1"), "ping", json!({})),
                make_call(2, Some("call_2"), "ping", json!({})),
            ],
        },
        DialectPromptAdapter::new(DialectKind::Hermes),
        ScannerConfig::new().with_max_calls_per_turn(1),
    )
    .unwrap();
    let (tx, _rx) = mpsc::channel(16);
    assert!(matches!(
        capped_adapter
            .stream_turn(sample_plan(sample_tools()), tx)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));
}

#[test]
fn all_six_dialects_stream_large_bodies_one_byte_at_a_time_with_exact_results() {
    let tools = sample_tools();
    let unit = "héllo_🦀_0123456789_";
    let large_text = unit.repeat(2_500); // ~55 KiB UTF-8 payload

    // 1. Hermes JSON with embedded close tag & escaped quotes inside string.
    let hermes_raw = format!("{large_text}\"</tool_call>\\end");
    let hermes_json_val = serde_json::to_string(&hermes_raw).unwrap();
    let hermes_payload = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"path\":\"a.rs\",\"raw_code\":{hermes_json_val}}}}}</tool_call>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Hermes, &hermes_payload, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_name, "read_file");
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "a.rs", "raw_code": hermes_raw })
    );

    // 2. DeepSeek native with embedded re-spelled close token inside JSON string.
    let ds_raw = format!("{large_text}<｜tool_call_end｜>\\trailing");
    let ds_json_val = serde_json::to_string(&ds_raw).unwrap();
    let ds_native = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{{\"path\":\"b.rs\",\"raw_code\":{ds_json_val}}}<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::DeepSeek, &ds_native, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "b.rs", "raw_code": ds_raw })
    );

    // 3. DeepSeek native legacy with embedded triple backticks + re-spelled close token.
    let ds_legacy_raw = format!("{large_text}```<｜tool_call_end｜>```");
    let ds_legacy_json_val = serde_json::to_string(&ds_legacy_raw).unwrap();
    let ds_legacy = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{{\"path\":\"c.rs\",\"raw_code\":{ds_legacy_json_val}}}\n```<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::DeepSeek, &ds_legacy, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "c.rs", "raw_code": ds_legacy_raw })
    );

    // 4. DeepSeek DSML large string parameter.
    let ds_dsml = format!(
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read_file\"><｜DSML｜parameter name=\"path\" string=\"true\">d.rs</｜DSML｜parameter><｜DSML｜parameter name=\"raw_code\" string=\"true\">{large_text}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::DeepSeek, &ds_dsml, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "d.rs", "raw_code": large_text })
    );

    // 5. Qwen JSON, XML function, and plural XML.
    let qwen_json = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"path\":\"e.rs\",\"raw_code\":{hermes_json_val}}}}}</tool_call>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Qwen, &qwen_json, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "e.rs", "raw_code": hermes_raw })
    );

    let qwen_fn = format!(
        "<tool_call><function=read_file><parameter=path>f.rs</parameter><parameter=raw_code>{large_text}</parameter></function></tool_call>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Qwen, &qwen_fn, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "f.rs", "raw_code": large_text })
    );

    let qwen_plural =
        format!("<tool_calls><read_file path=\"g.rs\" raw_code=\"{large_text}\" /></tool_calls>");
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Qwen, &qwen_plural, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "g.rs", "raw_code": large_text })
    );

    // 6. Kimi JSON args with embedded <|tool_call_end|> inside string.
    let kimi_raw = format!("{large_text}<|tool_call_end|>\\\"done");
    let kimi_json_val = serde_json::to_string(&kimi_raw).unwrap();
    let kimi_payload = format!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{{\"path\":\"h.rs\",\"raw_code\":{kimi_json_val}}}<|tool_call_end|><|tool_calls_section_end|>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Kimi, &kimi_payload, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "h.rs", "raw_code": kimi_raw })
    );

    // 7. GLM large streaming value.
    let glm_payload = format!(
        "<tool_call>read_file\n<arg_key>path</arg_key><arg_value>i.rs</arg_value><arg_key>raw_code</arg_key><arg_value>{large_text}</arg_value></tool_call>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Glm, &glm_payload, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "i.rs", "raw_code": large_text })
    );

    // 8. Harmony JSON args with embedded <|call|> and <|start|> inside string.
    let har_raw = format!("{large_text}<|call|><|start|>\\\"end");
    let har_json_val = serde_json::to_string(&har_raw).unwrap();
    let har_payload = format!(
        "<|start|>assistant<|channel|>commentary to=functions.read_file<|message|>{{\"path\":\"j.rs\",\"raw_code\":{har_json_val}}}<|call|>"
    );
    let (_, _, calls, _) = scan_with_byte_chunks(DialectKind::Harmony, &har_payload, 1, &tools);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "j.rs", "raw_code": har_raw })
    );
}

#[test]
fn exact_body_and_header_caps_and_escaped_quotes_succeed_on_one_byte_chunks() {
    // 1. Escaped backslash immediately before closing quote (`\\"`) followed immediately by close tag.
    let hermes_escaped = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"C:\\\\\",\"raw_code\":\"a\\\"</tool_call>\\\\\"}}</tool_call>";
    let (_, _, calls, _) =
        scan_with_byte_chunks(DialectKind::Hermes, hermes_escaped, 1, &sample_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments_json,
        json!({ "path": "C:\\", "raw_code": "a\"</tool_call>\\" })
    );

    // 2. Tool body exactly equal to max_tool_body_bytes succeeds even when close tag arrives 1 byte at a time.
    let exact_body = "{\"name\":\"ping\",\"arguments\":{}}";
    let cfg = ScannerConfig::new().with_max_tool_body_bytes(exact_body.len());
    let payload = format!("<tool_call>{exact_body}</tool_call>");
    let mut scanner = DialectStreamScanner::new(DialectKind::Hermes, cfg).unwrap();
    for byte in payload.as_bytes() {
        let _ = scanner.feed_bytes(std::slice::from_ref(byte)).unwrap();
    }
    let _ = scanner.finish().unwrap();
    assert_eq!(scanner.completed_calls().len(), 1);
    assert_eq!(scanner.completed_calls()[0].tool_name, "ping");

    // 3. Header exactly equal to max_header_bytes succeeds on 1-byte chunks for Kimi and Harmony.
    let kimi_header = "functions.ping:0";
    let kimi_cfg = ScannerConfig::new().with_max_header_bytes(kimi_header.len());
    let kimi_payload = format!(
        "<|tool_calls_section_begin|><|tool_call_begin|>{kimi_header}<|tool_call_argument_begin|>{{}}<|tool_call_end|><|tool_calls_section_end|>"
    );
    let mut kimi_scanner = DialectStreamScanner::new(DialectKind::Kimi, kimi_cfg).unwrap();
    for byte in kimi_payload.as_bytes() {
        let _ = kimi_scanner.feed_bytes(std::slice::from_ref(byte)).unwrap();
    }
    let _ = kimi_scanner.finish().unwrap();
    assert_eq!(kimi_scanner.completed_calls().len(), 1);

    let har_header = "assistant<|channel|>commentary to=functions.ping";
    let har_cfg = ScannerConfig::new().with_max_header_bytes(har_header.len());
    let har_payload = format!("<|start|>{har_header}<|message|>{{}}<|call|>");
    let mut har_scanner = DialectStreamScanner::new(DialectKind::Harmony, har_cfg).unwrap();
    for byte in har_payload.as_bytes() {
        let _ = har_scanner.feed_bytes(std::slice::from_ref(byte)).unwrap();
    }
    let _ = har_scanner.finish().unwrap();
    assert_eq!(har_scanner.completed_calls().len(), 1);
}
