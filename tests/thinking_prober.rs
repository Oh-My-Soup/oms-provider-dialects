//! DNS-pinned HTTP and [`oms_sdk::Provider`] runtime thinking capability probe tests
//! (`R19`, `B5`, `CS-34`, `CS-37`).

use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AuthorizationDomain, ContentBlock, HttpBrokerRequest, HttpBrokerResponse,
    ProjectionConstraints, ProviderEvent, ProviderFinishReason, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult, RedirectPolicy, SecretHandleId, ThinkingEffort,
    TokenUsage,
};
use oms_provider_dialects::{
    PinnedHttpProbeTarget, ProbeApiFamily, ProbeError, ProviderProbeTarget, ThinkingDisableMode,
    ThinkingProbeConfig, ThinkingProbeFormat, ThinkingProber, detect_observed_reasoning,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type HandlerFn = Arc<dyn Fn(&HttpBrokerRequest, &[SocketAddr]) -> MockBrokerReply + Send + Sync>;
type RecordedPinnedCalls = Arc<Mutex<Vec<(HttpBrokerRequest, Vec<SocketAddr>)>>>;

enum MockBrokerReply {
    Immediate(Result<HttpBrokerResponse, SdkError>),
    Delayed(Duration, Result<HttpBrokerResponse, SdkError>),
}

#[derive(Clone)]
struct RecordingPinnedBroker {
    pinned_calls: RecordedPinnedCalls,
    unpinned_calls: Arc<Mutex<usize>>,
    handler: HandlerFn,
}

impl RecordingPinnedBroker {
    fn new(
        handler: impl Fn(&HttpBrokerRequest, &[SocketAddr]) -> MockBrokerReply + Send + Sync + 'static,
    ) -> Self {
        Self {
            pinned_calls: Arc::new(Mutex::new(Vec::new())),
            unpinned_calls: Arc::new(Mutex::new(0)),
            handler: Arc::new(handler),
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for RecordingPinnedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        *self.unpinned_calls.lock().unwrap() += 1;
        Err(SdkError::CapabilityDenied(
            "unpinned execute_http must never be called by ThinkingProber".to_owned(),
        ))
    }

    async fn execute_http_pinned(
        &self,
        req: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        self.pinned_calls
            .lock()
            .unwrap()
            .push((req.clone(), pinned_addrs.to_vec()));
        match (self.handler)(&req, pinned_addrs) {
            MockBrokerReply::Immediate(result) => result,
            MockBrokerReply::Delayed(delay, result) => {
                tokio::time::sleep(delay).await;
                result
            }
        }
    }
}

fn json_http_ok(body: &Value) -> HttpBrokerResponse {
    HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: serde_json::to_vec(body).unwrap(),
        final_url: "https://api.example.test/v1/chat/completions".to_owned(),
        redirect_count: 0,
    }
}

fn pinned_addr() -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)), 443)
}

#[tokio::test]
async fn thinking_prober_uses_dns_pinned_broker_with_deny_all_redirects_and_learns_efforts() {
    let broker = RecordingPinnedBroker::new(|req, _addrs| {
        let payload: Value = serde_json::from_slice(&req.body).unwrap();
        if let Some(effort) = payload.get("reasoning_effort").and_then(Value::as_str) {
            if matches!(effort, "low" | "medium" | "high") {
                return MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "17 * 23 = 391",
                            "content": "391"
                        }
                    }],
                    "usage": {
                        "completion_tokens_details": { "reasoning_tokens": 19 }
                    }
                }))));
            }
            return MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
                status: 400,
                headers: BTreeMap::new(),
                body: b"{\"error\":\"unsupported effort\"}".to_vec(),
                final_url: req.url.clone(),
                redirect_count: 0,
            }));
        }
        // Plain control request.
        MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
            "choices": [{ "message": { "role": "assistant", "content": "391" } }]
        }))))
    });

    let prober = ThinkingProber::with_defaults();
    let mut target = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "reasoning-model-1",
        ProbeApiFamily::OpenAiCompletions,
    );
    target.secret_handle = Some(SecretHandleId::new("secret-openai-probe").unwrap());
    target.credential_header = Some("authorization".to_owned());
    target.credential_prefix = Some("Bearer ".to_owned());

    // Redacted Debug never leaks secret handle contents.
    let debug_str = format!("{target:?}");
    assert!(!debug_str.contains("secret-openai-probe"));

    let cap = prober.probe_http_endpoint(&broker, &target).await.unwrap();
    let enable = cap.enable.as_ref().unwrap();
    assert_eq!(enable.format, ThinkingProbeFormat::OpenAi);
    assert_eq!(
        enable.efforts,
        vec![
            ThinkingEffort::Low,
            ThinkingEffort::Medium,
            ThinkingEffort::High
        ]
    );
    assert!(enable.observed);
    assert!(!enable.partial);

    // Every single request went through execute_http_pinned with RedirectPolicy::DenyAll and exact pinned addrs.
    assert_eq!(*broker.unpinned_calls.lock().unwrap(), 0);
    let call_count_before = {
        let recorded = broker.pinned_calls.lock().unwrap();
        assert_ne!(recorded.len(), 0);
        for (req, addrs) in recorded.iter() {
            assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
            assert_eq!(addrs, &[pinned_addr()]);
            assert_eq!(
                req.secret_handle.as_ref().map(SecretHandleId::as_str),
                Some("secret-openai-probe")
            );
        }
        recorded.len()
    };

    // Second probe hits bounded cache without issuing any new broker requests.
    let cached = prober.probe_http_endpoint(&broker, &target).await.unwrap();
    assert_eq!(cached, cap);
    assert_eq!(broker.pinned_calls.lock().unwrap().len(), call_count_before);
}

#[tokio::test]
async fn thinking_prober_falls_back_to_second_batch_when_primary_fails_with_500_beside_ok_control()
{
    let broker = RecordingPinnedBroker::new(|req, _addrs| {
        let payload: Value = serde_json::from_slice(&req.body).unwrap();
        if payload.get("reasoning_effort").is_some() {
            // Host crashes 500 on unknown `reasoning_effort` kwarg.
            return MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
                status: 500,
                headers: BTreeMap::new(),
                body: b"internal server error".to_vec(),
                final_url: req.url.clone(),
                redirect_count: 0,
            }));
        }
        if payload.get("enable_thinking") == Some(&Value::Bool(true)) {
            return MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
                "choices": [{
                    "message": { "content": "<think>17*23=391</think>391" }
                }]
            }))));
        }
        if payload.get("reasoning").is_some()
            || payload.get("thinking").is_some()
            || payload.get("chat_template_kwargs").is_some()
        {
            return MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
                status: 400,
                headers: BTreeMap::new(),
                body: b"bad request".to_vec(),
                final_url: req.url.clone(),
                redirect_count: 0,
            }));
        }
        // Plain control succeeds.
        MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
            "choices": [{ "message": { "content": "391" } }]
        }))))
    });

    let prober = ThinkingProber::with_defaults();
    let mut target = PinnedHttpProbeTarget::new(
        "https://relay.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "qwen3-32b",
        ProbeApiFamily::OpenAiCompletions,
    );
    target.candidate_efforts = vec![ThinkingEffort::High];

    let cap = prober.probe_http_endpoint(&broker, &target).await.unwrap();
    let enable = cap.enable.unwrap();
    assert_eq!(enable.format, ThinkingProbeFormat::Qwen);
    assert_eq!(enable.efforts, vec![ThinkingEffort::High]);
    assert!(enable.observed);
    assert!(!enable.partial);
}

#[tokio::test]
async fn thinking_prober_learns_disable_mode_that_stops_reasoning() {
    let broker = RecordingPinnedBroker::new(|req, _addrs| {
        let payload: Value = serde_json::from_slice(&req.body).unwrap();
        if payload.get("reasoning_effort") == Some(&json!("none")) {
            return MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
                status: 400,
                headers: BTreeMap::new(),
                body: b"rejected".to_vec(),
                final_url: req.url.clone(),
                redirect_count: 0,
            }));
        }
        if payload.get("enable_thinking") == Some(&Value::Bool(false)) {
            return MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
                "choices": [{ "message": { "content": "391" } }]
            }))));
        }
        // Other modes accepted but still emit reasoning.
        MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
            "choices": [{ "message": { "reasoning_content": "still thinking", "content": "391" } }]
        }))))
    });

    let prober = ThinkingProber::with_defaults();
    let target = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "qwen3-32b",
        ProbeApiFamily::OpenAiCompletions,
    );

    let disable = prober
        .probe_http_disable(&broker, &target, None)
        .await
        .unwrap();
    assert_eq!(disable.mode, ThinkingDisableMode::QwenEnableThinkingFalse);
    assert!(!disable.partial);
}

#[tokio::test]
async fn thinking_prober_enforces_security_boundaries_and_response_caps() {
    let prober = ThinkingProber::new(
        ThinkingProbeConfig::new()
            .with_max_response_bytes(128)
            .with_timeout_ms(100),
    )
    .unwrap();

    let dummy_broker =
        RecordingPinnedBroker::new(|_, _| MockBrokerReply::Immediate(Ok(json_http_ok(&json!({})))));

    // 1. Missing pinned addresses fails closed.
    let no_addrs = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        Vec::new(),
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    assert!(matches!(
        prober.probe_http_endpoint(&dummy_broker, &no_addrs).await,
        Err(ProbeError::MissingPinnedAddresses { .. })
    ));

    // 2. Non-loopback plaintext HTTP fails closed.
    let insecure = PinnedHttpProbeTarget::new(
        "http://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    assert!(matches!(
        prober.probe_http_endpoint(&dummy_broker, &insecure).await,
        Err(ProbeError::InsecureEndpoint { .. })
    ));

    // 3. Embedded URL credentials fail closed AND are redacted from the error message.
    let creds_in_url = PinnedHttpProbeTarget::new(
        "https://user:supersecretpw@api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    let cred_err = prober
        .probe_http_endpoint(&dummy_broker, &creds_in_url)
        .await
        .unwrap_err();
    assert!(matches!(cred_err, ProbeError::InvalidEndpoint { .. }));
    assert!(!cred_err.to_string().contains("supersecretpw"));

    // 3b. SSRF pinned addresses (private, metadata, loopback, IPv4-mapped IPv6) fail closed.
    for bad_ip in [
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1)),
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V6(Ipv6Addr::new(0, 0, 0, 0, 0, 0xffff, 0x7f00, 0x0001)),
    ] {
        let ssrf_target = PinnedHttpProbeTarget::new(
            "https://api.example.test/v1/chat/completions",
            vec![SocketAddr::new(bad_ip, 443)],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        assert!(
            matches!(
                prober
                    .probe_http_endpoint(&dummy_broker, &ssrf_target)
                    .await,
                Err(ProbeError::DisallowedPinnedAddress { .. })
            ),
            "expected SSRF rejection for {bad_ip}"
        );
    }

    // 4. Raw Authorization header alongside SecretHandleId fails closed.
    let mut header_smuggle = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    header_smuggle.secret_handle = Some(SecretHandleId::new("secret-1").unwrap());
    header_smuggle
        .extra_headers
        .insert("Authorization".to_owned(), "Bearer raw-key".to_owned());
    assert!(matches!(
        prober
            .probe_http_endpoint(&dummy_broker, &header_smuggle)
            .await,
        Err(ProbeError::ForbiddenHeader { .. })
    ));

    // 5. Redirect reported by broker (count > 0 or raw 3xx status) under DenyAll fails closed.
    let redirecting_broker = RecordingPinnedBroker::new(|req, _| {
        MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            final_url: req.url.clone(),
            redirect_count: 1,
        }))
    });
    let mut target = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    target.candidate_efforts = vec![ThinkingEffort::High];
    assert!(matches!(
        prober
            .probe_http_endpoint(&redirecting_broker, &target)
            .await,
        Err(ProbeError::RedirectObserved {
            redirect_count: 1,
            ..
        })
    ));

    let raw_302_broker = RecordingPinnedBroker::new(|req, _| {
        MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
            status: 302,
            headers: BTreeMap::from([(
                "location".to_owned(),
                "https://evil.example/steal".to_owned(),
            )]),
            body: Vec::new(),
            final_url: req.url.clone(),
            redirect_count: 0,
        }))
    });
    assert!(matches!(
        prober.probe_http_endpoint(&raw_302_broker, &target).await,
        Err(ProbeError::RedirectObserved {
            redirect_count: 0,
            ..
        })
    ));

    // 6. Oversized response body fails closed before JSON parsing.
    let giant_broker = RecordingPinnedBroker::new(|req, _| {
        MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: vec![b' '; 256],
            final_url: req.url.clone(),
            redirect_count: 0,
        }))
    });
    assert!(matches!(
        prober.probe_http_endpoint(&giant_broker, &target).await,
        Err(ProbeError::ResponseTooLarge {
            limit: 128,
            actual: 256
        })
    ));

    // 7. Timed-out probe stays inconclusive (partial) rather than hanging.
    let slow_broker = RecordingPinnedBroker::new(|_, _| {
        MockBrokerReply::Delayed(Duration::from_millis(500), Ok(json_http_ok(&json!({}))))
    });
    let cap = prober
        .probe_http_endpoint(&slow_broker, &target)
        .await
        .unwrap();
    assert!(cap.enable.unwrap().partial);
}

struct MockThinkingProvider {
    reasoning_delta: String,
    text_delta: String,
    reasoning_tokens: u64,
    delay: Duration,
    reject_status: Option<u16>,
    capability_denied: bool,
}

#[async_trait]
impl Provider for MockThinkingProvider {
    fn provider_id(&self) -> &'static str {
        "mock-thinking-provider"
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
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if self.capability_denied {
            return Err(SdkError::CapabilityDenied(
                "provider thinking probe denied by policy".to_owned(),
            ));
        }
        if let Some(status) = self.reject_status {
            return Err(SdkError::ProviderRejected {
                status,
                retryable: false,
                retry_after: None,
                context_overflow: false,
                message: "rejected".to_owned(),
            });
        }
        if !self.reasoning_delta.is_empty() {
            let _send = event_tx
                .send(ProviderEvent::ReasoningDelta {
                    delta: self.reasoning_delta.clone(),
                })
                .await;
        }
        if !self.text_delta.is_empty() {
            let _send = event_tx
                .send(ProviderEvent::TextDelta {
                    delta: self.text_delta.clone(),
                })
                .await;
        }
        Ok(ProviderTurnResult {
            response_id: Some("probe-resp-1".to_owned()),
            assistant_content: vec![ContentBlock::Text {
                text: self.text_delta.clone(),
            }],
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::Stop,
            usage: TokenUsage {
                input_tokens: 10,
                output_tokens: 5,
                cached_input_tokens: 0,
                reasoning_tokens: self.reasoning_tokens,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        })
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        envelope.validate()?;
        self.stream_turn(envelope.plan, event_tx).await
    }
}

#[tokio::test]
async fn thinking_prober_probes_sdk_provider_with_bounds_and_timeout() {
    let domain = AuthorizationDomain::new("domain-probe").unwrap();
    let target = ProviderProbeTarget::new(
        "claude-sonnet-4-6",
        domain.clone(),
        ProbeApiFamily::AnthropicMessages,
        ThinkingProbeFormat::AnthropicAdaptive,
    );

    let prober = ThinkingProber::new(
        ThinkingProbeConfig::new()
            .with_max_response_bytes(64)
            .with_timeout_ms(150),
    )
    .unwrap();

    // 1. Observed reasoning via streamed delta + reasoning_tokens.
    let reasoning_provider = MockThinkingProvider {
        reasoning_delta: "17 * 23 = 391".to_owned(),
        text_delta: "391".to_owned(),
        reasoning_tokens: 12,
        delay: Duration::ZERO,
        reject_status: None,
        capability_denied: false,
    };
    let cap = prober
        .probe_provider(&reasoning_provider, &target)
        .await
        .unwrap();
    let enable = cap.enable.unwrap();
    assert_eq!(enable.format, ThinkingProbeFormat::AnthropicAdaptive);
    assert!(enable.observed);
    assert!(!enable.partial);

    // 2. Oversized streamed response fails closed with ResponseTooLarge.
    prober.clear_cache();
    let oversized_provider = MockThinkingProvider {
        reasoning_delta: "x".repeat(128),
        text_delta: String::new(),
        reasoning_tokens: 0,
        delay: Duration::ZERO,
        reject_status: None,
        capability_denied: false,
    };
    assert!(matches!(
        prober.probe_provider(&oversized_provider, &target).await,
        Err(ProbeError::ResponseTooLarge { limit: 64, .. })
    ));

    // 3. Slow provider hits hard timeout cap.
    let slow_provider = MockThinkingProvider {
        reasoning_delta: String::new(),
        text_delta: "391".to_owned(),
        reasoning_tokens: 0,
        delay: Duration::from_millis(500),
        reject_status: None,
        capability_denied: false,
    };
    assert!(matches!(
        prober.probe_provider(&slow_provider, &target).await,
        Err(ProbeError::Timeout { timeout_ms: 150 })
    ));

    // 4. CapabilityDenied propagates fail closed instead of downgrading to partial.
    let denied_provider = MockThinkingProvider {
        reasoning_delta: String::new(),
        text_delta: String::new(),
        reasoning_tokens: 0,
        delay: Duration::ZERO,
        reject_status: None,
        capability_denied: true,
    };
    assert!(matches!(
        prober.probe_provider(&denied_provider, &target).await,
        Err(ProbeError::BrokerFailure(SdkError::CapabilityDenied(_)))
    ));

    // 5. HTTP 400 rejection resolves cleanly to ThinkingProbeFormat::None.
    let rejecting_provider = MockThinkingProvider {
        reasoning_delta: String::new(),
        text_delta: String::new(),
        reasoning_tokens: 0,
        delay: Duration::ZERO,
        reject_status: Some(400),
        capability_denied: false,
    };
    let rejected = prober
        .probe_provider(&rejecting_provider, &target)
        .await
        .unwrap();
    let rejected_enable = rejected.enable.unwrap();
    assert_eq!(rejected_enable.format, ThinkingProbeFormat::None);
    assert_eq!(rejected_enable.efforts.len(), 0);
    assert!(!rejected_enable.partial);
}

#[test]
fn detect_observed_reasoning_recognizes_all_provider_response_shapes() {
    assert!(detect_observed_reasoning(&json!({
        "output": [{"type": "reasoning", "summary": [{"text": "step 1"}]}]
    })));
    assert!(detect_observed_reasoning(&json!({
        "content": [{"type": "thinking", "thinking": "chain of thought"}]
    })));
    assert!(detect_observed_reasoning(&json!({
        "candidates": [{"content": {"parts": [{"thought": true, "text": "thinking"}]}}]
    })));
    assert!(detect_observed_reasoning(&json!({
        "usageMetadata": {"thoughtsTokenCount": 42}
    })));
    assert!(!detect_observed_reasoning(&json!({
        "choices": [{"message": {"content": "391"}}]
    })));
}

#[tokio::test]
async fn thinking_prober_evicts_oldest_cache_entry_at_capacity_and_honors_loopback_policy() {
    let broker = RecordingPinnedBroker::new(|_, _| {
        MockBrokerReply::Immediate(Ok(json_http_ok(&json!({
            "choices": [{ "message": { "reasoning_content": "ok", "content": "391" } }]
        }))))
    });
    let prober = ThinkingProber::new(
        ThinkingProbeConfig::new()
            .with_max_cache_entries(1)
            .with_allow_loopback_http(true),
    )
    .unwrap();

    let loopback_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080);
    let mut first = PinnedHttpProbeTarget::new(
        "http://127.0.0.1:8080/v1/chat/completions",
        vec![loopback_addr],
        "model-a",
        ProbeApiFamily::OpenAiCompletions,
    );
    first.candidate_efforts = vec![ThinkingEffort::High];
    let mut second = PinnedHttpProbeTarget::new(
        "http://127.0.0.1:8080/v1/chat/completions",
        vec![loopback_addr],
        "model-b",
        ProbeApiFamily::OpenAiCompletions,
    );
    second.candidate_efforts = vec![ThinkingEffort::High];

    let _ = prober.probe_http_endpoint(&broker, &first).await.unwrap();
    let count_after_first = broker.pinned_calls.lock().unwrap().len();
    let _ = prober.probe_http_endpoint(&broker, &second).await.unwrap();
    let count_after_second = broker.pinned_calls.lock().unwrap().len();
    assert!(count_after_second > count_after_first);

    // First entry was evicted because max_cache_entries == 1, so probing first again hits broker.
    let _ = prober.probe_http_endpoint(&broker, &first).await.unwrap();
    assert!(broker.pinned_calls.lock().unwrap().len() > count_after_second);

    // Disabling loopback HTTP rejects http://127.0.0.1 fail closed.
    let strict_https =
        ThinkingProber::new(ThinkingProbeConfig::new().with_allow_loopback_http(false)).unwrap();
    assert!(matches!(
        strict_https.probe_http_endpoint(&broker, &first).await,
        Err(ProbeError::InsecureEndpoint { .. })
    ));
}

#[tokio::test]
async fn thinking_prober_defaults_loopback_off_and_blocks_ssrf_ports_hosts_headers_and_3xx() {
    let default_cfg = ThinkingProbeConfig::new();
    assert!(!default_cfg.allow_loopback_http);

    let prober = ThinkingProber::with_defaults();
    let dummy_broker =
        RecordingPinnedBroker::new(|_, _| MockBrokerReply::Immediate(Ok(json_http_ok(&json!({})))));

    // 1. Default config rejects loopback over both https:// and http://.
    for (url, addr) in [
        (
            "https://127.0.0.1/v1/chat/completions",
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 443),
        ),
        (
            "https://[::1]/v1/chat/completions",
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 443),
        ),
        (
            "https://localhost/v1/chat/completions",
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 443),
        ),
        (
            "http://127.0.0.1:8080/v1/chat/completions",
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
        ),
    ] {
        let target =
            PinnedHttpProbeTarget::new(url, vec![addr], "gpt-5", ProbeApiFamily::OpenAiCompletions);
        assert!(
            prober
                .probe_http_endpoint(&dummy_broker, &target)
                .await
                .is_err(),
            "expected default config to reject loopback URL {url}"
        );
    }

    // 2. Pinned-port mismatch or port 0 fails closed for both public and loopback endpoints.
    for bad_port in [0_u16, 25, 6379] {
        let mismatch = PinnedHttpProbeTarget::new(
            "https://api.example.test/v1/chat/completions",
            vec![SocketAddr::new(
                IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                bad_port,
            )],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        assert!(
            matches!(
                prober.probe_http_endpoint(&dummy_broker, &mismatch).await,
                Err(ProbeError::DisallowedPinnedAddress { .. })
            ),
            "expected port-mismatch rejection for port {bad_port}"
        );
    }
    let loopback_prober =
        ThinkingProber::new(ThinkingProbeConfig::new().with_allow_loopback_http(true)).unwrap();
    let loopback_port_mismatch = PinnedHttpProbeTarget::new(
        "http://127.0.0.1:8080/v1/chat/completions",
        vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 6379)],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    assert!(matches!(
        loopback_prober
            .probe_http_endpoint(&dummy_broker, &loopback_port_mismatch)
            .await,
        Err(ProbeError::DisallowedPinnedAddress { .. })
    ));

    // 3. SSRF hostnames and URL fragments fail closed.
    for bad_url in [
        "https://metadata.google.internal/computeMetadata/v1",
        "https://metadata.goog/v1",
        "https://instance-data/latest",
        "https://redis/v1/chat/completions",
        "https://svc.internal/v1/chat/completions",
        "https://printer.local/v1/chat/completions",
        "https://sub.localhost/v1/chat/completions",
        "https://1.1.1.1.in-addr.arpa/v1/chat/completions",
        "https://api.example.test/v1/chat/completions#frag",
    ] {
        let target = PinnedHttpProbeTarget::new(
            bad_url,
            vec![pinned_addr()],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        assert!(
            matches!(
                prober.probe_http_endpoint(&dummy_broker, &target).await,
                Err(ProbeError::InvalidEndpoint { .. })
            ),
            "expected SSRF / fragment rejection for {bad_url}"
        );
    }

    // 4. Expanded non-public IPv4 and IPv6 ranges (SIIT, discard, benchmarking, ORCHID, non-global).
    for bad_ip in [
        IpAddr::V4(Ipv4Addr::new(192, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(192, 88, 99, 1)),
        IpAddr::V6(Ipv6Addr::new(0, 0, 0, 0, 0xffff, 0, 0x7f00, 0x0001)),
        IpAddr::V6(Ipv6Addr::new(0x0100, 0, 0, 0, 0, 0, 0, 1)),
        IpAddr::V6(Ipv6Addr::new(0x2001, 0x0002, 0, 0, 0, 0, 0, 1)),
        IpAddr::V6(Ipv6Addr::new(0x2001, 0x0010, 0, 0, 0, 0, 0, 1)),
        IpAddr::V6(Ipv6Addr::new(0x2001, 0x0020, 0, 0, 0, 0, 0, 1)),
        IpAddr::V6(Ipv6Addr::new(0x4000, 0, 0, 0, 0, 0, 0, 1)),
    ] {
        let target = PinnedHttpProbeTarget::new(
            "https://api.example.test/v1/chat/completions",
            vec![SocketAddr::new(bad_ip, 443)],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        assert!(
            matches!(
                prober.probe_http_endpoint(&dummy_broker, &target).await,
                Err(ProbeError::DisallowedPinnedAddress { .. })
            ),
            "expected non-public IP rejection for {bad_ip}"
        );
    }

    // 5. Raw credential, cookie, and Host headers fail closed even without a SecretHandleId.
    for header in [
        "Authorization",
        "X-API-Key",
        "X-Auth-Token",
        "Cookie",
        "Proxy-Authorization",
        "Host",
    ] {
        let mut target = PinnedHttpProbeTarget::new(
            "https://api.example.test/v1/chat/completions",
            vec![pinned_addr()],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        target
            .extra_headers
            .insert(header.to_owned(), "raw-secret-value".to_owned());
        assert!(
            matches!(
                prober.probe_http_endpoint(&dummy_broker, &target).await,
                Err(ProbeError::ForbiddenHeader { .. })
            ),
            "expected forbidden raw header rejection for {header}"
        );
    }

    // 6. URL redaction scrubs query secrets, fragments, and passwords containing `@`.
    for leaky_url in [
        "https://user:p@ssword@api.example.test/v1/chat?api_key=leak123#secretfrag",
        "https://user:p@ssword@api.example.test:99999/v1/chat?api_key=leak123#secretfrag",
    ] {
        let target = PinnedHttpProbeTarget::new(
            leaky_url,
            vec![pinned_addr()],
            "gpt-5",
            ProbeApiFamily::OpenAiCompletions,
        );
        let err_text = prober
            .probe_http_endpoint(&dummy_broker, &target)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            !err_text.contains("p@ssword"),
            "leaked password: {err_text}"
        );
        assert!(
            !err_text.contains("ssword"),
            "leaked @ password suffix: {err_text}"
        );
        assert!(
            !err_text.contains("leak123"),
            "leaked query secret: {err_text}"
        );
        assert!(
            !err_text.contains("secretfrag"),
            "leaked fragment: {err_text}"
        );
    }

    // 7. Every 3xx status (including 300, 304, 308) fails closed as RedirectObserved.
    let mut target = PinnedHttpProbeTarget::new(
        "https://api.example.test/v1/chat/completions",
        vec![pinned_addr()],
        "gpt-5",
        ProbeApiFamily::OpenAiCompletions,
    );
    target.candidate_efforts = vec![ThinkingEffort::High];
    for status in [300_u16, 304, 308] {
        let redirect_broker = RecordingPinnedBroker::new(move |req, _| {
            MockBrokerReply::Immediate(Ok(HttpBrokerResponse {
                status,
                headers: BTreeMap::new(),
                body: Vec::new(),
                final_url: req.url.clone(),
                redirect_count: 0,
            }))
        });
        assert!(
            matches!(
                prober.probe_http_endpoint(&redirect_broker, &target).await,
                Err(ProbeError::RedirectObserved { .. })
            ),
            "expected 3xx redirect rejection for HTTP {status}"
        );
    }
}
