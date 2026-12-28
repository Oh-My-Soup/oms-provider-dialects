//! Types, validated targets, and bounded configuration for runtime thinking capability probes.

use std::{collections::BTreeMap, fmt, net::SocketAddr};

use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CapabilityEpoch, CredentialScope, LeaseEpoch,
    PolicyEpoch, RunId, SecretHandleId, SessionId, ThinkingEffort, TurnId,
};
use serde::{Deserialize, Serialize};

use super::payload::{
    redact_url_for_error, validate_header_token, validate_pinned_addr, validate_probe_model,
    validate_probe_url,
};
use crate::error::ProbeError;

/// Default per-probe HTTP / provider timeout in milliseconds.
pub const DEFAULT_PROBE_TIMEOUT_MS: u64 = 45_000;
/// Hard ceiling for per-probe timeout in milliseconds (`CS-37`).
pub const HARD_MAX_PROBE_TIMEOUT_MS: u64 = 120_000;
/// Default maximum response body bytes accepted from a thinking probe (`CS-37`).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 262_144;
/// Hard ceiling for response body bytes accepted from a thinking probe (`CS-37`).
pub const HARD_MAX_RESPONSE_BYTES: usize = 1_048_576;
/// Default `max_output_tokens` ceiling for enable probes.
pub const DEFAULT_ENABLE_MAX_OUTPUT_TOKENS: u32 = 1_024;
/// Default `max_output_tokens` ceiling for disable probes.
pub const DEFAULT_DISABLE_MAX_OUTPUT_TOKENS: u32 = 128;
/// Default concurrency cap for parallel probe batches (`CS-37`).
pub const DEFAULT_MAX_CONCURRENT_PROBES: usize = 8;
/// Hard concurrency ceiling for parallel probe batches (`CS-37`).
pub const HARD_MAX_CONCURRENT_PROBES: usize = 16;
/// Default maximum cached probe capability entries (`CS-37`).
pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 256;
/// Hard ceiling for cached probe capability entries (`CS-37`).
pub const HARD_MAX_CACHE_ENTRIES: usize = 2_048;
/// Minimal reasoning prompt used by runtime thinking probes.
pub const DEFAULT_THINKING_PROBE_PROMPT: &str = "What is 17 times 23? Answer with only the number.";

pub(super) const STANDARD_PROBE_EFFORTS: &[ThinkingEffort] = &[
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
    ThinkingEffort::Xhigh,
];

const CHAT_FORMATS: &[ThinkingProbeFormat] = &[
    ThinkingProbeFormat::OpenAi,
    ThinkingProbeFormat::OpenRouter,
    ThinkingProbeFormat::Zai,
    ThinkingProbeFormat::Qwen,
    ThinkingProbeFormat::QwenChatTemplate,
    ThinkingProbeFormat::ChatTemplate,
];

pub(super) const DISABLE_CANDIDATES: &[ThinkingDisableMode] = &[
    ThinkingDisableMode::NoneEffort,
    ThinkingDisableMode::ChatTemplateThinkingFalse,
    ThinkingDisableMode::QwenEnableThinkingFalse,
    ThinkingDisableMode::OpenRouterEnabledFalse,
];

/// Wire dialect tested when probing whether an endpoint accepts thinking/reasoning controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingProbeFormat {
    /// `OpenAI` Chat Completions top-level `reasoning_effort`.
    OpenAi,
    /// `OpenRouter` `reasoning: { effort }`.
    OpenRouter,
    /// Z.ai / GLM `thinking: { type: "enabled" }` toggle.
    Zai,
    /// Qwen `enable_thinking: true` toggle.
    Qwen,
    /// Qwen `chat_template_kwargs: { enable_thinking: true }` toggle.
    QwenChatTemplate,
    /// Generic `chat_template_kwargs: { reasoning_effort }`.
    ChatTemplate,
    /// `OpenAI` Responses API `reasoning: { effort }`.
    Responses,
    /// Anthropic adaptive thinking (`thinking: { type: "adaptive" }`).
    AnthropicAdaptive,
    /// Anthropic explicit token budget (`thinking: { type: "enabled", budget_tokens }`).
    AnthropicBudget,
    /// Google Gemini `thinkingConfig: { thinkingLevel }`.
    GoogleLevel,
    /// Google Gemini `thinkingConfig: { thinkingBudget }`.
    GoogleBudget,
    /// Plain control request without any thinking fields.
    None,
}

impl ThinkingProbeFormat {
    /// Whether this format is a binary on/off toggle rather than a multi-tier effort ladder.
    pub const fn is_toggle(self) -> bool {
        matches!(self, Self::Zai | Self::Qwen | Self::QwenChatTemplate)
    }
}

/// Wire encoding tested when probing how to explicitly disable reasoning on chat-completions hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingDisableMode {
    /// `reasoning_effort: "none"`.
    NoneEffort,
    /// `chat_template_kwargs: { enable_thinking: false }`.
    ChatTemplateThinkingFalse,
    /// `enable_thinking: false`.
    QwenEnableThinkingFalse,
    /// `reasoning: { enabled: false }`.
    OpenRouterEnabledFalse,
    /// No off switch prevented reasoning.
    None,
}

/// Target HTTP API family controlling which format batches are probed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeApiFamily {
    /// `OpenAI`-compatible `/v1/chat/completions`.
    OpenAiCompletions,
    /// `OpenRouter` gateway (chat completions or responses).
    OpenRouter { prefer_responses: bool },
    /// `OpenAI` `/v1/responses`.
    OpenAiResponses,
    /// Anthropic `/v1/messages`.
    AnthropicMessages,
    /// Google Generative AI / Vertex `generateContent`.
    GoogleGenerativeAi,
}

impl ProbeApiFamily {
    /// Format batches tried in priority order for this API family.
    pub fn format_batches(
        self,
        preferred: Option<ThinkingProbeFormat>,
    ) -> Vec<Vec<ThinkingProbeFormat>> {
        match self {
            Self::OpenAiCompletions => chat_batches(preferred),
            Self::OpenRouter { prefer_responses } => {
                if prefer_responses {
                    vec![vec![ThinkingProbeFormat::Responses]]
                } else {
                    chat_batches(preferred)
                }
            }
            Self::OpenAiResponses => vec![vec![ThinkingProbeFormat::Responses]],
            Self::AnthropicMessages => vec![
                vec![ThinkingProbeFormat::AnthropicAdaptive],
                vec![ThinkingProbeFormat::AnthropicBudget],
            ],
            Self::GoogleGenerativeAi => vec![
                vec![ThinkingProbeFormat::GoogleLevel],
                vec![ThinkingProbeFormat::GoogleBudget],
            ],
        }
    }
}

fn chat_batches(preferred: Option<ThinkingProbeFormat>) -> Vec<Vec<ThinkingProbeFormat>> {
    let first = preferred
        .filter(|fmt| CHAT_FORMATS.contains(fmt))
        .unwrap_or(ThinkingProbeFormat::OpenAi);
    let rest: Vec<ThinkingProbeFormat> = CHAT_FORMATS
        .iter()
        .copied()
        .filter(|fmt| *fmt != first)
        .collect();
    vec![vec![first], rest]
}

/// Result of one individual enable-probe attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingProbeAttempt {
    pub format: ThinkingProbeFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ThinkingEffort>,
    pub accepted: bool,
    pub observed: bool,
}

/// Result of one individual disable-probe attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingDisableAttempt {
    pub mode: ThinkingDisableMode,
    pub accepted: bool,
    pub observed: bool,
}

/// Learned enable capability for an endpoint/model pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingEnableCapability {
    pub checked_at_unix_ms: u64,
    pub format: ThinkingProbeFormat,
    pub efforts: Vec<ThinkingEffort>,
    pub observed: bool,
    pub partial: bool,
    pub attempts: Vec<ThinkingProbeAttempt>,
}

/// Learned disable capability for an endpoint/model pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingDisableCapability {
    pub checked_at_unix_ms: u64,
    pub mode: ThinkingDisableMode,
    pub partial: bool,
    pub attempts: Vec<ThinkingDisableAttempt>,
}

/// Combined runtime-probed thinking capability record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedThinkingCapability {
    pub endpoint: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable: Option<ThinkingEnableCapability>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disable: Option<ThinkingDisableCapability>,
}

/// Cache key identifying a probed `(endpoint_or_provider, api_family, model)` tuple.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProbeCacheKey {
    pub endpoint: String,
    pub model: String,
    pub api_family: ProbeApiFamily,
}

/// Bounded configuration for [`super::ThinkingProber`] (`CS-37`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingProbeConfig {
    /// Per-request deadline in milliseconds.
    pub timeout_ms: u64,
    /// Maximum response body bytes permitted from any probe call.
    pub max_response_bytes: usize,
    /// `max_tokens` / `max_output_tokens` requested during enable probes.
    pub enable_max_output_tokens: u32,
    /// `max_tokens` / `max_output_tokens` requested during disable probes.
    pub disable_max_output_tokens: u32,
    /// Maximum concurrent in-flight requests shared across probe batches.
    pub max_concurrent_probes: usize,
    /// Maximum number of learned capabilities held in memory.
    pub max_cache_entries: usize,
    /// Allow loopback endpoints (`127.0.0.1`, `::1`, `localhost`, over `http://` or `https://`).
    /// Defaults to `false` (fail closed).
    pub allow_loopback_http: bool,
}

impl Default for ThinkingProbeConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkingProbeConfig {
    /// Construct a [`ThinkingProbeConfig`] with strict default bounds.
    pub const fn new() -> Self {
        Self {
            timeout_ms: DEFAULT_PROBE_TIMEOUT_MS,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            enable_max_output_tokens: DEFAULT_ENABLE_MAX_OUTPUT_TOKENS,
            disable_max_output_tokens: DEFAULT_DISABLE_MAX_OUTPUT_TOKENS,
            max_concurrent_probes: DEFAULT_MAX_CONCURRENT_PROBES,
            max_cache_entries: DEFAULT_MAX_CACHE_ENTRIES,
            allow_loopback_http: false,
        }
    }

    /// Override per-request timeout in milliseconds.
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Override maximum response bytes accepted per probe.
    pub const fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes;
        self
    }

    /// Override maximum concurrent probe requests.
    pub const fn with_max_concurrent_probes(mut self, max_concurrent_probes: usize) -> Self {
        self.max_concurrent_probes = max_concurrent_probes;
        self
    }

    /// Override maximum cache entries retained in memory.
    pub const fn with_max_cache_entries(mut self, max_cache_entries: usize) -> Self {
        self.max_cache_entries = max_cache_entries;
        self
    }

    /// Configure whether loopback `http://` URLs are permitted.
    pub const fn with_allow_loopback_http(mut self, allow: bool) -> Self {
        self.allow_loopback_http = allow;
        self
    }

    /// Validate all bounds fail closed.
    pub fn validate(&self) -> Result<(), ProbeError> {
        if self.timeout_ms == 0 || self.timeout_ms > HARD_MAX_PROBE_TIMEOUT_MS {
            return Err(ProbeError::InvalidConfig {
                field: "timeout_ms",
                reason: format!(
                    "must be in 1..={HARD_MAX_PROBE_TIMEOUT_MS}, got {}",
                    self.timeout_ms
                ),
            });
        }
        if self.max_response_bytes == 0 || self.max_response_bytes > HARD_MAX_RESPONSE_BYTES {
            return Err(ProbeError::InvalidConfig {
                field: "max_response_bytes",
                reason: format!(
                    "must be in 1..={HARD_MAX_RESPONSE_BYTES}, got {}",
                    self.max_response_bytes
                ),
            });
        }
        if self.enable_max_output_tokens == 0 {
            return Err(ProbeError::InvalidConfig {
                field: "enable_max_output_tokens",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.disable_max_output_tokens == 0 {
            return Err(ProbeError::InvalidConfig {
                field: "disable_max_output_tokens",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_concurrent_probes == 0
            || self.max_concurrent_probes > HARD_MAX_CONCURRENT_PROBES
        {
            return Err(ProbeError::InvalidConfig {
                field: "max_concurrent_probes",
                reason: format!(
                    "must be in 1..={HARD_MAX_CONCURRENT_PROBES}, got {}",
                    self.max_concurrent_probes
                ),
            });
        }
        if self.max_cache_entries == 0 || self.max_cache_entries > HARD_MAX_CACHE_ENTRIES {
            return Err(ProbeError::InvalidConfig {
                field: "max_cache_entries",
                reason: format!(
                    "must be in 1..={HARD_MAX_CACHE_ENTRIES}, got {}",
                    self.max_cache_entries
                ),
            });
        }
        Ok(())
    }
}

/// Target specification for a DNS-pinned HTTP thinking probe via
/// [`oms_sdk::HttpCredentialBroker::execute_http_pinned`].
///
/// Implements redacted [`fmt::Debug`] so opaque credential handles and headers are never echoed
/// in raw form.
#[derive(Clone)]
pub struct PinnedHttpProbeTarget {
    /// Full endpoint URL (e.g. `https://api.openai.com/v1/chat/completions`).
    pub endpoint_url: String,
    /// Pre-validated socket addresses pinned at the transport boundary (must be non-empty).
    pub pinned_addrs: Vec<SocketAddr>,
    /// Model identifier to probe.
    pub model: String,
    /// Target wire API family.
    pub api_family: ProbeApiFamily,
    /// Optional preferred format probed first in the initial batch.
    pub preferred_format: Option<ThinkingProbeFormat>,
    /// Candidate effort ladder (defaults to standard efforts when empty).
    pub candidate_efforts: Vec<ThinkingEffort>,
    /// Optional opaque broker secret handle (`R19`).
    pub secret_handle: Option<SecretHandleId>,
    /// Optional header name where the broker injects the credential (e.g. `"authorization"`).
    pub credential_header: Option<String>,
    /// Optional prefix prepended to the injected credential (e.g. `"Bearer "`).
    pub credential_prefix: Option<String>,
    /// Optional provider/account credential scope.
    pub credential_scope: Option<CredentialScope>,
    /// Additional non-credential headers (e.g. `anthropic-version`).
    pub extra_headers: BTreeMap<String, String>,
    /// Fencing epochs passed to the broker.
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl fmt::Debug for PinnedHttpProbeTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedHttpProbeTarget")
            .field("endpoint_url", &redact_url_for_error(&self.endpoint_url))
            .field("pinned_addrs", &self.pinned_addrs)
            .field("model", &self.model)
            .field("api_family", &self.api_family)
            .field("preferred_format", &self.preferred_format)
            .field("has_secret_handle", &self.secret_handle.is_some())
            .field("extra_header_count", &self.extra_headers.len())
            .finish_non_exhaustive()
    }
}

impl PinnedHttpProbeTarget {
    /// Create a minimal [`PinnedHttpProbeTarget`] with initial epochs and no secret handle.
    pub fn new(
        endpoint_url: impl Into<String>,
        pinned_addrs: Vec<SocketAddr>,
        model: impl Into<String>,
        api_family: ProbeApiFamily,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            pinned_addrs,
            model: model.into(),
            api_family,
            preferred_format: None,
            candidate_efforts: Vec::new(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            extra_headers: BTreeMap::new(),
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }

    /// Validate endpoint URL, TLS policy, SSRF-safe pinned addresses & ports, model ID, and
    /// headers fail closed.
    pub fn validate(&self, allow_loopback: bool) -> Result<(), ProbeError> {
        let validated_url = validate_probe_url(&self.endpoint_url, allow_loopback)?;
        let safe_url = redact_url_for_error(&self.endpoint_url);
        if self.pinned_addrs.is_empty() {
            return Err(ProbeError::MissingPinnedAddresses { url: safe_url });
        }
        for &addr in &self.pinned_addrs {
            validate_pinned_addr(
                &safe_url,
                addr,
                validated_url.expected_port,
                validated_url.host_is_loopback,
                allow_loopback,
            )?;
        }
        validate_probe_model(&self.model)?;

        if let Some(header) = &self.credential_header {
            validate_header_token(header, "credential_header")?;
        }
        if let Some(prefix) = &self.credential_prefix {
            if prefix.bytes().any(|byte| matches!(byte, b'\r' | b'\n' | 0)) {
                return Err(ProbeError::ForbiddenHeader {
                    header: "credential_prefix".to_owned(),
                    reason: "must not contain CR, LF, or NUL",
                });
            }
        }
        for (key, value) in &self.extra_headers {
            validate_header_token(key, key)?;
            if value.bytes().any(|byte| matches!(byte, b'\r' | b'\n' | 0)) {
                return Err(ProbeError::ForbiddenHeader {
                    header: key.clone(),
                    reason: "header value must not contain CR, LF, or NUL",
                });
            }
            let lower = key.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "authorization"
                    | "x-api-key"
                    | "x-auth-token"
                    | "cookie"
                    | "proxy-authorization"
                    | "host"
            ) || self
                .credential_header
                .as_deref()
                .is_some_and(|cred| cred.eq_ignore_ascii_case(key))
            {
                return Err(ProbeError::ForbiddenHeader {
                    header: key.clone(),
                    reason: "raw credential, cookie, or host headers are forbidden in probes",
                });
            }
        }
        Ok(())
    }

    pub(super) fn cache_key(&self) -> ProbeCacheKey {
        ProbeCacheKey {
            endpoint: self.endpoint_url.clone(),
            model: self.model.clone(),
            api_family: self.api_family,
        }
    }
}

/// Target specification for probing thinking observation through an [`oms_sdk::Provider`].
#[derive(Debug, Clone)]
pub struct ProviderProbeTarget {
    pub model: String,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub run_id: RunId,
    pub turn_id: TurnId,
    pub attempt_id: AttemptId,
    pub authorization_domain: AuthorizationDomain,
    pub api_family: ProbeApiFamily,
    pub format: ThinkingProbeFormat,
    pub effort: Option<ThinkingEffort>,
}

impl ProviderProbeTarget {
    /// Construct a [`ProviderProbeTarget`] with initial session/turn identifiers.
    pub fn new(
        model: impl Into<String>,
        authorization_domain: AuthorizationDomain,
        api_family: ProbeApiFamily,
        format: ThinkingProbeFormat,
    ) -> Self {
        Self {
            model: model.into(),
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            run_id: RunId::initial(),
            turn_id: TurnId::initial(),
            attempt_id: AttemptId::initial(),
            authorization_domain,
            api_family,
            format,
            effort: Some(ThinkingEffort::High),
        }
    }
}
