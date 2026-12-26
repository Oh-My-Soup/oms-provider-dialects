//! Runtime thinking capability probing over [`oms_sdk::Provider`] and DNS-pinned
//! [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with hardcoded
//! [`RedirectPolicy::DenyAll`], SSRF pinned-address validation, bounded timeouts, shared
//! concurrency limits, and bounded response caps (`R19`, `B5`, `CS-34`, `CS-37`).

mod payload;
mod types;

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, HttpBrokerRequest, MessageRole,
    ModelRequestOptions, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy,
    SamplingParams, ThinkingEffort,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::Value;
use tokio::sync::{Semaphore, mpsc};

pub use self::{
    payload::detect_observed_reasoning,
    types::{
        DEFAULT_DISABLE_MAX_OUTPUT_TOKENS, DEFAULT_ENABLE_MAX_OUTPUT_TOKENS,
        DEFAULT_MAX_CACHE_ENTRIES, DEFAULT_MAX_CONCURRENT_PROBES, DEFAULT_MAX_RESPONSE_BYTES,
        DEFAULT_PROBE_TIMEOUT_MS, DEFAULT_THINKING_PROBE_PROMPT, HARD_MAX_CACHE_ENTRIES,
        HARD_MAX_CONCURRENT_PROBES, HARD_MAX_PROBE_TIMEOUT_MS, HARD_MAX_RESPONSE_BYTES,
        PinnedHttpProbeTarget, ProbeApiFamily, ProbeCacheKey, ProbedThinkingCapability,
        ProviderProbeTarget, ThinkingDisableAttempt, ThinkingDisableCapability,
        ThinkingDisableMode, ThinkingEnableCapability, ThinkingProbeAttempt, ThinkingProbeConfig,
        ThinkingProbeFormat,
    },
};
use self::{
    payload::{
        build_disable_probe_body, build_enable_probe_body, estimate_turn_content_bytes,
        redact_url_for_error, validate_probe_model,
    },
    types::{DISABLE_CANDIDATES, STANDARD_PROBE_EFFORTS},
};
use crate::error::ProbeError;

#[derive(Debug, Default)]
struct BoundedProbeCache {
    order: VecDeque<ProbeCacheKey>,
    entries: BTreeMap<ProbeCacheKey, ProbedThinkingCapability>,
}

impl BoundedProbeCache {
    fn get(&self, key: &ProbeCacheKey) -> Option<ProbedThinkingCapability> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: ProbeCacheKey, value: ProbedThinkingCapability, max_entries: usize) {
        if let std::collections::btree_map::Entry::Occupied(mut existing) =
            self.entries.entry(key.clone())
        {
            existing.insert(value);
            return;
        }
        while self.entries.len() >= max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }

    fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

/// Runtime thinking capability prober supporting both [`oms_sdk::Provider`] and DNS-pinned
/// [`oms_sdk::HttpCredentialBroker::execute_http_pinned`] with hardcoded
/// [`RedirectPolicy::DenyAll`] (`R19`, `B5`, `CS-37`).
pub struct ThinkingProber {
    config: ThinkingProbeConfig,
    semaphore: Arc<Semaphore>,
    cache: Mutex<BoundedProbeCache>,
}

/// Type alias matching the `ThinkingCapabilityProber` naming convention.
pub type ThinkingCapabilityProber = ThinkingProber;

impl fmt::Debug for ThinkingProber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached_count = self.cache.lock().map_or(0, |guard| guard.entries.len());
        formatter
            .debug_struct("ThinkingProber")
            .field("config", &self.config)
            .field("cached_entries", &cached_count)
            .finish_non_exhaustive()
    }
}

impl Default for ThinkingProber {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl ThinkingProber {
    /// Construct a validated [`ThinkingProber`].
    pub fn new(config: ThinkingProbeConfig) -> Result<Self, ProbeError> {
        config.validate()?;
        let semaphore = Arc::new(Semaphore::new(config.max_concurrent_probes));
        Ok(Self {
            config,
            semaphore,
            cache: Mutex::new(BoundedProbeCache::default()),
        })
    }

    /// Construct a [`ThinkingProber`] with default validated bounds.
    pub fn with_defaults() -> Self {
        let config = ThinkingProbeConfig::new();
        let semaphore = Arc::new(Semaphore::new(config.max_concurrent_probes));
        Self {
            config,
            semaphore,
            cache: Mutex::new(BoundedProbeCache::default()),
        }
    }

    /// Borrow the active probe configuration.
    pub const fn config(&self) -> &ThinkingProbeConfig {
        &self.config
    }

    /// Retrieve a previously cached capability record, if present.
    pub fn cached_capability(&self, key: &ProbeCacheKey) -> Option<ProbedThinkingCapability> {
        self.cache.lock().ok().and_then(|guard| guard.get(key))
    }

    /// Clear all cached capability entries.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }

    /// Probe thinking enable support against an HTTP endpoint strictly through
    /// [`HttpCredentialBroker::execute_http_pinned`] with [`RedirectPolicy::DenyAll`].
    pub async fn probe_http_endpoint(
        &self,
        broker: &dyn HttpCredentialBroker,
        target: &PinnedHttpProbeTarget,
    ) -> Result<ProbedThinkingCapability, ProbeError> {
        target.validate(self.config.allow_loopback_http)?;
        let cache_key = target.cache_key();
        if let Some(cached) = self.cached_capability(&cache_key) {
            if cached.enable.is_some() {
                return Ok(cached);
            }
        }

        let batches = target.api_family.format_batches(target.preferred_format);
        let efforts: Vec<ThinkingEffort> = if target.candidate_efforts.is_empty() {
            STANDARD_PROBE_EFFORTS.to_vec()
        } else {
            target.candidate_efforts.clone()
        };
        let mut all_attempts = Vec::new();
        let mut baseline: Option<ThinkingProbeAttempt> = None;

        for (batch_idx, formats) in batches.iter().enumerate() {
            let mut specs: Vec<(ThinkingProbeFormat, Option<ThinkingEffort>)> = Vec::new();
            for &format in formats {
                if format.is_toggle() {
                    specs.push((format, None));
                } else {
                    for &effort in &efforts {
                        specs.push((format, Some(effort)));
                    }
                }
            }
            if batch_idx == 0 {
                specs.push((ThinkingProbeFormat::None, None));
            }

            let outcomes = self.execute_http_batch(broker, target, &specs).await?;

            let mut probed: BTreeMap<ThinkingProbeFormat, Vec<ThinkingProbeAttempt>> =
                BTreeMap::new();
            for &format in formats {
                probed.insert(format, Vec::new());
            }
            let mut server_errors: Vec<ThinkingProbeAttempt> = Vec::new();

            for ((format, effort), outcome) in specs.iter().zip(outcomes) {
                if *format == ThinkingProbeFormat::None {
                    if let SingleProbeOutcome::Finished { accepted, observed } = outcome {
                        let row = ThinkingProbeAttempt {
                            format: ThinkingProbeFormat::None,
                            effort: None,
                            accepted,
                            observed,
                        };
                        baseline = Some(row.clone());
                        all_attempts.push(row);
                    }
                    continue;
                }
                match outcome {
                    SingleProbeOutcome::Finished { accepted, observed } => {
                        let row = ThinkingProbeAttempt {
                            format: *format,
                            effort: *effort,
                            accepted,
                            observed,
                        };
                        all_attempts.push(row.clone());
                        if let Some(list) = probed.get_mut(format) {
                            list.push(row);
                        }
                    }
                    SingleProbeOutcome::ServerError => {
                        server_errors.push(ThinkingProbeAttempt {
                            format: *format,
                            effort: *effort,
                            accepted: false,
                            observed: false,
                        });
                    }
                    SingleProbeOutcome::Inconclusive => {}
                }
            }

            if baseline.as_ref().is_some_and(|row| row.accepted) {
                for rejected in server_errors {
                    let already_accepted = probed
                        .get(&rejected.format)
                        .is_some_and(|rows| rows.iter().any(|row| row.accepted));
                    if !already_accepted {
                        all_attempts.push(rejected.clone());
                        if let Some(list) = probed.get_mut(&rejected.format) {
                            list.push(rejected);
                        }
                    }
                }
            }

            let mut prior_complete = true;
            for &format in formats {
                let rows = probed.get(&format).map_or(&[][..], Vec::as_slice);
                let expected_rows = if format.is_toggle() { 1 } else { efforts.len() };
                let complete = rows.len() == expected_rows;
                let accepted_rows: Vec<&ThinkingProbeAttempt> =
                    rows.iter().filter(|row| row.accepted).collect();
                if !accepted_rows.is_empty() {
                    let accepted_efforts = if format.is_toggle() {
                        vec![ThinkingEffort::High]
                    } else {
                        efforts
                            .iter()
                            .copied()
                            .filter(|candidate| {
                                accepted_rows
                                    .iter()
                                    .any(|row| row.effort == Some(*candidate))
                            })
                            .collect()
                    };
                    let enable = ThinkingEnableCapability {
                        checked_at_unix_ms: now_unix_ms(),
                        format,
                        efforts: accepted_efforts,
                        observed: accepted_rows.iter().any(|row| row.observed),
                        partial: !prior_complete || !complete,
                        attempts: all_attempts,
                    };
                    let capability = ProbedThinkingCapability {
                        endpoint: target.endpoint_url.clone(),
                        model: target.model.clone(),
                        enable: Some(enable),
                        disable: self
                            .cached_capability(&cache_key)
                            .and_then(|existing| existing.disable),
                    };
                    self.store_cache(cache_key, capability.clone());
                    return Ok(capability);
                }
                if !complete {
                    prior_complete = false;
                }
            }

            if !prior_complete {
                let fallback_format = formats
                    .first()
                    .copied()
                    .unwrap_or(ThinkingProbeFormat::None);
                let enable = ThinkingEnableCapability {
                    checked_at_unix_ms: now_unix_ms(),
                    format: fallback_format,
                    efforts: Vec::new(),
                    observed: false,
                    partial: true,
                    attempts: all_attempts,
                };
                return Ok(ProbedThinkingCapability {
                    endpoint: target.endpoint_url.clone(),
                    model: target.model.clone(),
                    enable: Some(enable),
                    disable: None,
                });
            }
        }

        let plain_accepted = baseline.as_ref().is_some_and(|row| row.accepted);
        let enable = ThinkingEnableCapability {
            checked_at_unix_ms: now_unix_ms(),
            format: ThinkingProbeFormat::None,
            efforts: Vec::new(),
            observed: baseline.as_ref().is_some_and(|row| row.observed),
            partial: !plain_accepted,
            attempts: all_attempts,
        };
        let capability = ProbedThinkingCapability {
            endpoint: target.endpoint_url.clone(),
            model: target.model.clone(),
            enable: Some(enable),
            disable: self
                .cached_capability(&cache_key)
                .and_then(|existing| existing.disable),
        };
        if plain_accepted {
            self.store_cache(cache_key, capability.clone());
        }
        Ok(capability)
    }

    /// Probe which disable encoding stops reasoning on a chat-completions endpoint via
    /// [`HttpCredentialBroker::execute_http_pinned`] with [`RedirectPolicy::DenyAll`].
    pub async fn probe_http_disable(
        &self,
        broker: &dyn HttpCredentialBroker,
        target: &PinnedHttpProbeTarget,
        preferred_mode: Option<ThinkingDisableMode>,
    ) -> Result<ThinkingDisableCapability, ProbeError> {
        target.validate(self.config.allow_loopback_http)?;
        let mut modes = Vec::new();
        if let Some(pref) = preferred_mode {
            if pref != ThinkingDisableMode::None {
                modes.push(pref);
            }
        }
        for &candidate in DISABLE_CANDIDATES {
            if !modes.contains(&candidate) {
                modes.push(candidate);
            }
        }

        let mut results = Vec::with_capacity(modes.len());
        for &mode in &modes {
            let body = build_disable_probe_body(
                &target.model,
                mode,
                self.config.disable_max_output_tokens,
            )?;
            results.push(self.send_single_http_probe(broker, target, body).await?);
        }

        let mut attempts = Vec::new();
        let mut winner: Option<ThinkingDisableMode> = None;
        let mut inconclusive_ahead = false;
        let mut any_inconclusive = false;

        for (mode, outcome) in modes.into_iter().zip(results) {
            match outcome {
                SingleProbeOutcome::Finished { accepted, observed } => {
                    attempts.push(ThinkingDisableAttempt {
                        mode,
                        accepted,
                        observed,
                    });
                    if winner.is_none() && accepted && !observed {
                        winner = Some(mode);
                    }
                }
                SingleProbeOutcome::ServerError | SingleProbeOutcome::Inconclusive => {
                    any_inconclusive = true;
                    if winner.is_none() {
                        inconclusive_ahead = true;
                    }
                }
            }
        }

        let partial = if winner.is_some() {
            inconclusive_ahead
        } else {
            any_inconclusive
        };
        let disable = ThinkingDisableCapability {
            checked_at_unix_ms: now_unix_ms(),
            mode: winner.unwrap_or(ThinkingDisableMode::None),
            partial,
            attempts,
        };
        let cache_key = target.cache_key();
        if !disable.attempts.is_empty() {
            let existing = self.cached_capability(&cache_key);
            let merged = ProbedThinkingCapability {
                endpoint: target.endpoint_url.clone(),
                model: target.model.clone(),
                enable: existing.and_then(|cap| cap.enable),
                disable: Some(disable.clone()),
            };
            self.store_cache(cache_key, merged);
        }
        Ok(disable)
    }

    /// Execute a bounded, transcript-isolated thinking observation probe over an
    /// [`oms_sdk::Provider`].
    pub async fn probe_provider(
        &self,
        provider: &dyn Provider,
        target: &ProviderProbeTarget,
    ) -> Result<ProbedThinkingCapability, ProbeError> {
        validate_probe_model(&target.model)?;
        let cache_key = ProbeCacheKey {
            endpoint: provider.provider_id().to_owned(),
            model: target.model.clone(),
            api_family: target.api_family,
        };
        if let Some(cached) = self.cached_capability(&cache_key) {
            if cached.enable.is_some() {
                return Ok(cached);
            }
        }

        let _permit = self.semaphore.acquire().await.map_err(|_| {
            ProbeError::BrokerFailure(SdkError::Internal(
                "probe concurrency semaphore closed".to_owned(),
            ))
        })?;

        let probe_message = CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: target.turn_id,
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: DEFAULT_THINKING_PROBE_PROMPT.to_owned(),
            }],
            created_at_unix_ms: now_unix_ms(),
            injection_receipts: Vec::new(),
        };
        let digest_input = format!("thinking-probe:{}:{}", provider.provider_id(), target.model);
        let plan = ProviderRequestPlan {
            session_id: target.session_id,
            branch_id: target.branch_id,
            run_id: target.run_id,
            turn_id: target.turn_id,
            attempt_id: target.attempt_id,
            model: target.model.clone(),
            messages: vec![probe_message],
            tools: Vec::new(),
            rendered_contributions: Vec::new(),
            replay_attachments: Vec::new(),
            continuation: None,
            projection_constraints: None,
            cache_routing_key: None,
            prefix_fingerprint: None,
            authorization_domain: target.authorization_domain.clone(),
            plan_digest: ContentDigest::sha256_of(digest_input.as_bytes()),
        };

        let sampling = SamplingParams::new()
            .with_max_output_tokens(self.config.enable_max_output_tokens)
            .map_err(|err| ProbeError::InvalidConfig {
                field: "enable_max_output_tokens",
                reason: err.to_string(),
            })?;
        let options = ModelRequestOptions::new()
            .with_sampling(sampling)
            .map_err(|err| ProbeError::InvalidConfig {
                field: "sampling",
                reason: err.to_string(),
            })?;
        let envelope = plan.with_options(options);

        let (event_tx, mut event_rx) = mpsc::channel(32);
        let max_bytes = self.config.max_response_bytes;
        let timeout_duration = Duration::from_millis(self.config.timeout_ms);

        let probe_future = async {
            let drain_future = async {
                let mut total_bytes: usize = 0;
                let mut observed_stream_reasoning = false;
                let mut exceeded: Option<usize> = None;
                while let Some(event) = event_rx.recv().await {
                    match event {
                        ProviderEvent::ReasoningDelta { delta } => {
                            if !delta.is_empty() {
                                observed_stream_reasoning = true;
                            }
                            if let Some(next) = total_bytes.checked_add(delta.len()) {
                                total_bytes = next;
                                if total_bytes > max_bytes {
                                    exceeded = Some(total_bytes);
                                    break;
                                }
                            } else {
                                exceeded = Some(usize::MAX);
                                break;
                            }
                        }
                        ProviderEvent::TextDelta { delta } => {
                            if let Some(next) = total_bytes.checked_add(delta.len()) {
                                total_bytes = next;
                                if total_bytes > max_bytes {
                                    exceeded = Some(total_bytes);
                                    break;
                                }
                            } else {
                                exceeded = Some(usize::MAX);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                (observed_stream_reasoning, exceeded)
            };

            let turn_future = provider.stream_turn_with_options(envelope, event_tx);
            tokio::join!(turn_future, drain_future)
        };

        let (turn_outcome, (observed_stream_reasoning, exceeded)) =
            tokio::time::timeout(timeout_duration, probe_future)
                .await
                .map_err(|_| ProbeError::Timeout {
                    timeout_ms: self.config.timeout_ms,
                })?;

        if let Some(actual) = exceeded {
            return Err(ProbeError::ResponseTooLarge {
                limit: max_bytes,
                actual,
            });
        }

        let outcome = match turn_outcome {
            Ok(result) => {
                let content_bytes = estimate_turn_content_bytes(&result.assistant_content)?;
                if content_bytes > max_bytes {
                    return Err(ProbeError::ResponseTooLarge {
                        limit: max_bytes,
                        actual: content_bytes,
                    });
                }
                if matches!(
                    result.finish_reason,
                    ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                ) {
                    SingleProbeOutcome::Inconclusive
                } else {
                    let observed = observed_stream_reasoning
                        || result.usage.reasoning_tokens > 0
                        || result.assistant_content.iter().any(|block| match block {
                            ContentBlock::Reasoning { text, signature } => {
                                !text.is_empty()
                                    || signature.as_ref().is_some_and(|sig| !sig.is_empty())
                            }
                            _ => false,
                        });
                    SingleProbeOutcome::Finished {
                        accepted: true,
                        observed,
                    }
                }
            }
            Err(SdkError::ProviderRejected { status, .. }) if status == 400 || status == 422 => {
                SingleProbeOutcome::Finished {
                    accepted: false,
                    observed: false,
                }
            }
            Err(SdkError::ProviderRejected { status, .. }) if status == 500 || status == 501 => {
                SingleProbeOutcome::ServerError
            }
            Err(SdkError::CapabilityDenied(reason)) => {
                return Err(ProbeError::BrokerFailure(SdkError::CapabilityDenied(
                    reason,
                )));
            }
            Err(SdkError::TimedOut(_)) => {
                return Err(ProbeError::Timeout {
                    timeout_ms: self.config.timeout_ms,
                });
            }
            Err(_) => SingleProbeOutcome::Inconclusive,
        };

        let enable = match outcome {
            SingleProbeOutcome::Finished { accepted, observed } => ThinkingEnableCapability {
                checked_at_unix_ms: now_unix_ms(),
                format: if accepted {
                    target.format
                } else {
                    ThinkingProbeFormat::None
                },
                efforts: if accepted {
                    target.effort.into_iter().collect()
                } else {
                    Vec::new()
                },
                observed,
                partial: false,
                attempts: vec![ThinkingProbeAttempt {
                    format: target.format,
                    effort: target.effort,
                    accepted,
                    observed,
                }],
            },
            SingleProbeOutcome::ServerError | SingleProbeOutcome::Inconclusive => {
                ThinkingEnableCapability {
                    checked_at_unix_ms: now_unix_ms(),
                    format: target.format,
                    efforts: Vec::new(),
                    observed: false,
                    partial: true,
                    attempts: Vec::new(),
                }
            }
        };

        let capability = ProbedThinkingCapability {
            endpoint: provider.provider_id().to_owned(),
            model: target.model.clone(),
            enable: Some(enable.clone()),
            disable: None,
        };
        if !enable.partial {
            self.store_cache(cache_key, capability.clone());
        }
        Ok(capability)
    }

    async fn execute_http_batch(
        &self,
        broker: &dyn HttpCredentialBroker,
        target: &PinnedHttpProbeTarget,
        specs: &[(ThinkingProbeFormat, Option<ThinkingEffort>)],
    ) -> Result<Vec<SingleProbeOutcome>, ProbeError> {
        let mut results = Vec::with_capacity(specs.len());
        for &(format, effort) in specs {
            let body = build_enable_probe_body(
                &target.model,
                format,
                effort,
                self.config.enable_max_output_tokens,
            )?;
            results.push(self.send_single_http_probe(broker, target, body).await?);
        }
        Ok(results)
    }

    async fn send_single_http_probe(
        &self,
        broker: &dyn HttpCredentialBroker,
        target: &PinnedHttpProbeTarget,
        body: Vec<u8>,
    ) -> Result<SingleProbeOutcome, ProbeError> {
        let _permit = self.semaphore.acquire().await.map_err(|_| {
            ProbeError::BrokerFailure(SdkError::Internal(
                "probe concurrency semaphore closed".to_owned(),
            ))
        })?;

        let mut headers = target.extra_headers.clone();
        headers.insert("content-type".to_owned(), "application/json".to_owned());

        let request = HttpBrokerRequest {
            method: "POST".to_owned(),
            url: target.endpoint_url.clone(),
            headers,
            body,
            secret_handle: target.secret_handle.clone(),
            credential_header: target.credential_header.clone(),
            credential_prefix: target.credential_prefix.clone(),
            credential_scope: target.credential_scope.clone(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.config.timeout_ms,
            lease_epoch: target.lease_epoch,
            policy_epoch: target.policy_epoch,
            capability_epoch: target.capability_epoch,
        };

        let deadline = Duration::from_millis(self.config.timeout_ms);
        let broker_result = tokio::time::timeout(
            deadline,
            broker.execute_http_pinned(request, &target.pinned_addrs),
        )
        .await;

        let response = match broker_result {
            Ok(Ok(resp)) => resp,
            Ok(Err(SdkError::CapabilityDenied(reason))) => {
                return Err(ProbeError::BrokerFailure(SdkError::CapabilityDenied(
                    reason,
                )));
            }
            Ok(Err(SdkError::TimedOut(_))) | Err(_) => {
                return Ok(SingleProbeOutcome::Inconclusive);
            }
            Ok(Err(SdkError::ProviderRejected { status, .. })) => {
                return Ok(classify_http_error_status(status));
            }
            Ok(Err(_)) => return Ok(SingleProbeOutcome::Inconclusive),
        };

        if response.redirect_count > 0 || (300..=399).contains(&response.status) {
            return Err(ProbeError::RedirectObserved {
                url: redact_url_for_error(&target.endpoint_url),
                redirect_count: response.redirect_count,
            });
        }
        if response.body.len() > self.config.max_response_bytes {
            return Err(ProbeError::ResponseTooLarge {
                limit: self.config.max_response_bytes,
                actual: response.body.len(),
            });
        }

        if (200..300).contains(&response.status) {
            let parsed: Value = serde_json::from_slice(&response.body).map_err(|err| {
                ProbeError::InvalidResponseJson {
                    detail: err.to_string(),
                }
            })?;
            let observed = detect_observed_reasoning(&parsed);
            return Ok(SingleProbeOutcome::Finished {
                accepted: true,
                observed,
            });
        }

        Ok(classify_http_error_status(response.status))
    }

    fn store_cache(&self, key: ProbeCacheKey, capability: ProbedThinkingCapability) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(key, capability, self.config.max_cache_entries);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleProbeOutcome {
    Finished { accepted: bool, observed: bool },
    ServerError,
    Inconclusive,
}

const fn classify_http_error_status(status: u16) -> SingleProbeOutcome {
    match status {
        400 | 422 => SingleProbeOutcome::Finished {
            accepted: false,
            observed: false,
        },
        500 | 501 => SingleProbeOutcome::ServerError,
        _ => SingleProbeOutcome::Inconclusive,
    }
}

fn now_unix_ms() -> u64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    u64::try_from(millis).unwrap_or(u64::MAX)
}
