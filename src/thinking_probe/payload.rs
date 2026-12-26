//! Probe payload builders, reasoning-observation classifiers, SSRF pinned-address validation,
//! and diagnostic URL credential scrubbing (`R19`, `B5`, `CS-34`, `CS-55`).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use oms_contracts::{ContentBlock, ThinkingEffort};
use oms_sdk::sanitize_terminal_text;
use serde_json::{Value, json};
use url::Url;

use super::types::{DEFAULT_THINKING_PROBE_PROMPT, ThinkingDisableMode, ThinkingProbeFormat};
use crate::error::ProbeError;

/// Build the minimal JSON body for an enable thinking probe attempt.
pub(super) fn build_enable_probe_body(
    model: &str,
    format: ThinkingProbeFormat,
    effort: Option<ThinkingEffort>,
    max_output_tokens: u32,
) -> Result<Vec<u8>, ProbeError> {
    let effort_str = effort.unwrap_or(ThinkingEffort::High).as_str();
    let payload = match format {
        ThinkingProbeFormat::None => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::OpenAi => json!({
            "model": model,
            "stream": false,
            "max_completion_tokens": max_output_tokens,
            "reasoning_effort": effort_str,
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::OpenRouter => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "reasoning": {"effort": effort_str},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::Zai => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::Qwen => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "enable_thinking": true,
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::QwenChatTemplate => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "chat_template_kwargs": {"enable_thinking": true},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::ChatTemplate => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "chat_template_kwargs": {"reasoning_effort": effort_str},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::Responses => json!({
            "model": model,
            "stream": false,
            "store": false,
            "max_output_tokens": max_output_tokens,
            "reasoning": {"effort": effort_str},
            "input": DEFAULT_THINKING_PROBE_PROMPT,
        }),
        ThinkingProbeFormat::AnthropicAdaptive => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort_str},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::AnthropicBudget => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens.saturating_add(1024),
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingProbeFormat::GoogleLevel => json!({
            "contents": [{"role": "user", "parts": [{"text": DEFAULT_THINKING_PROBE_PROMPT}]}],
            "generationConfig": {
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {"thinkingLevel": effort_str.to_ascii_uppercase()},
            },
        }),
        ThinkingProbeFormat::GoogleBudget => json!({
            "contents": [{"role": "user", "parts": [{"text": DEFAULT_THINKING_PROBE_PROMPT}]}],
            "generationConfig": {
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {"thinkingBudget": 512},
            },
        }),
    };
    serde_json::to_vec(&payload).map_err(|err| ProbeError::SerializeRequest(err.to_string()))
}

/// Build the minimal JSON body for a disable thinking probe attempt.
pub(super) fn build_disable_probe_body(
    model: &str,
    mode: ThinkingDisableMode,
    max_output_tokens: u32,
) -> Result<Vec<u8>, ProbeError> {
    let payload = match mode {
        ThinkingDisableMode::NoneEffort => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingDisableMode::ChatTemplateThinkingFalse => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingDisableMode::QwenEnableThinkingFalse => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "enable_thinking": false,
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingDisableMode::OpenRouterEnabledFalse => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "reasoning": {"enabled": false},
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
        ThinkingDisableMode::None => json!({
            "model": model,
            "stream": false,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": DEFAULT_THINKING_PROBE_PROMPT}],
        }),
    };
    serde_json::to_vec(&payload).map_err(|err| ProbeError::SerializeRequest(err.to_string()))
}

/// Detect whether a JSON provider response contains observed reasoning tokens or thinking content.
pub fn detect_observed_reasoning(response: &Value) -> bool {
    if usage_has_reasoning_tokens(response) {
        return true;
    }

    if let Some(choices) = response.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(message) = choice.get("message") {
                if non_empty_str(message.get("reasoning_content"))
                    || non_empty_str(message.get("reasoning"))
                {
                    return true;
                }
                if let Some(content) = message.get("content").and_then(Value::as_str) {
                    if has_non_empty_think_tag(content) {
                        return true;
                    }
                }
            }
        }
    }

    if let Some(output) = response.get("output").and_then(Value::as_array) {
        for item in output {
            if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                let has_summary = item
                    .get("summary")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty());
                let has_content = item
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty());
                if has_summary || has_content || non_empty_str(item.get("encrypted_content")) {
                    return true;
                }
            }
        }
    }

    if let Some(content) = response.get("content").and_then(Value::as_array) {
        for block in content {
            if block.get("type").and_then(Value::as_str) == Some("thinking")
                && (non_empty_str(block.get("thinking")) || non_empty_str(block.get("signature")))
            {
                return true;
            }
        }
    }

    if let Some(candidates) = response.get("candidates").and_then(Value::as_array) {
        for candidate in candidates {
            if let Some(parts) = candidate
                .get("content")
                .and_then(|content| content.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    if part.get("thought").and_then(Value::as_bool) == Some(true)
                        && (non_empty_str(part.get("text"))
                            || non_empty_str(part.get("thoughtSignature")))
                    {
                        return true;
                    }
                }
            }
        }
    }

    false
}

fn usage_has_reasoning_tokens(response: &Value) -> bool {
    let paths: &[&[&str]] = &[
        &["usage", "reasoning_tokens"],
        &["usage", "completion_tokens_details", "reasoning_tokens"],
        &["usage", "output_tokens_details", "reasoning_tokens"],
        &["usageMetadata", "thoughtsTokenCount"],
    ];
    for path in paths {
        let mut cursor = response;
        let mut matched = true;
        for key in *path {
            let Some(next) = cursor.get(*key) else {
                matched = false;
                break;
            };
            cursor = next;
        }
        if matched && cursor.as_u64().is_some_and(|count| count > 0) {
            return true;
        }
    }
    false
}

fn non_empty_str(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_str)
        .is_some_and(|text| !text.trim().is_empty())
}

fn has_non_empty_think_tag(content: &str) -> bool {
    let Some((_, after_open)) = content.split_once("<think>") else {
        return false;
    };
    let inner = after_open
        .split_once("</think>")
        .map_or(after_open, |(thought, _)| thought);
    !inner.trim().is_empty()
}

/// Checked sum of text and reasoning bytes in a [`oms_contracts::ProviderTurnResult`].
pub(super) fn estimate_turn_content_bytes(blocks: &[ContentBlock]) -> Result<usize, ProbeError> {
    let mut total: usize = 0;
    for block in blocks {
        let size = match block {
            ContentBlock::Text { text } => text.len(),
            ContentBlock::Reasoning { text, signature } => text
                .len()
                .checked_add(signature.as_ref().map_or(0, String::len))
                .ok_or(ProbeError::ArithmeticOverflow {
                    context: "probe_reasoning_bytes",
                })?,
            _ => 0,
        };
        total = total
            .checked_add(size)
            .ok_or(ProbeError::ArithmeticOverflow {
                context: "probe_response_bytes",
            })?;
    }
    Ok(total)
}

/// Validated probe endpoint metadata returned by [`validate_probe_url`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValidatedProbeEndpoint {
    pub(super) host_is_loopback: bool,
    pub(super) expected_port: u16,
}

/// Redact any embedded URL userinfo, query parameters, and fragments, and sanitize terminal
/// control characters for error messages.
pub(super) fn redact_url_for_error(raw: &str) -> String {
    let sanitized = if let Ok(mut parsed) = Url::parse(raw) {
        if !parsed.username().is_empty() || parsed.password().is_some() {
            let _user_res = parsed.set_username("REDACTED");
            let _pass_res = parsed.set_password(None);
        }
        if parsed.query().is_some() {
            parsed.set_query(Some("REDACTED"));
        }
        parsed.set_fragment(None);
        parsed.to_string()
    } else {
        let without_frag = raw.split_once('#').map_or(raw, |(left, _)| left);
        let (without_query, had_query) = match without_frag.split_once('?') {
            Some((left, _)) => (left, true),
            None => (without_frag, false),
        };
        let mut base = if let Some((scheme, rest)) = without_query.split_once("://") {
            let (authority, path_tail) = match rest.split_once('/') {
                Some((auth, tail)) => (auth, Some(tail)),
                None => (rest, None),
            };
            if let Some((_, host_part)) = authority.rsplit_once('@') {
                if let Some(tail) = path_tail {
                    format!("{scheme}://REDACTED@{host_part}/{tail}")
                } else {
                    format!("{scheme}://REDACTED@{host_part}")
                }
            } else {
                without_query.to_owned()
            }
        } else {
            without_query.to_owned()
        };
        if had_query {
            base.push_str("?REDACTED");
        }
        base
    };
    sanitize_terminal_text(&sanitized)
}

/// Validate a probe endpoint URL, returning its loopback classification and expected port.
pub(super) fn validate_probe_url(
    endpoint_url: &str,
    allow_loopback: bool,
) -> Result<ValidatedProbeEndpoint, ProbeError> {
    let safe_url = redact_url_for_error(endpoint_url);
    let parsed = Url::parse(endpoint_url).map_err(|err| ProbeError::InvalidEndpoint {
        url: safe_url.clone(),
        reason: err.to_string(),
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: "embedded URL credentials are forbidden".to_owned(),
        });
    }
    if parsed.fragment().is_some() {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: "URL fragments are forbidden in probe endpoints".to_owned(),
        });
    }
    let Some(host) = parsed.host_str() else {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: "endpoint URL must include a host".to_owned(),
        });
    };
    let scheme = parsed.scheme();
    if !matches!(scheme, "https" | "http") {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: format!("unsupported scheme `{scheme}`"),
        });
    }
    let Some(expected_port) = parsed.port_or_known_default() else {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: "endpoint URL must resolve to a valid port".to_owned(),
        });
    };
    if expected_port == 0 {
        return Err(ProbeError::InvalidEndpoint {
            url: safe_url,
            reason: "endpoint URL port must be non-zero".to_owned(),
        });
    }

    let host_is_loopback = is_loopback_host(&parsed, host);
    if host_is_loopback {
        if !allow_loopback {
            if scheme == "http" {
                return Err(ProbeError::InsecureEndpoint { url: safe_url });
            }
            return Err(ProbeError::InvalidEndpoint {
                url: safe_url,
                reason: "loopback endpoints require allow_loopback_http to be enabled".to_owned(),
            });
        }
        return Ok(ValidatedProbeEndpoint {
            host_is_loopback: true,
            expected_port,
        });
    }

    if scheme != "https" {
        return Err(ProbeError::InsecureEndpoint { url: safe_url });
    }

    match parsed.host() {
        Some(url::Host::Ipv4(v4)) => {
            if let Some(reason) = non_public_ipv4_reason(v4) {
                return Err(ProbeError::InvalidEndpoint {
                    url: safe_url,
                    reason: reason.to_owned(),
                });
            }
        }
        Some(url::Host::Ipv6(v6)) => {
            if let Some(reason) = non_public_ipv6_reason(v6) {
                return Err(ProbeError::InvalidEndpoint {
                    url: safe_url,
                    reason: reason.to_owned(),
                });
            }
        }
        Some(url::Host::Domain(domain)) => {
            if let Some(reason) = disallowed_ssrf_hostname_reason(domain) {
                return Err(ProbeError::InvalidEndpoint {
                    url: safe_url,
                    reason: reason.to_owned(),
                });
            }
        }
        None => {
            return Err(ProbeError::InvalidEndpoint {
                url: safe_url,
                reason: "endpoint URL must include a host".to_owned(),
            });
        }
    }

    Ok(ValidatedProbeEndpoint {
        host_is_loopback: false,
        expected_port,
    })
}

/// Enforce SSRF routing and port-binding boundaries on a pre-resolved pinned [`SocketAddr`].
pub(super) fn validate_pinned_addr(
    safe_url: &str,
    addr: SocketAddr,
    expected_port: u16,
    host_is_loopback: bool,
    allow_loopback: bool,
) -> Result<(), ProbeError> {
    if addr.port() == 0 {
        return Err(ProbeError::DisallowedPinnedAddress {
            url: safe_url.to_owned(),
            addr,
            reason: "pinned socket address port must be non-zero",
        });
    }
    if addr.port() != expected_port {
        return Err(ProbeError::DisallowedPinnedAddress {
            url: safe_url.to_owned(),
            addr,
            reason: "pinned socket address port must match endpoint URL port",
        });
    }
    if host_is_loopback {
        if !allow_loopback {
            return Err(ProbeError::DisallowedPinnedAddress {
                url: safe_url.to_owned(),
                addr,
                reason: "loopback pinned socket addresses are disabled by probe policy",
            });
        }
        if !addr.ip().is_loopback() {
            return Err(ProbeError::DisallowedPinnedAddress {
                url: safe_url.to_owned(),
                addr,
                reason: "loopback endpoint must pin strictly to a loopback socket address",
            });
        }
        return Ok(());
    }
    if let Some(reason) = non_public_ip_reason(addr.ip()) {
        return Err(ProbeError::DisallowedPinnedAddress {
            url: safe_url.to_owned(),
            addr,
            reason,
        });
    }
    Ok(())
}

fn non_public_ip_reason(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => non_public_ipv4_reason(v4),
        IpAddr::V6(v6) => non_public_ipv6_reason(v6),
    }
}

const fn non_public_ipv4_reason(v4: Ipv4Addr) -> Option<&'static str> {
    let [oct0, oct1, oct2, _] = v4.octets();
    if v4.is_loopback() {
        return Some("loopback IPv4 address is disallowed for non-loopback endpoints");
    }
    if v4.is_private() {
        return Some("private RFC1918 IPv4 address is disallowed");
    }
    if v4.is_link_local() {
        return Some("link-local / cloud metadata IPv4 address is disallowed");
    }
    if v4.is_unspecified() || oct0 == 0 {
        return Some("unspecified IPv4 address is disallowed");
    }
    if v4.is_broadcast() || v4.is_multicast() || oct0 >= 240 {
        return Some("multicast, broadcast, or reserved IPv4 address is disallowed");
    }
    if oct0 == 100 && (oct1 & 0xC0) == 64 {
        return Some("CGNAT IPv4 address (100.64.0.0/10) is disallowed");
    }
    if oct0 == 192 && oct1 == 0 && oct2 == 0 {
        return Some("IETF protocol-assignment IPv4 range (192.0.0.0/24) is disallowed");
    }
    if oct0 == 192 && oct1 == 88 && oct2 == 99 {
        return Some("6to4 relay anycast IPv4 range (192.88.99.0/24) is disallowed");
    }
    if (oct0 == 192 && oct1 == 0 && oct2 == 2)
        || (oct0 == 198 && oct1 == 51 && oct2 == 100)
        || (oct0 == 203 && oct1 == 0 && oct2 == 113)
        || (oct0 == 198 && (oct1 == 18 || oct1 == 19))
    {
        return Some("documentation or benchmarking IPv4 range is disallowed");
    }
    None
}

const fn non_public_ipv6_reason(v6: Ipv6Addr) -> Option<&'static str> {
    let seg = v6.segments();
    if v6.is_loopback() {
        return Some("loopback IPv6 address is disallowed for non-loopback endpoints");
    }
    if v6.is_unspecified() {
        return Some("unspecified IPv6 address is disallowed");
    }
    if v6.is_multicast() {
        return Some("multicast IPv6 address is disallowed");
    }
    if (seg[0] & 0xFE00) == 0xFC00 {
        return Some("unique-local IPv6 address (fc00::/7) is disallowed");
    }
    if (seg[0] & 0xFFC0) == 0xFE80 {
        return Some("link-local IPv6 address (fe80::/10) is disallowed");
    }
    if (seg[0] & 0xFFC0) == 0xFEC0 {
        return Some("deprecated site-local IPv6 address (fec0::/10) is disallowed");
    }
    if (seg[0] == 0x2001 && seg[1] == 0x0DB8) || (seg[0] == 0x3FFF && seg[1] < 0x1000) {
        return Some("documentation IPv6 range is disallowed");
    }
    if seg[0] == 0
        && seg[1] == 0
        && seg[2] == 0
        && seg[3] == 0
        && seg[4] == 0
        && (seg[5] == 0xFFFF || seg[5] == 0)
    {
        return Some("IPv4-mapped or IPv4-compatible IPv6 address is disallowed");
    }
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0xFFFF && seg[5] == 0 {
        return Some("SIIT IPv4-translated IPv6 address (::ffff:0:0:0/96) is disallowed");
    }
    if seg[0] == 0x0064 && seg[1] == 0xFF9B {
        return Some("NAT64 IPv6 address is disallowed");
    }
    if seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 {
        return Some("discard-only IPv6 range (100::/64) is disallowed");
    }
    if seg[0] == 0x2002 || (seg[0] == 0x2001 && seg[1] == 0x0000) {
        return Some("6to4 or Teredo tunneled IPv6 address is disallowed");
    }
    if seg[0] == 0x2001 && seg[1] == 0x0002 && seg[2] == 0 {
        return Some("benchmarking IPv6 range (2001:2::/48) is disallowed");
    }
    if seg[0] == 0x2001 && ((seg[1] & 0xFFF0) == 0x0010 || (seg[1] & 0xFFF0) == 0x0020) {
        return Some("ORCHID IPv6 range (2001:10::/28, 2001:20::/28) is disallowed");
    }
    if (seg[0] & 0xE000) != 0x2000 {
        return Some("non-global IPv6 prefix outside 2000::/3 is disallowed");
    }
    None
}

fn is_loopback_host(parsed: &Url, host: &str) -> bool {
    if host.trim_end_matches('.').eq_ignore_ascii_case("localhost") {
        return true;
    }
    match parsed.host() {
        Some(url::Host::Ipv4(v4)) => v4.is_loopback(),
        Some(url::Host::Ipv6(v6)) => v6.is_loopback(),
        _ => false,
    }
}

fn disallowed_ssrf_hostname_reason(domain: &str) -> Option<&'static str> {
    let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty() || !normalized.contains('.') {
        return Some("single-label or empty internal hostnames are disallowed");
    }
    if normalized == "metadata.google.internal"
        || normalized == "metadata.goog"
        || normalized.starts_with("metadata.")
    {
        return Some("cloud metadata hostname is disallowed");
    }
    for suffix in [
        ".internal",
        ".local",
        ".localhost",
        ".localdomain",
        ".arpa",
        ".lan",
        ".corp",
    ] {
        if normalized.ends_with(suffix) {
            return Some("internal, local, or reserved DNS suffix is disallowed");
        }
    }
    None
}

pub(super) fn validate_probe_model(model: &str) -> Result<(), ProbeError> {
    if model.is_empty() || model.len() > 256 || model.trim() != model {
        return Err(ProbeError::InvalidConfig {
            field: "model",
            reason: "model identifier must be 1..=256 trimmed UTF-8 bytes".to_owned(),
        });
    }
    if model.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(ProbeError::InvalidConfig {
            field: "model",
            reason: "model identifier must not contain control characters".to_owned(),
        });
    }
    Ok(())
}

pub(super) fn validate_header_token(header: &str, label: &str) -> Result<(), ProbeError> {
    if header.is_empty()
        || !header
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(ProbeError::ForbiddenHeader {
            header: label.to_owned(),
            reason: "header name must contain only ASCII letters, digits, `-`, or `_`",
        });
    }
    Ok(())
}
