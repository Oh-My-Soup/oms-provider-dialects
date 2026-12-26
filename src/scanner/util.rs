//! Shared UTF-8 boundary-safe streaming helpers for dialect scanners (`CS-35`, `CS-36`, `CS-37`).

use crate::{dialect::DialectKind, error::DialectError};

/// Longest byte length of a suffix of `text` that is a proper prefix of `tag`.
///
/// Always returns a length such that `text.len() - hold` lies on a valid UTF-8 char boundary.
pub(super) fn partial_suffix_overlap(text: &str, tag: &str) -> usize {
    let tag_bytes = tag.as_bytes();
    let max_len = text.len().min(tag_bytes.len().saturating_sub(1));
    for suffix_len in (1..=max_len).rev() {
        let Some(split_at) = text.len().checked_sub(suffix_len) else {
            continue;
        };
        if text.is_char_boundary(split_at)
            && text.as_bytes().get(split_at..) == tag_bytes.get(..suffix_len)
        {
            return suffix_len;
        }
    }
    0
}

/// Maximum [`partial_suffix_overlap`] across all candidate `tags`.
pub(super) fn partial_suffix_overlap_any(text: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for &tag in tags {
        best = best.max(partial_suffix_overlap(text, tag));
    }
    best
}

/// Earliest occurrence among `tokens` inside `text`, breaking ties in favor of the longest token.
pub(super) fn find_earliest_token<'tok>(
    text: &str,
    tokens: &[&'tok str],
) -> Option<(usize, &'tok str)> {
    let mut best: Option<(usize, &'tok str)> = None;
    for &token in tokens {
        if let Some(found) = text.find(token) {
            let replace = match best {
                None => true,
                Some((best_at, best_tok)) => {
                    found < best_at || (found == best_at && token.len() > best_tok.len())
                }
            };
            if replace {
                best = Some((found, token));
            }
        }
    }
    best
}

/// Drain `prefix_bytes` bytes from the front of `buf` into an owned `String`.
///
/// Returns an empty string if `prefix_bytes == 0` or is not a valid char boundary.
pub(super) fn drain_prefix(buf: &mut String, prefix_bytes: usize) -> String {
    if prefix_bytes == 0 || prefix_bytes > buf.len() || !buf.is_char_boundary(prefix_bytes) {
        return String::new();
    }
    let tail = buf.split_off(prefix_bytes);
    std::mem::replace(buf, tail)
}

/// Discard `count` bytes from the front of `buf` if `count` is a valid char boundary.
pub(super) fn drop_prefix(buf: &mut String, count: usize) {
    if count == 0 || count > buf.len() || !buf.is_char_boundary(count) {
        return;
    }
    let tail = buf.split_off(count);
    *buf = tail;
}

/// Append `incoming` to `target` while enforcing a strict byte ceiling (`CS-36`, `CS-37`).
pub(super) fn checked_push_bounded(
    target: &mut String,
    incoming: &str,
    limit: usize,
    dialect: DialectKind,
    context: &'static str,
) -> Result<(), DialectError> {
    let Some(new_len) = target.len().checked_add(incoming.len()) else {
        return Err(DialectError::ArithmeticOverflow { context });
    };
    if new_len > limit {
        return Err(DialectError::BufferLimitExceeded {
            dialect,
            context,
            limit,
            actual: new_len,
        });
    }
    target.push_str(incoming);
    Ok(())
}

/// Verify that `buf` is within `limit` bytes.
pub(super) fn ensure_buffer_within(
    actual: usize,
    limit: usize,
    dialect: DialectKind,
    context: &'static str,
) -> Result<(), DialectError> {
    if actual > limit {
        return Err(DialectError::BufferLimitExceeded {
            dialect,
            context,
            limit,
            actual,
        });
    }
    Ok(())
}

/// Extract a complete `"name": "..."` JSON string from the start of a partial Hermes/Qwen
/// `<tool_call>` JSON body without ever returning a truncated tool name.
pub(super) fn parse_complete_json_tool_name(body: &str) -> Option<String> {
    let trimmed = body.trim_start();
    let after_brace = trimmed.strip_prefix('{')?.trim_start();
    let after_key = after_brace.strip_prefix("\"name\"")?.trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }

    let bytes = after_colon.as_bytes();
    let mut cursor: usize = 1;
    let mut escaped = false;
    while let Some(&byte) = bytes.get(cursor) {
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            let literal_end = cursor.checked_add(1)?;
            let literal = after_colon.get(..literal_end)?;
            let parsed: String = serde_json::from_str(literal).ok()?;
            return (!parsed.is_empty()).then_some(parsed);
        }
        cursor = cursor.checked_add(1)?;
    }
    None
}

/// Locate the first occurrence of `close_tag` inside `body` that is NOT inside an open JSON
/// string literal.
///
/// If `body` does not begin with `{` (non-JSON body), falls back to plain substring lookup so
/// malformed bodies terminate at the first closing tag and fail closed cleanly.
pub(super) fn find_json_safe_close_tag(body: &str, close_tag: &str) -> Option<usize> {
    let trimmed = body.trim_start();
    if !trimmed.starts_with('{') {
        return body.find(close_tag);
    }

    let leading_ws = body.len().checked_sub(trimmed.len())?;
    let mut in_string = false;
    let mut escaped = false;
    let mut cursor = leading_ws;

    while let Some(rest) = body.get(cursor..) {
        if rest.is_empty() {
            break;
        }
        if !in_string && rest.starts_with(close_tag) {
            return Some(cursor);
        }
        let ch = rest.chars().next()?;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        }
        cursor = cursor.checked_add(ch.len_utf8())?;
    }
    None
}

/// Return `true` when `prefix` ends inside an open JSON string or container (brace/bracket depth > 0).
///
/// Used by the `DeepSeek` native scanner to avoid cutting a JSON string argument early at a
/// re-spelled template token mentioned inside the argument itself.
pub(super) fn is_open_json_prefix(text: &str) -> bool {
    let trimmed = text.trim_start();
    if !trimmed.starts_with('{') && !trimmed.starts_with('[') && !trimmed.starts_with('"') {
        return false;
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut depth: usize = 0;

    for ch in trimmed.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => {
                depth = depth.saturating_add(1);
            }
            '}' | ']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    in_string || depth > 0
}

/// Normalize a Kimi call identifier (`functions.ns.read_file:0`) to its base function name
/// (`read_file`).
pub(super) fn normalize_kimi_function_name(raw_id: &str) -> &str {
    let before_colon = raw_id.split(':').next().unwrap_or(raw_id);
    before_colon
        .rsplit('.')
        .next()
        .unwrap_or(before_colon)
        .trim()
}
