//! Shared UTF-8 boundary-safe streaming helpers for dialect scanners (`CS-35`, `CS-36`, `CS-37`).

use crate::{dialect::DialectKind, error::DialectError, scanner::ScannerContext};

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
    if prefix_bytes == buf.len() {
        return std::mem::take(buf);
    }
    let tail = buf.split_off(prefix_bytes);
    std::mem::replace(buf, tail)
}

/// Discard `count` bytes from the front of `buf` if `count` is a valid char boundary.
pub(super) fn drop_prefix(buf: &mut String, count: usize) {
    if count == 0 || count > buf.len() || !buf.is_char_boundary(count) {
        return;
    }
    if count == buf.len() {
        buf.clear();
        return;
    }
    buf.drain(..count);
}

/// Move the first `prefix_bytes` of `source` directly into `target` while enforcing `limit`,
/// avoiding intermediate `String` allocations and never copying previously accumulated bytes
/// in `target`.
pub(super) fn push_prefix_bounded(
    source: &mut String,
    prefix_bytes: usize,
    target: &mut String,
    limit: usize,
    dialect: DialectKind,
    context: &'static str,
    ctx: &mut ScannerContext,
) -> Result<(), DialectError> {
    if prefix_bytes == 0 || prefix_bytes > source.len() || !source.is_char_boundary(prefix_bytes) {
        return Ok(());
    }
    let piece = source.get(..prefix_bytes).unwrap_or_default();
    checked_push_bounded(target, piece, limit, dialect, context)?;
    ctx.record_copied(piece.len());
    if prefix_bytes == source.len() {
        source.clear();
    } else {
        let shifted = source.len().saturating_sub(prefix_bytes);
        ctx.record_copied(shifted);
        source.drain(..prefix_bytes);
    }
    Ok(())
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
