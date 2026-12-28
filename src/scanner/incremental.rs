//! Incremental, strictly linear-work streaming scan primitives shared across dialect scanners
//! (`CS-35`, `CS-36`, `CS-37`).
//!
//! These state machines track JSON string/escape/delimiter state incrementally across arbitrary
//! chunk boundaries so every dialect scans only newly appended bytes (with at most close-tag
//! overlap) and never rebuilds or rescans previously accumulated tool-call bodies.

use crate::scanner::{
    ScannerContext,
    util::{find_earliest_token, partial_suffix_overlap_any},
};

/// Deterministic byte-level scan/copy counters used by linear-work regression tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ScanWorkStats {
    pub(super) bytes_scanned: usize,
    pub(super) bytes_copied: usize,
}

/// Outcome of scanning an incoming lookahead slice for one or more closing delimiters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScanStep<'tok> {
    /// A closing delimiter matched starting at `index` within the current lookahead buffer.
    Found { index: usize, token: &'tok str },
    /// No complete delimiter matched yet; the first `commit_len` bytes are safe to commit into
    /// the body accumulator and any trailing bytes must stay in the lookahead buffer.
    Commit { commit_len: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonCloseMode {
    LeadingWhitespace,
    JsonObject { in_string: bool, escaped: bool },
    Plain,
}

/// Incremental close-tag scanner that ignores closing tags occurring inside JSON string literals
/// when the tool body begins with `{`, and falls back to plain substring scanning otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct JsonCloseTagScanner {
    mode: JsonCloseMode,
}

impl JsonCloseTagScanner {
    /// Start in whitespace-detecting mode: switch to JSON string/escape tracking if the first
    /// non-whitespace character is `{`, otherwise plain delimiter search.
    pub(super) const fn json_or_plain() -> Self {
        Self {
            mode: JsonCloseMode::LeadingWhitespace,
        }
    }

    /// Start directly in plain substring search mode (no JSON string skipping).
    pub(super) const fn plain() -> Self {
        Self {
            mode: JsonCloseMode::Plain,
        }
    }

    /// Scan `buf` for the earliest valid delimiter in `tags`.
    ///
    /// Maintains the invariant that `self.mode` reflects ONLY bytes already committed prior to
    /// any uncommitted holdback suffix left in `buf`.
    pub(super) fn scan<'tok>(
        &mut self,
        buf: &str,
        tags: &[&'tok str],
        is_final: bool,
        ctx: &mut ScannerContext,
    ) -> ScanStep<'tok> {
        ctx.record_scanned(buf.len());
        let mut cursor: usize = 0;

        if matches!(self.mode, JsonCloseMode::LeadingWhitespace) {
            for (rel, ch) in buf.char_indices() {
                if ch.is_whitespace() {
                    cursor = rel.saturating_add(ch.len_utf8());
                    continue;
                }
                if ch == '{' {
                    self.mode = JsonCloseMode::JsonObject {
                        in_string: false,
                        escaped: false,
                    };
                    cursor = rel.saturating_add(1);
                } else {
                    let rest = buf.get(rel..).unwrap_or_default();
                    if let Some((found_rel, token)) = find_earliest_token(rest, tags) {
                        return ScanStep::Found {
                            index: rel.saturating_add(found_rel),
                            token,
                        };
                    }
                    let hold = if is_final {
                        0
                    } else {
                        partial_suffix_overlap_any(rest, tags)
                    };
                    let commit_len = buf.len().saturating_sub(hold);
                    if commit_len > rel {
                        self.mode = JsonCloseMode::Plain;
                    }
                    return ScanStep::Commit { commit_len };
                }
                break;
            }
            if matches!(self.mode, JsonCloseMode::LeadingWhitespace) {
                return ScanStep::Commit {
                    commit_len: buf.len(),
                };
            }
        }

        if matches!(self.mode, JsonCloseMode::Plain) {
            if let Some((found_at, token)) = find_earliest_token(buf, tags) {
                return ScanStep::Found {
                    index: found_at,
                    token,
                };
            }
            let hold = if is_final {
                0
            } else {
                partial_suffix_overlap_any(buf, tags)
            };
            return ScanStep::Commit {
                commit_len: buf.len().saturating_sub(hold),
            };
        }

        let JsonCloseMode::JsonObject {
            mut in_string,
            mut escaped,
        } = self.mode
        else {
            return ScanStep::Commit {
                commit_len: buf.len(),
            };
        };

        let bytes = buf.as_bytes();
        while let Some(&byte) = bytes.get(cursor) {
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
                cursor = cursor.saturating_add(1);
                continue;
            }

            if byte == b'"' {
                in_string = true;
                cursor = cursor.saturating_add(1);
                continue;
            }

            if tag_starts_with_byte(tags, byte) && buf.is_char_boundary(cursor) {
                let rest = buf.get(cursor..).unwrap_or_default();
                if let Some(token) = matching_tag_at_start(rest, tags) {
                    self.mode = JsonCloseMode::JsonObject {
                        in_string: false,
                        escaped: false,
                    };
                    return ScanStep::Found {
                        index: cursor,
                        token,
                    };
                }
                if !is_final && is_proper_prefix_of_any(rest, tags) {
                    self.mode = JsonCloseMode::JsonObject {
                        in_string: false,
                        escaped: false,
                    };
                    return ScanStep::Commit { commit_len: cursor };
                }
            }

            cursor = cursor.saturating_add(1);
        }

        self.mode = JsonCloseMode::JsonObject { in_string, escaped };
        ScanStep::Commit {
            commit_len: buf.len(),
        }
    }
}

fn tag_starts_with_byte(tags: &[&str], byte: u8) -> bool {
    tags.iter()
        .any(|tag| tag.as_bytes().first().copied() == Some(byte))
}

fn matching_tag_at_start<'tok>(rest: &str, tags: &[&'tok str]) -> Option<&'tok str> {
    let mut best: Option<&'tok str> = None;
    for &tag in tags {
        if rest.starts_with(tag) {
            let replace = match best {
                None => true,
                Some(current) => tag.len() > current.len(),
            };
            if replace {
                best = Some(tag);
            }
        }
    }
    best
}

fn is_proper_prefix_of_any(rest: &str, tags: &[&str]) -> bool {
    tags.iter()
        .any(|tag| rest.len() < tag.len() && tag.starts_with(rest))
}

const NAME_KEY_CHARS: [char; 6] = ['"', 'n', 'a', 'm', 'e', '"'];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NameProbeState {
    BeforeBrace,
    BeforeKey,
    InKey { matched: usize },
    BeforeColon,
    BeforeQuote,
    InString { start_offset: usize, escaped: bool },
    Done,
}

/// Incremental extractor for a leading `{"name": "..."` JSON tool name so `ToolCallStarted`
/// can be emitted early without rescanning accumulated body bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct JsonToolNameProbe {
    state: NameProbeState,
}

impl JsonToolNameProbe {
    pub(super) const fn new() -> Self {
        Self {
            state: NameProbeState::BeforeBrace,
        }
    }

    /// Inspect only the newly committed tail `body[new_start..]` and return the unescaped
    /// non-empty tool name once its closing quote has arrived.
    pub(super) fn advance(
        &mut self,
        body: &str,
        new_start: usize,
        ctx: &mut ScannerContext,
    ) -> Option<String> {
        if matches!(self.state, NameProbeState::Done) {
            return None;
        }
        let added = body.get(new_start..).unwrap_or_default();
        ctx.record_scanned(added.len());

        for (rel, ch) in added.char_indices() {
            match self.state {
                NameProbeState::Done => break,
                NameProbeState::BeforeBrace => {
                    if ch.is_whitespace() {
                        continue;
                    }
                    self.state = if ch == '{' {
                        NameProbeState::BeforeKey
                    } else {
                        NameProbeState::Done
                    };
                }
                NameProbeState::BeforeKey => {
                    if ch.is_whitespace() {
                        continue;
                    }
                    self.state = if ch == '"' {
                        NameProbeState::InKey { matched: 1 }
                    } else {
                        NameProbeState::Done
                    };
                }
                NameProbeState::InKey { matched } => {
                    if NAME_KEY_CHARS.get(matched) == Some(&ch) {
                        let next = matched.saturating_add(1);
                        self.state = if next == NAME_KEY_CHARS.len() {
                            NameProbeState::BeforeColon
                        } else {
                            NameProbeState::InKey { matched: next }
                        };
                    } else {
                        self.state = NameProbeState::Done;
                    }
                }
                NameProbeState::BeforeColon => {
                    if ch.is_whitespace() {
                        continue;
                    }
                    self.state = if ch == ':' {
                        NameProbeState::BeforeQuote
                    } else {
                        NameProbeState::Done
                    };
                }
                NameProbeState::BeforeQuote => {
                    if ch.is_whitespace() {
                        continue;
                    }
                    self.state = if ch == '"' {
                        NameProbeState::InString {
                            start_offset: new_start.saturating_add(rel),
                            escaped: false,
                        }
                    } else {
                        NameProbeState::Done
                    };
                }
                NameProbeState::InString {
                    start_offset,
                    escaped,
                } => {
                    if escaped {
                        self.state = NameProbeState::InString {
                            start_offset,
                            escaped: false,
                        };
                    } else if ch == '\\' {
                        self.state = NameProbeState::InString {
                            start_offset,
                            escaped: true,
                        };
                    } else if ch == '"' {
                        let end_offset = new_start.saturating_add(rel).saturating_add(1);
                        self.state = NameProbeState::Done;
                        let literal = body.get(start_offset..end_offset)?;
                        let parsed: String = serde_json::from_str(literal).ok()?;
                        return (!parsed.is_empty()).then_some(parsed);
                    }
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonDepthMode {
    EmptyOrWs,
    NonJson,
    Tracking {
        in_string: bool,
        escaped: bool,
        depth: usize,
    },
}

impl JsonDepthMode {
    const fn is_open(self) -> bool {
        match self {
            Self::EmptyOrWs | Self::NonJson => false,
            Self::Tracking {
                in_string, depth, ..
            } => in_string || depth > 0,
        }
    }

    fn advance_char(&mut self, ch: char) {
        match self {
            Self::EmptyOrWs => {
                if ch.is_whitespace() {
                    return;
                }
                *self = match ch {
                    '{' | '[' => Self::Tracking {
                        in_string: false,
                        escaped: false,
                        depth: 1,
                    },
                    '"' => Self::Tracking {
                        in_string: true,
                        escaped: false,
                        depth: 0,
                    },
                    _ => Self::NonJson,
                };
            }
            Self::NonJson => {}
            Self::Tracking {
                in_string,
                escaped,
                depth,
            } => {
                if *in_string {
                    if *escaped {
                        *escaped = false;
                    } else if ch == '\\' {
                        *escaped = true;
                    } else if ch == '"' {
                        *in_string = false;
                    }
                    return;
                }
                match ch {
                    '"' => *in_string = true,
                    '{' | '[' => *depth = depth.saturating_add(1),
                    '}' | ']' => *depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
    }
}

/// Incremental JSON string/container depth tracker for `DeepSeek` native argument bodies.
///
/// When `legacy` is enabled, also snapshots the JSON state immediately preceding the most recent
/// triple-backtick code fence so re-spelled close tokens inside JSON strings are never mistaken
/// for call terminators without rescanning accumulated bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct IncrementalJsonDepthTracker {
    current: JsonDepthMode,
    last_fence_pre_state: Option<JsonDepthMode>,
    backtick_pre_first: JsonDepthMode,
    backtick_pre_second: JsonDepthMode,
    backtick_run: usize,
}

impl IncrementalJsonDepthTracker {
    pub(super) const fn new() -> Self {
        Self {
            current: JsonDepthMode::EmptyOrWs,
            last_fence_pre_state: None,
            backtick_pre_first: JsonDepthMode::EmptyOrWs,
            backtick_pre_second: JsonDepthMode::EmptyOrWs,
            backtick_run: 0,
        }
    }

    /// Advance the tracker over newly observed bytes `text`.
    pub(super) fn advance(&mut self, text: &str, track_fences: bool) {
        if !track_fences {
            for ch in text.chars() {
                self.current.advance_char(ch);
            }
            return;
        }
        for ch in text.chars() {
            if ch == '`' {
                let pre_state = self.current;
                match self.backtick_run {
                    0 => {
                        self.backtick_pre_first = pre_state;
                        self.backtick_run = 1;
                    }
                    1 => {
                        self.backtick_pre_second = pre_state;
                        self.backtick_run = 2;
                    }
                    _ => {
                        self.last_fence_pre_state = Some(self.backtick_pre_first);
                        self.backtick_pre_first = self.backtick_pre_second;
                        self.backtick_pre_second = pre_state;
                        self.backtick_run = 2;
                    }
                }
            } else {
                self.backtick_run = 0;
            }
            self.current.advance_char(ch);
        }
    }

    /// Return `true` when the accumulated prefix ends inside an open JSON string or container.
    pub(super) const fn is_open(self, legacy: bool) -> bool {
        let effective = if legacy {
            match self.last_fence_pre_state {
                Some(fence_state) => fence_state,
                None => self.current,
            }
        } else {
            self.current
        };
        effective.is_open()
    }
}
