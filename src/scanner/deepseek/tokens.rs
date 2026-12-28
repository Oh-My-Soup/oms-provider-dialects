//! `DeepSeek` template token definitions, re-spelling normalization, Markdown code-span tracking,
//! and DSML tag attribute parsing.

use crate::{
    dialect::DialectKind,
    error::DialectError,
    scanner::{incremental::IncrementalJsonDepthTracker, util::find_earliest_token},
};

pub(crate) const DEEPSEEK_TOOL_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
pub(crate) const DEEPSEEK_TOOL_CALLS_END: &str = "<｜tool▁calls▁end｜>";
pub(crate) const DEEPSEEK_TOOL_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
pub(crate) const DEEPSEEK_TOOL_CALL_END: &str = "<｜tool▁call▁end｜>";
pub(crate) const DEEPSEEK_TOOL_SEPARATOR: &str = "<｜tool▁sep｜>";
pub(crate) const DEEPSEEK_TOOL_OUTPUT_BEGIN: &str = "<｜tool▁output▁begin｜>";
pub(crate) const DEEPSEEK_TOOL_OUTPUT_END: &str = "<｜tool▁output▁end｜>";
pub(super) const DEEPSEEK_TOOL_OUTPUTS_BEGIN: &str = "<｜tool▁outputs▁begin｜>";
pub(super) const DEEPSEEK_TOOL_OUTPUTS_END: &str = "<｜tool▁outputs▁end｜>";
pub(crate) const DEEPSEEK_BOS: &str = "<｜begin▁of▁sentence｜>";
pub(crate) const DEEPSEEK_EOS: &str = "<｜end▁of▁sentence｜>";
pub(crate) const DEEPSEEK_USER: &str = "<｜User｜>";
pub(crate) const DEEPSEEK_ASSISTANT: &str = "<｜Assistant｜>";
pub(super) const DEEPSEEK_PAD: &str = "<｜▁pad▁｜>";
pub(super) const DEEPSEEK_EOT: &str = "<|EOT|>";

pub(super) const THINK_OPEN: &str = "<think>";
pub(super) const THINK_CLOSE: &str = "</think>";
pub(super) const LEGACY_TOOL_TYPE: &str = "function";
pub(super) const LEGACY_JSON_FENCE: &str = "```json";
pub(super) const CODE_FENCE: &str = "```";

pub(super) const DSML_TOOL_CALLS_OPEN_FW: &str = "<｜DSML｜tool_calls>";
pub(super) const DSML_TOOL_CALLS_CLOSE_FW: &str = "</｜DSML｜tool_calls>";
pub(super) const DSML_TOOL_CALLS_OPEN_ASCII: &str = "<|DSML|tool_calls>";
pub(super) const DSML_TOOL_CALLS_CLOSE_ASCII: &str = "</|DSML|tool_calls>";
pub(super) const DSML_FUNC_CALLS_OPEN_FW: &str = "<｜DSML｜function_calls>";
pub(super) const DSML_FUNC_CALLS_CLOSE_FW: &str = "</｜DSML｜function_calls>";
pub(super) const DSML_FUNC_CALLS_OPEN_ASCII: &str = "<|DSML|function_calls>";
pub(super) const DSML_FUNC_CALLS_CLOSE_ASCII: &str = "</|DSML|function_calls>";
pub(super) const DSML_INVOKE_OPEN_FW: &str = "<｜DSML｜invoke";
pub(super) const DSML_INVOKE_OPEN_ASCII: &str = "<|DSML|invoke";
pub(super) const DSML_INVOKE_CLOSE_FW: &str = "</｜DSML｜invoke>";
pub(super) const DSML_INVOKE_CLOSE_ASCII: &str = "</|DSML|invoke>";
pub(super) const DSML_PARAM_OPEN_FW: &str = "<｜DSML｜parameter";
pub(super) const DSML_PARAM_OPEN_ASCII: &str = "<|DSML|parameter";
pub(super) const DSML_PARAM_CLOSE_FW: &str = "</｜DSML｜parameter>";
pub(super) const DSML_PARAM_CLOSE_ASCII: &str = "</|DSML|parameter>";

const FULLWIDTH_BAR: &str = "｜";
const SENTENCEPIECE_SPACE: char = '▁';
const MAX_TEMPLATE_TOKEN_BYTES: usize = 44;

const TEMPLATE_KEYS: &[(&str, &str)] = &[
    ("tool_calls_begin", DEEPSEEK_TOOL_CALLS_BEGIN),
    ("tool_calls_end", DEEPSEEK_TOOL_CALLS_END),
    ("tool_call_begin", DEEPSEEK_TOOL_CALL_BEGIN),
    ("tool_call_end", DEEPSEEK_TOOL_CALL_END),
    ("tool_sep", DEEPSEEK_TOOL_SEPARATOR),
    ("tool_outputs_begin", DEEPSEEK_TOOL_OUTPUTS_BEGIN),
    ("tool_outputs_end", DEEPSEEK_TOOL_OUTPUTS_END),
    ("tool_output_begin", DEEPSEEK_TOOL_OUTPUT_BEGIN),
    ("tool_output_end", DEEPSEEK_TOOL_OUTPUT_END),
    ("begin_of_sentence", DEEPSEEK_BOS),
    ("end_of_sentence", DEEPSEEK_EOS),
    ("User", DEEPSEEK_USER),
    ("Assistant", DEEPSEEK_ASSISTANT),
];

pub(super) const OUTSIDE_LITERALS_WITH_THINK: &[&str] = &[
    DEEPSEEK_TOOL_CALLS_BEGIN,
    DEEPSEEK_TOOL_CALLS_END,
    DEEPSEEK_TOOL_CALL_BEGIN,
    DEEPSEEK_TOOL_CALL_END,
    DEEPSEEK_TOOL_OUTPUTS_BEGIN,
    DEEPSEEK_TOOL_OUTPUT_BEGIN,
    DEEPSEEK_TOOL_OUTPUTS_END,
    DEEPSEEK_TOOL_OUTPUT_END,
    DEEPSEEK_BOS,
    DEEPSEEK_EOS,
    DEEPSEEK_USER,
    DEEPSEEK_ASSISTANT,
    DEEPSEEK_PAD,
    DEEPSEEK_EOT,
    DSML_TOOL_CALLS_OPEN_FW,
    DSML_TOOL_CALLS_OPEN_ASCII,
    DSML_TOOL_CALLS_CLOSE_FW,
    DSML_TOOL_CALLS_CLOSE_ASCII,
    DSML_FUNC_CALLS_OPEN_FW,
    DSML_FUNC_CALLS_OPEN_ASCII,
    DSML_FUNC_CALLS_CLOSE_FW,
    DSML_FUNC_CALLS_CLOSE_ASCII,
    DSML_INVOKE_OPEN_FW,
    DSML_INVOKE_OPEN_ASCII,
    DSML_INVOKE_CLOSE_FW,
    DSML_INVOKE_CLOSE_ASCII,
    DSML_PARAM_OPEN_FW,
    DSML_PARAM_OPEN_ASCII,
    DSML_PARAM_CLOSE_FW,
    DSML_PARAM_CLOSE_ASCII,
    THINK_OPEN,
];

pub(super) const OUTSIDE_LITERALS_NO_THINK: &[&str] = &[
    DEEPSEEK_TOOL_CALLS_BEGIN,
    DEEPSEEK_TOOL_CALLS_END,
    DEEPSEEK_TOOL_CALL_BEGIN,
    DEEPSEEK_TOOL_CALL_END,
    DEEPSEEK_TOOL_OUTPUTS_BEGIN,
    DEEPSEEK_TOOL_OUTPUT_BEGIN,
    DEEPSEEK_TOOL_OUTPUTS_END,
    DEEPSEEK_TOOL_OUTPUT_END,
    DEEPSEEK_BOS,
    DEEPSEEK_EOS,
    DEEPSEEK_USER,
    DEEPSEEK_ASSISTANT,
    DEEPSEEK_PAD,
    DEEPSEEK_EOT,
    DSML_TOOL_CALLS_OPEN_FW,
    DSML_TOOL_CALLS_OPEN_ASCII,
    DSML_TOOL_CALLS_CLOSE_FW,
    DSML_TOOL_CALLS_CLOSE_ASCII,
    DSML_FUNC_CALLS_OPEN_FW,
    DSML_FUNC_CALLS_OPEN_ASCII,
    DSML_FUNC_CALLS_CLOSE_FW,
    DSML_FUNC_CALLS_CLOSE_ASCII,
    DSML_INVOKE_OPEN_FW,
    DSML_INVOKE_OPEN_ASCII,
    DSML_INVOKE_CLOSE_FW,
    DSML_INVOKE_CLOSE_ASCII,
    DSML_PARAM_OPEN_FW,
    DSML_PARAM_OPEN_ASCII,
    DSML_PARAM_CLOSE_FW,
    DSML_PARAM_CLOSE_ASCII,
];

pub(super) const DSML_PARAM_CLOSERS: &[&str] = &[DSML_PARAM_CLOSE_FW, DSML_PARAM_CLOSE_ASCII];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsmlEnvelope {
    ToolCalls,
    FunctionCalls,
}

impl DsmlEnvelope {
    pub(super) const fn close_tokens(self) -> [&'static str; 2] {
        match self {
            Self::ToolCalls => [DSML_TOOL_CALLS_CLOSE_FW, DSML_TOOL_CALLS_CLOSE_ASCII],
            Self::FunctionCalls => [DSML_FUNC_CALLS_CLOSE_FW, DSML_FUNC_CALLS_CLOSE_ASCII],
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MarkdownCodeTracker {
    fence: usize,
    run: usize,
    saw_newline: bool,
}

impl MarkdownCodeTracker {
    pub(super) const fn new() -> Self {
        Self {
            fence: 0,
            run: 0,
            saw_newline: false,
        }
    }

    pub(super) fn advance(&mut self, text: &str) {
        for ch in text.chars() {
            if ch == '`' {
                self.run = self.run.saturating_add(1);
                self.saw_newline = false;
                continue;
            }
            self.settle_run();
            if ch == '\n' {
                if self.saw_newline && self.fence < 3 {
                    self.fence = 0;
                }
                self.saw_newline = true;
            } else if !ch.is_whitespace() {
                self.saw_newline = false;
            }
        }
    }

    fn settle_run(&mut self) {
        if self.run == 0 {
            return;
        }
        if self.fence == 0 {
            self.fence = self.run;
        } else if self.run == self.fence {
            self.fence = 0;
        }
        self.run = 0;
    }

    pub(super) const fn is_in_code(&self) -> bool {
        let effective = if self.run == 0 {
            self.fence
        } else if self.fence == 0 {
            self.run
        } else if self.run == self.fence {
            0
        } else {
            self.fence
        };
        effective > 0
    }
}

pub(super) struct TemplateMatch {
    pub(super) canonical: &'static str,
    pub(super) index: usize,
    pub(super) raw_len: usize,
}

pub(super) struct ParsedDsmlTag {
    pub(super) name: String,
    pub(super) string_attr: Option<bool>,
}

pub(super) fn parse_dsml_open_tag(
    raw_tag: &str,
    kind: &str,
) -> Result<ParsedDsmlTag, DialectError> {
    let inner = raw_tag
        .strip_prefix(&format!("<｜DSML｜{kind}"))
        .or_else(|| raw_tag.strip_prefix(&format!("<|DSML|{kind}")))
        .and_then(|rest| rest.strip_suffix('>'))
        .ok_or_else(|| DialectError::MalformedToolCall {
            dialect: DialectKind::DeepSeek,
            detail: format!("malformed DSML {kind} opening tag `{raw_tag}`"),
        })?;
    let mut rest = inner.trim();
    let mut name: Option<String> = None;
    let mut string_attr: Option<bool> = None;

    while !rest.is_empty() {
        let Some(eq_pos) = rest.find('=') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: format!("malformed attribute in DSML {kind} tag `{raw_tag}`"),
            });
        };
        let attr_key = rest.get(..eq_pos).unwrap_or_default().trim();
        let after_eq = rest
            .get(eq_pos.saturating_add(1)..)
            .unwrap_or_default()
            .trim_start();
        let Some(after_quote) = after_eq.strip_prefix('"') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: format!("DSML {kind} attribute `{attr_key}` must be double-quoted"),
            });
        };
        let Some((val, tail)) = after_quote.split_once('"') else {
            return Err(DialectError::MalformedToolCall {
                dialect: DialectKind::DeepSeek,
                detail: format!("unterminated DSML {kind} attribute `{attr_key}`"),
            });
        };
        match attr_key {
            "name" => {
                if name.is_some() {
                    return Err(DialectError::AmbiguousToolCall {
                        dialect: DialectKind::DeepSeek,
                        detail: format!("duplicate `name` attribute in DSML {kind} tag"),
                    });
                }
                if val.trim().is_empty() {
                    return Err(DialectError::MalformedToolCall {
                        dialect: DialectKind::DeepSeek,
                        detail: format!("empty `name` attribute in DSML {kind} tag"),
                    });
                }
                name = Some(val.to_owned());
            }
            "string" => {
                if string_attr.is_some() {
                    return Err(DialectError::AmbiguousToolCall {
                        dialect: DialectKind::DeepSeek,
                        detail: format!("duplicate `string` attribute in DSML {kind} tag"),
                    });
                }
                let parsed_bool = match val {
                    "true" => true,
                    "false" => false,
                    other => {
                        return Err(DialectError::MalformedToolCall {
                            dialect: DialectKind::DeepSeek,
                            detail: format!(
                                "invalid DSML `string` attribute `{other}`, expected `true` or `false`"
                            ),
                        });
                    }
                };
                string_attr = Some(parsed_bool);
            }
            other => {
                return Err(DialectError::AmbiguousToolCall {
                    dialect: DialectKind::DeepSeek,
                    detail: format!("unexpected attribute `{other}` on DSML {kind} tag"),
                });
            }
        }
        rest = tail.trim_start();
    }

    let Some(resolved_name) = name else {
        return Err(DialectError::MalformedToolCall {
            dialect: DialectKind::DeepSeek,
            detail: format!("missing required `name` attribute in DSML {kind} tag"),
        });
    };
    Ok(ParsedDsmlTag {
        name: resolved_name,
        string_attr,
    })
}

pub(super) fn find_earliest_outside_token(
    buf: &str,
    literals: &[&'static str],
    base_code: MarkdownCodeTracker,
) -> Option<TemplateMatch> {
    let literal = find_earliest_token(buf, literals).map(|(index, token)| TemplateMatch {
        canonical: token,
        index,
        raw_len: token.len(),
    });

    let mut search_from: usize = 0;
    let mut tracker = base_code;
    let mut tracked_pos: usize = 0;
    let mut template_candidate: Option<TemplateMatch> = None;
    while let Some(found) = find_any_template_token(buf, search_from) {
        if let Some(ref lit) = literal {
            if found.index >= lit.index {
                break;
            }
        }
        let raw_slice = buf
            .get(found.index..found.index.saturating_add(found.raw_len))
            .unwrap_or_default();
        let is_respelled = raw_slice != found.canonical;
        if is_respelled {
            if found.index > tracked_pos {
                tracker.advance(buf.get(tracked_pos..found.index).unwrap_or_default());
                tracked_pos = found.index;
            }
            if tracker.is_in_code() {
                search_from = found.index.saturating_add(found.raw_len);
                continue;
            }
        }
        template_candidate = Some(found);
        break;
    }

    match (template_candidate, literal) {
        (Some(tpl), Some(lit)) => {
            if tpl.index < lit.index {
                Some(tpl)
            } else {
                Some(lit)
            }
        }
        (Some(tpl), None) => Some(tpl),
        (None, Some(lit)) => Some(lit),
        (None, None) => None,
    }
}

pub(super) fn find_native_args_terminator_incremental(
    buf: &str,
    legacy: bool,
    base_tracker: IncrementalJsonDepthTracker,
) -> Option<TemplateMatch> {
    let mut probe = base_tracker;
    let mut probe_pos: usize = 0;
    let mut search_from: usize = 0;

    while let Some(candidate) = find_template_token(buf, &[DEEPSEEK_TOOL_CALL_END], search_from) {
        let end_pos = candidate.index.saturating_add(candidate.raw_len);
        let raw_slice = buf.get(candidate.index..end_pos).unwrap_or_default();
        if raw_slice == DEEPSEEK_TOOL_CALL_END {
            return Some(candidate);
        }
        if candidate.index > probe_pos {
            probe.advance(
                buf.get(probe_pos..candidate.index).unwrap_or_default(),
                legacy,
            );
            probe_pos = candidate.index;
        }
        if !probe.is_open(legacy) {
            return Some(candidate);
        }
        probe.advance(buf.get(probe_pos..end_pos).unwrap_or_default(), legacy);
        probe_pos = end_pos;
        search_from = end_pos;
    }
    None
}

pub(super) fn find_template_token(
    text: &str,
    allowed: &[&'static str],
    from: usize,
) -> Option<TemplateMatch> {
    let mut search_from = from;
    while let Some(found) = find_any_template_token(text, search_from) {
        if allowed.contains(&found.canonical) {
            return Some(found);
        }
        search_from = found.index.saturating_add(1);
    }
    None
}

fn find_any_template_token(text: &str, from: usize) -> Option<TemplateMatch> {
    let mut pos = from;
    while pos < text.len() {
        let rest = text.get(pos..)?;
        let rel = rest.find('<')?;
        let start = pos.checked_add(rel)?;
        let slice = text.get(start..)?;
        if let Some(found) = template_token_at_start(slice) {
            return Some(TemplateMatch {
                canonical: found.canonical,
                index: start,
                raw_len: found.raw_len,
            });
        }
        pos = start.checked_add(1)?;
    }
    None
}

pub(super) fn template_token_at_start(text: &str) -> Option<TemplateMatch> {
    if !text.starts_with('<') {
        return None;
    }
    let mut pos: usize = 1;
    let has_leading_bar = if text.get(pos..)?.starts_with(FULLWIDTH_BAR) {
        pos = pos.checked_add(FULLWIDTH_BAR.len())?;
        true
    } else {
        false
    };

    let mut normalized = String::new();
    let mut consumed: usize = 0;
    for (rel, ch) in text.get(pos..)?.char_indices() {
        if ch.is_ascii_alphabetic() {
            normalized.push(ch);
            consumed = rel.checked_add(ch.len_utf8())?;
        } else if ch == SENTENCEPIECE_SPACE || ch == '_' {
            normalized.push('_');
            consumed = rel.checked_add(ch.len_utf8())?;
        } else {
            consumed = rel;
            break;
        }
        if pos.saturating_add(consumed) >= MAX_TEMPLATE_TOKEN_BYTES {
            return None;
        }
    }
    if normalized.is_empty() {
        return None;
    }
    pos = pos.checked_add(consumed)?;

    let has_trailing_bar = if text.get(pos..)?.starts_with(FULLWIDTH_BAR) {
        pos = pos.checked_add(FULLWIDTH_BAR.len())?;
        true
    } else {
        false
    };

    if !has_leading_bar && !has_trailing_bar {
        return None;
    }
    if !text.get(pos..)?.starts_with('>') {
        return None;
    }
    let raw_len = pos.checked_add(1)?;
    let (_, canonical) = TEMPLATE_KEYS
        .iter()
        .find(|&&(key, _)| key == normalized.as_str())?;
    Some(TemplateMatch {
        canonical,
        index: 0,
        raw_len,
    })
}

pub(super) fn template_token_partial_len(text: &str) -> usize {
    let Some(start) = text.rfind('<') else {
        return 0;
    };
    let tail = text.get(start..).unwrap_or_default();
    if tail.len() >= MAX_TEMPLATE_TOKEN_BYTES {
        return 0;
    }
    let Some(after_lt) = tail.strip_prefix('<') else {
        return 0;
    };
    let rest = after_lt.strip_prefix(FULLWIDTH_BAR).unwrap_or(after_lt);
    let mut normalized = String::new();
    let mut trailing_bar = false;
    let mut chars = rest.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch.is_ascii_alphabetic() {
            normalized.push(ch);
        } else if ch == SENTENCEPIECE_SPACE || ch == '_' {
            normalized.push('_');
        } else if ch == '｜' && chars.peek().is_none() {
            trailing_bar = true;
        } else {
            return 0;
        }
    }
    let viable = if trailing_bar {
        TEMPLATE_KEYS
            .iter()
            .any(|&(key, _)| key == normalized.as_str())
    } else {
        TEMPLATE_KEYS
            .iter()
            .any(|&(key, _)| key.starts_with(normalized.as_str()))
    };
    if viable { tail.len() } else { 0 }
}
