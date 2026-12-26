//! Dialect enumeration, prompt format guides, and metadata for all six supported non-native
//! text tool-calling dialects.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::DialectError;

/// Shared outer prompt template instructing models to emit in-band text tool calls.
pub const SHARED_TOOL_PROMPT_HEADER: &str = "\
# Tools

You may call one or more functions to assist with the user query.
Tool calls are emitted as text using the exact syntax below, not as native provider tool messages.

Available functions are listed inside `<tools></tools>` as one JSON object per line:

<tools>";

/// Closing fence separating the tool catalog from the dialect-specific format guide.
pub const SHARED_TOOL_PROMPT_MID: &str = "</tools>";

/// Format guide for [`DialectKind::Hermes`].
pub const HERMES_FORMAT_GUIDE: &str = "\
## Format guide

Emit each call as a `<tool_call>` block wrapping a single-line JSON object with `name` and `arguments`:

```text
<tool_call>
{\"name\":\"function_name\",\"arguments\":{\"arg\":\"value\"}}
</tool_call>
```

Results arrive later as `<tool_response>` blocks:

```text
<tool_response>
verbatim tool result
</tool_response>
```

## Rules

- `name` MUST match a listed function; `arguments` is a JSON object, never a stringified JSON.
- Argument string values use only normal JSON string escaping (`\\\"`, `\\\\`, `\\n`); never HTML-escape their contents.
- Emit multiple calls as consecutive `<tool_call>` blocks; keep any prose outside them.
- Read each `<tool_response>` in call order. NEVER emit `<tool_response>` yourself.";

/// Format guide for [`DialectKind::DeepSeek`].
pub const DEEPSEEK_FORMAT_GUIDE: &str = "\
## Format guide

A tool call wraps the function name, a separator, and one JSON object of arguments in fixed tokens:

```text
<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>tool_name<｜tool▁sep｜>{\"arg\":\"value\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>
```

Results arrive as output tokens:

```text
<｜tool▁output▁begin｜>verbatim tool result<｜tool▁output▁end｜>
```

## Rules

- Use `｜` (U+FF5C) and `▁` (U+2581) exactly.
- Tool name MUST match an available function; arguments are one valid JSON object.
- Multiple calls chain `<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>` directly without separators.
- Private reasoning, when needed, goes in `<think>...</think>` before the tokens.
- Read each output token in call order. NEVER emit output tokens yourself.";

/// Format guide for [`DialectKind::Qwen`].
pub const QWEN_FORMAT_GUIDE: &str = "\
## Format guide

Emit each tool call as one `<tool_call>` block wrapping a single-line JSON object with `name` and a nested `arguments` object:

```text
<tool_call>
{\"name\":\"function_name\",\"arguments\":{\"arg\":\"value\"}}
</tool_call>
```

Do any private reasoning in `<think>...</think>` before your tool calls.

Tool results arrive later in a user turn:

```text
<tool_response>
verbatim tool result
</tool_response>
```

## Rules

- `name` MUST match a listed function; `arguments` is a JSON object, never a JSON string.
- Multiple calls are consecutive `<tool_call>...</tool_call>` blocks; keep prose outside them.
- NEVER put tool calls inside `<think>`.
- Read each `<tool_response>` in call order. NEVER emit `<tool_response>` yourself.";

/// Format guide for [`DialectKind::Kimi`].
pub const KIMI_FORMAT_GUIDE: &str = "\
## Format guide

Emit every call of a turn inside one section. Each call has an id of the form `functions.NAME:INDEX` followed by one JSON arguments object:

```text
<|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:INDEX<|tool_call_argument_begin|>{\"arg\":\"value\"}<|tool_call_end|><|tool_calls_section_end|>
```

Tool results arrive later as turns whose body starts with `## Return of functions.NAME:INDEX`:

```text
<|im_system|>NAME<|im_middle|>## Return of functions.NAME:INDEX
verbatim tool result<|im_end|>
```

## Rules

- `NAME` MUST match a listed function exactly.
- Arguments MUST be one JSON object with double-quoted keys.
- Multiple calls are consecutive `<|tool_call_begin|>...<|tool_call_end|>` blocks in the same section; `INDEX` increments from `0`.
- Private reasoning goes in `<think>...</think>` before the tool-call section.
- Read each result turn in call order. NEVER emit result turns yourself.";

/// Format guide for [`DialectKind::Glm`].
pub const GLM_FORMAT_GUIDE: &str = "\
## Format guide

Emit each call as a `<tool_call>` block. The function name goes on the same line as the opening tag, followed by one `<arg_key>`/`<arg_value>` pair per argument, closed by `</tool_call>`:

```text
<tool_call>get_weather
<arg_key>location</arg_key>
<arg_value>Beijing</arg_value>
<arg_key>days</arg_key>
<arg_value>3</arg_value>
</tool_call>
```

Tool results return in an observation block:

```text
<observation>
<tool_response>
verbatim tool result
</tool_response>
</observation>
```

## Rules

- The name after `<tool_call>` must match a listed function and sit on the same line.
- Emit one `<arg_key>name</arg_key>` + `<arg_value>value</arg_value>` pair per argument.
- String values are raw literal text and must not be HTML-escaped; non-string values are valid JSON.
- Multiple calls are consecutive `<tool_call>...</tool_call>` blocks.
- Private reasoning goes in `<think>...</think>`; NEVER put tool calls inside `<think>`.
- Read each `<tool_response>` in call order. NEVER emit `<tool_response>` yourself.";

/// Format guide for [`DialectKind::Harmony`].
pub const HARMONY_FORMAT_GUIDE: &str = "\
## Format guide

Each function call is one assistant message on the `commentary` channel addressed to the function:

```text
<|start|>assistant<|channel|>commentary to=functions.function_name<|message|>{\"arg\":\"value\"}<|call|>
```

Put private reasoning in an `analysis` message:

```text
<|start|>assistant<|channel|>analysis<|message|>private reasoning<|end|>
```

Tool results arrive as messages authored by the function, addressed back to the assistant:

```text
<|start|>functions.function_name to=assistant<|channel|>commentary<|message|>verbatim tool result<|end|>
```

## Rules

- Recipient is `functions.` + a listed function name.
- Body is one JSON object matching the schema.
- Multiple calls are consecutive call messages.
- NEVER put tool calls in `analysis`.
- Read each tool-result message in call order. NEVER emit tool-result messages yourself.";

/// Supported non-native text tool-calling dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialectKind {
    /// Hermes `<tool_call>{"name":...,"arguments":{...}}</tool_call>` JSON format.
    Hermes,
    /// `DeepSeek` native `<｜tool▁calls▁begin｜>...` and `<｜DSML｜tool_calls>...` formats.
    DeepSeek,
    /// Qwen3 JSON `<tool_call>`, Qwen-Coder `<function=...><parameter=...>`, and `<tool_calls>` XML.
    Qwen,
    /// Kimi `<|tool_calls_section_begin|><|tool_call_begin|>functions.name:0<|tool_call_argument_begin|>...`.
    Kimi,
    /// GLM `<tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
    Glm,
    /// Harmony `<|start|>assistant<|channel|>commentary to=functions.name<|message|>...<|call|>`.
    Harmony,
}

impl DialectKind {
    /// Every supported [`DialectKind`] in canonical order.
    pub const ALL: &[Self] = &[
        Self::Hermes,
        Self::DeepSeek,
        Self::Qwen,
        Self::Kimi,
        Self::Glm,
        Self::Harmony,
    ];

    /// Canonical lowercase wire identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hermes => "hermes",
            Self::DeepSeek => "deepseek",
            Self::Qwen => "qwen",
            Self::Kimi => "kimi",
            Self::Glm => "glm",
            Self::Harmony => "harmony",
        }
    }

    /// Format guide markdown snippet injected into system prompts for this dialect.
    pub const fn format_guide(self) -> &'static str {
        match self {
            Self::Hermes => HERMES_FORMAT_GUIDE,
            Self::DeepSeek => DEEPSEEK_FORMAT_GUIDE,
            Self::Qwen => QWEN_FORMAT_GUIDE,
            Self::Kimi => KIMI_FORMAT_GUIDE,
            Self::Glm => GLM_FORMAT_GUIDE,
            Self::Harmony => HARMONY_FORMAT_GUIDE,
        }
    }

    /// Minimum lookahead buffer size (in bytes) required to safely detect split control tags
    /// for this dialect.
    pub const fn min_lookahead_bytes(self) -> usize {
        match self {
            Self::DeepSeek => 64,
            Self::Kimi => 40,
            Self::Harmony => 32,
            Self::Hermes | Self::Qwen | Self::Glm => 24,
        }
    }

    /// Whether this dialect carries native provider call identifiers inside its text wire format.
    pub const fn has_native_call_ids(self) -> bool {
        matches!(self, Self::Kimi)
    }
}

impl fmt::Display for DialectKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for DialectKind {
    type Err = DialectError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let normalized = raw.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "hermes" => Ok(Self::Hermes),
            "deepseek" | "dsml" => Ok(Self::DeepSeek),
            "qwen" | "qwen3" | "qwen-xml" | "qwen_xml" => Ok(Self::Qwen),
            "kimi" => Ok(Self::Kimi),
            "glm" => Ok(Self::Glm),
            "harmony" => Ok(Self::Harmony),
            _ => Err(DialectError::InvalidConfig {
                field: "dialect",
                reason: format!("unknown dialect `{raw}`"),
            }),
        }
    }
}

/// Output style when rendering [`DialectKind::Qwen`] tool calls in prompts and transcripts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenRenderStyle {
    /// Standard Qwen3 `<tool_call>\n{"name":...,"arguments":{...}}\n</tool_call>` JSON blocks.
    #[default]
    Json,
    /// Qwen-Coder XML `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`.
    XmlFunction,
}
