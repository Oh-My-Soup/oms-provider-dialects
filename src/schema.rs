//! Tool schema hints, strict bounded JSON parsing, duplicate-key rejection, and tool-name
//! validation (`CS-34`, `CS-36`, `CS-37`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use oms_contracts::{ProviderCallId, ToolDescriptor};
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

use crate::{dialect::DialectKind, error::DialectError};

/// Maximum length in bytes of a validated tool name (`CS-37`).
pub const MAX_TOOL_NAME_BYTES: usize = 256;

/// Maximum depth inspected when classifying tool JSON schema property types.
const MAX_SCHEMA_WALK_DEPTH: usize = 8;

/// Argument schema classification for a single tool parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterTypeHint {
    /// Parameter schema is strictly `string` (ignoring `null`): preserve text verbatim.
    StringOnly,
    /// Parameter schema is explicitly non-string (e.g., `number`, `integer`, `boolean`, `array`, `object`).
    StrictJson,
    /// Parameter schema permits multiple types or is unconstrained: decode valid JSON, else text.
    Flexible,
}

/// Per-tool schema hints derived from [`ToolDescriptor`] definitions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolArgHints {
    /// Parameter names classified as strictly string-typed.
    pub string_args: BTreeSet<String>,
    /// Parameter names classified as strictly non-string JSON types.
    pub strict_json_args: BTreeSet<String>,
    /// Declared parameter names in deterministic order.
    pub parameter_order: Vec<String>,
}

impl ToolArgHints {
    /// Classify how an unquoted text parameter value for `key` should be decoded.
    pub fn hint_for(&self, key: &str) -> ParameterTypeHint {
        if self.string_args.contains(key) {
            ParameterTypeHint::StringOnly
        } else if self.strict_json_args.contains(key) {
            ParameterTypeHint::StrictJson
        } else {
            ParameterTypeHint::Flexible
        }
    }
}

/// Collection of schema hints and optional allow-listed tool names across a turn's tool catalog.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolSchemaHints {
    tools: BTreeMap<String, ToolArgHints>,
    catalog_configured: bool,
}

impl ToolSchemaHints {
    /// Create an unconfigured hint map (no known-tool allow-list enforced).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an explicitly empty tool catalog (forbids all tool calls when
    /// `enforce_known_tools` is enabled).
    pub const fn empty_catalog() -> Self {
        Self {
            tools: BTreeMap::new(),
            catalog_configured: true,
        }
    }

    /// Build [`ToolSchemaHints`] from a slice of [`ToolDescriptor`] definitions.
    ///
    /// Marks the catalog as configured even when `descriptors` is empty so zero-tool turns fail
    /// closed against unexpected tool calls.
    pub fn from_descriptors(descriptors: &[ToolDescriptor]) -> Self {
        let mut tools = BTreeMap::new();
        for descriptor in descriptors {
            let arg_hints = extract_arg_hints(&descriptor.input_schema_json);
            tools.insert(descriptor.tool_id.clone(), arg_hints);
        }
        Self {
            tools,
            catalog_configured: true,
        }
    }

    /// Returns `true` when no tool descriptors were registered.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Returns `true` when an explicit tool catalog (including an empty zero-tool catalog) was
    /// provided.
    pub const fn is_catalog_configured(&self) -> bool {
        self.catalog_configured
    }

    /// Returns `true` if `tool_name` is present in the registered catalog.
    pub fn contains_tool(&self, tool_name: &str) -> bool {
        self.tools.contains_key(tool_name)
    }

    /// Look up parameter hints for `tool_name`.
    pub fn for_tool(&self, tool_name: &str) -> Option<&ToolArgHints> {
        self.tools.get(tool_name)
    }

    /// Classify parameter `key` of `tool_name`.
    pub fn parameter_hint(&self, tool_name: &str, key: &str) -> ParameterTypeHint {
        self.tools
            .get(tool_name)
            .map_or(ParameterTypeHint::Flexible, |hints| hints.hint_for(key))
    }
}

fn extract_arg_hints(schema: &Value) -> ToolArgHints {
    let mut hints = ToolArgHints::default();
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return hints;
    };
    for (key, prop_schema) in properties {
        hints.parameter_order.push(key.clone());
        let mut types = BTreeSet::new();
        collect_schema_types(prop_schema, &mut types, 0);
        types.remove("null");
        if types.len() == 1 && types.contains("string") {
            hints.string_args.insert(key.clone());
        } else if !types.is_empty() && !types.contains("string") {
            hints.strict_json_args.insert(key.clone());
        }
    }
    hints
}

fn collect_schema_types(schema: &Value, out: &mut BTreeSet<&'static str>, depth: usize) {
    if depth > MAX_SCHEMA_WALK_DEPTH {
        return;
    }
    let Some(object) = schema.as_object() else {
        return;
    };
    if let Some(type_val) = object.get("type") {
        match type_val {
            Value::String(name) => {
                if let Some(kind) = canonical_schema_type(name) {
                    out.insert(kind);
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(kind) = item.as_str().and_then(canonical_schema_type) {
                        out.insert(kind);
                    }
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => {}
        }
    } else {
        if let Some(enum_items) = object.get("enum").and_then(Value::as_array) {
            for item in enum_items {
                out.insert(json_value_type(item));
            }
        }
        if let Some(const_val) = object.get("const") {
            out.insert(json_value_type(const_val));
        }
    }

    let Some(next_depth) = depth.checked_add(1) else {
        return;
    };
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = object.get(keyword).and_then(Value::as_array) {
            for branch in branches {
                collect_schema_types(branch, out, next_depth);
            }
        }
    }
}

fn canonical_schema_type(raw: &str) -> Option<&'static str> {
    match raw {
        "null" => Some("null"),
        "boolean" => Some("boolean"),
        "integer" => Some("integer"),
        "number" => Some("number"),
        "string" => Some("string"),
        "array" => Some("array"),
        "object" => Some("object"),
        _ => None,
    }
}

const fn json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Validate a tool name against length, syntax, control-character, and catalog rules.
pub fn validate_tool_name(
    dialect: DialectKind,
    raw_name: &str,
    hints: &ToolSchemaHints,
    enforce_known_tools: bool,
) -> Result<String, DialectError> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: raw_name.to_owned(),
            reason: "tool name must not be empty",
        });
    }
    if trimmed.len() > MAX_TOOL_NAME_BYTES {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: trimmed.chars().take(64).collect(),
            reason: "tool name exceeds maximum byte length",
        });
    }
    if trimmed
        .bytes()
        .any(|byte| byte < 0x20 || byte == 0x7F || byte.is_ascii_whitespace())
    {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: trimmed.to_owned(),
            reason: "tool name must not contain control characters or whitespace",
        });
    }
    let Some(&first) = trimmed.as_bytes().first() else {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: raw_name.to_owned(),
            reason: "tool name must not be empty",
        });
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: trimmed.to_owned(),
            reason: "tool name must start with an ASCII letter or underscore",
        });
    }
    if !trimmed.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':' | b'/')
    }) {
        return Err(DialectError::InvalidToolName {
            dialect,
            name: trimmed.to_owned(),
            reason: "tool name contains disallowed punctuation",
        });
    }
    if enforce_known_tools && hints.is_catalog_configured() && !hints.contains_tool(trimmed) {
        return Err(DialectError::UnknownTool {
            dialect,
            name: trimmed.to_owned(),
        });
    }
    Ok(trimmed.to_owned())
}

/// Strict bounds enforced during JSON decoding (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonParseLimits {
    /// Maximum allowed nesting depth of JSON objects and arrays.
    pub max_depth: usize,
    /// Maximum allowed total JSON nodes (scalars, keys, objects, arrays).
    pub max_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrictJsonFault {
    DepthExceeded,
    NodeLimitExceeded,
    DuplicateKey,
}

struct StrictBudget {
    max_depth: usize,
    max_nodes: usize,
    nodes_used: usize,
    fault: Option<StrictJsonFault>,
}

impl StrictBudget {
    const fn new(limits: JsonParseLimits) -> Self {
        Self {
            max_depth: limits.max_depth,
            max_nodes: limits.max_nodes,
            nodes_used: 0,
            fault: None,
        }
    }

    fn count_node<E: de::Error>(&mut self) -> Result<(), E> {
        let Some(next) = self.nodes_used.checked_add(1) else {
            self.fault = Some(StrictJsonFault::NodeLimitExceeded);
            return Err(E::custom("json node budget overflow"));
        };
        if next > self.max_nodes {
            self.fault = Some(StrictJsonFault::NodeLimitExceeded);
            return Err(E::custom("json node budget exceeded"));
        }
        self.nodes_used = next;
        Ok(())
    }

    fn enter_nested<E: de::Error>(&mut self, depth: usize) -> Result<usize, E> {
        let Some(next) = depth.checked_add(1) else {
            self.fault = Some(StrictJsonFault::DepthExceeded);
            return Err(E::custom("json depth overflow"));
        };
        if next > self.max_depth {
            self.fault = Some(StrictJsonFault::DepthExceeded);
            return Err(E::custom("json depth limit exceeded"));
        }
        Ok(next)
    }
}

struct StrictValueSeed<'budget> {
    budget: &'budget mut StrictBudget,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for StrictValueSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        self.budget.count_node::<D::Error>()?;
        deserializer.deserialize_any(StrictValueVisitor {
            budget: self.budget,
            depth: self.depth,
        })
    }
}

struct StrictValueVisitor<'budget> {
    budget: &'budget mut StrictBudget,
    depth: usize,
}

impl<'de> Visitor<'de> for StrictValueVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid bounded JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Value::from(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Value::from(v))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite floating point value"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let next_depth = self.budget.enter_nested::<A::Error>(self.depth)?;
        let mut items = Vec::new();
        while let Some(elem) = seq.next_element_seed(StrictValueSeed {
            budget: self.budget,
            depth: next_depth,
        })? {
            items.push(elem);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let next_depth = self.budget.enter_nested::<A::Error>(self.depth)?;
        let mut entries = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if entries.contains_key(&key) {
                self.budget.fault = Some(StrictJsonFault::DuplicateKey);
                return Err(de::Error::custom(format!(
                    "duplicate JSON object key `{key}`"
                )));
            }
            let val = map.next_value_seed(StrictValueSeed {
                budget: self.budget,
                depth: next_depth,
            })?;
            entries.insert(key, val);
        }
        Ok(Value::Object(entries))
    }
}

/// Parse a strict, bounded JSON value rejecting duplicate keys and trailing tokens.
pub fn parse_strict_json_value(
    dialect: DialectKind,
    tool_name: &str,
    raw: &str,
    limits: JsonParseLimits,
) -> Result<Value, DialectError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DialectError::MalformedToolArguments {
            dialect,
            tool_name: tool_name.to_owned(),
            detail: "empty JSON payload".to_owned(),
        });
    }
    let mut budget = StrictBudget::new(limits);
    let mut deserializer = serde_json::Deserializer::from_str(trimmed);
    let parsed = StrictValueSeed {
        budget: &mut budget,
        depth: 0,
    }
    .deserialize(&mut deserializer);

    match parsed {
        Ok(value) => {
            if let Err(trailing) = deserializer.end() {
                return Err(DialectError::AmbiguousToolCall {
                    dialect,
                    detail: format!("trailing data after JSON value for `{tool_name}`: {trailing}"),
                });
            }
            Ok(value)
        }
        Err(error) => match budget.fault {
            Some(StrictJsonFault::DepthExceeded) => Err(DialectError::JsonLimitExceeded {
                dialect,
                context: "nesting depth",
                limit: limits.max_depth,
            }),
            Some(StrictJsonFault::NodeLimitExceeded) => Err(DialectError::JsonLimitExceeded {
                dialect,
                context: "node count",
                limit: limits.max_nodes,
            }),
            Some(StrictJsonFault::DuplicateKey) => Err(DialectError::AmbiguousToolCall {
                dialect,
                detail: error.to_string(),
            }),
            None => Err(DialectError::MalformedToolArguments {
                dialect,
                tool_name: tool_name.to_owned(),
                detail: error.to_string(),
            }),
        },
    }
}

/// Parse a tool call argument payload into a JSON object (`{}` if `raw.trim().is_empty()`).
pub fn parse_strict_arguments_object(
    dialect: DialectKind,
    tool_name: &str,
    raw: &str,
    limits: JsonParseLimits,
) -> Result<Value, DialectError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let value = parse_strict_json_value(dialect, tool_name, trimmed, limits)?;
    if !value.is_object() {
        return Err(DialectError::MalformedToolArguments {
            dialect,
            tool_name: tool_name.to_owned(),
            detail: format!(
                "expected JSON object arguments, got {}",
                json_value_type(&value)
            ),
        });
    }
    Ok(value)
}

/// Decoded Hermes/Qwen JSON tool-call envelope `{ "name": ..., "arguments": {...}, "id"?: ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedJsonCallEnvelope {
    pub tool_name: String,
    pub arguments: Value,
    pub native_call_id: Option<ProviderCallId>,
}

/// Parse a strict Hermes/Qwen `<tool_call>` JSON object envelope fail closed.
pub fn parse_hermes_json_envelope(
    dialect: DialectKind,
    raw_body: &str,
    hints: &ToolSchemaHints,
    enforce_known_tools: bool,
    limits: JsonParseLimits,
) -> Result<ParsedJsonCallEnvelope, DialectError> {
    let value = parse_strict_json_value(dialect, "<tool_call>", raw_body, limits).map_err(
        |err| match err {
            DialectError::MalformedToolArguments { detail, .. } => {
                DialectError::MalformedToolCall { dialect, detail }
            }
            other => other,
        },
    )?;
    let Some(mut map) = value.as_object().cloned() else {
        return Err(DialectError::MalformedToolCall {
            dialect,
            detail: "tool_call body must be a JSON object".to_owned(),
        });
    };

    for key in map.keys() {
        if !matches!(key.as_str(), "name" | "arguments" | "id") {
            return Err(DialectError::AmbiguousToolCall {
                dialect,
                detail: format!("unexpected top-level field `{key}` in tool_call JSON object"),
            });
        }
    }

    let raw_name = match map.remove("name") {
        Some(Value::String(name)) => name,
        Some(_) => {
            return Err(DialectError::MalformedToolCall {
                dialect,
                detail: "`name` field must be a JSON string".to_owned(),
            });
        }
        None => {
            return Err(DialectError::MalformedToolCall {
                dialect,
                detail: "missing required `name` field in tool_call JSON object".to_owned(),
            });
        }
    };
    let tool_name = validate_tool_name(dialect, &raw_name, hints, enforce_known_tools)?;

    let arguments = match map.remove("arguments") {
        None => Value::Object(Map::new()),
        Some(Value::Object(obj)) => Value::Object(obj),
        Some(other) => {
            return Err(DialectError::MalformedToolArguments {
                dialect,
                tool_name,
                detail: format!(
                    "`arguments` must be a JSON object, got {}",
                    json_value_type(&other)
                ),
            });
        }
    };

    let native_call_id = match map.remove("id") {
        None => None,
        Some(Value::String(raw_id)) => {
            let trimmed_id = raw_id.trim();
            if trimmed_id.is_empty() {
                return Err(DialectError::MalformedToolCall {
                    dialect,
                    detail: "`id` field must not be empty when present".to_owned(),
                });
            }
            let parsed_id = ProviderCallId::new(trimmed_id).map_err(|source| {
                DialectError::InvalidNativeCallId {
                    dialect,
                    native_id: trimmed_id.to_owned(),
                    source,
                }
            })?;
            Some(parsed_id)
        }
        Some(_) => {
            return Err(DialectError::MalformedToolCall {
                dialect,
                detail: "`id` field must be a JSON string when present".to_owned(),
            });
        }
    };

    Ok(ParsedJsonCallEnvelope {
        tool_name,
        arguments,
        native_call_id,
    })
}

/// Coerce an unquoted text parameter value (GLM / Qwen XML / DSML) according to schema hints.
pub fn coerce_text_argument(
    dialect: DialectKind,
    tool_name: &str,
    key: &str,
    raw: &str,
    hint: ParameterTypeHint,
    limits: JsonParseLimits,
) -> Result<Value, DialectError> {
    match hint {
        ParameterTypeHint::StringOnly => Ok(Value::String(raw.to_owned())),
        ParameterTypeHint::StrictJson => parse_strict_json_value(dialect, tool_name, raw, limits)
            .map_err(|err| match err {
                DialectError::JsonLimitExceeded { .. } | DialectError::AmbiguousToolCall { .. } => {
                    err
                }
                DialectError::MalformedToolArguments { detail, .. } => {
                    DialectError::MalformedToolArguments {
                        dialect,
                        tool_name: tool_name.to_owned(),
                        detail: format!("parameter `{key}` expected valid JSON: {detail}"),
                    }
                }
                other => other,
            }),
        ParameterTypeHint::Flexible => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Value::String(String::new()));
            }
            match parse_strict_json_value(dialect, tool_name, trimmed, limits) {
                Ok(parsed) => Ok(parsed),
                Err(
                    err @ (DialectError::JsonLimitExceeded { .. }
                    | DialectError::AmbiguousToolCall { .. }),
                ) => Err(err),
                Err(_) => Ok(Value::String(raw.to_owned())),
            }
        }
    }
}
