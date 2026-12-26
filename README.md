# oms-provider-dialects

Streaming non-native text tool-calling dialect scanners, prompt adapters, provider wrappers, and runtime thinking capability probing for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Supported Dialects

`DialectKind` supports six text tool-calling dialects:

| Dialect | Tool Call Syntax | Reasoning Syntax |
| --- | --- | --- |
| `Hermes` | `<tool_call>{"name":...,"arguments":{...}}</tool_call>` | `<think>...</think>` |
| `DeepSeek` | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>name<｜tool▁sep｜>{...}<｜tool▁call▁end｜><｜tool▁calls▁end｜>` and `<｜DSML｜tool_calls>...` / `<\|DSML\|tool_calls>...` | `<think>...</think>` |
| `Qwen` | `<tool_call>{"name":...,"arguments":{...}}</tool_call>`, `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`, and `<tool_calls><name k="v" /></tool_calls>` | `<think>...</think>` |
| `Kimi` | `<\|tool_calls_section_begin\|><\|tool_call_begin\|>functions.name:0<\|tool_call_argument_begin\|>{...}<\|tool_call_end\|><\|tool_calls_section_end\|>` | `<think>...</think>` |
| `Glm` | `<tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>` | `<think>...</think>` |
| `Harmony` | `<\|start\|>assistant<\|channel\|>commentary to=functions.name<\|message\|>{...}<\|call\|>` | `<\|start\|>assistant<\|channel\|>analysis<\|message\|>...<\|end\|>` |

## Core APIs

- **`DialectKind`**: Enumerates all six supported dialects with string parsing (`FromStr`), canonical identifiers, and metadata helpers.
- **`DialectStreamScanner`**: Bounded-lookahead (`CS-37`), UTF-8 boundary-safe streaming scanner (`feed` and raw-byte `feed_bytes` + `finish`) assigning unique checked `LogicalCallId`s (`oms_provider_support::LogicalCallIdAllocator`), validating native call IDs (`B4`), and rejecting malformed, unterminated, duplicate, or fabricated batches fail closed (`CS-34`).
- **`DialectPromptAdapter`**: Renders tool catalogs, dialect format guides, assistant tool calls, canonical tool outcomes, thinking blocks, demoted thinking, full transcripts, and adapts `ProviderRequestPlan`s for non-native tool transport.
- **`DialectProviderAdapter<P: oms_sdk::Provider>`**: Wraps any `oms_sdk::Provider` to inject dialect tool prompts and atomically parse and validate in-band tool call batches from streamed assistant text.
- **`ThinkingProber`**: Runtime thinking capability prober supporting both `oms_sdk::Provider` and DNS-pinned `oms_sdk::HttpCredentialBroker::execute_http_pinned` with hardcoded `RedirectPolicy::DenyAll`, bounded timeouts, bounded response byte caps, and bounded in-memory caching.

## Security Guarantees

- `#![forbid(unsafe_code)]` across the entire crate.
- Strict `CS-29` dependency boundary: depends only on `oms-contracts`, `oms-sdk`, and `oms-provider-support` (zero dependency on `oms-engine` or sibling provider repositories).
- Checked arithmetic on call IDs, buffer caps, call counts, JSON nesting depth, and node budgets.
- Fail-closed rejection of unterminated tool blocks, duplicate JSON or XML parameter keys, duplicate native call IDs, unknown tools (when tool descriptors are configured), fabricated tool results, and ambiguous mixed native/in-band tool batches.
- DNS-pinned HTTP probing with `RedirectPolicy::DenyAll`, opaque `SecretHandleId` credentials, redacted `Debug` formatting, and hard response size & timeout caps.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` next to this repository.

```bash
cargo test --workspace --all-features
```

## License

[MIT](LICENSE)
