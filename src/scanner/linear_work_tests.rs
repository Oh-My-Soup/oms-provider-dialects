//! Deterministic linear-work regression tests verifying that 1-byte streaming feeds inspect
//! and copy `O(N)` bytes across every dialect, sub-format, header state, and adversarial
//! partial-tag overlap pattern.

use serde_json::json;

use super::{DialectScanEvent, DialectStreamScanner, ScannerConfig, incremental::ScanWorkStats};
use crate::dialect::DialectKind;

fn stream_one_byte_at_a_time(
    dialect: DialectKind,
    config: ScannerConfig,
    payload: &str,
) -> (Vec<DialectScanEvent>, ScanWorkStats) {
    let mut scanner = DialectStreamScanner::new(dialect, config).unwrap();
    let mut all_events = Vec::new();
    for byte in payload.as_bytes() {
        let events = scanner.feed_bytes(std::slice::from_ref(byte)).unwrap();
        all_events.extend(events);
    }
    let tail = scanner.finish().unwrap();
    all_events.extend(tail);
    let stats = scanner.work_stats();
    (all_events, stats)
}

fn completed_calls(events: &[DialectScanEvent]) -> Vec<&oms_contracts::ToolCallSpec> {
    events
        .iter()
        .filter_map(|event| match event {
            DialectScanEvent::ToolCallCompleted { call, .. } => Some(call),
            _ => None,
        })
        .collect()
}

fn assert_linear_work(
    label: &str,
    small_len: usize,
    small_stats: ScanWorkStats,
    large_len: usize,
    large_stats: ScanWorkStats,
    max_scan_factor: usize,
    max_copy_factor: usize,
) {
    assert!(
        large_stats.bytes_scanned <= large_len.saturating_mul(max_scan_factor),
        "{label}: scanned bytes exceeded linear ceiling ({} > {} * {large_len})",
        large_stats.bytes_scanned,
        max_scan_factor
    );
    assert!(
        large_stats.bytes_copied <= large_len.saturating_mul(max_copy_factor),
        "{label}: copied bytes exceeded linear ceiling ({} > {} * {large_len})",
        large_stats.bytes_copied,
        max_copy_factor
    );

    // At 8x input growth, O(N^2) increases per-byte work by ~8x; O(N) stays <= 1.25x.
    let lhs_scan = (large_stats.bytes_scanned as u128)
        .saturating_mul(small_len as u128)
        .saturating_mul(4);
    let rhs_scan = (small_stats.bytes_scanned as u128)
        .saturating_mul(large_len as u128)
        .saturating_mul(5);
    assert!(
        lhs_scan <= rhs_scan,
        "{label}: bytes_scanned scaled super-linearly: small=({small_len}B -> {} scanned), large=({large_len}B -> {} scanned)",
        small_stats.bytes_scanned,
        large_stats.bytes_scanned
    );

    let lhs_copy = (large_stats.bytes_copied as u128)
        .saturating_mul(small_len as u128)
        .saturating_mul(4);
    let rhs_copy = (small_stats.bytes_copied as u128)
        .saturating_mul(large_len as u128)
        .saturating_mul(5);
    assert!(
        lhs_copy <= rhs_copy,
        "{label}: bytes_copied scaled super-linearly: small=({small_len}B -> {} copied), large=({large_len}B -> {} copied)",
        small_stats.bytes_copied,
        large_stats.bytes_copied
    );
}

fn build_json_string_filler(target_bytes: usize, decoy: &str) -> String {
    let unit = format!("abc\\\"{decoy}\\\\xyz0123456789");
    let repeats = target_bytes.div_ceil(unit.len());
    unit.repeat(repeats)
}

fn build_plain_filler(target_bytes: usize, decoy: &str) -> String {
    let unit = format!("plain_{decoy}_chunk_0123456789");
    let repeats = target_bytes.div_ceil(unit.len());
    unit.repeat(repeats)
}

#[test]
fn hermes_one_byte_streaming_work_scales_linearly() {
    let small_filler = build_json_string_filler(4_096, "</tool_call>");
    let large_filler = build_json_string_filler(32_768, "</tool_call>");
    let small_payload = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"raw_code\":\"{small_filler}\"}}}}</tool_call>"
    );
    let large_payload = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"raw_code\":\"{large_filler}\"}}}}</tool_call>"
    );

    let (small_events, small_stats) =
        stream_one_byte_at_a_time(DialectKind::Hermes, ScannerConfig::new(), &small_payload);
    let (large_events, large_stats) =
        stream_one_byte_at_a_time(DialectKind::Hermes, ScannerConfig::new(), &large_payload);

    assert_eq!(completed_calls(&small_events).len(), 1);
    assert_eq!(completed_calls(&large_events).len(), 1);
    assert_eq!(completed_calls(&large_events)[0].tool_name, "read_file");
    assert_linear_work(
        "hermes_json_body",
        small_payload.len(),
        small_stats,
        large_payload.len(),
        large_stats,
        6,
        6,
    );

    // Pathological leading whitespace + arguments-before-name must also stay linear in name probe.
    let ws_small = format!(
        "<tool_call>{}{{\"arguments\":{{\"x\":\"{}\"}},\"name\":\"read_file\"}}</tool_call>",
        " ".repeat(2_048),
        "a".repeat(2_048)
    );
    let ws_large = format!(
        "<tool_call>{}{{\"arguments\":{{\"x\":\"{}\"}},\"name\":\"read_file\"}}</tool_call>",
        " ".repeat(16_384),
        "a".repeat(16_384)
    );
    let (ws_small_events, ws_small_stats) =
        stream_one_byte_at_a_time(DialectKind::Hermes, ScannerConfig::new(), &ws_small);
    let (ws_large_events, ws_large_stats) =
        stream_one_byte_at_a_time(DialectKind::Hermes, ScannerConfig::new(), &ws_large);
    assert_eq!(completed_calls(&ws_small_events).len(), 1);
    assert_eq!(completed_calls(&ws_large_events).len(), 1);
    assert_linear_work(
        "hermes_leading_ws_args_first",
        ws_small.len(),
        ws_small_stats,
        ws_large.len(),
        ws_large_stats,
        6,
        6,
    );
}

#[test]
fn deepseek_native_legacy_and_dsml_one_byte_work_scales_linearly() {
    // 1. DeepSeek native args containing re-spelled close token inside JSON string.
    let small_native_filler = build_json_string_filler(4_096, "<｜tool_call_end｜>");
    let large_native_filler = build_json_string_filler(32_768, "<｜tool_call_end｜>");
    let small_native = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{{\"raw_code\":\"{small_native_filler}\"}}<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let large_native = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{{\"raw_code\":\"{large_native_filler}\"}}<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let (small_events, small_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &small_native);
    let (large_events, large_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &large_native);
    assert_eq!(completed_calls(&small_events).len(), 1);
    assert_eq!(completed_calls(&large_events).len(), 1);
    assert_linear_work(
        "deepseek_native_args",
        small_native.len(),
        small_stats,
        large_native.len(),
        large_stats,
        16,
        8,
    );

    // 2. DeepSeek legacy fenced args containing embedded triple backticks and re-spelled tokens.
    let small_legacy_filler = build_json_string_filler(4_096, "```<｜tool_call_end｜>");
    let large_legacy_filler = build_json_string_filler(32_768, "```<｜tool_call_end｜>");
    let small_legacy = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{{\"raw_code\":\"{small_legacy_filler}\"}}\n```<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let large_legacy = format!(
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{{\"raw_code\":\"{large_legacy_filler}\"}}\n```<｜tool_call_end｜><｜tool▁calls▁end｜>"
    );
    let (small_leg_ev, small_leg_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &small_legacy);
    let (large_leg_ev, large_leg_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &large_legacy);
    assert_eq!(completed_calls(&small_leg_ev).len(), 1);
    assert_eq!(completed_calls(&large_leg_ev).len(), 1);
    assert_linear_work(
        "deepseek_legacy_args",
        small_legacy.len(),
        small_leg_stats,
        large_legacy.len(),
        large_leg_stats,
        16,
        8,
    );

    // 3. DeepSeek DSML streaming parameter body.
    let small_dsml_val = build_plain_filler(4_096, "</｜DSML｜param");
    let large_dsml_val = build_plain_filler(32_768, "</｜DSML｜param");
    let small_dsml = format!(
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read_file\"><｜DSML｜parameter name=\"raw_code\" string=\"true\">{small_dsml_val}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let large_dsml = format!(
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read_file\"><｜DSML｜parameter name=\"raw_code\" string=\"true\">{large_dsml_val}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let (small_dsml_ev, small_dsml_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &small_dsml);
    let (large_dsml_ev, large_dsml_stats) =
        stream_one_byte_at_a_time(DialectKind::DeepSeek, ScannerConfig::new(), &large_dsml);
    assert_eq!(completed_calls(&small_dsml_ev).len(), 1);
    assert_eq!(completed_calls(&large_dsml_ev).len(), 1);
    assert_linear_work(
        "deepseek_dsml_param",
        small_dsml.len(),
        small_dsml_stats,
        large_dsml.len(),
        large_dsml_stats,
        16,
        8,
    );
}

#[test]
fn qwen_json_function_and_plural_xml_one_byte_work_scales_linearly() {
    // 1. Qwen singular JSON body.
    let small_json_filler = build_json_string_filler(4_096, "</tool_call>");
    let large_json_filler = build_json_string_filler(32_768, "</tool_call>");
    let small_json = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"raw_code\":\"{small_json_filler}\"}}}}</tool_call>"
    );
    let large_json = format!(
        "<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"raw_code\":\"{large_json_filler}\"}}}}</tool_call>"
    );
    let (small_ev, small_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &small_json);
    let (large_ev, large_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &large_json);
    assert_eq!(completed_calls(&small_ev).len(), 1);
    assert_eq!(completed_calls(&large_ev).len(), 1);
    assert_linear_work(
        "qwen_json_body",
        small_json.len(),
        small_stats,
        large_json.len(),
        large_stats,
        6,
        6,
    );

    // 2. Qwen XML function body with partial </tool_cal decoys.
    let small_xml_val = build_plain_filler(4_096, "</tool_cal");
    let large_xml_val = build_plain_filler(32_768, "</tool_cal");
    let small_fn = format!(
        "<tool_call><function=read_file><parameter=raw_code>{small_xml_val}</parameter></function></tool_call>"
    );
    let large_fn = format!(
        "<tool_call><function=read_file><parameter=raw_code>{large_xml_val}</parameter></function></tool_call>"
    );
    let (small_fn_ev, small_fn_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &small_fn);
    let (large_fn_ev, large_fn_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &large_fn);
    assert_eq!(completed_calls(&small_fn_ev).len(), 1);
    assert_eq!(completed_calls(&large_fn_ev).len(), 1);
    assert_linear_work(
        "qwen_function_xml",
        small_fn.len(),
        small_fn_stats,
        large_fn.len(),
        large_fn_stats,
        12,
        8,
    );

    // 3. Qwen plural <tool_calls> self-closing XML with partial </tool_calls decoys.
    let small_plural_val = build_plain_filler(4_096, "</tool_call");
    let large_plural_val = build_plain_filler(32_768, "</tool_call");
    let small_plural =
        format!("<tool_calls><read_file path=\"{small_plural_val}\" /></tool_calls>");
    let large_plural =
        format!("<tool_calls><read_file path=\"{large_plural_val}\" /></tool_calls>");
    let (small_pl_ev, small_pl_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &small_plural);
    let (large_pl_ev, large_pl_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &large_plural);
    assert_eq!(completed_calls(&small_pl_ev).len(), 1);
    assert_eq!(completed_calls(&large_pl_ev).len(), 1);
    assert_linear_work(
        "qwen_plural_xml",
        small_plural.len(),
        small_pl_stats,
        large_plural.len(),
        large_pl_stats,
        12,
        8,
    );
}

#[test]
fn kimi_glm_and_harmony_one_byte_body_work_scales_linearly() {
    // 1. Kimi JSON args with embedded <|tool_call_end|> inside string.
    let small_kimi_filler = build_json_string_filler(4_096, "<|tool_call_end|>");
    let large_kimi_filler = build_json_string_filler(32_768, "<|tool_call_end|>");
    let small_kimi = format!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{{\"raw_code\":\"{small_kimi_filler}\"}}<|tool_call_end|><|tool_calls_section_end|>"
    );
    let large_kimi = format!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{{\"raw_code\":\"{large_kimi_filler}\"}}<|tool_call_end|><|tool_calls_section_end|>"
    );
    let (small_ev, small_stats) =
        stream_one_byte_at_a_time(DialectKind::Kimi, ScannerConfig::new(), &small_kimi);
    let (large_ev, large_stats) =
        stream_one_byte_at_a_time(DialectKind::Kimi, ScannerConfig::new(), &large_kimi);
    assert_eq!(completed_calls(&small_ev).len(), 1);
    assert_eq!(completed_calls(&large_ev).len(), 1);
    assert_linear_work(
        "kimi_args",
        small_kimi.len(),
        small_stats,
        large_kimi.len(),
        large_stats,
        6,
        6,
    );

    // 2. GLM streaming arg value with partial </arg_valu decoys.
    let small_glm_val = build_plain_filler(4_096, "</arg_valu");
    let large_glm_val = build_plain_filler(32_768, "</arg_valu");
    let small_glm = format!(
        "<tool_call>read_file\n<arg_key>raw_code</arg_key><arg_value>{small_glm_val}</arg_value></tool_call>"
    );
    let large_glm = format!(
        "<tool_call>read_file\n<arg_key>raw_code</arg_key><arg_value>{large_glm_val}</arg_value></tool_call>"
    );
    let (small_glm_ev, small_glm_stats) =
        stream_one_byte_at_a_time(DialectKind::Glm, ScannerConfig::new(), &small_glm);
    let (large_glm_ev, large_glm_stats) =
        stream_one_byte_at_a_time(DialectKind::Glm, ScannerConfig::new(), &large_glm);
    assert_eq!(completed_calls(&small_glm_ev).len(), 1);
    assert_eq!(completed_calls(&large_glm_ev).len(), 1);
    assert_linear_work(
        "glm_value",
        small_glm.len(),
        small_glm_stats,
        large_glm.len(),
        large_glm_stats,
        12,
        8,
    );

    // 3. Harmony tool args with embedded <|call|> and <|start|> inside JSON string.
    let small_har_filler = build_json_string_filler(4_096, "<|call|><|start|>");
    let large_har_filler = build_json_string_filler(32_768, "<|call|><|start|>");
    let small_har = format!(
        "<|start|>assistant<|channel|>commentary to=functions.read_file<|message|>{{\"raw_code\":\"{small_har_filler}\"}}<|call|>"
    );
    let large_har = format!(
        "<|start|>assistant<|channel|>commentary to=functions.read_file<|message|>{{\"raw_code\":\"{large_har_filler}\"}}<|call|>"
    );
    let (small_har_ev, small_har_stats) =
        stream_one_byte_at_a_time(DialectKind::Harmony, ScannerConfig::new(), &small_har);
    let (large_har_ev, large_har_stats) =
        stream_one_byte_at_a_time(DialectKind::Harmony, ScannerConfig::new(), &large_har);
    assert_eq!(completed_calls(&small_har_ev).len(), 1);
    assert_eq!(completed_calls(&large_har_ev).len(), 1);
    assert_linear_work(
        "harmony_tool_args",
        small_har.len(),
        small_har_stats,
        large_har.len(),
        large_har_stats,
        6,
        6,
    );
}

#[test]
fn all_header_states_scale_linearly_on_one_byte_feeds() {
    let header_cfg = || ScannerConfig::new().with_max_header_bytes(8_192);
    let small_pad = " ".repeat(512);
    let large_pad = " ".repeat(4_096);

    let cases: [(&str, DialectKind, String, String); 8] = [
        (
            "deepseek_native_header",
            DialectKind::DeepSeek,
            format!(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{small_pad}ping<｜tool▁sep｜>{{}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            format!(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{large_pad}ping<｜tool▁sep｜>{{}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
        ),
        (
            "deepseek_legacy_name",
            DialectKind::DeepSeek,
            format!(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{small_pad}ping\n```json\n{{}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            format!(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{large_pad}ping\n```json\n{{}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
        ),
        (
            "deepseek_dsml_invoke_open_tag",
            DialectKind::DeepSeek,
            format!(
                "<｜DSML｜tool_calls><｜DSML｜invoke {small_pad}name=\"ping\"></｜DSML｜invoke></｜DSML｜tool_calls>"
            ),
            format!(
                "<｜DSML｜tool_calls><｜DSML｜invoke {large_pad}name=\"ping\"></｜DSML｜invoke></｜DSML｜tool_calls>"
            ),
        ),
        (
            "deepseek_dsml_param_open_tag",
            DialectKind::DeepSeek,
            format!(
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"ping\"><｜DSML｜parameter {small_pad}name=\"k\" string=\"true\">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
            ),
            format!(
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"ping\"><｜DSML｜parameter {large_pad}name=\"k\" string=\"true\">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
            ),
        ),
        (
            "kimi_header",
            DialectKind::Kimi,
            format!(
                "<|tool_calls_section_begin|><|tool_call_begin|>{small_pad}functions.ping:0<|tool_call_argument_begin|>{{}}<|tool_call_end|><|tool_calls_section_end|>"
            ),
            format!(
                "<|tool_calls_section_begin|><|tool_call_begin|>{large_pad}functions.ping:0<|tool_call_argument_begin|>{{}}<|tool_call_end|><|tool_calls_section_end|>"
            ),
        ),
        (
            "glm_name",
            DialectKind::Glm,
            format!("<tool_call>{small_pad}ping</tool_call>"),
            format!("<tool_call>{large_pad}ping</tool_call>"),
        ),
        (
            "glm_key",
            DialectKind::Glm,
            format!(
                "<tool_call>ping\n<arg_key>{small_pad}k</arg_key><arg_value>1</arg_value></tool_call>"
            ),
            format!(
                "<tool_call>ping\n<arg_key>{large_pad}k</arg_key><arg_value>1</arg_value></tool_call>"
            ),
        ),
        (
            "harmony_header",
            DialectKind::Harmony,
            format!(
                "<|start|>assistant<|channel|>commentary {small_pad}to=functions.ping<|message|>{{}}<|call|>"
            ),
            format!(
                "<|start|>assistant<|channel|>commentary {large_pad}to=functions.ping<|message|>{{}}<|call|>"
            ),
        ),
    ];

    for (label, dialect, small_payload, large_payload) in cases {
        let (small_ev, small_stats) =
            stream_one_byte_at_a_time(dialect, header_cfg(), &small_payload);
        let (large_ev, large_stats) =
            stream_one_byte_at_a_time(dialect, header_cfg(), &large_payload);
        assert_eq!(completed_calls(&small_ev).len(), 1, "{label} small");
        assert_eq!(completed_calls(&large_ev).len(), 1, "{label} large");
        assert_eq!(completed_calls(&large_ev)[0].tool_name, "ping", "{label}");
        assert_linear_work(
            label,
            small_payload.len(),
            small_stats,
            large_payload.len(),
            large_stats,
            10,
            8,
        );
    }
}

#[test]
fn adversarial_repeated_partial_close_tags_outside_strings_remain_strictly_linear() {
    // Repeated partial close-tag prefixes in plain XML mode (where every prefix hits holdback
    // and then immediately fails on the next `<`): work must still stay O(N * tag_len), never O(N^2).
    let small_decoys = "</tool_cal".repeat(400);
    let large_decoys = "</tool_cal".repeat(3_200);
    let small_payload = format!(
        "<tool_call><function=read_file><parameter=raw_code>{small_decoys}</parameter></function></tool_call>"
    );
    let large_payload = format!(
        "<tool_call><function=read_file><parameter=raw_code>{large_decoys}</parameter></function></tool_call>"
    );
    let (small_ev, small_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &small_payload);
    let (large_ev, large_stats) =
        stream_one_byte_at_a_time(DialectKind::Qwen, ScannerConfig::new(), &large_payload);
    assert_eq!(completed_calls(&small_ev).len(), 1);
    assert_eq!(completed_calls(&large_ev).len(), 1);
    assert_eq!(
        completed_calls(&large_ev)[0].arguments_json,
        json!({ "raw_code": large_decoys })
    );
    assert_linear_work(
        "adversarial_partial_tag_decoys",
        small_payload.len(),
        small_stats,
        large_payload.len(),
        large_stats,
        16,
        16,
    );
}
