//! Raw-text segmentation (`raw=True`) and waveform cross-fade joining.
//!
//! Mirrors `TextNormalizer.segment_text` / `TextNormalizer.is_only_punctuation`
//! from `confuciustts/frontend/text_normalizer.py` with the defaults used by
//! `ConfuciusTTS.generate(..., raw=True)`: `min_tokens = 60`,
//! `merge_threshold = 20`, `split_on_comma = False`. `cross_fade_concat`
//! mirrors `confuciustts/utils/audio_post.py` for mono `f32` waveforms.
//!
//! Known differences from the Python reference:
//! * Invalid arguments return `Err` instead of raising Python exceptions or
//!   panicking. `max_tokens == 0` is rejected (Python would raise `ValueError`
//!   only when splitting a single over-long segment). `sample_rate == 0`,
//!   negative or non-finite `duration`, and oversized outputs are rejected.
//! * An empty `chunks` list yields an empty waveform (Python raises
//!   `IndexError`); a single chunk is returned unchanged after validation.
//! * `segment_text` returns an empty vector when nothing survives filtering;
//!   the caller applies the reference's `[text]` fallback.

use std::sync::OnceLock;

use anyhow::bail;
use regex::Regex;

/// `segment_text` with the Python defaults (`min_tokens = 60`,
/// `merge_threshold = 20`, `split_on_comma = false`).
pub fn segment_text(
    text: &str,
    lang: &str,
    tokenizer: &crate::tok::TextTokenizer,
    max_tokens: usize,
) -> anyhow::Result<Vec<String>> {
    segment_text_with_options(text, lang, tokenizer, max_tokens, 60, 20, false)
}

/// Full set of thresholds from TextNormalizer.segment_text. A short final
/// segment may merge back into its predecessor even beyond max_tokens.
pub fn segment_text_with_options(
    text: &str,
    lang: &str,
    tokenizer: &crate::tok::TextTokenizer,
    max_tokens: usize,
    min_tokens: usize,
    merge_threshold: usize,
    split_on_comma: bool,
) -> anyhow::Result<Vec<String>> {
    if max_tokens == 0 {
        bail!("segment_text: max_tokens must be greater than zero");
    }

    let is_zh = lang == "zh";
    let punctuation: &[char] = if is_zh {
        &['。', '？', '！', '；', '：', '.', '?', '!', ';']
    } else {
        &['.', '?', '!', ';', ':']
    };

    let is_boundary =
        |ch: char| punctuation.contains(&ch) || (split_on_comma && matches!(ch, '，' | ','));
    let calc_length = |s: &str| -> anyhow::Result<usize> {
        if is_zh {
            Ok(s.chars().count())
        } else {
            tokenizer.token_count(s)
        }
    };

    let mut chars: Vec<char> = text.chars().collect();
    if let Some(&last) = chars.last() {
        if !is_boundary(last) {
            chars.push(if is_zh { '。' } else { '.' });
        }
    }

    // Split after each punctuation mark. A leading punctuation mark (empty
    // prefix) is skipped without advancing `start`, exactly like the reference.
    let mut segments: Vec<String> = Vec::new();
    let mut start = 0usize;
    for (i, &ch) in chars.iter().enumerate() {
        if is_boundary(ch) && i > start {
            let mut segment: String = chars[start..i].iter().collect();
            segment.push(ch);
            if i + 1 < chars.len() && chars[i + 1] == '"' {
                segment.push('"');
                start = i + 2;
            } else {
                start = i + 1;
            }
            segments.push(segment);
        }
    }

    // A single over-long segment is re-chunked by `max_tokens` characters
    // (Python slices the string, not tokens) after dropping its last character.
    if segments.len() == 1 && calc_length(&segments[0])? > max_tokens {
        let mut long: Vec<char> = segments[0].chars().collect();
        long.pop();
        segments = long
            .chunks(max_tokens)
            .map(|chunk| chunk.iter().collect())
            .collect();
    }

    let mut final_segments: Vec<String> = Vec::new();
    let mut current = String::new();
    for seg in segments {
        let combined = format!("{current}{seg}");
        if calc_length(&combined)? > max_tokens && calc_length(&current)? > min_tokens {
            final_segments.push(std::mem::take(&mut current));
        }
        current.push_str(&seg);
    }

    if !current.is_empty() {
        if calc_length(&current)? < merge_threshold && !final_segments.is_empty() {
            final_segments.last_mut().unwrap().push_str(&current);
        } else {
            final_segments.push(current);
        }
    }

    if is_zh {
        for seg in &mut final_segments {
            if let Some(last) = seg.chars().last() {
                if matches!(last, '。' | '；' | '：' | '.' | ';') {
                    seg.pop();
                }
            }
        }
    }

    final_segments.retain(|seg| !is_only_punctuation(seg));
    Ok(final_segments)
}

/// Python `regex.fullmatch(r'^[\p{P}\p{S}]*$', text)`: true for empty strings
/// and strings made only of Unicode punctuation and symbol characters.
fn is_only_punctuation(text: &str) -> bool {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    let pattern = PATTERN
        .get_or_init(|| Regex::new(r"^[\p{P}\p{S}]*$").expect("punctuation pattern is valid"));
    pattern.is_match(text)
}

/// Cross-fade-concatenate mono `f32` chunks like `audio_post.cross_fade_concat`.
///
/// `total_n = int(duration * sample_rate)`, `fade_n = total_n // 3`; every join
/// inserts `fade_n` zeros, fades the outgoing tail with `linspace(1, 0, k)` and
/// the incoming head with `linspace(0, 1, k)`, clipped to the merged tail and incoming chunk respectively.
/// Written into one pre-sized buffer, so joining is linear in the output size.
pub fn cross_fade_concat(
    chunks: Vec<Vec<f32>>,
    sample_rate: u32,
    duration: f64,
) -> anyhow::Result<Vec<f32>> {
    if sample_rate == 0 {
        bail!("cross_fade_concat: sample_rate must be greater than zero");
    }
    if !duration.is_finite() || duration < 0.0 {
        bail!("cross_fade_concat: duration must be finite and non-negative");
    }
    let total_n_f = duration * f64::from(sample_rate);
    if !total_n_f.is_finite() || total_n_f > usize::MAX as f64 {
        bail!("cross_fade_concat: duration is too large");
    }
    let total_n = total_n_f as usize;
    let fade_n = total_n / 3;
    let silence_n = fade_n;

    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    if chunks.len() == 1 {
        return Ok(chunks.into_iter().next().expect("checked single chunk"));
    }

    let join_count = chunks.len() - 1;
    let mut total_len = silence_n
        .checked_mul(join_count)
        .ok_or_else(|| anyhow::anyhow!("cross_fade_concat: output length overflow"))?;
    for chunk in &chunks {
        total_len = total_len
            .checked_add(chunk.len())
            .ok_or_else(|| anyhow::anyhow!("cross_fade_concat: output length overflow"))?;
    }
    if total_len > isize::MAX as usize / std::mem::size_of::<f32>() {
        bail!("cross_fade_concat: output length exceeds addressable memory");
    }

    let mut chunks = chunks.into_iter();
    let mut out = chunks.next().unwrap();
    out.try_reserve_exact(total_len - out.len())?;
    for mut chunk in chunks {
        // Python fades the tail of the entire merged waveform. A very short
        // middle segment can share its fade-out with the preceding silence.
        let fout = fade_n.min(out.len());
        if fout > 0 {
            let offset = out.len() - fout;
            apply_linspace_fade(&mut out[offset..], 1.0, 0.0);
        }
        out.resize(out.len() + silence_n, 0.0);
        let fin = fade_n.min(chunk.len());
        if fin > 0 {
            apply_linspace_fade(&mut chunk[..fin], 0.0, 1.0);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Multiply `samples` by `torch.linspace(start, end, samples.len())` in f32.
///
/// CUDA evaluates each half from its nearest endpoint using fused multiply-add.
/// A single sample takes the start value.
fn apply_linspace_fade(samples: &mut [f32], start: f32, end: f32) {
    let n = samples.len();
    debug_assert!(n > 0);
    if n == 1 {
        samples[0] *= start;
        return;
    }
    let step = (end - start) / (n - 1) as f32;
    let halfway = n / 2;
    for (i, sample) in samples.iter_mut().enumerate() {
        let ramp = if i < halfway {
            step.mul_add(i as f32, start)
        } else {
            (-step).mul_add((n - 1 - i) as f32, end)
        };
        *sample *= ramp;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tok::TextTokenizer;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Build a tiny WordLevel tokenizer on disk so `TextTokenizer::load` accepts
    /// it: `<unk>=0`, `<s>=1`, `</s>=2`, whitespace-separated words (one token
    /// each, unknown pieces map to `<unk>`). `encode` adds BOS/EOS, so
    /// `encode("a b").len() == 4`.
    fn test_tokenizer() -> TextTokenizer {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "confucius4-segments-test-{}-{}.json",
            std::process::id(),
            id
        ));
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4, "foo": 5, "bar": 6},
                "unk_token": "<unk>"
            }
        }"#;
        std::fs::write(&path, json).expect("write temporary tokenizer.json");
        let tokenizer = TextTokenizer::load(&path).expect("load temporary tokenizer");
        let _ = std::fs::remove_file(&path);
        tokenizer
    }

    #[test]
    fn punctuation_predicate_matches_reference_categories() {
        assert!(is_only_punctuation(""));
        assert!(is_only_punctuation("。"));
        assert!(is_only_punctuation("，。！？；："));
        assert!(is_only_punctuation("...!?"));
        assert!(is_only_punctuation("$+=")); // Unicode S* symbols
        assert!(is_only_punctuation("￥"));
        assert!(!is_only_punctuation("你好。"));
        assert!(!is_only_punctuation("a."));
        assert!(!is_only_punctuation("。a"));
        assert!(!is_only_punctuation("123"));
    }

    #[test]
    fn custom_thresholds_and_both_comma_styles() {
        let tok = test_tokenizer();
        let text = "甲乙，丙丁,戊己。";
        let split =
            |min, merge| segment_text_with_options(text, "zh", &tok, 4, min, merge, true).unwrap();
        assert_eq!(split(2, 3), ["甲乙，", "丙丁,", "戊己"]);
        assert_eq!(split(3, 3), ["甲乙，丙丁,", "戊己"]);
        assert_eq!(split(2, 4), ["甲乙，", "丙丁,戊己"]);
    }

    #[test]
    fn empty_text_yields_empty_segments() {
        let tok = test_tokenizer();
        assert!(segment_text("", "zh", &tok, 80).unwrap().is_empty());
        assert!(segment_text("", "en", &tok, 80).unwrap().is_empty());
    }

    #[test]
    fn zh_short_sentences_stay_in_one_segment() {
        let tok = test_tokenizer();
        let out = segment_text("你好。世界！再见？", "zh", &tok, 80).unwrap();
        assert_eq!(out, vec!["你好。世界！再见？".to_string()]);
    }

    #[test]
    fn zh_splits_after_min_and_max_thresholds_and_strips_tail() {
        let tok = test_tokenizer();
        let a = "甲".repeat(30);
        let text = format!("{a}。{a}。{a}。");
        // Segment 1 (31 chars) + segment 2 = 62 chars, still <= 80 and > 60,
        // so adding segment 3 (93 > 80) flushes the first two.
        let out = segment_text(&text, "zh", &tok, 80).unwrap();
        assert_eq!(out, vec![format!("{a}。{a}"), a.clone()]);
    }

    #[test]
    fn zh_short_tail_merges_into_previous_segment_below_twenty() {
        let tok = test_tokenizer();
        let head = "甲".repeat(76);
        let tail_five = format!("{}。", "乙".repeat(4)); // 5 chars < 20
        let text = format!("{head}。{tail_five}");
        // 77 + 5 = 82 > 80 and 77 > 60 flushes the head; the 5-char tail is
        // then merged back because 5 < merge_threshold(20).
        let out = segment_text(&text, "zh", &tok, 80).unwrap();
        assert_eq!(out, vec![format!("{head}。{}", "乙".repeat(4))]);
    }

    #[test]
    fn zh_tail_of_exactly_twenty_chars_is_not_merged() {
        let tok = test_tokenizer();
        let head = "甲".repeat(76);
        let tail = "乙".repeat(19); // + "。" = 20 chars
        let text = format!("{head}。{tail}。");
        let out = segment_text(&text, "zh", &tok, 80).unwrap();
        // 20 < 20 is false, so the tail stays separate; both lose their
        // trailing "。".
        assert_eq!(out, vec![head, tail]);
    }

    #[test]
    fn zh_single_long_segment_is_chunked_by_characters() {
        let tok = test_tokenizer();
        let text = format!("{}。", "字".repeat(100));
        // 101 chars > 80: drop the final "。", then chunk the 100 chars into
        // 80 + 20; the 20-char tail is not merged (< 20 is false).
        let out = segment_text(&text, "zh", &tok, 80).unwrap();
        assert_eq!(out, vec!["字".repeat(80), "字".repeat(20)]);
    }

    #[test]
    fn zh_chunks_not_exceeding_min_tokens_accumulate() {
        let tok = test_tokenizer();
        let text = format!("{}。", "字".repeat(100));
        // Splits into 50-char chunks, but each flush requires the accumulated
        // current to exceed min_tokens(60), so everything accumulates again.
        let out = segment_text(&text, "zh", &tok, 50).unwrap();
        assert_eq!(out, vec!["字".repeat(100)]);
    }

    #[test]
    fn zh_punctuation_only_text_is_filtered_out() {
        let tok = test_tokenizer();
        // "。。。" -> one segment "。。" -> strip trailing "。" -> "。" is only
        // punctuation and gets removed, leaving an empty vector.
        assert!(segment_text("。。", "zh", &tok, 80).unwrap().is_empty());
        assert!(segment_text("。", "zh", &tok, 80).unwrap().is_empty());
        assert!(segment_text("!!!", "zh", &tok, 80).unwrap().is_empty());
    }

    #[test]
    fn zh_punctuation_only_case_with_multiple_marks() {
        let tok = test_tokenizer();
        // First mark at i == start is skipped while scanning, the next pair
        // forms "。。", which is stripped to "。" and filtered.
        let out = segment_text("。。。", "zh", &tok, 80).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn zh_quote_after_punctuation_is_kept_with_previous_segment() {
        let tok = test_tokenizer();
        let out = segment_text("你好。\"世界。", "zh", &tok, 80).unwrap();
        assert_eq!(out, vec!["你好。\"世界".to_string()]);
    }

    #[test]
    fn zh_non_stripped_terminal_marks_remain() {
        let tok = test_tokenizer();
        assert_eq!(
            segment_text("你好！", "zh", &tok, 80).unwrap(),
            vec!["你好！".to_string()]
        );
        assert_eq!(
            segment_text("你好？", "zh", &tok, 80).unwrap(),
            vec!["你好？".to_string()]
        );
        assert_eq!(
            segment_text("你好：", "zh", &tok, 80).unwrap(),
            vec!["你好".to_string()]
        );
    }

    #[test]
    fn non_zh_single_segment_over_limit_is_chunked_by_chars_then_remerged() {
        let tok = test_tokenizer();
        // Five raw tokens exceed four. Stripping the period and rejoining
        // the character chunks leaves the original unpunctuated string.
        let out = segment_text("hello world hello world", "en", &tok, 4).unwrap();
        assert_eq!(out, vec!["hello world hello world"]);
        let out = segment_text("hello world hello world", "en", &tok, 5).unwrap();
        assert_eq!(out, vec!["hello world hello world."]);
    }

    #[test]
    fn non_zh_uses_raw_token_counts_for_split_and_merge() {
        let tok = test_tokenizer();
        // 26 sentences use 78 tokens. A 21-token tail stays separate,
        // while 18 tokens merge back even though BOS/EOS would make 20.
        let head = ["hello world."; 26].join(" ");
        let tail = " hello world.".repeat(7);
        assert_eq!(
            segment_text(&format!("{head}{tail}"), "en", &tok, 80).unwrap(),
            vec![head.clone(), tail]
        );
        let text = ["hello world."; 32].join(" ");
        assert_eq!(segment_text(&text, "en", &tok, 80).unwrap(), vec![text]);
    }

    #[test]
    fn fade_out_includes_silence_before_a_short_middle_chunk() {
        let wav = cross_fade_concat(vec![vec![1.0], vec![1.0; 3], vec![1.0]], 15, 1.0).unwrap();
        assert_eq!(&wav[6..9], &[0.0, 0.125, 0.0]);
    }

    #[test]
    fn non_zh_appends_period_and_strips_nothing() {
        let tok = test_tokenizer();
        let out = segment_text("hello world", "en", &tok, 80).unwrap();
        assert_eq!(out, vec!["hello world.".to_string()]);
    }

    #[test]
    fn max_tokens_zero_is_rejected() {
        let tok = test_tokenizer();
        assert!(segment_text("你好。", "zh", &tok, 0).is_err());
        assert!(segment_text("hello.", "en", &tok, 0).is_err());
    }

    #[test]
    fn cross_fade_empty_chunks_returns_empty() {
        let out = cross_fade_concat(Vec::new(), 22050, 0.3).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn cross_fade_single_chunk_is_unchanged() {
        let chunk = vec![0.25f32, -0.5, 1.0, 0.75];
        let out = cross_fade_concat(vec![chunk.clone()], 22050, 0.3).unwrap();
        assert_eq!(out, chunk);
    }

    #[test]
    fn cross_fade_rejects_invalid_parameters() {
        let chunks = vec![vec![1.0f32], vec![2.0f32]];
        assert!(cross_fade_concat(chunks.clone(), 0, 0.3).is_err());
        assert!(cross_fade_concat(chunks.clone(), 22050, -0.1).is_err());
        assert!(cross_fade_concat(chunks.clone(), 22050, f64::NAN).is_err());
        assert!(cross_fade_concat(chunks.clone(), 22050, f64::INFINITY).is_err());
        assert!(cross_fade_concat(chunks, 22050, f64::NEG_INFINITY).is_err());
    }

    #[test]
    fn cross_fade_zero_duration_is_plain_concatenation() {
        let out = cross_fade_concat(vec![vec![1.0, 2.0], vec![3.0]], 22050, 0.0).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn cross_fade_single_sample_fades_use_linspace_start() {
        // total_n = 3 -> fade_n = 1, silence_n = 1.
        // w_out = linspace(1, 0, 1) = [1.0]; w_in = linspace(0, 1, 1) = [0.0].
        let out = cross_fade_concat(vec![vec![1.0, 2.0], vec![3.0, 4.0, 5.0]], 3, 1.0).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 0.0, 0.0, 4.0, 5.0]);
    }

    #[test]
    fn cross_fade_ramps_with_silence_between_chunks() {
        // total_n = 9 -> fade_n = 3, silence_n = 3.
        // w_out = linspace(1, 0, 3) = [1.0, 0.5, 0.0].
        // w_in = linspace(0, 1, 3) = [0.0, 0.5, 1.0].
        let out = cross_fade_concat(
            vec![vec![1.0, 1.0, 1.0, 1.0], vec![2.0, 2.0, 2.0, 2.0]],
            9,
            1.0,
        )
        .unwrap();
        assert_eq!(
            out,
            vec![1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]
        );
    }

    #[test]
    fn cross_fade_clips_fades_to_short_chunks() {
        // total_n = 12 -> fade_n = 4, silence_n = 4 (silence is not clipped).
        // First chunk length 2: w_out = linspace(1, 0, 2) = [1.0, 0.0].
        // Second chunk length 2: w_in = linspace(0, 1, 2) = [0.0, 1.0].
        let out = cross_fade_concat(vec![vec![1.0, 1.0], vec![2.0, 2.0]], 12, 1.0).unwrap();
        assert_eq!(out, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn cross_fade_handles_empty_individual_chunks() {
        // total_n = 6 -> fade_n = 2, silence_n = 2.
        let out = cross_fade_concat(vec![vec![1.0], Vec::new(), vec![2.0, 3.0]], 6, 1.0).unwrap();
        // chunk0 faded out with linspace(1, 0, 1) = [1.0] -> [1.0];
        // + 2 silence; empty chunk adds nothing, then 2 silence;
        // chunk2 faded in with linspace(0, 1, 2) = [0.0, 1.0] -> [0.0, 3.0].
        assert_eq!(out, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0]);
    }

    #[test]
    fn linspace_fade_matches_torch_half_split_rounding() {
        // torch.linspace(1, 0, 4, dtype=torch.float32)
        let mut out_ramp = [1.0f32; 4];
        apply_linspace_fade(&mut out_ramp, 1.0, 0.0);
        assert_eq!(
            out_ramp.map(f32::to_bits),
            [0x3f80_0000, 0x3f2a_aaaa, 0x3eaa_aaab, 0x0000_0000]
        );
        // torch.linspace(0, 1, 7, dtype=torch.float32)
        let mut in_ramp = [1.0f32; 7];
        apply_linspace_fade(&mut in_ramp, 0.0, 1.0);
        assert_eq!(
            in_ramp.map(f32::to_bits),
            [
                0x0000_0000,
                0x3e2a_aaab,
                0x3eaa_aaab,
                0x3f00_0000,
                0x3f2a_aaaa,
                0x3f55_5555,
                0x3f80_0000,
            ]
        );
        // CUDA torch.linspace(1, 0, 10) uses fused multiply-add at index 3.
        let mut ten = [1.0f32; 10];
        apply_linspace_fade(&mut ten, 1.0, 0.0);
        assert_eq!(
            ten.map(f32::to_bits),
            [
                0x3f80_0000,
                0x3f63_8e39,
                0x3f47_1c72,
                0x3f2a_aaab,
                0x3f0e_38e4,
                0x3ee3_8e39,
                0x3eaa_aaab,
                0x3e63_8e39,
                0x3de3_8e39,
                0x0000_0000,
            ]
        );
        // n == 1 multiplies by `start`, as torch.linspace(start, end, 1).
        let mut single = [3.0f32];
        apply_linspace_fade(&mut single, 0.0, 1.0);
        assert_eq!(single, [0.0]);
        let mut single = [3.0f32];
        apply_linspace_fade(&mut single, 1.0, 0.0);
        assert_eq!(single, [3.0]);
    }

    #[test]
    fn cross_fade_three_chunks_keep_order_and_length() {
        let chunks = vec![vec![1.0f32; 5], vec![2.0f32; 2], vec![3.0f32; 4]];
        // total_n = 6 -> fade_n = 2, silence_n = 2.
        let out = cross_fade_concat(chunks, 6, 1.0).unwrap();
        assert_eq!(out.len(), 5 + 2 + 2 + 2 + 4);
        // chunk0 tail 2 samples: w_out = [1.0, 0.0] -> [1, 1, 1, 1, 0].
        assert_eq!(&out[..5], &[1.0, 1.0, 1.0, 1.0, 0.0]);
        // silence after chunk0.
        assert_eq!(&out[5..7], &[0.0, 0.0]);
        // chunk1: w_in = [0.0, 1.0] -> [0, 2]; w_out = [1.0, 0.0] -> [0, 0].
        assert_eq!(&out[7..9], &[0.0, 0.0]);
        // silence after chunk1.
        assert_eq!(&out[9..11], &[0.0, 0.0]);
        // chunk2: w_in = [0.0, 1.0] -> [0, 3, 3, 3].
        assert_eq!(&out[11..], &[0.0, 3.0, 3.0, 3.0]);
    }
}
