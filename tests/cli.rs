//! CLI surface checks that need no GPU: `synthesize` is listed alongside the
//! preserved `devices`/`vocode` commands, and its help labels the single raw
//! segment / greedy / sampled beam / no-normalization contract and the
//! non-PyTorch seed. Invalid sampling parameters fail before any GPU work.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    loop {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("confucius4-cli-{tag}-{}-{n}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return dir,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("create new temp dir {}: {e}", dir.display()),
        }
    }
}

fn run_without_tn_env(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_confucius4-tts"))
        .args(args)
        .env_remove("C4_TN_DIR")
        .output()
        .expect("run confucius4-tts binary");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

fn touch(path: &Path) {
    std::fs::write(path, b"").expect("create placeholder file");
}

fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_confucius4-tts"))
        .args(args)
        .output()
        .expect("run confucius4-tts binary");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

#[test]
fn synthesize_help_labels_raw_greedy_and_sampled_beam_options() {
    let (ok, help) = run(&["synthesize", "--help"]);
    assert!(ok, "synthesize --help failed:\n{help}");
    for needle in [
        "--text",
        "--lang",
        "--prompt-wav",
        "--output",
        "--device",
        "--model-dir",
        "--seed",
        "--greedy",
        "--single-segment",
        "--max-text-tokens-per-segment",
        "--cross-fade-duration",
        "--diffusion-steps",
        "--cfg-strength",
        "--num-beams",
        "--temperature",
        "--top-k",
        "--top-p",
        "--repetition-penalty",
        "--max-length",
        "--length-penalty",
        "--no-early-stopping",
        "vulkan",
        "--raw",
        "--verbose",
        "greedy",
        "sampled",
        "beam",
        "no text normalization",
        "not PyTorch",
    ] {
        assert!(help.contains(needle), "help is missing {needle:?}:\n{help}");
    }
}

#[test]
fn top_level_help_preserves_devices_and_vocode() {
    let (ok, help) = run(&["--help"]);
    assert!(ok, "--help failed:\n{help}");
    for needle in ["devices", "vocode", "synthesize", "normalize"] {
        assert!(help.contains(needle), "help is missing {needle:?}:\n{help}");
    }
}

#[test]
fn synthesize_rejects_invalid_sampling_parameters_before_model_loading() {
    let base = [
        "synthesize",
        "--text",
        "hi",
        "--lang",
        "en",
        "--prompt-wav",
        "missing_prompt.wav",
        "--output",
        "unused_output.wav",
    ];
    let cases: [(&[&str], &str); 6] = [
        (&["--temperature", "0"], "temperature"),
        (&["--num-beams", "0"], "num_beams"),
        (&["--top-k", "0"], "top_k"),
        (&["--top-p", "0"], "top_p"),
        (&["--repetition-penalty", "0"], "repetition_penalty"),
        (&["--max-length", "0"], "max_length"),
    ];
    for (extra, needle) in cases {
        let mut args: Vec<&str> = base.to_vec();
        args.extend_from_slice(extra);
        let (ok, text) = run(&args);
        assert!(
            !ok,
            "invalid args {extra:?} unexpectedly succeeded:\n{text}"
        );
        assert!(
            text.contains("decode:") && text.contains(needle),
            "invalid args {extra:?} error missing {needle:?}:\n{text}"
        );
    }
}

#[test]
fn invalid_generation_options_are_rejected_before_gpu_loading() {
    for (flag, value, expected) in [
        (
            "--max-text-tokens-per-segment",
            "0",
            "max_text_tokens_per_segment",
        ),
        ("--cross-fade-duration", "NaN", "cross_fade_duration"),
        ("--diffusion-steps", "0", "diffusion steps"),
        ("--cfg-strength", "inf", "CFG strength"),
    ] {
        let (ok, output) = run(&[
            "synthesize",
            "--text",
            "test",
            "--lang",
            "en",
            "--prompt-wav",
            "missing.wav",
            "--output",
            "unused.wav",
            flag,
            value,
        ]);
        assert!(!ok && output.contains(expected), "{output}");
    }
}

#[test]
fn normalize_uses_model_dir_normalization_data() {
    let root = temp_dir("tn-normalize");
    let tn = root.join("tn");
    std::fs::create_dir_all(&tn).expect("create tn dir");
    // A digit forces the zh rules to load; they are absent from this root.
    std::fs::write(tn.join("digits.json"), r#"{"1":"1"}"#).expect("write digits.json");
    let root_arg = root.to_str().expect("utf-8 temp path");
    let (ok, output) = run_without_tn_env(&[
        "normalize",
        "--text",
        "1",
        "--lang",
        "zh",
        "--model-dir",
        root_arg,
    ]);
    let expected = root.join("tn").display().to_string();
    assert!(
        !ok && output.contains(&expected),
        "normalize must resolve tn from --model-dir ({expected}), got ok={ok}:\n{output}"
    );
    // Pure Han text needs only digits.json, so it succeeds from the same root.
    let (ok, output) = run_without_tn_env(&[
        "normalize",
        "--text",
        "你好",
        "--lang",
        "zh",
        "--model-dir",
        root_arg,
    ]);
    assert!(ok && output.trim() == "你好", "{output}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn synthesize_uses_model_dir_normalization_data_before_model_loading() {
    let root = temp_dir("tn-synthesize");
    // Minimal checkpoint layout so Paths::discover_all succeeds; normalization
    // must run before any checkpoint content or GPU model is loaded.
    for name in [
        "bigvgan_generator.pt",
        "config.json",
        "model.safetensors",
        "t2s_model.safetensors",
        "s2a_model.pt",
        "campplus_cn_common.bin",
        "tokenizer.json",
        "wav2vec2bert_stats.pt",
    ] {
        touch(&root.join(name));
    }
    let tn = root.join("tn");
    std::fs::create_dir_all(&tn).expect("create tn dir");
    std::fs::write(tn.join("digits.json"), r#"{"1":"1"}"#).expect("write digits.json");
    let root_arg = root.to_str().expect("utf-8 temp path");
    let (ok, output) = run_without_tn_env(&[
        "synthesize",
        "--text",
        "1",
        "--lang",
        "zh",
        "--prompt-wav",
        "missing_prompt.wav",
        "--output",
        "unused_output.wav",
        "--model-dir",
        root_arg,
    ]);
    let expected = root.join("tn").display().to_string();
    assert!(
        !ok && output.contains(&expected),
        "synthesize must resolve tn from --model-dir ({expected}), got ok={ok}:\n{output}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
