//! Prompt-template tests and the opt-in full deterministic GPU pipeline parity
//! test.
//!
//! Real GPU run:
//! `cargo test --release --test pipeline_gpu -- --ignored --nocapture`
//! Requires `C4_MODEL_DIR`, `C4_GOLDEN` (a golden dump directory) and a
//! discrete Vulkan adapter (default; override with `C4_DEVICE`). Set `C4_TEST_WAV` to also
//! write the generated waveform with `audio::write_wav`.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::time::Instant;

use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::pipeline::{self, Pipeline, PromptFeatures};
use confucius4_tts_wgpu::tok::{self, TextTokenizer};

#[derive(Deserialize)]
struct Meta {
    text: String,
    lang: String,
    formatted: String,
    ids: Vec<u32>,
    codes: Vec<u32>,
    sample_rate: u32,
}

fn require_golden(name: &str) -> Result<golden::Npy> {
    golden::load(name)?.with_context(|| format!("missing golden {name}.npy"))
}

fn check_tensor(
    name: &str,
    got: &[f32],
    want: &[f32],
    shape: &[usize],
    max_abs_limit: f32,
    max_l2_limit: f32,
) {
    let expected: usize = shape.iter().product();
    assert_eq!(got.len(), expected, "{name}: got length for {shape:?}");
    assert_eq!(want.len(), expected, "{name}: golden length for {shape:?}");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{name}: non-finite GPU value"
    );
    assert!(
        want.iter().all(|v| v.is_finite()),
        "{name}: non-finite golden value"
    );
    let (max_abs, max_rel, l2) = golden::compare(got, want);
    println!(
        "{name}: shape={shape:?} max_abs={max_abs:.3e} max_rel={max_rel:.3e} rel_l2={l2:.3e}"
    );
    assert!(
        max_abs < max_abs_limit,
        "{name}: max_abs {max_abs:.3e} >= {max_abs_limit:.1e}"
    );
    assert!(
        l2 < max_l2_limit,
        "{name}: rel_l2 {l2:.3e} >= {max_l2_limit:.1e}"
    );
}

#[test]
fn prompt_template_matches_reference() {
    assert_eq!(
        tok::format_prompt("Hello, this is a test.", "en"),
        "You are a helpful assistant. 请用英文朗读接下来的文字:Hello, this is a test."
    );
    assert_eq!(
        tok::format_prompt("未归一化文本", "zh"),
        "You are a helpful assistant. 请用中文朗读接下来的文字:未归一化文本"
    );
    assert_eq!(
        tok::format_prompt("raw", "xx"),
        "You are a helpful assistant. 请用xx朗读接下来的文字:raw"
    );
    assert_eq!(tok::LANGUAGE_TOKEN_MAP.len(), 93);
    assert_eq!(tok::language_token("ja"), "请用日语朗读接下来的文字");
    assert_eq!(tok::language_token("no"), "请用挪威语朗读接下来的文字");
    assert_eq!(tok::language_token("eo"), "请用世界语朗读接下来的文字");
}

#[test]
fn target_length_matches_reference_heuristic() {
    assert_eq!(pipeline::target_mel_frames(129), 221);
    assert_eq!(pipeline::target_mel_frames(25), 43);
}

#[test]
fn tokenizer_literal_special_tokens_match_reference() -> Result<()> {
    let paths = match Paths::discover(None) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("skip: no checkpoints ({e:#}); set C4_MODEL_DIR");
            return Ok(());
        }
    };
    let tokenizer = TextTokenizer::load(&paths.tokenizer)?;
    let cases: [(&str, &[u32]); 5] = [
        ("Hello</s>", &[1, 22557, 2, 2]),
        ("<s>", &[1, 1, 2]),
        ("</s>", &[1, 2, 2]),
        ("<unk>", &[1, 0, 2]),
        ("", &[1, 2]),
    ];
    for (text, want) in cases {
        let got = tokenizer.encode(text)?;
        assert_eq!(got, want, "token ids for {text:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn pipeline_gpu_matches_cuda_golden() -> Result<()> {
    let dir = golden::dir().context("C4_GOLDEN is not set to an existing golden directory")?;
    let meta_text = std::fs::read_to_string(dir.join("meta.json"))
        .with_context(|| format!("read {}", dir.join("meta.json").display()))?;
    let meta: Meta = serde_json::from_str(&meta_text).context("parse meta.json")?;
    assert_eq!(
        tok::format_prompt(&meta.text, &meta.lang),
        meta.formatted,
        "formatted prompt must match meta.json"
    );

    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let t_load = Instant::now();
    let gpu = Pipeline::load(&paths, device.as_deref())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    println!("t2s adapter: {}", gpu.t2s().adapter().summary());
    println!("s2a adapter: {}", gpu.s2a().adapter().summary());
    println!("bigvgan adapter: {}", gpu.bigvgan().adapter().summary());
    println!("pipeline load: {load_ms:.1} ms");
    for (stage, adapter) in [
        ("t2s", gpu.t2s().adapter()),
        ("s2a", gpu.s2a().adapter()),
        ("bigvgan", gpu.bigvgan().adapter()),
    ] {
        assert_eq!(adapter.backend, "vulkan", "{stage}: backend");
        assert_eq!(
            adapter.device_type, "discrete",
            "{stage}: default must select a discrete Vulkan GPU (got {})",
            adapter.summary()
        );
    }

    let semantic = require_golden("semantic")?;
    assert_eq!(semantic.shape.len(), 2, "semantic rank");
    assert_eq!(semantic.shape[1], 1024, "semantic width");
    let semantic_frames = semantic.shape[0];
    let style = require_golden("style")?;
    assert_eq!(style.shape, vec![192], "style shape");
    let refmel = require_golden("refmel")?;
    assert_eq!(refmel.shape.len(), 2, "refmel rank");
    assert_eq!(refmel.shape[1], 80, "refmel bands");
    let reference_frames = refmel.shape[0];

    // CUDA dumps store refmel as (frames, 80); the pipeline takes the
    // channel-major (80, frames) layout used by audio::mel_spectrogram.
    let mut reference_mel = vec![0.0f32; 80 * reference_frames];
    for t in 0..reference_frames {
        for c in 0..80 {
            reference_mel[c * reference_frames + t] = refmel.data[t * 80 + c];
        }
    }
    let prompt = PromptFeatures {
        semantic: &semantic.data,
        semantic_frames,
        style: &style.data,
        reference_mel: &reference_mel,
        reference_frames,
    };

    let z = require_golden("s2a_z")?;
    let want_latent = require_golden("latent")?;
    let want_mel = require_golden("s2a_mel")?;
    let want_wav = require_golden("bg_wav")?;
    let target_frames = pipeline::target_mel_frames(meta.codes.len());
    assert_eq!(
        want_mel.shape,
        vec![80, target_frames],
        "target length from meta codes"
    );
    assert_eq!(
        want_latent.shape,
        vec![meta.codes.len(), 1280],
        "latent shape"
    );
    assert_eq!(
        z.shape,
        vec![80, reference_frames + target_frames],
        "noise shape"
    );
    assert_eq!(want_wav.shape.len(), 2, "waveform rank");
    assert_eq!(want_wav.shape[0], 1, "waveform mono");
    assert_eq!(gpu.sample_rate(), meta.sample_rate, "sample rate");

    let expected_noise = 80 * (reference_frames + target_frames);
    let t_synth = Instant::now();
    let out = gpu
        .synthesize(&meta.text, &meta.lang, &prompt, |samples| {
            assert_eq!(
                samples, expected_noise,
                "noise source sized after greedy decode"
            );
            assert_eq!(samples, z.data.len(), "noise size matches s2a_z");
            Ok(z.data.clone())
        })
        .context("run deterministic GPU pipeline")?;
    let synth_ms = t_synth.elapsed().as_secs_f64() * 1e3;
    println!(
        "pipeline synthesize: {synth_ms:.1} ms (ids={} codes={} target_frames={} wav_samples={})",
        out.ids.len(),
        out.codes.len(),
        out.target_frames,
        out.wav.len()
    );

    assert_eq!(out.ids, meta.ids, "token ids must match meta.json exactly");
    assert_eq!(
        out.codes, meta.codes,
        "greedy semantic codes must match meta.json exactly"
    );
    assert_eq!(out.target_frames, target_frames, "target frames");
    assert_eq!(out.latent.len(), want_latent.data.len(), "latent length");
    assert_eq!(out.mel.len(), want_mel.data.len(), "mel length");
    assert_eq!(out.wav.len(), want_wav.data.len(), "waveform length");
    assert!(
        out.wav.iter().all(|v| v.abs() <= 1.00001),
        "waveform outside [-1, 1]"
    );

    check_tensor(
        "latent",
        &out.latent,
        &want_latent.data,
        &want_latent.shape,
        5.0e-5,
        5.0e-6,
    );
    check_tensor(
        "s2a_mel",
        &out.mel,
        &want_mel.data,
        &want_mel.shape,
        1.0e-4,
        2.0e-6,
    );
    check_tensor(
        "bg_wav",
        &out.wav,
        &want_wav.data,
        &want_wav.shape,
        2.0e-4,
        1.5e-4,
    );

    if let Some(path) = std::env::var_os("C4_TEST_WAV") {
        if !path.is_empty() {
            let path = path.to_string_lossy();
            confucius4_tts_wgpu::audio::write_wav(&path, &out.wav, out.sample_rate)
                .with_context(|| format!("write C4_TEST_WAV {path}"))?;
            println!("wrote {path}");
        }
    }

    println!("timings: load={load_ms:.1}ms synthesize={synth_ms:.1}ms");
    Ok(())
}
