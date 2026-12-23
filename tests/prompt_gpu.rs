//! GPU prompt-encoder proof: Naga validation, golden parity for the actual
//! `C4_PROMPT_WAV`, and the real WAV -> `Pipeline::synthesize` path.
//!
//! Real GPU run:
//! `cargo test --release --test prompt_gpu -- --ignored --nocapture --test-threads=1`
//! Requires `C4_MODEL_DIR`, `C4_GOLDEN` and `C4_PROMPT_WAV`. When opted in,
//! missing prerequisites are hard errors (never silent skips).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::time::Instant;

use confucius4_tts_wgpu::audio;
use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::pipeline::{self, Pipeline};
use confucius4_tts_wgpu::prompt_gpu::PromptGpu;
use confucius4_tts_wgpu::spk_gpu;
use confucius4_tts_wgpu::t2s_gpu::validate_shader;
use confucius4_tts_wgpu::w2v_gpu;

#[derive(Deserialize)]
struct Meta {
    text: String,
    lang: String,
    #[serde(default)]
    ids: Vec<u32>,
    codes: Vec<u32>,
}

fn require_env(name: &str) -> Result<String> {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => Ok(v),
        _ => bail!("{name} is required when the opt-in prompt GPU test is run"),
    }
}

fn require_golden(name: &str) -> Result<golden::Npy> {
    golden::load(name)?.with_context(|| format!("missing golden {name}.npy (set C4_GOLDEN)"))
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
    println!("{name}: shape={shape:?} max_abs={max_abs:.3e} max_rel={max_rel:.3e} rel_l2={l2:.3e}");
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
#[ignore = "requires discrete Vulkan GPU and C4_MODEL_DIR"]
fn w2v_checkpoint_layout_matches_reference_for_single_and_partial_tiles() -> Result<()> {
    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let gpu = w2v_gpu::W2vGpu::load(&paths.w2v_weights, &paths.w2v_stats, device.as_deref())?;
    let model = confucius4_tts_wgpu::w2v::W2vBert::load(&paths.w2v_weights, &paths.w2v_stats)?;
    // One row takes GEMV, while 17 also exercises the partial second GEMM tile.
    for rows in [1, 17] {
        let features: Vec<f32> = (0..rows * 160)
            .map(|i| ((i * 71 + 3) % 251) as f32 / 125.0 - 1.0)
            .collect();
        let want = model.forward(&features, rows)?;
        let got = gpu.forward(&features, rows)?;
        check_tensor("w2v checkpoint layout", &got, &want, &[rows, 1024], 5e-4, 3e-5);
    }
    Ok(())
}

#[test]
fn prompt_shaders_validate_with_naga() {
    let mut total = 0usize;
    for (name, source) in w2v_gpu::SHADERS.iter().chain(spk_gpu::SHADERS.iter()) {
        validate_shader(name, source).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        total += 1;
    }
    assert!(total >= 15, "expected all prompt shaders, got {total}");
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR, C4_GOLDEN and C4_PROMPT_WAV"]
fn prompt_gpu_matches_cuda_golden() -> Result<()> {
    let _golden_dir = golden::dir().context("C4_GOLDEN is not set to an existing directory")?;
    let wav = require_env("C4_PROMPT_WAV")?;
    assert!(
        Path::new(&wav).is_file(),
        "C4_PROMPT_WAV does not exist: {wav}"
    );

    let semantic = require_golden("semantic")?;
    let style = require_golden("style")?;
    let refmel = require_golden("refmel")?;
    assert_eq!(semantic.shape.len(), 2, "semantic rank");
    assert_eq!(semantic.shape[1], 1024, "semantic width");
    assert_eq!(style.shape, vec![192], "style shape");
    assert_eq!(refmel.shape.len(), 2, "refmel rank");
    assert_eq!(refmel.shape[1], 80, "refmel bands");
    let semantic_frames = semantic.shape[0];
    let refmel_frames = refmel.shape[0];
    // CUDA dump stores refmel as (frames, 80); the pipeline and encoder use
    // channel-major (80, frames).
    let mut want_mel = vec![0.0f32; 80 * refmel_frames];
    for t in 0..refmel_frames {
        for c in 0..80 {
            want_mel[c * refmel_frames + t] = refmel.data[t * 80 + c];
        }
    }

    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let t_load = Instant::now();
    let prompt = PromptGpu::load(&paths, device.as_deref())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    println!("w2v adapter: {}", prompt.w2v().describe());
    println!("spk adapter: {}", prompt.spk().describe());
    assert_eq!(
        prompt.w2v().adapter().device_type,
        "discrete",
        "w2v encoder must use a discrete Vulkan GPU (got {})",
        prompt.w2v().describe()
    );
    assert_eq!(
        prompt.spk().adapter().device_type,
        "discrete",
        "spk encoder must use a discrete Vulkan GPU (got {})",
        prompt.spk().describe()
    );

    let t_enc = Instant::now();
    let owned = prompt.encode_wav(&wav)?;
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;
    println!(
        "prompt encode from {}: {:.1} ms (semantic={:?}, style={:?}, refmel={:?})",
        wav,
        enc_ms,
        [owned.semantic_frames, 1024],
        owned.style.len(),
        [80, owned.reference_frames]
    );
    assert_eq!(
        owned.semantic_frames, semantic_frames,
        "semantic frames must match golden"
    );
    assert_eq!(
        owned.reference_frames, refmel_frames,
        "reference mel frames must match golden"
    );

    check_tensor(
        "semantic",
        &owned.semantic,
        &semantic.data,
        &semantic.shape,
        2.0e-3,
        2.0e-4,
    );
    check_tensor(
        "style",
        &owned.style,
        &style.data,
        &style.shape,
        1.0e-3,
        1.0e-4,
    );
    // The reference mel is CPU preprocessing. Near-silent bands clamp at 1e-5,
    // so float32 resampler/STFT rounding versus the CUDA reference becomes a
    // ~1e-3 log-mel difference on those bands even though rel_l2 stays ~6e-6.
    check_tensor(
        "refmel",
        &owned.reference_mel,
        &want_mel,
        &[80, refmel_frames],
        2.0e-3,
        1.0e-5,
    );

    println!("timings: load={load_ms:.1}ms encode={enc_ms:.1}ms");
    Ok(())
}

/// Prompt parity across the offline CUDA variants in `C4_VARIANTS_DIR`:
/// `0.wav` is 44100 Hz stereo, `1.wav` is 22050 Hz with an odd Wav2Vec2-BERT
/// frame count (239 frames -> 120 pairs, final pair masked), and `2.wav` is
/// 16000 Hz. Each `{i}semantic.npy` / `{i}style.npy` / `{i}refmel.npy` is the
/// original Python CUDA output; `refmel` is time-major `(frames, 80)`.
#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_VARIANTS_DIR"]
fn prompt_gpu_variants_match_cuda_golden() -> Result<()> {
    let dir_str = require_env("C4_VARIANTS_DIR")?;
    let dir = Path::new(&dir_str);
    assert!(
        dir.is_dir(),
        "C4_VARIANTS_DIR does not exist: {dir_str}"
    );
    // (index, wav channels, wav rate, semantic pairs, refmel frames, odd frames)
    let cases = [
        (0usize, 2u16, 44100u32, 85usize, 148usize, false),
        (1, 1, 22050, 120, 207, true),
        (2, 1, 16000, 175, 303, false),
    ];

    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let prompt = PromptGpu::load(&paths, device.as_deref())?;
    println!("w2v adapter: {}", prompt.w2v().describe());
    println!("spk adapter: {}", prompt.spk().describe());
    assert_eq!(
        prompt.w2v().adapter().device_type,
        "discrete",
        "w2v encoder must use a discrete Vulkan GPU (got {})",
        prompt.w2v().describe()
    );
    assert_eq!(
        prompt.spk().adapter().device_type,
        "discrete",
        "spk encoder must use a discrete Vulkan GPU (got {})",
        prompt.spk().describe()
    );

    for (i, channels, rate, semantic_frames, refmel_frames, odd) in cases {
        let wav = dir.join(format!("{i}.wav"));
        assert!(wav.is_file(), "missing variant wav {}", wav.display());
        let spec = hound::WavReader::open(&wav)
            .with_context(|| format!("read {}", wav.display()))?
            .spec();
        assert_eq!(spec.channels, channels, "variant {i} channels");
        assert_eq!(spec.sample_rate, rate, "variant {i} sample rate");

        // Feature-mask parity with `SeamlessM4TFeatureExtractor` on the real
        // resampled audio: odd frame counts pad the final pair and mask it.
        let (mono, _sr) = audio::read_wav(wav.to_str().context("variant path utf-8")?)?;
        let wav16 = audio::resample(&mono, rate, 16000);
        let (features, mask, pairs) = audio::w2v_bert_features_with_mask(&wav16);
        assert_eq!(pairs, semantic_frames, "variant {i} feature pairs");
        assert_eq!(features.len(), pairs * 160, "variant {i} feature size");
        if odd {
            assert!(
                mask[..pairs - 1].iter().all(|&m| m == 1) && mask[pairs - 1] == 0,
                "variant {i}: final pair of an odd frame count must be masked, got {mask:?}"
            );
        } else {
            assert!(
                mask.iter().all(|&m| m == 1),
                "variant {i}: even frame count must be fully valid, got {mask:?}"
            );
        }

        let semantic = golden::read_npy(&dir.join(format!("{i}semantic.npy")))
            .with_context(|| format!("missing variant {i}semantic.npy"))?;
        let style = golden::read_npy(&dir.join(format!("{i}style.npy")))
            .with_context(|| format!("missing variant {i}style.npy"))?;
        let refmel = golden::read_npy(&dir.join(format!("{i}refmel.npy")))
            .with_context(|| format!("missing variant {i}refmel.npy"))?;
        assert_eq!(semantic.shape, vec![semantic_frames, 1024], "variant {i} semantic shape");
        assert_eq!(style.shape, vec![192], "variant {i} style shape");
        assert_eq!(refmel.shape, vec![refmel_frames, 80], "variant {i} refmel shape");
        // CUDA dump stores refmel time-major (frames, 80); the encoder uses
        // channel-major (80, frames).
        let mut want_mel = vec![0.0f32; 80 * refmel_frames];
        for t in 0..refmel_frames {
            for c in 0..80 {
                want_mel[c * refmel_frames + t] = refmel.data[t * 80 + c];
            }
        }

        let t_enc = Instant::now();
        let owned = prompt.encode_wav(wav.to_str().context("variant path utf-8")?)?;
        println!(
            "variant {i} encode: {:.1} ms (semantic={}x1024 style={} refmel=80x{})",
            t_enc.elapsed().as_secs_f64() * 1e3,
            owned.semantic_frames,
            owned.style.len(),
            owned.reference_frames
        );
        assert_eq!(owned.semantic_frames, semantic_frames, "variant {i} semantic frames");
        assert_eq!(owned.reference_frames, refmel_frames, "variant {i} refmel frames");

        check_tensor(
            &format!("variant{i} semantic"),
            &owned.semantic,
            &semantic.data,
            &semantic.shape,
            2.0e-3,
            2.0e-4,
        );
        check_tensor(
            &format!("variant{i} style"),
            &owned.style,
            &style.data,
            &style.shape,
            1.0e-3,
            1.0e-4,
        );
        check_tensor(
            &format!("variant{i} refmel"),
            &owned.reference_mel,
            &want_mel,
            &[80, refmel_frames],
            2.0e-3,
            1.0e-5,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR, C4_GOLDEN and C4_PROMPT_WAV"]
fn prompt_wav_pipeline_matches_cuda_golden() -> Result<()> {
    let dir = golden::dir().context("C4_GOLDEN is not set to an existing directory")?;
    let wav = require_env("C4_PROMPT_WAV")?;
    assert!(
        Path::new(&wav).is_file(),
        "C4_PROMPT_WAV does not exist: {wav}"
    );
    let meta_text = std::fs::read_to_string(dir.join("meta.json"))
        .with_context(|| format!("read {}", dir.join("meta.json").display()))?;
    let meta: Meta = serde_json::from_str(&meta_text).context("parse meta.json")?;

    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();

    // Encode the real WAV on the GPU prompt encoders, then drop them before
    // loading the three synthesis stages so the 8 GB card holds one stack at a
    // time.
    let owned = {
        let prompt = PromptGpu::load(&paths, device.as_deref())?;
        println!("prompt w2v adapter: {}", prompt.w2v().describe());
        println!("prompt spk adapter: {}", prompt.spk().describe());
        let t = Instant::now();
        let owned = prompt.encode_wav(&wav)?;
        println!(
            "prompt encode: {:.1} ms (semantic={}x1024 style={} refmel=80x{})",
            t.elapsed().as_secs_f64() * 1e3,
            owned.semantic_frames,
            owned.style.len(),
            owned.reference_frames
        );
        owned
    };

    let t_load = Instant::now();
    let pipeline = Pipeline::load(&paths, device.as_deref())?;
    println!("pipeline load: {:.1} ms", t_load.elapsed().as_secs_f64() * 1e3);
    for (stage, adapter) in [
        ("t2s", pipeline.t2s().adapter()),
        ("s2a", pipeline.s2a().adapter()),
        ("bigvgan", pipeline.bigvgan().adapter()),
    ] {
        println!("{stage} adapter: {}", adapter.summary());
        assert_eq!(adapter.device_type, "discrete", "{stage}: discrete GPU");
    }

    let z = require_golden("s2a_z")?;
    let want_mel = require_golden("s2a_mel")?;
    let want_wav = require_golden("bg_wav")?;
    let expected_noise = 80 * (owned.reference_frames + pipeline::target_mel_frames(meta.codes.len()));
    let features = owned.as_features();
    let t_synth = Instant::now();
    let out = pipeline
        .synthesize(&meta.text, &meta.lang, &features, |samples| {
            assert_eq!(samples, expected_noise, "noise source size");
            assert_eq!(samples, z.data.len(), "noise size matches s2a_z");
            Ok(z.data.clone())
        })
        .context("run deterministic GPU pipeline from real WAV prompt features")?;
    let synth_ms = t_synth.elapsed().as_secs_f64() * 1e3;
    println!(
        "pipeline synthesize: {synth_ms:.1} ms (ids={} codes={} target_frames={} wav_samples={})",
        out.ids.len(),
        out.codes.len(),
        out.target_frames,
        out.wav.len()
    );

    if !meta.ids.is_empty() {
        assert_eq!(out.ids, meta.ids, "token ids must match meta.json exactly");
    }
    if out.codes != meta.codes {
        let first = out
            .codes
            .iter()
            .zip(&meta.codes)
            .position(|(a, b)| a != b);
        println!(
            "greedy code divergence: got {} codes vs {} golden; first mismatch index {first:?}",
            out.codes.len(),
            meta.codes.len()
        );
        if let Some(i) = first {
            println!(
                "  index {i}: got {:?} golden {:?}",
                out.codes.get(i),
                meta.codes.get(i)
            );
        }
    }
    assert_eq!(
        out.codes, meta.codes,
        "greedy semantic codes from real-WAV prompt features must match meta.json exactly"
    );

    let want_latent = require_golden("latent")?;
    check_tensor(
        "latent",
        &out.latent,
        &want_latent.data,
        &want_latent.shape,
        2.0e-4,
        2.0e-5,
    );
    check_tensor(
        "s2a_mel",
        &out.mel,
        &want_mel.data,
        &want_mel.shape,
        5.0e-4,
        1.0e-5,
    );
    // End-to-end waveform from real-WAV prompt features includes the CPU
    // reference-mel residual and GPU prompt feature residuals upstream of S2A.
    check_tensor(
        "bg_wav",
        &out.wav,
        &want_wav.data,
        &want_wav.shape,
        5.0e-4,
        2.5e-4,
    );
    Ok(())
}
