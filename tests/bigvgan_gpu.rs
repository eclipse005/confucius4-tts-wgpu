//! Static Naga checks plus the opt-in real-GPU BigVGAN parity test.
//!
//! Real GPU run:
//! `cargo test --release --test bigvgan_gpu -- --ignored --nocapture`
//! Requires `C4_MODEL_DIR`, `C4_GOLDEN` and a discrete Vulkan adapter
//! (default; override with `C4_DEVICE`).

use anyhow::{bail, Context, Result};
use std::time::Instant;

use confucius4_tts_wgpu::bigvgan_gpu::{validate_bigvgan_shader, BigVganGpu, SHADERS};
use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::golden;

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

fn make_dynamic_mel(src: &[f32], src_frames: usize, frames: usize, bands: usize) -> Vec<f32> {
    let mut mel = vec![0.0f32; bands * frames];
    for c in 0..bands {
        for t in 0..frames {
            let src_t = (t * 7 + c * 13) % src_frames;
            mel[c * frames + t] = src[c * src_frames + src_t] * 0.75;
        }
    }
    mel
}

#[test]
fn bigvgan_shaders_validate_with_naga() {
    for (name, source) in SHADERS {
        let bytes = validate_bigvgan_shader(name, source)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
        println!("naga ok: {name} ({bytes} workgroup bytes)");
    }
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn bigvgan_gpu_matches_cuda_golden() -> Result<()> {
    if golden::dir().is_none() {
        bail!("C4_GOLDEN is not set to an existing golden directory");
    }
    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let cfg = paths.bigvgan_cfg()?;
    let device = std::env::var("C4_DEVICE").ok();
    let t0 = Instant::now();
    let gpu = BigVganGpu::load(&paths.bigvgan_weights, cfg, device.as_deref())?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("adapter: {}", gpu.adapter().summary());
    println!("load: {load_ms:.1} ms");
    assert_eq!(gpu.adapter().backend, "vulkan");
    assert_eq!(
        gpu.adapter().device_type, "discrete",
        "default must select a discrete Vulkan GPU (got {})",
        gpu.adapter().summary()
    );

    let want_mel = require_golden("bg_mel")?;
    let want_wav = require_golden("bg_wav")?;
    assert_eq!(want_mel.shape.len(), 2, "bg_mel rank");
    let bands = want_mel.shape[0];
    let frames = want_mel.shape[1];
    assert_eq!(bands, 80, "bg_mel bands");
    assert_eq!(want_wav.shape.len(), 2, "bg_wav rank");
    assert_eq!(want_wav.shape[0], 1, "bg_wav mono");
    let hop: usize = gpu.cfg().upsample_rates.iter().product();
    let expected_samples = frames * hop;
    assert_eq!(
        want_wav.shape[1], expected_samples,
        "fixture waveform length"
    );

    // Tight bounds derived from the measured CUDA fixture parity on this GPU
    // (worst observed: max_abs 3.96e-4 at bg_post_act, rel_l2 1.40e-5 at
    // bg_post_act / 1.34e-5 at bg_wav).
    const STAGE_MAX_ABS: f32 = 6.0e-4;
    const STAGE_MAX_L2: f32 = 2.5e-5;

    let mut stages: Vec<(String, Vec<f32>, usize, usize)> = Vec::new();
    let t1 = Instant::now();
    let traced = gpu.forward_traced(&want_mel.data, frames, |name, data, c, f| {
        stages.push((name.to_string(), data.to_vec(), c, f));
    })?;
    let traced_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!("traced forward: {traced_ms:.1} ms ({frames} mel frames -> {} samples)", traced.len());

    let mut expected_names: Vec<(String, usize, usize)> = Vec::new();
    let conv_pre = require_golden("bg_conv_pre")?;
    expected_names.push(("bg_conv_pre".to_string(), conv_pre.shape[0], conv_pre.shape[1]));
    let num_ups = gpu.cfg().upsample_rates.len();
    for i in 0..num_ups {
        let up = require_golden(&format!("bg_up{i}"))?;
        let res = require_golden(&format!("bg_res{i}"))?;
        expected_names.push((format!("bg_up{i}"), up.shape[0], up.shape[1]));
        expected_names.push((format!("bg_res{i}"), res.shape[0], res.shape[1]));
    }
    let post_act = require_golden("bg_post_act")?;
    let conv_post = require_golden("bg_conv_post")?;
    expected_names.push(("bg_post_act".to_string(), post_act.shape[0], post_act.shape[1]));
    expected_names.push(("bg_conv_post".to_string(), conv_post.shape[0], conv_post.shape[1]));
    expected_names.push(("bg_wav".to_string(), want_wav.shape[0], want_wav.shape[1]));

    assert_eq!(stages.len(), expected_names.len(), "trace stage count");
    for ((got_name, got_data, got_c, got_t), (name, want_c, want_t)) in
        stages.iter().zip(&expected_names)
    {
        assert_eq!(got_name, name, "trace stage order");
        assert_eq!(*got_c, *want_c, "{name}: channels");
        assert_eq!(*got_t, *want_t, "{name}: frames");
        let golden_name = if name == "bg_wav" { "bg_wav" } else { name.as_str() };
        let want = require_golden(golden_name)?;
        check_tensor(
            name,
            got_data,
            &want.data,
            &want.shape,
            STAGE_MAX_ABS,
            STAGE_MAX_L2,
        );
    }

    // Returned waveform from traced forward also matches the final golden.
    check_tensor(
        "bg_wav_traced_return",
        &traced,
        &want_wav.data,
        &want_wav.shape,
        STAGE_MAX_ABS,
        STAGE_MAX_L2,
    );

    // Trace-free forward must agree with both the golden and the traced run.
    let t2 = Instant::now();
    let plain = gpu.forward(&want_mel.data, frames)?;
    let plain_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!("plain forward: {plain_ms:.1} ms");
    check_tensor(
        "bg_wav_plain",
        &plain,
        &want_wav.data,
        &want_wav.shape,
        STAGE_MAX_ABS,
        STAGE_MAX_L2,
    );
    let (agree_abs, agree_rel, agree_l2) = golden::compare(&plain, &traced);
    println!(
        "plain vs traced: max_abs={agree_abs:.3e} max_rel={agree_rel:.3e} rel_l2={agree_l2:.3e}"
    );
    assert!(agree_abs < 1.0e-5, "plain/traced disagree: {agree_abs:.3e}");
    assert!(agree_l2 < 1.0e-6, "plain/traced L2 disagree: {agree_l2:.3e}");

    // Dynamic frame counts: shorter, odd/minimal, and longer than the fixture.
    let dynamic_frames = [
        ("dynamic_tiny", 1usize),
        ("dynamic_short", (frames / 3).max(1)),
        ("dynamic_long", frames * 2 + 13),
    ];
    let mut timings = Vec::new();
    for (label, dyn_frames) in dynamic_frames {
        let mel = make_dynamic_mel(&want_mel.data, frames, dyn_frames, bands);
        let td = Instant::now();
        let wav = gpu.forward(&mel, dyn_frames)?;
        let ms = td.elapsed().as_secs_f64() * 1e3;
        let expected = dyn_frames * hop;
        assert_eq!(wav.len(), expected, "{label}: output length");
        assert!(
            wav.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        assert!(
            wav.iter().all(|v| v.abs() <= 1.00001),
            "{label}: output outside [-1, 1]"
        );
        println!("{label}: frames={dyn_frames} samples={} time={ms:.1} ms", wav.len());
        timings.push((label, ms));
        if dyn_frames > frames {
            // Traced dynamic run must agree with plain and emit scaled stages.
            let mut seen: Vec<(String, usize, usize)> = Vec::new();
            let tt = Instant::now();
            let traced_dyn = gpu.forward_traced(&mel, dyn_frames, |name, data, c, f| {
                assert!(
                    data.iter().all(|v| v.is_finite()),
                    "{label} {name}: non-finite trace value"
                );
                seen.push((name.to_string(), c, f));
            })?;
            let traced_dyn_ms = tt.elapsed().as_secs_f64() * 1e3;
            assert_eq!(
                seen.len(),
                expected_names.len(),
                "{label}: traced stage count"
            );
            assert_eq!(seen[0].0, "bg_conv_pre");
            assert_eq!(seen.last().unwrap().0, "bg_wav");
            assert_eq!(
                seen.last().unwrap().2,
                dyn_frames * hop,
                "{label}: traced waveform frames"
            );
            let (dyn_abs, _, dyn_l2) = golden::compare(&wav, &traced_dyn);
            println!(
                "{label} traced: {traced_dyn_ms:.1} ms; plain vs traced max_abs={dyn_abs:.3e} rel_l2={dyn_l2:.3e}"
            );
            assert!(dyn_abs < 1.0e-5, "{label}: plain/traced differ {dyn_abs:.3e}");
            assert!(dyn_l2 < 1.0e-6, "{label}: plain/traced L2 differ {dyn_l2:.3e}");
        }
    }

    // Cross the Vulkan per-dimension workgroup limit (65535) on the largest
    // elementwise dispatch to exercise the shader grid linearization.
    let last_res = require_golden(&format!("bg_res{}", num_ups - 1))?;
    let last_channels = last_res.shape[0];
    let split_frames = (65535usize * 256 / (2 * hop * last_channels)) + 2;
    let split_mel = make_dynamic_mel(&want_mel.data, frames, split_frames, bands);
    let ts = Instant::now();
    let split_wav = gpu.forward(&split_mel, split_frames)?;
    let split_ms = ts.elapsed().as_secs_f64() * 1e3;
    assert_eq!(split_wav.len(), split_frames * hop, "dispatch-split length");
    assert!(
        split_wav.iter().all(|v| v.is_finite()),
        "dispatch-split output is non-finite"
    );
    assert!(
        split_wav.iter().all(|v| v.abs() <= 1.00001),
        "dispatch-split output outside [-1, 1]"
    );
    println!(
        "dispatch_split: frames={split_frames} samples={} time={split_ms:.1} ms",
        split_wav.len()
    );

    println!(
        "timings: load={load_ms:.1}ms traced={traced_ms:.1}ms plain={plain_ms:.1}ms {} dispatch_split={split_ms:.1}ms",
        timings
            .iter()
            .map(|(name, ms)| format!("{name}={ms:.1}ms"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(())
}
