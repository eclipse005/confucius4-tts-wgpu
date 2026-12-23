//! Real-GPU T2S GPT2 parity against the Python golden tensors.
//!
//! Opt-in (`cargo test --release --test t2s_gpu -- --ignored --nocapture`) so
//! plain `cargo test` stays GPU-free. Requires `C4_MODEL_DIR`, `C4_GOLDEN` and
//! a discrete Vulkan adapter (default; override with `C4_DEVICE`).

use anyhow::{bail, Context, Result};
use std::time::Instant;

use confucius4_tts_wgpu::config::{Paths, T2S_BOS};
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::t2s_gpu::T2sGpu;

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
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn t2s_gpu_matches_python_golden() -> Result<()> {
    if golden::dir().is_none() {
        bail!("C4_GOLDEN is not set to an existing golden directory");
    }
    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let t0 = Instant::now();
    let gpu = T2sGpu::load(&paths.t2s, device.as_deref())?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("adapter: {}", gpu.adapter().summary());
    println!("load: {load_ms:.1} ms");
    assert_eq!(gpu.adapter().backend, "vulkan");
    assert_eq!(
        gpu.adapter().device_type, "discrete",
        "default must select a discrete Vulkan GPU (got {})",
        gpu.adapter().summary()
    );

    let ids = require_golden("ids")?;
    let semantic = require_golden("semantic")?;
    let codes = require_golden("codes")?;
    let want_hidden = require_golden("t2s_hidden")?;
    let want_logits = require_golden("t2s_logits")?;
    let want_latent = require_golden("latent")?;

    let text_ids: Vec<u32> = ids.data.iter().map(|v| *v as u32).collect();
    let code_ids: Vec<u32> = codes.data.iter().map(|v| *v as u32).collect();
    assert_eq!(semantic.shape.len(), 2, "semantic rank");
    assert_eq!(semantic.shape[1], 1024, "semantic width");
    let frames = semantic.shape[0];
    let start = 1 + text_ids.len();
    let count = code_ids.len();
    let total_rows = 1 + text_ids.len() + (1 + count);

    let mut sem_in = Vec::with_capacity(1 + count);
    sem_in.push(T2S_BOS);
    sem_in.extend_from_slice(&code_ids);
    let embeds = gpu
        .model()
        .prepare_embeds(&text_ids, &sem_in, &semantic.data, frames)?;
    assert_eq!(embeds.len(), total_rows * 1280, "prepared embeds size");

    // Teacher-forced forward: hidden after ln_f and logits after final_norm+head.
    let t1 = Instant::now();
    let out = gpu.forward_embeds(&embeds, total_rows, true)?;
    let teacher_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!("teacher forward: {teacher_ms:.1} ms for {total_rows} rows");
    let hidden = out.hidden.context("forward returned no hidden")?;
    let logits = out.logits.context("forward returned no logits")?;

    check_tensor(
        "t2s_hidden",
        &hidden[start * 1280..(start + count) * 1280],
        &want_hidden.data,
        &[count, 1280],
        5.0e-5,
        5.0e-6,
    );
    check_tensor(
        "t2s_logits",
        &logits[start * 8194..(start + count) * 8194],
        &want_logits.data,
        &[count, 8194],
        2.0e-4,
        5.0e-6,
    );

    // Cached greedy decode and GPU-resident latent.
    let t2 = Instant::now();
    let generated = gpu.generate_greedy(&text_ids, &semantic.data, frames, 1520, true)?;
    let greedy_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!(
        "greedy decode: {greedy_ms:.1} ms for {} codes ({:.2} ms/token)",
        generated.codes.len(),
        greedy_ms / generated.codes.len().max(1) as f64
    );
    assert_eq!(
        generated.codes, code_ids,
        "greedy semantic codes must match Python golden exactly"
    );
    let latent = generated.latent.context("generate returned no latent")?;
    check_tensor(
        "latent",
        &latent,
        &want_latent.data,
        &[count, 1280],
        5.0e-5,
        5.0e-6,
    );

    // Capped generation drops the final code and latent row like the reference.
    let start_rows = 1 + text_ids.len() + 1;
    let capped = gpu.generate_greedy(&text_ids, &semantic.data, frames, start_rows + 3, true)?;
    assert_eq!(capped.codes, code_ids[..2], "capped greedy codes");
    let capped_latent = capped.latent.context("capped generate returned no latent")?;
    check_tensor(
        "latent_cap",
        &capped_latent,
        &want_latent.data[..2 * 1280],
        &[2, 1280],
        5.0e-5,
        5.0e-6,
    );

    println!(
        "timings: load={load_ms:.1}ms teacher={teacher_ms:.1}ms greedy={greedy_ms:.1}ms"
    );
    Ok(())
}
