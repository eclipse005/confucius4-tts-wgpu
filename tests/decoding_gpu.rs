//! Opt-in real-GPU tests for sampled T2S decoding (`generate_sampled`).
//!
//! `cargo test --release --test decoding_gpu -- --ignored --nocapture`
//! Requires `C4_MODEL_DIR`, `C4_GOLDEN` and a discrete Vulkan adapter (default;
//! override with `C4_DEVICE`). Kept short by capping `max_length` above the
//! prompt+BOS prefix; the full 1520 default is exercised by the CLI smoke run.

use anyhow::{bail, Context, Result};
use std::time::Instant;

use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::decoding::DecodeOptions;
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::t2s::Generated;
use confucius4_tts_wgpu::t2s_gpu::T2sGpu;

const DIM: usize = 1280;

fn require_golden(name: &str) -> Result<golden::Npy> {
    golden::load(name)?.with_context(|| format!("missing golden {name}.npy"))
}

fn check_latent_output(opts: &DecodeOptions, generated: &Generated, start_rows: usize) {
    let latent = generated
        .latent
        .as_ref()
        .expect("return_latent=true must produce latent");
    assert_eq!(
        latent.len(),
        generated.codes.len() * DIM,
        "latent rows must equal codes.len()"
    );
    assert!(
        latent.iter().all(|v| v.is_finite()),
        "latent contains non-finite values"
    );
    assert!(
        generated.codes.iter().all(|&c| (c as usize) < 8194),
        "code outside semantic vocabulary"
    );
    // The final generated token (EOS or capped last token) is dropped by the
    // reference's semantic_codes[:, 1:-1] slice.
    assert!(
        generated.codes.len() <= opts.max_length - start_rows - 1,
        "codes len {} exceeds capped slice bound for max_length {} and start_rows {}",
        generated.codes.len(),
        opts.max_length,
        start_rows
    );
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn sampled_gpu_decode_is_reproducible_and_slices_latent_like_reference() -> Result<()> {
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
    assert_eq!(gpu.adapter().device_type, "discrete");

    let ids = require_golden("ids")?;
    let semantic = require_golden("semantic")?;
    assert_eq!(semantic.shape.len(), 2, "semantic rank");
    assert_eq!(semantic.shape[1], 1024, "semantic width");
    let text_ids: Vec<u32> = ids.data.iter().map(|v| *v as u32).collect();
    let frames = semantic.shape[0];
    let start_rows = 1 + text_ids.len() + 1;

    // Reference defaults except for a short max_length cap (still > prefix).
    let mut opts = DecodeOptions::default();
    opts.max_length = start_rows + 8;
    opts.seed = 123;

    let t1 = Instant::now();
    let a = gpu.generate_sampled(&text_ids, &semantic.data, frames, &opts, true)?;
    let beam_ms = t1.elapsed().as_secs_f64() * 1e3;
    check_latent_output(&opts, &a, start_rows);
    assert!(!a.codes.is_empty(), "sampled beam produced no codes");

    let b = gpu.generate_sampled(&text_ids, &semantic.data, frames, &opts, true)?;
    assert_eq!(a.codes, b.codes, "beam codes must be seed-reproducible");
    assert_eq!(a.latent, b.latent, "beam latent must be seed-reproducible");

    // Same seed with return_latent=false performs the same decode and returns
    // the full generated sequence; the latent path is that sequence without its
    // final token, as in Text2Semantic.generate(return_latent=True).
    let raw = gpu.generate_sampled(&text_ids, &semantic.data, frames, &opts, false)?;
    assert!(raw.latent.is_none(), "return_latent=false must not return latent");
    assert_eq!(
        raw.codes.len(),
        a.codes.len() + 1,
        "return_latent=true must drop exactly the final generated token"
    );
    assert_eq!(
        &raw.codes[..a.codes.len()],
        &a.codes[..],
        "latent-path codes must be the full sequence minus its final token"
    );
    println!(
        "sampled beam: num_beams={} codes={} latent_rows={} same_seed_match=true {:.1} ms",
        opts.num_beams,
        a.codes.len(),
        a.codes.len(),
        beam_ms
    );

    // Single-beam `_sample` path (processors applied to raw logits) also works
    // and is seed-reproducible.
    let mut single = opts.clone();
    single.num_beams = 1;
    single.seed = 123;
    let t2 = Instant::now();
    let s1 = gpu.generate_sampled(&text_ids, &semantic.data, frames, &single, true)?;
    let single_ms = t2.elapsed().as_secs_f64() * 1e3;
    check_latent_output(&single, &s1, start_rows);
    let s2 = gpu.generate_sampled(&text_ids, &semantic.data, frames, &single, true)?;
    assert_eq!(s1.codes, s2.codes, "single-beam codes must be seed-reproducible");
    assert_eq!(s1.latent, s2.latent, "single-beam latent must be seed-reproducible");
    println!(
        "single-beam sample: codes={} latent_rows={} same_seed_match=true {:.1} ms",
        s1.codes.len(),
        s1.codes.len(),
        single_ms
    );

    println!("timings: load={load_ms:.1}ms beam_runs={beam_ms:.1}ms single_run={single_ms:.1}ms");
    Ok(())
}
