//! Headless adapter report and the T2S GPT2 GPU diagnostic.
//!
//! With no arguments this keeps the original adapter listing. `--t2s` opens the
//! GPU-resident T2S GPT2 (discrete Vulkan by default, or `--device SPEC`) and
//! compares teacher-forced hidden/logits plus greedy codes/latent against the
//! Python `.golden` dump (`C4_GOLDEN`), loading checkpoints from `C4_MODEL_DIR`.

use anyhow::{bail, Context, Result};
use std::process::ExitCode;
use std::time::Instant;

use confucius4_tts_wgpu::config::{Paths, T2S_BOS};
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::t2s_gpu::T2sGpu;

fn print_adapters() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::GL | wgpu::Backends::METAL;
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() {
        println!("no wgpu adapter");
        std::process::exit(1);
    }
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        println!(
            "#{index} {} ({:?}, {:?}, driver {})",
            info.name, info.backend, info.device_type, info.driver
        );
    }
}

fn require_golden(name: &str) -> Result<golden::Npy> {
    let npy = golden::load(name)?.with_context(|| {
        format!("missing golden {name}.npy (set C4_GOLDEN to the Python dump directory)")
    })?;
    Ok(npy)
}

fn check_tensor(
    name: &str,
    got: &[f32],
    want: &[f32],
    shape: &[usize],
    max_abs_limit: f32,
    max_l2_limit: f32,
    failures: &mut usize,
) {
    let expected: usize = shape.iter().product();
    if got.len() != expected || want.len() != expected {
        eprintln!(
            "FAIL {name}: length got {} want {} expected {expected} for {shape:?}",
            got.len(),
            want.len()
        );
        *failures += 1;
        return;
    }
    if got.iter().any(|v| !v.is_finite()) || want.iter().any(|v| !v.is_finite()) {
        eprintln!("FAIL {name}: non-finite value");
        *failures += 1;
        return;
    }
    let (max_abs, max_rel, l2) = golden::compare(got, want);
    let ok = max_abs < max_abs_limit && l2 < max_l2_limit;
    println!(
        "{} {name:<12} shape={shape:?} max_abs={max_abs:.3e} max_rel={max_rel:.3e} rel_l2={l2:.3e}",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok {
        eprintln!(
            "  {name}: thresholds max_abs<{max_abs_limit:.1e}, rel_l2<{max_l2_limit:.1e}"
        );
        *failures += 1;
    }
}

fn run_t2s(device: Option<&str>) -> Result<usize> {
    let golden_dir = golden::dir()
        .context("C4_GOLDEN is not set to an existing golden directory")?;
    println!("golden: {}", golden_dir.display());

    let t0 = Instant::now();
    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let gpu = T2sGpu::load(&paths.t2s, device)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("adapter: {}", gpu.adapter().summary());
    println!("t2s: {}", paths.t2s.display());
    println!("load: {load_ms:.1} ms (T2S model + GPU weights/scratch/KV)");

    let ids = require_golden("ids")?;
    let semantic = require_golden("semantic")?;
    let codes = require_golden("codes")?;
    let want_hidden = require_golden("t2s_hidden")?;
    let want_logits = require_golden("t2s_logits")?;
    let want_latent = require_golden("latent")?;

    let text_ids: Vec<u32> = ids.data.iter().map(|v| *v as u32).collect();
    let code_ids: Vec<u32> = codes.data.iter().map(|v| *v as u32).collect();
    if semantic.shape.len() != 2 || semantic.shape[1] != 1024 {
        bail!("golden semantic has shape {:?}, expected [frames, 1024]", semantic.shape);
    }
    let frames = semantic.shape[0];
    let start = 1 + text_ids.len();
    let count = code_ids.len();
    let total_rows = 1 + text_ids.len() + (1 + count);

    let mut sem_in = Vec::with_capacity(1 + count);
    sem_in.push(T2S_BOS);
    sem_in.extend_from_slice(&code_ids);
    let embeds = gpu
        .model()
        .prepare_embeds(&text_ids, &sem_in, &semantic.data, frames)
        .context("host prepare_embeds")?;
    if embeds.len() != total_rows * 1280 {
        bail!(
            "prepared embeds has {} values, expected {total_rows}x1280",
            embeds.len()
        );
    }

    let t1 = Instant::now();
    let out = gpu
        .forward_embeds(&embeds, total_rows, true)
        .context("GPU teacher-forced forward")?;
    let teacher_ms = t1.elapsed().as_secs_f64() * 1e3;
    let hidden = out.hidden.context("forward returned no hidden")?;
    let logits = out.logits.context("forward returned no logits")?;
    println!(
        "teacher forward: {:.1} ms for {total_rows} rows (all 24 layers + ln_f + final_norm + head)",
        teacher_ms
    );

    let mut failures = 0usize;
    check_tensor(
        "t2s_hidden",
        &hidden[start * 1280..(start + count) * 1280],
        &want_hidden.data,
        &[count, 1280],
        5.0e-5,
        5.0e-6,
        &mut failures,
    );
    check_tensor(
        "t2s_logits",
        &logits[start * 8194..(start + count) * 8194],
        &want_logits.data,
        &[count, 8194],
        2.0e-4,
        5.0e-6,
        &mut failures,
    );

    let t2 = Instant::now();
    let generated = gpu
        .generate_greedy(&text_ids, &semantic.data, frames, 1520, true)
        .context("GPU greedy generate")?;
    let greedy_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!(
        "greedy decode: {:.1} ms, {} codes ({:.2} ms/token incl. prefill)",
        greedy_ms,
        generated.codes.len(),
        greedy_ms / generated.codes.len().max(1) as f64
    );
    if generated.codes == code_ids {
        println!("PASS greedy codes exact ({} tokens)", generated.codes.len());
    } else {
        eprintln!(
            "FAIL greedy codes differ: got {} tokens, want {}",
            generated.codes.len(),
            code_ids.len()
        );
        for (i, (a, b)) in generated.codes.iter().zip(&code_ids).enumerate() {
            if a != b {
                eprintln!("  first mismatch at {i}: got {a}, want {b}");
                break;
            }
        }
        failures += 1;
    }
    let latent = generated.latent.context("generate returned no latent")?;
    check_tensor(
        "latent",
        &latent,
        &want_latent.data,
        &[count, 1280],
        5.0e-5,
        5.0e-6,
        &mut failures,
    );

    // Capped decode mirrors the reference's max_length truncation of the final
    // token and its latent row.
    let start_rows = 1 + text_ids.len() + 1;
    let t3 = Instant::now();
    let capped = gpu
        .generate_greedy(&text_ids, &semantic.data, frames, start_rows + 3, true)
        .context("GPU capped greedy generate")?;
    let capped_ms = t3.elapsed().as_secs_f64() * 1e3;
    println!("capped greedy: {:.1} ms, {} codes", capped_ms, capped.codes.len());
    if capped.codes == code_ids[..2] {
        println!("PASS capped greedy codes exact");
    } else {
        eprintln!("FAIL capped greedy codes: {:?} != {:?}", capped.codes, &code_ids[..2]);
        failures += 1;
    }
    let capped_latent = capped.latent.context("capped generate returned no latent")?;
    check_tensor(
        "latent_cap",
        &capped_latent,
        &want_latent.data[..2 * 1280],
        &[2, 1280],
        5.0e-5,
        5.0e-6,
        &mut failures,
    );

    println!(
        "timings: load={load_ms:.1}ms teacher={teacher_ms:.1}ms greedy={greedy_ms:.1}ms capped={capped_ms:.1}ms"
    );
    Ok(failures)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut t2s = false;
    let mut device: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--t2s" => t2s = true,
            "--device" => match args.next() {
                Some(value) => device = Some(value),
                None => {
                    eprintln!("--device needs a value (e.g. vulkan:1, #1 or a name substring)");
                    return ExitCode::FAILURE;
                }
            },
            "-h" | "--help" => {
                println!(
                    "usage: gpu_check [--t2s [--device SPEC]]\n\
                     no --t2s: list wgpu adapters\n\
                     --t2s: run GPU T2S GPT2 diagnostic using C4_MODEL_DIR and C4_GOLDEN"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument {other:?} (try --help)");
                return ExitCode::FAILURE;
            }
        }
    }
    if !t2s {
        if device.is_some() {
            eprintln!("--device is only used with --t2s");
            return ExitCode::FAILURE;
        }
        print_adapters();
        return ExitCode::SUCCESS;
    }
    match run_t2s(device.as_deref()) {
        Ok(0) => {
            println!("T2S GPU diagnostic: ALL PASS");
            ExitCode::SUCCESS
        }
        Ok(n) => {
            eprintln!("T2S GPU diagnostic: {n} FAILURE(S)");
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
