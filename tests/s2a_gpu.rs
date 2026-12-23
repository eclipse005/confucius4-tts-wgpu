//! Real-GPU S2A parity against the verified CUDA golden tensors.
//!
//! Opt-in (`cargo test --release --test s2a_gpu -- --ignored --nocapture`) so
//! plain `cargo test` stays GPU-free. Requires `C4_MODEL_DIR`, `C4_GOLDEN`
//! (a golden dump directory) and a discrete Vulkan adapter (default; override
//! with `C4_DEVICE`).

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::time::Instant;

use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::s2a_gpu::{S2aGpu, MAX_ROWS};

fn require_golden(name: &str) -> Result<golden::Npy> {
    golden::load(name)?.with_context(|| format!("missing golden {name}.npy"))
}

/// Optional stage goldens may be Fortran-order (`s2a_t_wavenet` is saved from
/// a transposed, non-contiguous tensor). Load those into row-major f32 here so
/// the trace parity test doesn't have to skip them.
fn load_stage_golden(name: &str) -> Result<Option<golden::Npy>> {
    match golden::load(name) {
        Ok(v) => Ok(v),
        Err(e) if format!("{e:#}").contains("fortran-order") => {
            let Some(dir) = golden::dir() else {
                return Ok(None);
            };
            let path = dir.join(format!("{name}.npy"));
            if !path.is_file() {
                return Ok(None);
            }
            let bytes = std::fs::read(&path)
                .with_context(|| format!("read {}", path.display()))?;
            if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
                bail!("{}: not an npy file", path.display());
            }
            let major = bytes[6];
            let (hlen, off) = if major == 1 {
                (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
            } else {
                (
                    u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                    12,
                )
            };
            let header = std::str::from_utf8(&bytes[off..off + hlen])
                .with_context(|| format!("{}: header not utf-8", path.display()))?;
            let start = header
                .find("'shape':")
                .with_context(|| format!("{}: no shape", path.display()))?
                + "'shape':".len();
            let rest = &header[start..];
            let open = rest.find('(').context("shape open")?;
            let close = rest.find(')').context("shape close")?;
            let shape: Vec<usize> = rest[open + 1..close]
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<usize>().context("shape component"))
                .collect::<Result<_>>()?;
            if shape.len() != 2 {
                bail!("{}: expected 2-D fortran npy", path.display());
            }
            let payload = &bytes[off + hlen..];
            let vals: Vec<f32> = payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (d0, d1) = (shape[0], shape[1]);
            assert_eq!(vals.len(), d0 * d1, "{}: payload", path.display());
            let mut data = vec![0.0f32; d0 * d1];
            for i in 0..d0 {
                for j in 0..d1 {
                    data[i * d1 + j] = vals[j * d0 + i];
                }
            }
            Ok(Some(golden::Npy { shape, data }))
        }
        Err(e) => Err(e),
    }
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
#[ignore = "requires discrete Vulkan GPU and C4_MODEL_DIR"]
fn s2a_partial_tiles_and_reused_conditioning() -> Result<()> {
    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let gpu = S2aGpu::load(&paths.s2a, device.as_deref())?;
    let signal = |len: usize, offset: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 73 + offset) % 251) as f32 / 125.0 - 1.0)
            .collect()
    };
    let style = signal(192, 17);
    // Cross a 64-row boundary and exercise each possible query tail.
    for rows in [65, 2, 3, 4, 5, 6, 7, 8, 1] {
        let x = signal(80 * rows, 5);
        let cond = signal(80 * rows, 19);
        let mu = signal(512 * rows, 43);
        let got = gpu.velocity(&x, &cond, &mu, &style, 0.25, rows)?;
        let want = gpu.model().velocity(&x, &cond, &mu, &style, 0.25, rows)?;
        check_tensor("partial tile", &got, &want, &[80, rows], 2e-4, 1e-5);
    }
    // The projection is constant within a solve, but must change between calls.
    let solve = |offset, cfg| {
        gpu.solve_euler(
            &signal(80 * 5, 3), &signal(512 * 5, offset), &signal(80, 5),
            &style, 1, 5, 2, cfg,
        )
    };
    let first = solve(1, 0.7)?;
    assert_ne!(first, solve(88, 0.7)?);
    assert_ne!(first, solve(1, 0.0)?);
    assert_eq!(first, solve(1, 0.7)?);
    Ok(())
}

#[test]
#[ignore = "requires discrete Vulkan GPU and C4_MODEL_DIR"]
fn s2a_wavenet_suffix_matches_full_euler() -> Result<()> {
    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let gpu = S2aGpu::load(&paths.s2a, device.as_deref())?;
    let signal = |len: usize, offset: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 73 + offset) % 251) as f32 / 125.0 - 1.0)
            .collect()
    };
    let style = signal(192, 17);
    // (prompt_frames, target_len, steps, cfg_rate): alternate untrimmed and
    // trimmed lengths on the same device to exercise uniform/buffer reuse.
    let cases: &[(usize, usize, usize, f32)] = &[
        (16, 31, 2, 0.7),
        (17, 48, 1, 0.7),
        (8, 32, 2, 0.0),
        (64, 101, 2, 0.7),
        (15, 30, 1, 0.7),
        (100, 1, 1, 0.0),
        (1, 16, 1, 0.7),
        (18, 47, 2, 0.7),
        (16, 31, 1, 0.0),
        (33, 32, 3, 0.7),
        (32, 64, 2, 0.7),
        (0, 20, 1, 0.7),
    ];
    for (case_idx, &(prompt_frames, target_len, steps, cfg)) in cases.iter().enumerate() {
        let rows = prompt_frames + target_len;
        let z = signal(80 * rows, 3 + case_idx * 7);
        let mu = signal(rows * 512, 43 + case_idx * 11);
        let prompt_mel = signal(80 * prompt_frames, 5 + case_idx * 3);
        let opt = gpu.solve_euler(
            &z,
            &mu,
            &prompt_mel,
            &style,
            prompt_frames,
            rows,
            steps,
            cfg,
        )?;
        let full = gpu.solve_euler_traced(
            &z,
            &mu,
            &prompt_mel,
            &style,
            prompt_frames,
            rows,
            steps,
            cfg,
            &mut |_, _, _| {},
        )?;
        let ctx = format!(
            "case {case_idx} prompt={prompt_frames} target={target_len} steps={steps} cfg={cfg}"
        );
        // The traced and compact paths share prompt setup. Make sure both
        // cannot silently agree by ignoring the prompt on a fresh device.
        if case_idx == 0 {
            let silent = gpu.solve_euler(
                &z, &mu, &vec![0.0; prompt_mel.len()], &style, prompt_frames, rows, steps, cfg,
            )?;
            assert_ne!(opt, silent, "{ctx}: changing the prompt must affect the target");
        }
        assert_eq!(opt.len(), 80 * rows, "{ctx}: optimized length");
        assert_eq!(full.len(), 80 * rows, "{ctx}: full length");
        assert!(opt.iter().all(|v| v.is_finite()), "{ctx}: non-finite");
        for c in 0..80 {
            for t in 0..rows {
                let idx = c * rows + t;
                if t < prompt_frames {
                    assert_eq!(
                        opt[idx].to_bits(),
                        0.0f32.to_bits(),
                        "{ctx}: prompt region not zero at c={c} t={t}"
                    );
                    assert_eq!(
                        full[idx].to_bits(),
                        0.0f32.to_bits(),
                        "{ctx}: full prompt region not zero at c={c} t={t}"
                    );
                } else {
                    assert_eq!(
                        opt[idx].to_bits(),
                        full[idx].to_bits(),
                        "{ctx}: target bit mismatch at c={c} t={t}: {} vs {}",
                        opt[idx],
                        full[idx]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn s2a_gpu_matches_python_golden() -> Result<()> {
    if golden::dir().is_none() {
        bail!("C4_GOLDEN is not set to an existing golden directory");
    }
    let paths = Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let t0 = Instant::now();
    let gpu = S2aGpu::load(&paths.s2a, device.as_deref())?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("adapter: {}", gpu.adapter().summary());
    println!("load: {load_ms:.1} ms");
    assert_eq!(gpu.adapter().backend, "vulkan");
    assert_eq!(
        gpu.adapter().device_type, "discrete",
        "default must select a discrete Vulkan GPU (got {})",
        gpu.adapter().summary()
    );

    let codes = require_golden("codes")?;
    let latent = require_golden("latent")?;
    let refmel = require_golden("refmel")?;
    let style = require_golden("style")?;
    let z = require_golden("s2a_z")?;
    let want_mel = require_golden("s2a_mel")?;

    let code_ids: Vec<u32> = codes.data.iter().map(|v| *v as u32).collect();
    let prompt_frames = refmel.shape[0];
    let target_len = want_mel.shape[1];
    assert_eq!(refmel.shape[1], 80, "refmel width");
    assert_eq!(want_mel.shape, vec![80, target_len], "s2a_mel shape");
    assert_eq!(
        z.shape,
        vec![80, prompt_frames + target_len],
        "noise shape"
    );
    assert_eq!(latent.shape[1], 1280, "latent width");
    assert_eq!(latent.shape[0], code_ids.len(), "latent rows");
    let rows_total = prompt_frames + target_len;
    assert!(rows_total <= MAX_ROWS, "fixture rows fit the GPU capacity");

    // (prompt_frames, 80) -> (80, prompt_frames) mel tensor.
    let mut prompt_mel = vec![0.0f32; 80 * prompt_frames];
    for t in 0..prompt_frames {
        for c in 0..80 {
            prompt_mel[c * prompt_frames + t] = refmel.data[t * 80 + c];
        }
    }
    // prompt_x is (80, rows_total), prompt region only.
    let mut prompt_x = vec![0.0f32; 80 * rows_total];
    for c in 0..80 {
        for t in 0..prompt_frames {
            prompt_x[c * rows_total + t] = prompt_mel[c * prompt_frames + t];
        }
    }
    let mut x0 = z.data.clone();
    for c in 0..80 {
        for t in 0..prompt_frames {
            x0[c * rows_total + t] = 0.0;
        }
    }

    // ---- conditioning / mu ----
    let t_mu = Instant::now();
    let mu = gpu.build_mu(&code_ids, &latent.data, prompt_frames, target_len)?;
    let mu_ms = t_mu.elapsed().as_secs_f64() * 1e3;
    println!("build_mu: {mu_ms:.1} ms for {rows_total} rows");
    let want_mu = require_golden("s2a_step1_mu_in")?;
    check_tensor(
        "s2a_step1_mu_in",
        &mu,
        &want_mu.data,
        &[rows_total, 512],
        2.0e-6,
        3.0e-6,
    );

    // ---- first velocity evaluation + stage trace ----
    let mut stages: HashMap<String, Vec<f32>> = HashMap::new();
    let t_dphi = Instant::now();
    let dphi = gpu.velocity_traced(
        &x0,
        &prompt_x,
        &mu,
        &style.data,
        0.0,
        rows_total,
        &mut |name, data, _rows| {
            stages.insert(name.to_string(), data.to_vec());
        },
    )?;
    let dphi_ms = t_dphi.elapsed().as_secs_f64() * 1e3;
    println!("first velocity_traced: {dphi_ms:.1} ms");
    let want_dphi = require_golden("s2a_step1_dphi")?;
    check_tensor(
        "s2a_step1_dphi",
        &dphi,
        &want_dphi.data,
        &[80, rows_total],
        1.0e-4,
        2.0e-6,
    );

    // Optional stage-by-stage trace comparison against the CUDA hook dumps.
    let stage_shapes: Vec<(&str, Vec<usize>)> = vec![
        ("t_input_embed", vec![rows_total, 512]),
        ("t_norm", vec![rows_total, 512]),
        ("t_skip", vec![rows_total, 512]),
        ("t_conv1", vec![rows_total, 512]),
        ("t_wavenet", vec![512, rows_total]),
        ("t_res", vec![rows_total, 512]),
        ("t_final", vec![rows_total, 512]),
        ("t_conv2", vec![80, rows_total]),
    ];
    let mut all_stages: Vec<(String, Vec<usize>)> = stage_shapes
        .iter()
        .map(|(n, s)| (n.to_string(), s.clone()))
        .collect();
    for i in 0..13 {
        all_stages.push((format!("t_block{i}"), vec![rows_total, 512]));
    }
    for (name, shape) in &all_stages {
        let Some(got) = stages.get(name) else {
            bail!("trace did not emit {name}");
        };
        match load_stage_golden(&format!("s2a_{name}"))? {
            Some(want) => check_tensor(name, got, &want.data, shape, 2.0e-4, 1.0e-5),
            None => {}
        }
    }

    // ---- full traced inference: mu, 25 ODE states, mel ----
    let mut n_steps = 0usize;
    while golden::load(&format!("s2a_ode_x{}", n_steps + 1))?.is_some() {
        n_steps += 1;
    }
    assert!(n_steps > 0, "no s2a_ode_x* goldens found");
    let t_traced = Instant::now();
    let mut events: Vec<(String, Vec<f32>, usize)> = Vec::new();
    let traced_mel = gpu.inference_traced(
        &code_ids,
        &latent.data,
        &prompt_mel,
        prompt_frames,
        &style.data,
        target_len,
        &z.data,
        n_steps,
        0.7,
        &mut |name, data, rows| {
            events.push((name.to_string(), data.to_vec(), rows));
        },
    )?;
    let traced_ms = t_traced.elapsed().as_secs_f64() * 1e3;
    println!(
        "inference_traced: {traced_ms:.1} ms for {n_steps} steps ({:.2} ms/step)",
        traced_ms / n_steps as f64
    );
    let mut by_name: HashMap<String, Vec<f32>> = HashMap::new();
    for (name, data, rows) in events {
        assert_eq!(rows, if name == "mel" { target_len } else { rows_total });
        by_name.insert(name, data);
    }
    let trace_mu = by_name
        .get("mu")
        .context("traced inference did not emit mu")?;
    check_tensor(
        "trace_mu",
        trace_mu,
        &want_mu.data,
        &[rows_total, 512],
        2.0e-6,
        3.0e-6,
    );
    for step in 1..=n_steps {
        let name = format!("ode_x{step}");
        let got = by_name
            .get(&name)
            .with_context(|| format!("traced inference did not emit {name}"))?;
        let want = require_golden(&format!("s2a_ode_x{step}"))?;
        check_tensor(&name, got, &want.data, &[80, rows_total], 1.0e-4, 2.0e-6);
    }
    let trace_mel = by_name
        .get("mel")
        .context("traced inference did not emit mel")?;
    check_tensor(
        "s2a_mel_traced",
        trace_mel,
        &want_mel.data,
        &[80, target_len],
        1.0e-4,
        2.0e-6,
    );
    check_tensor(
        "s2a_mel_traced_vs_return",
        &traced_mel,
        &want_mel.data,
        &[80, target_len],
        1.0e-4,
        2.0e-6,
    );

    // ---- trace-free normal inference ----
    let t_plain = Instant::now();
    let mel = gpu.inference(
        &code_ids,
        &latent.data,
        &prompt_mel,
        prompt_frames,
        &style.data,
        target_len,
        &z.data,
        n_steps,
        0.7,
    )?;
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
    println!(
        "inference (trace-free): {plain_ms:.1} ms for {n_steps} steps ({:.2} ms/step)",
        plain_ms / n_steps as f64
    );
    check_tensor(
        "s2a_mel",
        &mel,
        &want_mel.data,
        &[80, target_len],
        1.0e-4,
        2.0e-6,
    );
    let (abs, rel, l2) = golden::compare(&mel, &traced_mel);
    println!("trace-free vs traced mel: abs={abs:.3e} rel={rel:.3e} l2={l2:.3e}");
    assert!(abs < 1.0e-5, "trace-free and traced mel differ: {abs:.3e}");
    assert!(l2 < 1.0e-6, "trace-free and traced inference diverged: {l2:.3e}");

    // ---- dynamic length + CFG=0 smoke path (no fixture-derived dims) ----
    let dyn_target = (target_len / 3).max(1);
    let dyn_prompt = (prompt_frames / 2).max(1);
    let dyn_rows = dyn_prompt + dyn_target;
    let mut dyn_z = vec![0.0f32; 80 * dyn_rows];
    for c in 0..80 {
        for t in 0..dyn_rows {
            let src_t = t % rows_total;
            dyn_z[c * dyn_rows + t] = z.data[c * rows_total + src_t] * 0.5;
        }
    }
    let mut dyn_prompt_mel = vec![0.0f32; 80 * dyn_prompt];
    for c in 0..80 {
        for t in 0..dyn_prompt {
            dyn_prompt_mel[c * dyn_prompt + t] = prompt_mel[c * prompt_frames + t];
        }
    }
    let t_dyn = Instant::now();
    let dyn_mel = gpu.inference(
        &code_ids,
        &latent.data,
        &dyn_prompt_mel,
        dyn_prompt,
        &style.data,
        dyn_target,
        &dyn_z,
        2,
        0.0,
    )?;
    let dyn_ms = t_dyn.elapsed().as_secs_f64() * 1e3;
    println!(
        "dynamic cfg=0 inference: {dyn_ms:.1} ms ({dyn_prompt}+{dyn_target} rows, 2 steps)"
    );
    assert_eq!(dyn_mel.len(), 80 * dyn_target, "dynamic mel shape");
    assert!(
        dyn_mel.iter().all(|v| v.is_finite()),
        "dynamic cfg=0 mel is finite"
    );

    println!(
        "timings: load={load_ms:.1}ms mu={mu_ms:.1}ms dphi={dphi_ms:.1}ms traced={traced_ms:.1}ms plain={plain_ms:.1}ms dynamic={dyn_ms:.1}ms"
    );
    Ok(())
}
