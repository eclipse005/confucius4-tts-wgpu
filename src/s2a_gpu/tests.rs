use super::*;

#[test]
fn all_s2a_shaders_validate_with_naga() {
    for (name, source) in SHADERS {
        let bytes = validate_s2a_shader(name, source).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
    }
}

#[test]
fn wavenet_suffix_start_boundaries() {
    assert_eq!(wavenet_suffix_start(0, 32, 16), None);
    assert_eq!(wavenet_suffix_start(15, 32, 16), None);
    assert_eq!(wavenet_suffix_start(16, 32, 16), None);
    assert_eq!(wavenet_suffix_start(17, 32, 16), Some(1));
    assert_eq!(wavenet_suffix_start(32, 96, 16), Some(16));
    assert_eq!(wavenet_suffix_start(17, 17, 16), Some(1));
    assert_eq!(wavenet_suffix_start(100, 101, 16), Some(84));
}

#[test]
#[ignore = "requires discrete Vulkan GPU and C4_MODEL_DIR"]
fn wavenet_suffix_path_is_selected() -> anyhow::Result<()> {
    use crate::config::Paths;

    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let gpu = S2aGpu::load(&paths.s2a, device.as_deref())?;
    let signal = |len: usize, offset: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 73 + offset) % 251) as f32 / 125.0 - 1.0)
            .collect()
    };
    let style = signal(192, 17);
    let run = |prompt_frames: usize, target_len: usize| -> anyhow::Result<()> {
        let rows = prompt_frames + target_len;
        let _ = gpu.solve_euler(
            &signal(80 * rows, 3),
            &signal(rows * 512, 43),
            &signal(80 * prompt_frames, 5),
            &style,
            prompt_frames,
            rows,
            1,
            0.7,
        )?;
        Ok(())
    };

    run(17, 48)?;
    assert_eq!(gpu.last_wn_rows.get(), 64);
    run(16, 31)?;
    assert_eq!(gpu.last_wn_rows.get(), 47);
    Ok(())
}
