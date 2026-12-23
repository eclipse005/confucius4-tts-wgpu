//! Shared WGSL kernels and static Naga validation.

use anyhow::{bail, Context, Result};

pub(crate) const ADD_SHADER: &str = include_str!("../shaders/shared/add.wgsl");

pub(crate) const GEMV_SHADER: &str = include_str!("../shaders/shared/gemv.wgsl");

pub(crate) const GEMM_SHADER: &str = include_str!("../shaders/shared/gemm.wgsl");
pub(crate) const TILED_GEMM_SHADER: &str = concat!(
    "const CONVOLUTION: bool = false;\n",
    include_str!("../shaders/shared/tiled_gemm.wgsl")
);
pub(crate) const TILED_CONV_SHADER: &str = concat!(
    "const CONVOLUTION: bool = true;\n",
    include_str!("../shaders/shared/tiled_gemm.wgsl")
);

/// Parse, Naga-validate and check the 16 KiB workgroup-storage ceiling. Returns
/// the total workgroup bytes used. No GPU device is needed.
pub fn validate_shader(name: &str, wgsl: &str) -> Result<u32> {
    let module = naga::front::wgsl::parse_str(wgsl)
        .map_err(|e| anyhow::anyhow!("{name}: WGSL parse: {}", e.emit_to_string(wgsl)))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| anyhow::anyhow!("{name}: Naga validation: {e:?}"))?;
    let ctx = module.to_ctx();
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(ctx)
        .with_context(|| format!("{name}: workgroup layout"))?;
    let mut total = 0u32;
    for (_, global) in module.global_variables.iter() {
        if global.space == naga::AddressSpace::WorkGroup {
            let layout = layouter[global.ty];
            total = total
                .checked_add(layout.to_stride())
                .ok_or_else(|| anyhow::anyhow!("{name}: workgroup size overflow"))?;
        }
    }
    if total > 16_384 {
        bail!("{name}: workgroup storage {total} B exceeds 16,384 B");
    }
    Ok(total)
}
