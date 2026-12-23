pub(crate) enum BindingKind {
    Uniform,
    Read,
    Write,
    /// Storage read-write binding array with four fixed elements.
    WriteArray4,
}

pub(crate) fn make_layout(
    device: &wgpu::Device,
    label: &str,
    kinds: &[BindingKind],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = kinds
        .iter()
        .enumerate()
        .map(|(i, kind)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match kind {
                BindingKind::Uniform => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::Read => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::Write => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::WriteArray4 => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
            count: match kind {
                BindingKind::WriteArray4 => std::num::NonZeroU32::new(4),
                _ => None,
            },
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(crate) fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &'static str,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    make_pipeline_entry(device, label, wgsl, layout, "main")
}

pub(crate) fn make_pipeline_entry(
    device: &wgpu::Device,
    label: &str,
    wgsl: &'static str,
    layout: &wgpu::PipelineLayout,
    entry: &'static str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) fn make_pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    })
}

/// Bind group whose `array_bindings` map to four-element buffer arrays and
/// whose other bindings are single buffers, in binding order.
pub(crate) fn make_bind_group_arrays(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    entries: &[ArrayBinding<'_>],
) -> wgpu::BindGroup {
    let owned: Vec<Vec<wgpu::BufferBinding>> = entries
        .iter()
        .map(|entry| match entry {
            ArrayBinding::Single(_) => Vec::new(),
            ArrayBinding::Array(bs) => bs
                .iter()
                .map(|b| wgpu::BufferBinding {
                    buffer: b,
                    offset: 0,
                    size: None,
                })
                .collect(),
        })
        .collect();
    let bg_entries: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let resource = match entry {
                ArrayBinding::Single(b) => b.as_entire_binding(),
                ArrayBinding::Array(_) => wgpu::BindingResource::BufferArray(&owned[i]),
            };
            wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            }
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &bg_entries,
    })
}

pub(crate) enum ArrayBinding<'a> {
    Single(&'a wgpu::Buffer),
    Array(&'a [&'a wgpu::Buffer]),
}

pub(crate) fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}
