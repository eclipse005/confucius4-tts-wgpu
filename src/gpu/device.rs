use anyhow::{bail, Context, Result};

/// Adapter that actually opened, for reporting and assertions.
#[derive(Clone, Debug)]
pub struct AdapterReport {
    pub index: usize,
    pub name: String,
    pub backend: &'static str,
    pub device_type: &'static str,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
}

impl AdapterReport {
    pub fn summary(&self) -> String {
        format!(
            "#{} {} ({}, {}) vendor 0x{:04x} device 0x{:04x} driver {} / {}",
            self.index,
            self.name,
            self.backend,
            self.device_type,
            self.vendor,
            self.device,
            self.driver,
            self.driver_info
        )
    }
}

fn device_type_label(kind: wgpu::DeviceType) -> &'static str {
    match kind {
        wgpu::DeviceType::DiscreteGpu => "discrete",
        wgpu::DeviceType::IntegratedGpu => "integrated",
        wgpu::DeviceType::VirtualGpu => "virtual",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
}

fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Gl => "gl",
        _ => "other",
    }
}

fn adapter_listing(adapters: &[wgpu::Adapter]) -> String {
    let mut out = String::new();
    for (i, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        out.push_str(&format!(
            "\n  #{} {} ({}, {})",
            i,
            info.name,
            backend_label(info.backend),
            device_type_label(info.device_type)
        ));
    }
    out
}

pub(crate) struct DeviceState {
    pub(crate) _instance: wgpu::Instance,
    pub(crate) _adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) report: AdapterReport,
    /// Whether the adapter accepted the optional storage-buffer binding-array
    /// features (batched beam KV/attention); otherwise callers fall back to
    /// per-slot bind groups.
    pub(crate) binding_arrays: bool,
}

/// Open a Vulkan adapter. Default is the first discrete Vulkan GPU; an explicit
/// spec may be `vulkan:N`, `#N` (Vulkan enumeration index) or a case-insensitive
/// adapter-name substring. Missing/unknown specs fail with the adapter list;
/// there is no fallback to Intel GL or a software CPU adapter.
pub(crate) fn open_device(spec: Option<&str>) -> Result<DeviceState> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    if adapters.is_empty() {
        bail!("no Vulkan adapter available (no CPU fallback)");
    }
    let listing = adapter_listing(&adapters);
    let text = spec.unwrap_or("").trim();
    let lower = text.to_ascii_lowercase();
    let index = match lower.as_str() {
        "" | "auto" | "default" | "discrete" | "discrete-vulkan" | "vulkan" => adapters
            .iter()
            .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .with_context(|| {
                format!(
                    "no discrete Vulkan GPU available; adapters:{listing}\n\
                     pass an explicit device (e.g. vulkan:0, #0 or a name substring)"
                )
            })?,
        _ => {
            if let Some(rest) = lower.strip_prefix("vulkan:") {
                let n: usize = rest
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid Vulkan adapter index in {text:?}"))?;
                if n >= adapters.len() {
                    bail!("requested Vulkan adapter vulkan:{n} is unavailable; adapters:{listing}");
                }
                n
            } else if let Some(rest) = lower.strip_prefix('#') {
                let n: usize = rest
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid adapter index in {text:?}"))?;
                if n >= adapters.len() {
                    bail!("requested adapter #{n} is unavailable; Vulkan adapters:{listing}");
                }
                n
            } else {
                adapters
                    .iter()
                    .position(|a| a.get_info().name.to_ascii_lowercase().contains(&lower))
                    .with_context(|| {
                        format!("no Vulkan adapter name contains {text:?}; adapters:{listing}")
                    })?
            }
        }
    };
    let adapter = adapters[index].clone();
    let info = adapter.get_info();
    let report = AdapterReport {
        index,
        name: info.name.clone(),
        backend: backend_label(info.backend),
        device_type: device_type_label(info.device_type),
        vendor: info.vendor,
        device: info.device,
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
    };
    let array_features = wgpu::Features::BUFFER_BINDING_ARRAY
        | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    let binding_arrays = adapter.features().contains(array_features);
    let required_features = if binding_arrays {
        array_features
    } else {
        wgpu::Features::empty()
    };
    let required_limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("confucius4-t2s-gpu"),
        required_features,
        required_limits,
        ..Default::default()
    }))
    .context("request wgpu device")?;
    Ok(DeviceState {
        _instance: instance,
        _adapter: adapter,
        device,
        queue,
        report,
        binding_arrays,
    })
}
