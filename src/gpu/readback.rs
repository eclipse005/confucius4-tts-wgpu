use anyhow::{bail, Result};

/// Resource label and error wording used by a model's readback path.
#[derive(Clone, Copy)]
pub(crate) struct ReadbackLabel {
    pub resource: &'static str,
    pub error_prefix: &'static str,
    pub callback_with_source: bool,
}

pub(crate) fn download_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    src_off: usize,
    len: usize,
    label: ReadbackLabel,
) -> Result<Vec<f32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let resource = label.resource;
    let prefix = label.error_prefix;
    let bytes = (len * 4) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{resource}-readback")),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(&format!("{resource}-readback-copy")),
    });
    encoder.copy_buffer_to_buffer(src, (src_off * 4) as u64, &staging, 0, bytes);
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow::anyhow!("device poll during {prefix}readback: {e:?}"))?;
    rx.recv()
        .map_err(|e| {
            if label.callback_with_source {
                anyhow::anyhow!("{prefix}buffer map callback: {e}")
            } else {
                anyhow::Error::new(e).context(format!("{prefix}buffer map callback did not fire"))
            }
        })?
        .map_err(|e| anyhow::anyhow!("{prefix}buffer map failed: {e:?}"))?;
    let out = {
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow::anyhow!("{prefix}mapped range: {e:?}"))?;
        bytemuck::cast_slice::<u8, f32>(&view).to_vec()
    };
    staging.unmap();
    Ok(out)
}

pub(crate) fn ensure_finite(name: &str, data: &[f32]) -> Result<()> {
    if let Some((i, v)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        bail!("{name}: non-finite value {v} at index {i}");
    }
    Ok(())
}
