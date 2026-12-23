use super::buffers::storage_buffer;

pub(crate) struct BulkUploader<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    blob: Vec<u8>,
    copies: Vec<(wgpu::Buffer, u64, u64)>,
}

impl<'a> BulkUploader<'a> {
    pub(crate) fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            blob: Vec::new(),
            copies: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, label: &str, data: &[f32]) -> wgpu::Buffer {
        self.push_bytes(label, bytemuck::cast_slice(data), data.len())
    }

    /// Upload raw bytes into a storage buffer sized for `elems` u32 words.
    /// Packed W8A8 codes/scales are copied verbatim so the shader layout is
    /// exactly what the packer wrote.
    pub(crate) fn push_bytes(&mut self, label: &str, bytes: &[u8], elems: usize) -> wgpu::Buffer {
        let buf = storage_buffer(self.device, elems, label);
        let offset = self.blob.len() as u64;
        self.blob.extend_from_slice(bytes);
        self.copies.push((buf.clone(), offset, bytes.len() as u64));
        if self.blob.len() >= 32 << 20 {
            self.flush();
        }
        buf
    }

    pub(crate) fn flush(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("t2s-upload-staging"),
            size: self.blob.len() as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&staging, 0, &self.blob);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("t2s-upload"),
            });
        for (dst, offset, len) in self.copies.drain(..) {
            encoder.copy_buffer_to_buffer(&staging, offset, &dst, 0, len);
        }
        self.queue.submit(Some(encoder.finish()));
        self.blob.clear();
    }
}
