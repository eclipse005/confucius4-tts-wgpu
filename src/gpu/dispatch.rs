use std::cell::Cell;

struct PendingDispatch {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: (u32, u32, u32),
}

fn flush_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pending: &mut Vec<PendingDispatch>,
    primed: &Cell<bool>,
    label: &str,
    copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)>,
) {
    if pending.is_empty() && copy.is_none() {
        return;
    }
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    if !pending.is_empty() {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for p in pending.drain(..) {
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bind_group, &[]);
            pass.dispatch_workgroups(p.workgroups.0, p.workgroups.1, p.workgroups.2);
        }
    }
    if let Some((src, src_off, dst, dst_off, bytes)) = copy {
        encoder.copy_buffer_to_buffer(src, src_off, dst, dst_off, bytes);
    }
    queue.submit(Some(encoder.finish()));
    if !primed.get() {
        // Older Pascal drivers fault a cold first compute command buffer above a
        // handful of dispatches; drain it once before the main batch follows.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        primed.set(true);
    }
}

pub(crate) struct Batch<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    primed: &'a Cell<bool>,
    label: &'static str,
    pending: Vec<PendingDispatch>,
}

impl<'a> Batch<'a> {
    pub(crate) fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        primed: &'a Cell<bool>,
        label: &'static str,
    ) -> Self {
        Self {
            device,
            queue,
            primed,
            label,
            pending: Vec::new(),
        }
    }

    pub(crate) fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        self.pending.push(PendingDispatch {
            pipeline: pipeline.clone(),
            bind_group: bind_group.clone(),
            workgroups,
        });
        let cap = if self.primed.get() { 64 } else { 8 };
        if self.pending.len() >= cap {
            flush_batch(
                self.device,
                self.queue,
                &mut self.pending,
                self.primed,
                self.label,
                None,
            );
        }
    }

    pub(crate) fn finish(&mut self) {
        flush_batch(
            self.device,
            self.queue,
            &mut self.pending,
            self.primed,
            self.label,
            None,
        );
    }

    /// Like [`Self::finish`], but records one `copy_buffer_to_buffer` on the
    /// same command encoder after the final compute pass, so the readback copy
    /// costs no extra command buffer or queue submission.
    pub(crate) fn finish_with_copy(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        bytes: u64,
    ) {
        flush_batch(
            self.device,
            self.queue,
            &mut self.pending,
            self.primed,
            self.label,
            Some((src, src_off, dst, dst_off, bytes)),
        );
    }
}
