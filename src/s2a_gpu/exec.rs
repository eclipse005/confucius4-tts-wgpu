use anyhow::{bail, Result};

use super::*;
use crate::config::{S2A_CODEBOOK, S2A_DIT_DEPTH, S2A_LM_LATENT};
use crate::gpu::dispatch::Batch;
use crate::gpu::readback::download_f32;

impl S2aGpu {
    /// The adapter actually opened.
    pub fn adapter(&self) -> &AdapterReport {
        &self.adapter
    }

    pub fn describe(&self) -> String {
        self.adapter.summary()
    }

    /// The validated host S2A checkpoint view.
    pub fn model(&self) -> &S2a {
        &self.s2a
    }

    fn write_words(&self, buf: &wgpu::Buffer, words: &[u32]) {
        let mut full = [0u32; 16];
        for (i, w) in words.iter().enumerate() {
            full[i] = *w;
        }
        self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&full));
    }

    fn set_linear(&self, op: &LinearOp, m: usize) {
        self.write_words(&op.uniform, &[m as u32, op.n, op.k, 0]);
    }

    fn set_conv(&self, op: &ConvOp, rows: usize) {
        // W8 conv also reads pad = ((ks - 1) * dilation) / 2 with dilation = 1.
        let pad = (op.ks - 1) / 2;
        self.write_words(&op.uniform, &[rows as u32, op.cout, op.cin, op.ks, 1, pad]);
    }

    fn write_cond_uniforms(
        &self,
        sem_rows: usize,
        target_len: usize,
        prompt_frames: usize,
        batch: usize,
    ) {
        self.write_words(&self.cond.embed.uniform, &[sem_rows as u32, 0, 0, 0]);
        self.set_linear(&self.cond.out_proj, sem_rows);
        self.write_words(&self.cond.concat_cond.uniform, &[sem_rows as u32, 0, 0, 0]);
        self.set_linear(&self.cond.encoder_proj, sem_rows);
        self.set_linear(&self.cond.content_in, sem_rows);
        self.write_words(
            &self.cond.nearest.uniform,
            &[sem_rows as u32, target_len as u32, 0, 0],
        );
        let len = (target_len * LR_CH) as u32;
        for i in 0..4 {
            self.set_conv(&self.cond.lr_conv[i], target_len);
            self.write_words(&self.cond.gn_red[i].uniform, &[len, 0, 0, 0]);
            self.write_words(&self.cond.gn_apply[i].uniform, &[len, 0, 0, 0]);
        }
        self.set_conv(&self.cond.lr_out, target_len);
        self.write_words(
            &self.cond.build_mu.uniform,
            &[prompt_frames as u32, target_len as u32, batch as u32, 0],
        );
    }

    fn wavenet_ops(&self, suffix: bool) -> (&[ConvOp], &ElemOp, &ElemOp, &ElemOp) {
        let d = &self.dit;
        if suffix {
            (&d.in_layers_suffix, &d.wn_update_suffix, &d.wn_final_add_suffix, &d.wn_zero_suffix)
        } else {
            (&d.in_layers, &d.wn_update, &d.wn_final_add, &d.wn_zero)
        }
    }

    fn write_dit_uniforms(&self, rows: usize, batch: usize, wn_rows: usize) {
        let rows_u = rows as u32;
        let batch_u = batch as u32;
        let mq = (batch * rows) as u32;
        let elem = mq * DIM as u32;
        self.set_linear(&self.dit.mu_proj, mq as usize);
        self.write_words(&self.dit.input_embed.uniform, &[rows_u, batch_u, 0, 0]);
        self.set_linear(&self.dit.proj, mq as usize);
        self.write_words(&self.dit.rope.uniform, &[rows_u, batch_u, 0, 0]);
        self.write_words(&self.dit.attention.uniform, &[rows_u, 0, 0, 0]);
        self.write_words(&self.dit.add_hidden.uniform, &[elem, 0, 0, 0]);
        self.write_words(&self.dit.silu_mul.uniform, &[mq * FF_DIM as u32, 0, 0, 0]);
        for i in 0..6 {
            self.write_words(&self.dit.copy_skip[i].uniform, &[elem, 0, 0, 0]);
            self.write_words(&self.dit.concat2[i].uniform, &[mq * 1024u32, 0, 0, 0]);
        }
        for b in &self.dit.blocks {
            if let Some(si) = &b.skip_in {
                self.set_linear(si, mq as usize);
            }
            self.set_linear(&b.attn_mod, 1);
            self.write_words(&b.attn_norm.uniform, &[mq, 0, 0, 0]);
            self.set_linear(&b.wqkv, mq as usize);
            self.set_linear(&b.wo, mq as usize);
            self.set_linear(&b.ffn_mod, 1);
            self.write_words(&b.ffn_norm.uniform, &[mq, 0, 0, 0]);
            self.set_linear(&b.w1, mq as usize);
            self.set_linear(&b.w3, mq as usize);
            self.set_linear(&b.w2, mq as usize);
        }
        self.set_linear(&self.dit.trans_mod, 1);
        self.write_words(&self.dit.trans_norm.uniform, &[mq, 0, 0, 0]);
        self.write_words(
            &self.dit.concat_long.uniform,
            &[rows_u, batch_u, mq * 592u32, 0],
        );
        self.set_linear(&self.dit.skip_linear, mq as usize);
        self.set_linear(&self.dit.conv1, mq as usize);
        self.set_linear(&self.dit.conv1_suffix, batch * wn_rows);
        self.set_conv(&self.dit.cond_conv, 1);
        let (layers, update, add, zero) = self.wavenet_ops(wn_rows < rows);
        let wn_len = (batch * wn_rows * DIM) as u32;
        if wn_rows < rows {
            let layout = [rows_u, (rows - wn_rows) as u32, wn_rows as u32, batch_u];
            self.write_words(&self.dit.wn_pack_x.uniform, &layout);
            self.write_words(&self.dit.wn_unpack.uniform, &layout);
        }
        for (i, layer) in layers.iter().enumerate() {
            self.set_conv(layer, wn_rows);
            self.write_words(&self.dit.gates[i].uniform, &[wn_rows as u32, batch_u, i as u32, 0]);
            let res = &self.dit.res_skip[i];
            debug_assert_eq!(res.ks, 1, "s2a-gpu: res_skip must be a 1x1 conv");
            self.write_words(
                &res.uniform,
                &[(batch * wn_rows) as u32, res.cout, res.cin, 0, 0],
            );
        }
        self.write_words(&update.uniform, &[wn_len, 0, 0, 0]);
        self.write_words(&add.uniform, &[wn_len, 0, 0, 0]);
        self.write_words(&zero.uniform, &[0, wn_len, 0, 0]);
        self.set_linear(&self.dit.res_proj, mq as usize);
        self.write_words(&self.dit.add_wn_res.uniform, &[elem, 0, 0, 0]);
        self.write_words(&self.dit.silu_t1.uniform, &[DIM as u32, 0, 0, 0]);
        self.set_linear(&self.dit.final_ada, 1);
        self.write_words(&self.dit.final_ln.uniform, &[mq, 0, 0, 0]);
        self.set_linear(&self.dit.final_linear, mq as usize);
        self.set_linear(&self.dit.conv2, mq as usize);
        self.write_words(&self.dit.transpose.uniform, &[rows_u, batch_u, 0, 0]);
        self.set_linear(&self.dit.t0, 1);
        self.set_linear(&self.dit.t_out, 1);
        self.set_linear(&self.dit.t2_first, 1);
        self.set_linear(&self.dit.t2_out, 1);
        self.write_words(&self.dit.silu_t_h.uniform, &[DIM as u32, 0, 0, 0]);
    }

    fn write_timestep(&self, t: f32) {
        self.write_words(&self.dit.sinusoid.uniform, &[1, 0, 0, 0]);
        self.queue
            .write_buffer(&self.mod_batch.t, 0, bytemuck::cast_slice(&[t]));
    }

    /// Point the adaptive-norm, final-LN and WaveNet-gate kernels at one
    /// precomputed modulation row. Shared uniforms cover both the plain and
    /// fused-prep variants of each kernel.
    fn write_mod_row(&self, row: u32, rows: usize, batch: usize, wn_rows: usize) {
        let mq = (batch * rows) as u32;
        for b in &self.dit.blocks {
            self.write_words(&b.attn_norm.uniform, &[mq, row, 0, 0]);
            self.write_words(&b.ffn_norm.uniform, &[mq, row, 0, 0]);
        }
        self.write_words(&self.dit.trans_norm.uniform, &[mq, row, 0, 0]);
        for (i, gate) in self.dit.gates.iter().enumerate() {
            self.write_words(&gate.uniform, &[wn_rows as u32, batch as u32, i as u32, row]);
        }
        self.write_words(&self.dit.final_ln.uniform, &[mq, row, 0, 0]);
    }

    #[allow(clippy::too_many_arguments)]
    fn write_euler_uniform(
        &self,
        dt: f32,
        cfg: f32,
        total: u32,
        b_offset: u32,
        prompt_len: u32,
        rows: u32,
    ) {
        self.write_words(
            &self.dit.euler.uniform,
            &[
                dt.to_bits(),
                cfg.to_bits(),
                total,
                b_offset,
                prompt_len,
                rows,
                0,
                0,
            ],
        );
    }

    fn dispatch_w8_gemm(&self, batch: &mut Batch<'_>, op: &LinearOp, m: usize) {
        let w8 = op.w8.as_ref().expect("W8 linear without W8 state");
        let rows = m as u32;
        if rows <= 32 {
            batch.dispatch(&self.pipes.w8_gemm, &w8.gemm_bg, (op.n.div_ceil(64), 1, 1));
        } else {
            let grid = (op.n.div_ceil(64), rows.div_ceil(64), 1);
            batch.dispatch(&self.pipes.w8_gemm64, &w8.gemm_bg, grid);
        }
    }

    fn dispatch_w8_gemm_bg(
        &self,
        batch: &mut Batch<'_>,
        op: &LinearOp,
        bg: &wgpu::BindGroup,
        m: usize,
    ) {
        let rows = m as u32;
        if rows <= 32 {
            batch.dispatch(&self.pipes.w8_gemm_add, bg, (op.n.div_ceil(64), 1, 1));
        } else {
            let grid = (op.n.div_ceil(64), rows.div_ceil(64), 1);
            batch.dispatch(&self.pipes.w8_gemm64_add, bg, grid);
        }
    }

    fn dispatch_w8_prep(&self, batch: &mut Batch<'_>, op: &LinearOp, m: usize) {
        let w8 = op.w8.as_ref().expect("W8 linear without W8 state");
        let rows = m as u32;
        debug_assert!(
            (rows as usize) * (w8.ng as usize) <= W8_MAX_ROW_GROUPS,
            "s2a-gpu: W8 activation scratch overflow (rows={rows}, ng={})",
            w8.ng
        );
        batch.dispatch(&self.pipes.w8_prep, &w8.prep_bg, (w8.nblocks, rows, 1));
    }

    /// Batched modulation linear. FP32 linears reuse the gemv K-split order
    /// (one workgroup per row) so batched and single-step modulation are
    /// bit-identical; packed W8 linears already process rows independently.
    fn dispatch_mod_linear(&self, batch: &mut Batch<'_>, op: &LinearOp, m: usize) {
        if op.w8.is_some() {
            self.dispatch_linear(batch, op, m);
            return;
        }
        let bg = op.bg.as_ref().expect("FP32 linear without bind group");
        let grid = (op.n.div_ceil(64), m as u32, 1);
        batch.dispatch(&self.pipes.mod_gemv_batch, bg, grid);
    }

    fn dispatch_linear(&self, batch: &mut Batch<'_>, op: &LinearOp, m: usize) {
        if op.w8.is_some() {
            // Packed W8: quantize the FP32 activation rows into the shared
            // split scale/quad scratch, then run the dp4a GEMM.
            self.dispatch_w8_prep(batch, op, m);
            self.dispatch_w8_gemm(batch, op, m);
            return;
        }
        let bg = op.bg.as_ref().expect("FP32 linear without bind group");
        if m == 1 {
            let grid = (op.n.div_ceil(64), 1, 1);
            batch.dispatch(&self.pipes.gemv, bg, grid);
        } else {
            let grid = (op.n.div_ceil(64), (m as u32).div_ceil(64), 1);
            batch.dispatch(&self.pipes.gemm, bg, grid);
        }
    }

    fn dispatch_conv(&self, batch: &mut Batch<'_>, op: &ConvOp, rows: usize, batch_count: usize) {
        let grid = (
            op.cout.div_ceil(64),
            (rows as u32).div_ceil(64),
            batch_count as u32,
        );
        if let Some(w8) = &op.w8 {
            let total_rows = rows * batch_count;
            debug_assert!(
                total_rows * w8.ng as usize <= W8_MAX_ROW_GROUPS,
                "s2a-gpu: W8 conv activation scratch overflow (rows={total_rows}, ng={})",
                w8.ng
            );
            batch.dispatch(
                &self.pipes.w8_prep,
                &w8.prep_bg,
                (w8.nblocks, total_rows as u32, 1),
            );
            batch.dispatch(&self.pipes.w8_conv, &w8.conv_bg, grid);
            return;
        }
        let bg = op.bg.as_ref().expect("FP32 conv without bind group");
        batch.dispatch(&self.pipes.conv, bg, grid);
    }

    fn dispatch_res_skip(
        &self,
        batch: &mut Batch<'_>,
        op: &ConvOp,
        total_rows: usize,
        skip_prep: bool,
    ) {
        assert_eq!(op.ks, 1, "s2a-gpu: res_skip must be a 1x1 conv");
        let rows = total_rows as u32;
        let grid = (op.cout.div_ceil(64), rows.div_ceil(64), 1);
        if let Some(w8) = &op.w8 {
            debug_assert!(
                total_rows * w8.ng as usize <= W8_MAX_ROW_GROUPS,
                "s2a-gpu: W8 res_skip activation scratch overflow (rows={total_rows}, ng={})",
                w8.ng
            );
            if !skip_prep {
                batch.dispatch(
                    &self.pipes.w8_prep,
                    &w8.prep_bg,
                    (w8.nblocks, rows, 1),
                );
            }
            if rows <= 32 {
                batch.dispatch(
                    &self.pipes.w8_gemm,
                    &w8.conv_bg,
                    (op.cout.div_ceil(64), 1, 1),
                );
            } else {
                batch.dispatch(&self.pipes.w8_gemm64, &w8.conv_bg, grid);
            }
            return;
        }
        let bg = op.bg.as_ref().expect("FP32 res_skip without bind group");
        if rows == 1 {
            batch.dispatch(&self.pipes.gemv, bg, (op.cout.div_ceil(64), 1, 1));
        } else {
            batch.dispatch(&self.pipes.gemm, bg, grid);
        }
    }

    fn dispatch_elems_bg(
        &self,
        batch: &mut Batch<'_>,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        total: usize,
    ) {
        if total == 0 {
            return;
        }
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(pipeline, bg, grid);
    }

    fn dispatch_elems(
        &self,
        batch: &mut Batch<'_>,
        pipeline: &wgpu::ComputePipeline,
        op: &ElemOp,
        total: usize,
    ) {
        self.dispatch_elems_bg(batch, pipeline, &op.bg, total);
    }

    /// Compute every timestep-only modulation tensor for all Euler steps in
    /// one batched pass (one row per step).
    fn dispatch_mod_batch(&self, batch: &mut Batch<'_>, steps: usize) {
        let m = steps;
        let len = (m * DIM) as u32;
        self.write_words(&self.dit.sinusoid_batch.uniform, &[m as u32, 0, 0, 0]);
        batch.dispatch(&self.pipes.timestep, &self.dit.sinusoid_batch.bg, (m as u32, 1, 1));
        self.write_words(&self.dit.silu_t_h_batch.uniform, &[len, 0, 0, 0]);
        self.write_words(&self.dit.silu_t1_batch.uniform, &[len, 0, 0, 0]);

        self.set_linear(&self.dit.t0_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.t0_batch, m);
        self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t_h_batch, m * DIM);
        self.set_linear(&self.dit.t_out_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.t_out_batch, m);
        self.set_linear(&self.dit.t2_first_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.t2_first_batch, m);
        self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t_h_batch, m * DIM);
        self.set_linear(&self.dit.t2_out_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.t2_out_batch, m);

        // cond_conv is a 1x1 convolution: dense GEMM over [m, 512] -> [m, 8192]
        // with the same [k, n] weight layout and the same row-major output.
        let cond_conv = &self.dit.cond_conv;
        self.write_words(
            &cond_conv.uniform,
            &[m as u32, cond_conv.cout, cond_conv.cin, 0, 0],
        );
        let grid = (
            cond_conv.cout.div_ceil(64),
            (m as u32).div_ceil(64),
            1,
        );
        batch.dispatch(&self.pipes.gemm, &self.dit.cond_conv_batch_bg, grid);

        for block in &self.dit.blocks {
            self.set_linear(&block.attn_mod_batch, m);
            self.dispatch_mod_linear(batch, &block.attn_mod_batch, m);
            self.set_linear(&block.ffn_mod_batch, m);
            self.dispatch_mod_linear(batch, &block.ffn_mod_batch, m);
        }
        self.set_linear(&self.dit.trans_mod_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.trans_mod_batch, m);
        // silu_t1 runs after every modulation GEMM (they read pre-silu t1)
        // and before final_ada, matching the per-step order.
        self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t1_batch, m * DIM);
        self.set_linear(&self.dit.final_ada_batch, m);
        self.dispatch_mod_linear(batch, &self.dit.final_ada_batch, m);
    }

    fn dispatch_cond(&self, batch: &mut Batch<'_>, sem_rows: usize, target_len: usize) {
        self.dispatch_elems(batch, &self.pipes.embed, &self.cond.embed, sem_rows * 8);
        self.dispatch_linear(batch, &self.cond.out_proj, sem_rows);
        self.dispatch_elems(
            batch,
            &self.pipes.concat_cond,
            &self.cond.concat_cond,
            sem_rows * 2304,
        );
        self.dispatch_linear(batch, &self.cond.encoder_proj, sem_rows);
        self.dispatch_linear(batch, &self.cond.content_in, sem_rows);
        self.dispatch_elems(
            batch,
            &self.pipes.nearest,
            &self.cond.nearest,
            target_len * LR_CH,
        );
        for i in 0..4 {
            self.dispatch_conv(batch, &self.cond.lr_conv[i], target_len, 1);
            batch.dispatch(&self.pipes.gn_red, &self.cond.gn_red[i].bg, (1, 1, 1));
            self.dispatch_elems(
                batch,
                &self.pipes.gn_apply,
                &self.cond.gn_apply[i],
                target_len * LR_CH,
            );
        }
        self.dispatch_conv(batch, &self.cond.lr_out, target_len, 1);
    }

    fn trace_stage(
        &self,
        batch: &mut Batch<'_>,
        trace: &mut Option<&mut dyn FnMut(&str, &[f32], usize)>,
        name: &str,
        buf: &wgpu::Buffer,
        len: usize,
        rows: usize,
    ) -> Result<()> {
        if let Some(cb) = reborrow_trace(&mut *trace) {
            batch.finish();
            let data = download_f32(&self.device, &self.queue, buf, 0, len, READBACK)?;
            cb(name, &data, rows);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dit_eval(
        &self,
        batch: &mut Batch<'_>,
        rows: usize,
        batch_count: usize,
        mut trace: Option<&mut dyn FnMut(&str, &[f32], usize)>,
        wn_rows: usize,
        mod_batch: bool,
    ) -> Result<()> {
        let mq = batch_count * rows;
        // Timestep embeddings t1 (blocks/final) and t2 (WaveNet cond).
        if !mod_batch {
            batch.dispatch(&self.pipes.timestep, &self.dit.sinusoid.bg, (1, 1, 1));
            self.dispatch_linear(batch, &self.dit.t0, 1);
            self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t_h, DIM);
            self.dispatch_linear(batch, &self.dit.t_out, 1);
            self.dispatch_linear(batch, &self.dit.t2_first, 1);
            self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t_h, DIM);
            self.dispatch_linear(batch, &self.dit.t2_out, 1);
        }

        // Input embedding.
        self.dispatch_elems(
            batch,
            &self.pipes.input_embed,
            &self.dit.input_embed,
            mq * 864,
        );
        self.dispatch_linear(batch, &self.dit.proj, mq);
        self.trace_stage(
            batch,
            &mut trace,
            "t_input_embed",
            &self.buf.hidden,
            rows * DIM,
            rows,
        )?;

        let emit_end = S2A_DIT_DEPTH / 2;
        for (idx, block) in self.dit.blocks.iter().enumerate() {
            let receive = idx > S2A_DIT_DEPTH / 2;
            if receive {
                let slot = S2A_DIT_DEPTH - 1 - idx;
                self.dispatch_elems(
                    batch,
                    &self.pipes.concat2,
                    &self.dit.concat2[slot],
                    mq * 1024,
                );
                if let Some(si) = &block.skip_in {
                    self.dispatch_linear(batch, si, mq);
                }
            }
            // Attention with adaptive RMSNorm.
            if !mod_batch {
                self.dispatch_linear(batch, &block.attn_mod, 1);
            }
            if let Some(prep_bg) = &block.attn_norm_prep {
                let bg = if mod_batch {
                    block
                        .attn_norm_prep_batch_bg
                        .as_ref()
                        .expect("batch attn_norm_prep bind group")
                } else {
                    prep_bg
                };
                batch.dispatch(&self.pipes.adaptive_norm_prep, bg, (mq as u32, 1, 1));
                self.dispatch_w8_gemm(batch, &block.wqkv, mq);
            } else {
                let bg = if mod_batch {
                    &block.attn_norm_batch_bg
                } else {
                    &block.attn_norm.bg
                };
                batch.dispatch(&self.pipes.adaptive_norm, bg, (mq as u32, 1, 1));
                self.dispatch_linear(batch, &block.wqkv, mq);
            }
            self.dispatch_elems(batch, &self.pipes.rope, &self.dit.rope, mq * 256);
            batch.dispatch(
                &self.pipes.attention,
                &self.dit.attention.bg,
                ((rows as u32).div_ceil(8), HEADS as u32, batch_count as u32),
            );
            if let Some(add_bg) = &block.wo_w8_add {
                self.dispatch_w8_prep(batch, &block.wo, mq);
                self.dispatch_w8_gemm_bg(batch, &block.wo, add_bg, mq);
            } else if let (true, Some(fused)) = (mq > 1, &block.wo_fused) {
                let grid = (block.wo.n.div_ceil(64), (mq as u32).div_ceil(64), 1);
                batch.dispatch(&self.pipes.gemm_add, fused, grid);
            } else {
                self.dispatch_linear(batch, &block.wo, mq);
                self.dispatch_elems(batch, &self.pipes.add, &self.dit.add_hidden, mq * DIM);
            }

            // SwiGLU FFN.
            if !mod_batch {
                self.dispatch_linear(batch, &block.ffn_mod, 1);
            }
            let use_fused_silu_prep =
                block.w2_prep_silu_mul.is_some() && block.w3_fused.is_none();
            // w1 and w3 read the same normalized input with the same
            // width; W8 w1's prepare feeds both dp4a GEMMs.
            let shared_prep = match (&block.w1.w8, &block.w3.w8) {
                (Some(a), Some(b)) => block.w1.k == block.w3.k && a.ng == b.ng,
                _ => false,
            };
            let fused_ffn_norm = block.ffn_norm_prep.is_some() && shared_prep;
            if let (true, Some(prep_bg)) = (fused_ffn_norm, &block.ffn_norm_prep) {
                let bg = if mod_batch {
                    block
                        .ffn_norm_prep_batch_bg
                        .as_ref()
                        .expect("batch ffn_norm_prep bind group")
                } else {
                    prep_bg
                };
                batch.dispatch(&self.pipes.adaptive_norm_prep, bg, (mq as u32, 1, 1));
                self.dispatch_w8_gemm(batch, &block.w1, mq);
            } else {
                let bg = if mod_batch {
                    &block.ffn_norm_batch_bg
                } else {
                    &block.ffn_norm.bg
                };
                batch.dispatch(&self.pipes.adaptive_norm, bg, (mq as u32, 1, 1));
                self.dispatch_linear(batch, &block.w1, mq);
            }
            if let (true, Some(fused)) = (mq > 1, &block.w3_fused) {
                let grid = (block.w3.n.div_ceil(64), (mq as u32).div_ceil(64), 1);
                batch.dispatch(&self.pipes.gemm_silu_mul, fused, grid);
            } else {
                if shared_prep {
                    self.dispatch_w8_gemm(batch, &block.w3, mq);
                } else {
                    self.dispatch_linear(batch, &block.w3, mq);
                }
                if !use_fused_silu_prep {
                    self.dispatch_elems(
                        batch,
                        &self.pipes.silu_mul,
                        &self.dit.silu_mul,
                        mq * FF_DIM,
                    );
                }
            }
            if use_fused_silu_prep {
                let prep = block.w2_prep_silu_mul.as_ref().expect("fused w2 prep");
                let w8 = block.w2.w8.as_ref().expect("fused w2 prep requires W8 w2");
                let rows = mq as u32;
                debug_assert!(
                    (rows as usize) * (w8.ng as usize) <= W8_MAX_ROW_GROUPS,
                    "s2a-gpu: W8 activation scratch overflow (rows={rows}, ng={})",
                    w8.ng
                );
                batch.dispatch(
                    &self.pipes.w8_prep_silu_mul,
                    prep,
                    (w8.nblocks, rows, 1),
                );
                if let Some(add_bg) = &block.w2_w8_add {
                    self.dispatch_w8_gemm_bg(batch, &block.w2, add_bg, mq);
                } else {
                    self.dispatch_w8_gemm(batch, &block.w2, mq);
                    self.dispatch_elems(batch, &self.pipes.add, &self.dit.add_hidden, mq * DIM);
                }
            } else if let Some(add_bg) = &block.w2_w8_add {
                self.dispatch_w8_prep(batch, &block.w2, mq);
                self.dispatch_w8_gemm_bg(batch, &block.w2, add_bg, mq);
            } else if let (true, Some(fused)) = (mq > 1, &block.w2_fused) {
                let grid = (block.w2.n.div_ceil(64), (mq as u32).div_ceil(64), 1);
                batch.dispatch(&self.pipes.gemm_add, fused, grid);
            } else {
                self.dispatch_linear(batch, &block.w2, mq);
                self.dispatch_elems(batch, &self.pipes.add, &self.dit.add_hidden, mq * DIM);
            }

            if idx < emit_end {
                self.dispatch_elems(batch, &self.pipes.copy, &self.dit.copy_skip[idx], mq * DIM);
            }
            self.trace_stage(
                batch,
                &mut trace,
                &format!("t_block{idx}"),
                &self.buf.hidden,
                rows * DIM,
                rows,
            )?;
        }

        // Transformer norm + long skip.
        if !mod_batch {
            self.dispatch_linear(batch, &self.dit.trans_mod, 1);
        }
        let trans_norm_bg = if mod_batch {
            &self.dit.trans_norm_batch_bg
        } else {
            &self.dit.trans_norm.bg
        };
        batch.dispatch(&self.pipes.adaptive_norm, trans_norm_bg, (mq as u32, 1, 1));
        self.trace_stage(
            batch,
            &mut trace,
            "t_norm",
            &self.buf.x_res,
            rows * DIM,
            rows,
        )?;
        self.dispatch_elems(
            batch,
            &self.pipes.concat_long,
            &self.dit.concat_long,
            mq * 592,
        );
        self.dispatch_linear(batch, &self.dit.skip_linear, mq);
        self.trace_stage(
            batch,
            &mut trace,
            "t_skip",
            &self.buf.x_res,
            rows * DIM,
            rows,
        )?;
        let compact = wn_rows < rows;
        let wn_len = batch_count * wn_rows * DIM;
        if compact {
            self.dispatch_elems(batch, &self.pipes.wn_pack, &self.dit.wn_pack_x, wn_len);
            self.dispatch_linear(batch, &self.dit.conv1_suffix, batch_count * wn_rows);
        } else {
            self.dispatch_linear(batch, &self.dit.conv1, mq);
            self.trace_stage(
                batch,
                &mut trace,
                "t_conv1",
                &self.buf.wn_cur,
                rows * DIM,
                rows,
            )?;
        }

        // WaveNet head.
        if !mod_batch {
            self.dispatch_conv(batch, &self.dit.cond_conv, 1, 1);
        }
        #[cfg(test)]
        self.last_wn_rows.set(wn_rows);
        let (layers, update, add, zero) = self.wavenet_ops(compact);
        self.dispatch_elems(batch, &self.pipes.zero, zero, wn_len);
        for (i, layer) in layers.iter().enumerate() {
            self.dispatch_conv(batch, layer, wn_rows, batch_count);
            if let Some(prep_bg) = &self.dit.gates_prep[i] {
                let bg = if mod_batch {
                    self.dit.gates_prep_batch_bg[i]
                        .as_ref()
                        .expect("batch wn_gate_prep bind group")
                } else {
                    prep_bg
                };
                batch.dispatch(
                    &self.pipes.wn_gate_prep,
                    bg,
                    ((batch_count * wn_rows) as u32, 1, 1),
                );
                self.dispatch_res_skip(batch, &self.dit.res_skip[i], batch_count * wn_rows, true);
            } else {
                let bg = if mod_batch {
                    &self.dit.gates_batch_bg[i]
                } else {
                    &self.dit.gates[i].bg
                };
                self.dispatch_elems_bg(batch, &self.pipes.wn_gate, bg, wn_len);
                self.dispatch_res_skip(batch, &self.dit.res_skip[i], batch_count * wn_rows, false);
            }
            if i < WN_LAYERS - 1 {
                self.dispatch_elems(batch, &self.pipes.wn_update, update, wn_len);
            } else {
                self.dispatch_elems(batch, &self.pipes.add, add, wn_len);
            }
        }
        if compact {
            self.dispatch_elems(batch, &self.pipes.wn_unpack, &self.dit.wn_unpack, mq * DIM);
        }
        if let Some(cb) = reborrow_trace(&mut trace) {
            batch.finish();
            let tm = download_f32(
                &self.device,
                &self.queue,
                &self.buf.wn_out,
                0,
                rows * DIM,
                READBACK,
            )?;
            let mut cm = vec![0.0f32; DIM * rows];
            for r in 0..rows {
                for c in 0..DIM {
                    cm[c * rows + r] = tm[r * DIM + c];
                }
            }
            cb("t_wavenet", &cm, rows);
        }

        // Residual projection + final layer + conv2.
        self.dispatch_linear(batch, &self.dit.res_proj, mq);
        self.trace_stage(
            batch,
            &mut trace,
            "t_res",
            &self.buf.res_buf,
            rows * DIM,
            rows,
        )?;
        self.dispatch_elems(batch, &self.pipes.add, &self.dit.add_wn_res, mq * DIM);
        if !mod_batch {
            self.dispatch_elems(batch, &self.pipes.silu, &self.dit.silu_t1, DIM);
            self.dispatch_linear(batch, &self.dit.final_ada, 1);
        }
        if let Some(prep_bg) = &self.dit.final_ln_prep {
            let bg = if mod_batch {
                self.dit
                    .final_ln_prep_batch_bg
                    .as_ref()
                    .expect("batch final_ln_prep bind group")
            } else {
                prep_bg
            };
            batch.dispatch(&self.pipes.final_ln_prep, bg, (mq as u32, 1, 1));
            self.dispatch_w8_gemm(batch, &self.dit.final_linear, mq);
        } else {
            let bg = if mod_batch {
                &self.dit.final_ln_batch_bg
            } else {
                &self.dit.final_ln.bg
            };
            batch.dispatch(&self.pipes.final_ln, bg, (mq as u32, 1, 1));
            self.dispatch_linear(batch, &self.dit.final_linear, mq);
        }
        self.trace_stage(
            batch,
            &mut trace,
            "t_final",
            &self.buf.x_res,
            rows * DIM,
            rows,
        )?;
        self.dispatch_linear(batch, &self.dit.conv2, mq);
        self.dispatch_elems(
            batch,
            &self.pipes.transpose_mel,
            &self.dit.transpose,
            mq * MEL_DIM,
        );
        self.trace_stage(
            batch,
            &mut trace,
            "t_conv2",
            &self.buf.dphi,
            rows * MEL_DIM,
            rows,
        )?;
        Ok(())
    }

    fn run_conditioning(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_frames: usize,
        target_len: usize,
        batch: usize,
    ) -> Result<()> {
        let sem_rows = codes.len();
        if sem_rows == 0 {
            bail!("s2a-gpu: empty semantic codes");
        }
        if sem_rows > MAX_SEM_ROWS {
            bail!("s2a-gpu: {sem_rows} semantic rows exceed capacity {MAX_SEM_ROWS}");
        }
        if latent.len() != sem_rows * S2A_LM_LATENT {
            bail!(
                "s2a-gpu: latent has {} values, expected {sem_rows}x{S2A_LM_LATENT}",
                latent.len()
            );
        }
        for &code in codes {
            if code as usize >= S2A_CODEBOOK {
                bail!("s2a-gpu: semantic code {code} outside the {S2A_CODEBOOK}-row table");
            }
        }
        if target_len == 0 || target_len > MAX_ROWS {
            bail!("s2a-gpu: target_len {target_len} outside 1..={MAX_ROWS}");
        }
        let rows_total = prompt_frames + target_len;
        if prompt_frames > MAX_ROWS || rows_total > MAX_ROWS {
            bail!("s2a-gpu: prompt+target {rows_total} outside capacity {MAX_ROWS}");
        }
        self.write_cond_uniforms(sem_rows, target_len, prompt_frames, batch);
        self.queue
            .write_buffer(&self.buf.codes, 0, bytemuck::cast_slice(codes));
        self.queue
            .write_buffer(&self.buf.latent, 0, bytemuck::cast_slice(latent));
        let mut batch_ctx = Batch::new(&self.device, &self.queue, &self.primed, "s2a-forward");
        self.dispatch_cond(&mut batch_ctx, sem_rows, target_len);
        self.dispatch_elems(
            &mut batch_ctx,
            &self.pipes.build_mu,
            &self.cond.build_mu,
            batch * rows_total * DIM,
        );
        batch_ctx.finish();
        Ok(())
    }

    fn run_euler_device(
        &self,
        z: &[f32],
        prompt_mel: &[f32],
        spks: &[f32],
        prompt_frames: usize,
        rows: usize,
        n_timesteps: usize,
        cfg_rate: f32,
        mut trace: Option<&mut dyn FnMut(&str, &[f32], usize)>,
    ) -> Result<()> {
        if n_timesteps == 0 {
            bail!("s2a-gpu: n_timesteps must be positive");
        }
        if rows == 0 || rows > MAX_ROWS {
            bail!("s2a-gpu: rows {rows} outside 1..={MAX_ROWS}");
        }
        if prompt_frames > rows {
            bail!("s2a-gpu: prompt_frames {prompt_frames} exceeds rows {rows}");
        }
        if z.len() != MEL_DIM * rows {
            bail!(
                "s2a-gpu: noise has {} values, expected {MEL_DIM}x{rows}",
                z.len()
            );
        }
        if prompt_mel.len() != MEL_DIM * prompt_frames {
            bail!(
                "s2a-gpu: prompt mel has {} values, expected {MEL_DIM}x{prompt_frames}",
                prompt_mel.len()
            );
        }
        if spks.len() != 192 {
            bail!("s2a-gpu: style has {} values, expected 192", spks.len());
        }
        if !cfg_rate.is_finite() {
            bail!("s2a-gpu: cfg_rate must be finite");
        }
        let batch_count = if cfg_rate > 0.0 { 2 } else { 1 };
        let cfg_eff = if cfg_rate > 0.0 { cfg_rate } else { 0.0 };

        self.queue
            .write_buffer(&self.buf.x_state, 0, bytemuck::cast_slice(z));
        self.queue.write_buffer(
            &self.buf.prompt_mel_src,
            0,
            bytemuck::cast_slice(prompt_mel),
        );
        self.queue
            .write_buffer(&self.buf.spks, 0, bytemuck::cast_slice(spks));
        // Euler discards prompt velocities. Retain the left context of every
        // centered convolution; gates and 1x1 residuals do not mix time rows.
        let wn_context: usize = self
            .s2a
            .dit
            .wavenet
            .in_layers
            .iter()
            .map(|c| ((c.ks - 1) * c.dilation) / 2)
            .sum();
        let wn_suffix_rows = if trace.is_none() {
            wavenet_suffix_start(prompt_frames, rows, wn_context).map(|start| rows - start)
        } else {
            None
        };
        let wn_rows = wn_suffix_rows.unwrap_or(rows);
        self.write_dit_uniforms(rows, batch_count, wn_rows);
        self.write_words(
            &self.dit.build_prompt.uniform,
            &[prompt_frames as u32, rows as u32, 0, 0],
        );
        self.write_words(
            &self.dit.zero_prompt.uniform,
            &[rows as u32, prompt_frames as u32, 0, 0],
        );
        if batch_count == 2 {
            self.write_words(
                &self.dit.zero_mu_tail.uniform,
                &[(rows * DIM) as u32, (rows * DIM) as u32, 0, 0],
            );
        }

        let mut batch_ctx = Batch::new(&self.device, &self.queue, &self.primed, "s2a-forward");
        self.dispatch_elems(
            &mut batch_ctx,
            &self.pipes.build_prompt,
            &self.dit.build_prompt,
            MEL_DIM * rows,
        );
        self.dispatch_elems(
            &mut batch_ctx,
            &self.pipes.zero_prompt,
            &self.dit.zero_prompt,
            MEL_DIM * rows,
        );
        if batch_count == 2 {
            self.dispatch_elems(
                &mut batch_ctx,
                &self.pipes.zero,
                &self.dit.zero_mu_tail,
                rows * DIM,
            );
        }

        // Conditioning stays fixed across Euler steps, including the zeroed
        // unconditional half. Recompute after every new input, never per step.
        self.dispatch_linear(&mut batch_ctx, &self.dit.mu_proj, batch_count * rows);
        let n = n_timesteps + 1;
        let t_at = |i: usize| i as f32 / (n - 1) as f32;
        // Replay the exact Euler t/dt recurrence so the batched timestep
        // embeddings see bit-identical t values.
        let mut ts = Vec::with_capacity(n_timesteps);
        let mut dts = Vec::with_capacity(n_timesteps);
        let mut t = t_at(0);
        let mut dt = t_at(1) - t_at(0);
        for step in 1..n {
            ts.push(t);
            dts.push(dt);
            t = t + dt;
            if step < n - 1 {
                dt = t_at(step + 1) - t;
            }
        }
        let batch_mod = n_timesteps > 1 && n_timesteps <= MAX_MOD_STEPS && trace.is_none();
        if batch_mod {
            self.queue
                .write_buffer(&self.mod_batch.t, 0, bytemuck::cast_slice(&ts));
            self.dispatch_mod_batch(&mut batch_ctx, n_timesteps);
        }
        for step in 1..n {
            batch_ctx.finish();
            if batch_mod {
                self.write_mod_row((step - 1) as u32, rows, batch_count, wn_rows);
            } else {
                self.write_timestep(ts[step - 1]);
            }
            self.write_euler_uniform(
                dts[step - 1],
                cfg_eff,
                (MEL_DIM * rows) as u32,
                if batch_count == 2 {
                    (MEL_DIM * rows) as u32
                } else {
                    0
                },
                prompt_frames as u32,
                rows as u32,
            );
            self.record_dit_eval(
                &mut batch_ctx,
                rows,
                batch_count,
                None,
                wn_rows,
                batch_mod,
            )?;
            self.dispatch_elems(
                &mut batch_ctx,
                &self.pipes.euler,
                &self.dit.euler,
                MEL_DIM * rows,
            );
            if let Some(cb) = reborrow_trace(&mut trace) {
                batch_ctx.finish();
                let data = download_f32(
                    &self.device,
                    &self.queue,
                    &self.buf.x_state,
                    0,
                    MEL_DIM * rows,
                    READBACK,
                )?;
                cb(&format!("ode_x{step}"), &data, rows);
            }
        }
        batch_ctx.finish();
        Ok(())
    }

    /// Conditioning + length regulator on the GPU, returning the full `mu`
    /// tensor `[prompt_frames + target_len, 512]`.
    pub fn build_mu(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_frames: usize,
        target_len: usize,
    ) -> Result<Vec<f32>> {
        if prompt_frames > MAX_ROWS || prompt_frames + target_len > MAX_ROWS {
            bail!(
                "s2a-gpu: prompt+target {} outside capacity {MAX_ROWS}",
                prompt_frames + target_len
            );
        }
        self.run_conditioning(codes, latent, prompt_frames, target_len, 1)?;
        let rows = prompt_frames + target_len;
        download_f32(
            &self.device,
            &self.queue,
            &self.buf.mu_buf,
            0,
            rows * DIM,
            READBACK,
        )
    }

    fn velocity_impl(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
        trace: Option<&mut dyn FnMut(&str, &[f32], usize)>,
    ) -> Result<Vec<f32>> {
        if rows == 0 || rows > MAX_ROWS {
            bail!("s2a-gpu: rows {rows} outside 1..={MAX_ROWS}");
        }
        if x.len() != MEL_DIM * rows {
            bail!(
                "s2a-gpu: x has {} values, expected {MEL_DIM}x{rows}",
                x.len()
            );
        }
        if cond.len() != MEL_DIM * rows {
            bail!(
                "s2a-gpu: cond has {} values, expected {MEL_DIM}x{rows}",
                cond.len()
            );
        }
        if mu.len() != rows * DIM {
            bail!("s2a-gpu: mu has {} values, expected {rows}x{DIM}", mu.len());
        }
        if spks.len() != 192 {
            bail!("s2a-gpu: spks has {} values, expected 192", spks.len());
        }
        self.queue
            .write_buffer(&self.buf.x_state, 0, bytemuck::cast_slice(x));
        self.queue
            .write_buffer(&self.buf.prompt_x, 0, bytemuck::cast_slice(cond));
        self.queue
            .write_buffer(&self.buf.mu_buf, 0, bytemuck::cast_slice(mu));
        self.queue
            .write_buffer(&self.buf.spks, 0, bytemuck::cast_slice(spks));
        self.write_dit_uniforms(rows, 1, rows);
        self.write_timestep(t);
        let mut batch_ctx = Batch::new(&self.device, &self.queue, &self.primed, "s2a-forward");
        self.dispatch_linear(&mut batch_ctx, &self.dit.mu_proj, rows);
        self.record_dit_eval(&mut batch_ctx, rows, 1, trace, rows, false)?;
        batch_ctx.finish();
        download_f32(
            &self.device,
            &self.queue,
            &self.buf.dphi,
            0,
            MEL_DIM * rows,
            READBACK,
        )
    }

    /// One velocity-field evaluation on the GPU (conditional branch only).
    pub fn velocity(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.velocity_impl(x, cond, mu, spks, t, rows, None)
    }

    /// Traced velocity-field evaluation; emits the same stage names/layouts as
    /// [`S2a::velocity_traced`] (`t_input_embed`, `t_block*`, `t_norm`,
    /// `t_skip`, `t_conv1`, `t_wavenet`, `t_res`, `t_final`, `t_conv2`).
    #[allow(clippy::too_many_arguments)]
    pub fn velocity_traced(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
        trace: &mut dyn FnMut(&str, &[f32], usize),
    ) -> Result<Vec<f32>> {
        self.velocity_impl(x, cond, mu, spks, t, rows, Some(trace))
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_euler_impl(
        &self,
        z: &[f32],
        mu: &[f32],
        prompt_mel: &[f32],
        spks: &[f32],
        prompt_frames: usize,
        rows: usize,
        n_timesteps: usize,
        cfg_rate: f32,
        trace: Option<&mut dyn FnMut(&str, &[f32], usize)>,
    ) -> Result<Vec<f32>> {
        if rows == 0 || rows > MAX_ROWS {
            bail!("s2a-gpu: rows {rows} outside 1..={MAX_ROWS}");
        }
        if mu.len() != rows * DIM {
            bail!("s2a-gpu: mu has {} values, expected {rows}x{DIM}", mu.len());
        }
        self.queue
            .write_buffer(&self.buf.mu_buf, 0, bytemuck::cast_slice(mu));
        self.run_euler_device(
            z,
            prompt_mel,
            spks,
            prompt_frames,
            rows,
            n_timesteps,
            cfg_rate,
            trace,
        )?;
        download_f32(
            &self.device,
            &self.queue,
            &self.buf.x_state,
            0,
            MEL_DIM * rows,
            READBACK,
        )
    }

    /// The Euler solve with CFG on the GPU (matches `ConditionalCFM.solve_euler`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler(
        &self,
        z: &[f32],
        mu: &[f32],
        prompt_mel: &[f32],
        spks: &[f32],
        prompt_frames: usize,
        rows: usize,
        n_timesteps: usize,
        cfg_rate: f32,
    ) -> Result<Vec<f32>> {
        self.solve_euler_impl(
            z,
            mu,
            prompt_mel,
            spks,
            prompt_frames,
            rows,
            n_timesteps,
            cfg_rate,
            None,
        )
    }

    /// Traced Euler solve; emits `ode_x{step}` after every step as well as
    /// `prompt_x` is not emitted (matching CPU tracing of the ODE states).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler_traced(
        &self,
        z: &[f32],
        mu: &[f32],
        prompt_mel: &[f32],
        spks: &[f32],
        prompt_frames: usize,
        rows: usize,
        n_timesteps: usize,
        cfg_rate: f32,
        trace: &mut dyn FnMut(&str, &[f32], usize),
    ) -> Result<Vec<f32>> {
        self.solve_euler_impl(
            z,
            mu,
            prompt_mel,
            spks,
            prompt_frames,
            rows,
            n_timesteps,
            cfg_rate,
            Some(trace),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inference_impl(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_mel: &[f32],
        prompt_frames: usize,
        spk: &[f32],
        target_len: usize,
        z: &[f32],
        n_timesteps: usize,
        cfg_rate: f32,
        mut trace: Option<&mut dyn FnMut(&str, &[f32], usize)>,
    ) -> Result<Vec<f32>> {
        if target_len == 0 || target_len > MAX_ROWS {
            bail!("s2a-gpu: target_len {target_len} outside 1..={MAX_ROWS}");
        }
        let rows = prompt_frames + target_len;
        if prompt_frames > MAX_ROWS || rows > MAX_ROWS {
            bail!("s2a-gpu: prompt+target {rows} outside capacity {MAX_ROWS}");
        }
        if !cfg_rate.is_finite() {
            bail!("s2a-gpu: cfg_rate must be finite");
        }
        let batch_count = if cfg_rate > 0.0 { 2 } else { 1 };
        self.run_conditioning(codes, latent, prompt_frames, target_len, batch_count)?;
        if let Some(cb) = reborrow_trace(&mut trace) {
            let data = download_f32(
                &self.device,
                &self.queue,
                &self.buf.mu_buf,
                0,
                rows * DIM,
                READBACK,
            )?;
            cb("mu", &data, rows);
        }
        self.run_euler_device(
            z,
            prompt_mel,
            spk,
            prompt_frames,
            rows,
            n_timesteps,
            cfg_rate,
            reborrow_trace(&mut trace),
        )?;
        self.write_words(
            &self.dit.drop_prompt.uniform,
            &[rows as u32, prompt_frames as u32, target_len as u32, 0],
        );
        let mut batch_ctx = Batch::new(&self.device, &self.queue, &self.primed, "s2a-forward");
        self.dispatch_elems(
            &mut batch_ctx,
            &self.pipes.drop_prompt,
            &self.dit.drop_prompt,
            MEL_DIM * target_len,
        );
        batch_ctx.finish();
        let mel = download_f32(
            &self.device,
            &self.queue,
            &self.buf.final_mel,
            0,
            MEL_DIM * target_len,
            READBACK,
        )?;
        if let Some(cb) = reborrow_trace(&mut trace) {
            cb("mel", &mel, target_len);
        }
        Ok(mel)
    }

    /// Full S2A inference on the GPU: semantic codes + LLM latents + prompt mel
    /// `(80, prompt_frames)` + style + explicit Gaussian `z (80, prompt+target)`
    /// + step count and CFG -> mel `(80, target_len)`.
    #[allow(clippy::too_many_arguments)]
    pub fn inference(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_mel: &[f32],
        prompt_frames: usize,
        spk: &[f32],
        target_len: usize,
        z: &[f32],
        n_timesteps: usize,
        cfg_rate: f32,
    ) -> Result<Vec<f32>> {
        self.inference_impl(
            codes,
            latent,
            prompt_mel,
            prompt_frames,
            spk,
            target_len,
            z,
            n_timesteps,
            cfg_rate,
            None,
        )
    }

    /// Traced full inference; emits `mu`, `ode_x{step}` for every ODE step and
    /// `mel` (channel-major `(80, target_len)`), downloading only in trace mode.
    #[allow(clippy::too_many_arguments)]
    pub fn inference_traced(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_mel: &[f32],
        prompt_frames: usize,
        spk: &[f32],
        target_len: usize,
        z: &[f32],
        n_timesteps: usize,
        cfg_rate: f32,
        trace: &mut dyn FnMut(&str, &[f32], usize),
    ) -> Result<Vec<f32>> {
        self.inference_impl(
            codes,
            latent,
            prompt_mel,
            prompt_frames,
            spk,
            target_len,
            z,
            n_timesteps,
            cfg_rate,
            Some(trace),
        )
    }

    /// The reference initial-noise draw shape: `(80, prompt + target)`.
    pub fn noise_samples(prompt_frames: usize, target_len: usize) -> usize {
        MEL_DIM * (prompt_frames + target_len)
    }

    // End of part 2.
}

fn reborrow_trace<'a, 'b>(
    trace: &'a mut Option<&'b mut dyn FnMut(&str, &[f32], usize)>,
) -> Option<&'a mut dyn FnMut(&str, &[f32], usize)>
where
    'b: 'a,
{
    match trace {
        Some(t) => Some(&mut **t),
        None => None,
    }
}
