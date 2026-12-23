use super::cache::plan_beam_slots;
use super::*;
use crate::config::T2S_BOS;
use crate::decoding::DecodeOptions;
use anyhow::{bail, Context, Result};

#[test]
fn all_shaders_validate_with_naga() {
    for (name, source) in SHADERS {
        let bytes = validate_shader(name, source).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
    }
}

fn all_permutations(n: usize) -> Vec<Vec<usize>> {
    fn rec(n: usize, cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == n {
            out.push(cur.clone());
            return;
        }
        for i in 0..n {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                rec(n, cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(n);
    let mut used = vec![false; n];
    rec(n, &mut cur, &mut used, &mut out);
    out
}

fn all_parent_vectors(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for mask in 0..n.pow(n as u32) {
        let mut x = mask;
        let mut parents = Vec::with_capacity(n);
        for _ in 0..n {
            parents.push(x % n);
            x /= n;
        }
        out.push(parents);
    }
    out
}

#[test]
fn beam_slot_plan_covers_all_permutations_and_duplicates_for_2_to_4_beams() {
    for nb in 2..=4usize {
        let perms = all_permutations(nb);
        let parent_vectors = all_parent_vectors(nb);
        for current in &perms {
            for parents in &parent_vectors {
                let plan = plan_beam_slots(current, parents).unwrap_or_else(|e| {
                    panic!("nb={nb} current={current:?} parents={parents:?}: {e:#}")
                });
                let mut sorted_next = plan.next.clone();
                sorted_next.sort_unstable();
                assert_eq!(
                    sorted_next,
                    (0..nb).collect::<Vec<_>>(),
                    "next mapping must be a permutation for current={current:?} parents={parents:?}"
                );
                let parent_physical: Vec<usize> = parents.iter().map(|&p| current[p]).collect();
                let mut is_parent = vec![false; nb];
                for &slot in &parent_physical {
                    is_parent[slot] = true;
                }
                let mut first_seen = vec![false; nb];
                let mut dup_logicals = Vec::new();
                for (logical, &physical) in parent_physical.iter().enumerate() {
                    if !first_seen[physical] {
                        first_seen[physical] = true;
                        assert_eq!(
                            plan.next[logical], physical,
                            "first child must keep parent slot: current={current:?} parents={parents:?}"
                        );
                    } else {
                        dup_logicals.push(logical);
                    }
                }
                assert_eq!(
                    plan.copies.len(),
                    dup_logicals.len(),
                    "one copy per duplicate child: current={current:?} parents={parents:?}"
                );
                let mut copy_dsts = vec![false; nb];
                for (idx, &logical) in dup_logicals.iter().enumerate() {
                    let (src, dst) = plan.copies[idx];
                    assert_eq!(
                        src, parent_physical[logical],
                        "copy source must be parent slot: current={current:?} parents={parents:?}"
                    );
                    assert_eq!(
                        dst, plan.next[logical],
                        "copy destination must match new mapping: current={current:?} parents={parents:?}"
                    );
                    assert!(
                        !is_parent[dst],
                        "duplicate destination must not be a parent slot: current={current:?} parents={parents:?}"
                    );
                    assert!(!copy_dsts[dst], "duplicate destinations must be unique");
                    copy_dsts[dst] = true;
                }
                let distinct_parents = parent_physical
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                if distinct_parents == nb {
                    assert!(
                        plan.copies.is_empty(),
                        "permutation must need zero copies: current={current:?} parents={parents:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires discrete Vulkan GPU, C4_MODEL_DIR and C4_GOLDEN"]
fn sampled_beam_batch_matches_serial_reference_for_2_3_4_beams() -> Result<()> {
    if crate::golden::dir().is_none() {
        bail!("C4_GOLDEN is not set to an existing golden directory");
    }
    let paths =
        crate::config::Paths::discover(None).context("resolve model roots from C4_MODEL_DIR")?;
    let device = std::env::var("C4_DEVICE").ok();
    let mut gpu = T2sGpu::load(&paths.t2s, device.as_deref())?;
    let ids = crate::golden::load("ids")?.context("missing golden ids.npy")?;
    let semantic = crate::golden::load("semantic")?.context("missing golden semantic.npy")?;
    let text_ids: Vec<u32> = ids.data.iter().map(|v| *v as u32).collect();
    let frames = semantic.shape[0];
    let start_rows = 1 + text_ids.len() + 1;

    for num_beams in 2..=4usize {
        let embeds = gpu
            .t2s
            .prepare_embeds(&text_ids, &[T2S_BOS], &semantic.data, frames)?;
        gpu.queue
            .write_buffer(&gpu.scratch.x, 0, bytemuck::cast_slice(&embeds));
        let prefill = gpu.run_forward(
            start_rows,
            0,
            Some((start_rows - 1, 1)),
            None,
            false,
            W8Precision::A32,
        )?;
        let prefill_logits = prefill
            .logits
            .context("sampled beam regression: prefill produced no logits")?;

        let mut opts = DecodeOptions::default();
        opts.num_beams = num_beams;
        opts.max_length = start_rows + 8;
        opts.seed = 123;

        let batched = gpu
            .sample_beam_search(start_rows, &opts, &prefill_logits)
            .with_context(|| format!("batched beam search failed for {num_beams} beams"))?;
        let serial = gpu
            .sample_beam_search_serial_reference(start_rows, &opts, &prefill_logits)
            .with_context(|| format!("serial beam search failed for {num_beams} beams"))?;
        assert_eq!(
            batched, serial,
            "batched beam search diverged from serial reference for num_beams={num_beams}"
        );
        // On array-capable adapters, exercise the per-slot fallback too.
        if let Some(layout) = gpu.attn_beam_bgl.take() {
            let fallback = gpu.sample_beam_search(start_rows, &opts, &prefill_logits)?;
            gpu.attn_beam_bgl = Some(layout);
            assert_eq!(fallback, serial, "per-slot decode diverged for {num_beams} beams");
        }
    }
    Ok(())
}
