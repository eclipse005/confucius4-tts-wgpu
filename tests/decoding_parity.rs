//! Differential parity tests for public decoding primitives.
//!
//! The reference functions below are dense, independent copies of the
//! pre-optimization (`c18806a`) implementations. Outputs are compared bitwise,
//! including signed zeros, and RNG state is checked through `next_u64`.

use confucius4_tts_wgpu::decoding::{
    apply_top_p, sample_multinomial_without_replacement, DecodeRng,
};

const FILTER_VALUE: f32 = f32::NEG_INFINITY;

fn oracle_apply_top_p(scores: &mut [f32], top_p: f32, min_tokens_to_keep: usize) {
    if top_p >= 1.0 || scores.is_empty() {
        return;
    }
    let n = scores.len();
    let keep = min_tokens_to_keep.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));

    let max = scores[order[n - 1]];
    let mut exps = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for (pos, &idx) in order.iter().enumerate() {
        let e = (scores[idx] - max).exp();
        exps[pos] = e;
        sum += e;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return;
    }
    let cutoff = 1.0f32 - top_p;
    let mut remove = vec![false; n];
    let mut cumulative = 0.0f32;
    for pos in 0..n {
        cumulative += exps[pos] / sum;
        remove[pos] = cumulative <= cutoff;
    }
    for pos in n.saturating_sub(keep)..n {
        remove[pos] = false;
    }
    for (pos, &idx) in order.iter().enumerate() {
        if remove[pos] {
            scores[idx] = FILTER_VALUE;
        }
    }
}

fn oracle_sample(probs: &[f32], k: usize, rng: &mut DecodeRng) -> Result<Vec<usize>, ()> {
    if k == 0 || k > probs.len() {
        return Err(());
    }
    let mut weights: Vec<f64> = probs
        .iter()
        .map(|&p| {
            if p > 0.0 && p.is_finite() {
                p as f64
            } else {
                0.0
            }
        })
        .collect();
    if !weights.iter().any(|&w| w > 0.0) {
        return Err(());
    }
    let mut used = vec![false; weights.len()];
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let total: f64 = weights.iter().sum();
        let chosen = if total > 0.0 {
            let target = rng.next_f64() * total;
            let mut cumulative = 0.0f64;
            let mut picked = None;
            for (i, &w) in weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                cumulative += w;
                if target < cumulative {
                    picked = Some(i);
                    break;
                }
            }
            match picked.or_else(|| weights.iter().rposition(|&w| w > 0.0)) {
                Some(i) => i,
                None => return Err(()),
            }
        } else {
            (0..weights.len()).find(|&i| !used[i]).ok_or(())?
        };
        used[chosen] = true;
        weights[chosen] = 0.0;
        out.push(chosen);
    }
    Ok(out)
}

fn assert_top_p_matches(mut scores: Vec<f32>, top_p: f32, min_keep: usize) {
    let mut expected = scores.clone();
    oracle_apply_top_p(&mut expected, top_p, min_keep);
    apply_top_p(&mut scores, top_p, min_keep);
    for (i, (&got, &want)) in scores.iter().zip(&expected).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "apply_top_p mismatch at {i}: got {got:?} want {want:?} \
             (top_p={top_p}, min_keep={min_keep}, len={})",
            scores.len()
        );
    }
}

fn assert_sample_matches(probs: &[f32], k: usize, seed: u64) {
    let mut got_rng = DecodeRng::new(seed);
    let mut want_rng = DecodeRng::new(seed);
    let got = sample_multinomial_without_replacement(probs, k, &mut got_rng);
    let want = oracle_sample(probs, k, &mut want_rng);
    match (got, want) {
        (Ok(got), Ok(want)) => {
            assert_eq!(got, want, "indices mismatch: k={k} seed={seed}");
        }
        (Err(_), Err(())) => {}
        (got, want) => panic!("error parity mismatch: got={got:?} want={want:?}"),
    }
    for _ in 0..2 {
        assert_eq!(
            got_rng.next_u64(),
            want_rng.next_u64(),
            "RNG state mismatch: k={k} seed={seed}"
        );
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn pseudo_logits(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            let v = (next_u64(&mut state) >> 40) as i32 % 19 - 9;
            v as f32 * 0.375
        })
        .collect()
}

#[test]
fn apply_top_p_matches_dense_reference_on_edges_and_ties() {
    let tiny_p = f32::from_bits(1);
    let just_below_one = f32::from_bits(1.0f32.to_bits() - 1);
    let top_ps = [0.0, tiny_p, 0.5, 0.79, 0.8, just_below_one, 1.0, 1.5];
    let keeps = [0, 1, 2, 3, 5, usize::MAX];

    let cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![0.0],
        vec![-0.0, 0.0],
        vec![0.0, -0.0, 1.0, 1.0, -1.0],
        vec![2.0, 2.0, 2.0, 2.0, 2.0],
        vec![1.0, 1.0, 0.0, -0.0, -1.0, -1.0],
        vec![-1.0e9, 0.0, 1.0e9, 0.0],
        vec![f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 1.0, -0.0],
        vec![f32::NEG_INFINITY; 6],
        vec![
            f32::NEG_INFINITY,
            -0.5,
            f32::NEG_INFINITY,
            -0.5,
            f32::NEG_INFINITY,
        ],
        vec![f32::NAN, -1.0, 0.0, 1.0, f32::NEG_INFINITY, f32::INFINITY],
        vec![f32::NAN, 0.0, 1.0, -0.0],
        vec![f32::INFINITY, 0.0, 1.0, -1.0],
        vec![f32::MIN_POSITIVE, 0.0, f32::from_bits(1), 1.0, 80.0],
    ];
    for scores in &cases {
        for &top_p in &top_ps {
            for &min_keep in &keeps {
                assert_top_p_matches(scores.clone(), top_p, min_keep);
            }
        }
    }
}

#[test]
fn apply_top_p_matches_dense_reference_on_dense_and_sparse_inputs() {
    let top_ps = [0.01, 0.5, 0.8, 0.999_999_94, 1.0];
    let keeps = [0, 1, 2, 4];
    for (case, len) in [1usize, 2, 3, 5, 8, 16, 33, 64].into_iter().enumerate() {
        for seed in 0..4u64 {
            let dense = pseudo_logits(len, seed * 101 + case as u64);
            for &top_p in &top_ps {
                for &min_keep in &keeps {
                    assert_top_p_matches(dense.clone(), top_p, min_keep);
                }
            }
            let mut sparse = vec![f32::NEG_INFINITY; len];
            let mut state = seed.wrapping_mul(7919).wrapping_add(len as u64);
            for i in 0..len {
                if next_u64(&mut state) % 5 == 0 {
                    sparse[i] = ((next_u64(&mut state) >> 54) as f32 - 512.0) / 128.0;
                }
            }
            for &top_p in &top_ps {
                for &min_keep in &keeps {
                    assert_top_p_matches(sparse.clone(), top_p, min_keep);
                }
            }
        }
    }

    const VOCAB: usize = 8194;
    for &top_p in &[0.1, 0.8, 0.95, 1.0] {
        for &min_keep in &[1, 2, 30] {
            assert_top_p_matches(vec![f32::NEG_INFINITY; VOCAB], top_p, min_keep);
            let mut sparse = vec![f32::NEG_INFINITY; VOCAB];
            let mut state = 0x1234_5678_9abc_def0u64;
            for i in (7..VOCAB).step_by(311) {
                sparse[i] = ((next_u64(&mut state) >> 54) as f32 - 512.0) / 128.0;
            }
            assert_top_p_matches(sparse, top_p, min_keep);
        }
    }
}

#[test]
fn sample_matches_dense_reference_with_rng_state_across_seeds_ties_and_sparse_vocab() {
    let seeds = [0, 1, 7, 42, 0x9E37_79B9_7F4A_7C15, u64::MAX];
    let vectors: Vec<Vec<f32>> = vec![
        vec![0.5, 0.3, 0.15, 0.05, 0.0, 0.0],
        vec![0.25, 0.25, 0.25, 0.25],
        vec![1.0, 1.0, 1.0],
        vec![0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, 0.2, 0.0, 0.3],
        vec![f32::MIN_POSITIVE, f32::from_bits(1), 1.0, f32::MAX],
        vec![0.0, 0.0, 0.7, 0.0],
        vec![1.0],
    ];
    for probs in &vectors {
        for seed in seeds {
            for k in 1..=probs.len() {
                assert_sample_matches(probs, k, seed);
            }
        }
    }

    let mut vocab_probs = vec![0.0f32; 8194];
    let mut state = 0x0f0e_0d0c_0b0a_0908u64;
    for &idx in &[
        0usize, 17, 30, 63, 511, 1024, 2048, 3000, 4096, 5000, 6000, 7000, 8000, 8193,
    ] {
        vocab_probs[idx] = ((next_u64(&mut state) >> 40) as f32 + 1.0) * 0.001;
    }
    for seed in [0, 1, 42, u64::MAX] {
        for k in [1, 6, 14, 20] {
            assert_sample_matches(&vocab_probs, k, seed);
        }
    }
}

#[test]
fn sample_matches_dense_reference_on_exhaustion_and_invalid_inputs() {
    let probs = [0.2f32, 0.0, -1.0, f32::NAN, f32::INFINITY, 0.3, -0.0, 0.5];
    for seed in [0, 3, 42, u64::MAX] {
        for k in 1..=probs.len() {
            assert_sample_matches(&probs, k, seed);
        }
        for k in [0, probs.len() + 1, usize::MAX] {
            assert_sample_matches(&probs, k, seed);
        }
        for bad in [
            vec![],
            vec![0.0, 0.0],
            vec![-1.0, -0.0, f32::NAN, f32::INFINITY],
        ] {
            for k in [0, 1, bad.len().max(1), bad.len() + 1] {
                assert_sample_matches(&bad, k, seed);
            }
        }
    }
    let all_masked = vec![0.0f32; 8194];
    assert_sample_matches(&all_masked, 1, 42);
    assert_sample_matches(&all_masked, 8194, 42);
    assert_sample_matches(&all_masked, 0, 42);
    assert_sample_matches(&all_masked, 8195, 42);
}
