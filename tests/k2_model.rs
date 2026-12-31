//! CLN-0: a numerical gradient check and a tiny overfit run (procedure step 11).

use ffhq_diffusion_rs::k2::graph::{gen_split, Sample, MAX_NODES, TRAIN};
use ffhq_diffusion_rs::k2::model::{
    bce_grad, bce_with_logits, Cln0, Cln0Config, Deep, DeepConfig, Looped, LoopedConfig,
};
use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::unet::Rng;

fn tiny_cfg() -> Cln0Config {
    Cln0Config {
        slots: 4,
        d: 8,
        k: 3,
        heads: 2,
        cycles: 2,
        d_ff: 12,
        enc_hops: 2,
    }
}

/// A small deterministic graph input: `l` active slots, random edges, source 0, target l-1.
fn tiny_graph(l: usize, seed: u64) -> data::GraphInput {
    let mut rng = Rng::new(seed);
    let mut flags = vec![0f32; l * data::FLAGS];
    let mut adj = vec![0f32; l * l];
    let mut mask = vec![0u8; l];
    for i in 0..l {
        mask[i] = 1;
        flags[i * data::FLAGS + 2] = 1.0;
        for j in 0..l {
            if i != j && rng.next_f32() < 0.35 {
                adj[i * l + j] = 1.0;
            }
        }
    }
    flags[0] = 1.0;
    flags[(l - 1) * data::FLAGS + 1] = 1.0;
    data::GraphInput { flags, adj, mask }
}

fn loss_of(m: &Cln0, g: &data::GraphInput, target: f32) -> f32 {
    let (logit, _) = m.forward(g, target);
    bce_with_logits(logit, target)
}

#[test]
fn cln0_gradients_match_finite_differences() {
    let cfg = tiny_cfg();
    let m = Cln0::init(cfg, 3);
    let g0 = tiny_graph(cfg.slots, 17);
    let target = 1.0f32;

    let (logit, cache) = m.forward(&g0, target);
    let g = m.backward(&cache, bce_grad(logit, target)).to_flat();
    let flat = m.to_flat();
    assert_eq!(g.len(), flat.len(), "grad and param lengths");
    assert!(g.iter().all(|v| v.is_finite()), "non-finite gradient");

    let eps = 1e-2f32;
    let mut worst = 0f32;
    let mut worst_i = 0usize;
    let mut worst_num = 0f32;
    for i in (0..flat.len()).step_by(29) {
        let mut p1 = flat.clone();
        p1[i] += eps;
        let mut p2 = flat.clone();
        p2[i] -= eps;
        let l1 = loss_of(&Cln0::from_flat(cfg, &p1), &g0, target);
        let l2 = loss_of(&Cln0::from_flat(cfg, &p2), &g0, target);
        let num = (l1 - l2) / (2.0 * eps);
        let d = (num - g[i]).abs();
        if d > worst {
            worst = d;
            worst_i = i;
            worst_num = num;
        }
    }
    println!(
        "cln0 finite diff: worst abs diff {worst:.2e} at param {worst_i} (numeric {worst_num:.4}, analytic {:.4})",
        g[worst_i]
    );
    assert!(worst < 2e-2, "gradient mismatch {worst} at {worst_i}");
}

#[test]
fn cln0_can_overfit_a_tiny_batch() {
    // a real (tiny) graph batch: 16 samples from the training split
    let mut rng = Rng::new(5);
    let (samples, _) = gen_split(&mut rng, &TRAIN, 16);
    let cfg = Cln0Config {
        slots: 32,
        d: 32,
        k: 4,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let mut m = Cln0::init(cfg, 7);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut enc_rng = Rng::new(11);
    let encoded: Vec<(data::GraphInput, f32)> = samples
        .iter()
        .map(|s| {
            let map = data::random_slot_map(&mut enc_rng, s.n);
            (data::encode_graph(s, &map).unwrap(), s.label as u8 as f32)
        })
        .collect();

    let mut first = 0f32;
    let mut best = f32::INFINITY;
    let mut last = 0f32;
    for step in 1..=80 {
        let mut acc = vec![0f32; flat.len()];
        let mut loss = 0f32;
        for (g, y) in &encoded {
            let (logit, cache) = m.forward(g, *y);
            loss += bce_with_logits(logit, *y);
            let g = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += g[i];
            }
        }
        let n = encoded.len() as f32;
        loss /= n;
        for a in acc.iter_mut() {
            *a /= n;
        }
        // global gradient-norm clip at 1.0, as the trainer does: without it lr 3e-3
        // oscillates on this config
        let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for a in acc.iter_mut() {
                *a *= k;
            }
        }
        if step == 1 {
            first = loss;
        }
        if loss < best {
            best = loss;
        }
        last = loss;
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, 1e-3, 0.9, 0.999, 1e-8, 0.0,
        );
        m = Cln0::from_flat(cfg, &flat);
    }
    println!("cln0 overfit: loss {first:.4} -> best {best:.4} (last {last:.4}) over 80 steps");
    assert!(
        best < first * 0.85,
        "loss did not fall: first {first}, best {best}"
    );
}

#[test]
fn looped_can_overfit_a_tiny_batch() {
    // the same deterministic 16-example batch, seeds and 80-step criterion as the CLN-0
    // overfit test (Cycle 005)
    let mut rng = Rng::new(5);
    let (samples, _) = gen_split(&mut rng, &TRAIN, 16);
    let cfg = LoopedConfig {
        slots: 32,
        d: 32,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let mut m = Looped::init(cfg, 7);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut enc_rng = Rng::new(11);
    let encoded: Vec<(data::GraphInput, f32)> = samples
        .iter()
        .map(|s| {
            let map = data::random_slot_map(&mut enc_rng, s.n);
            (data::encode_graph(s, &map).unwrap(), s.label as u8 as f32)
        })
        .collect();

    let mut first = 0f32;
    let mut best = f32::INFINITY;
    let mut last = 0f32;
    for step in 1..=80 {
        let mut acc = vec![0f32; flat.len()];
        let mut loss = 0f32;
        for (g, y) in &encoded {
            let (logit, cache) = m.forward(g);
            loss += bce_with_logits(logit, *y);
            let gr = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += gr[i];
            }
        }
        let n = encoded.len() as f32;
        loss /= n;
        for a in acc.iter_mut() {
            *a /= n;
        }
        let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for a in acc.iter_mut() {
                *a *= k;
            }
        }
        if step == 1 {
            first = loss;
        }
        if loss < best {
            best = loss;
        }
        last = loss;
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, 1e-3, 0.9, 0.999, 1e-8, 0.0,
        );
        m = Looped::from_flat(cfg, &flat);
    }
    println!("looped overfit: loss {first:.4} -> best {best:.4} (last {last:.4}) over 80 steps");
    assert!(
        best < first * 0.85,
        "loss did not fall: first {first}, best {best}"
    );
}

// ---------------------------------------------------------------------------------------
// Deep Transformer baseline (Cycle 006): a non-recurrent stack of independent blocks.
// ---------------------------------------------------------------------------------------

#[test]
fn deep_transformer_can_overfit_a_tiny_batch() {
    // the same deterministic 16-example batch, seeds and 80-step criterion as the two
    // recurrent fit tests
    let mut rng = Rng::new(5);
    let (samples, _) = gen_split(&mut rng, &TRAIN, 16);
    let cfg = DeepConfig {
        slots: 32,
        d: 32,
        heads: 4,
        layers: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let mut m = Deep::init(cfg, 7);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut enc_rng = Rng::new(11);
    let encoded: Vec<(data::GraphInput, f32)> = samples
        .iter()
        .map(|s| {
            let map = data::random_slot_map(&mut enc_rng, s.n);
            (data::encode_graph(s, &map).unwrap(), s.label as u8 as f32)
        })
        .collect();

    let mut first = 0f32;
    let mut best = f32::INFINITY;
    let mut last = 0f32;
    for step in 1..=80 {
        let mut acc = vec![0f32; flat.len()];
        let mut loss = 0f32;
        for (g, y) in &encoded {
            let (logit, cache) = m.forward(g);
            loss += bce_with_logits(logit, *y);
            let gr = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += gr[i];
            }
        }
        let n = encoded.len() as f32;
        loss /= n;
        for a in acc.iter_mut() {
            *a /= n;
        }
        let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for a in acc.iter_mut() {
                *a *= k;
            }
        }
        if step == 1 {
            first = loss;
        }
        if loss < best {
            best = loss;
        }
        last = loss;
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, 1e-3, 0.9, 0.999, 1e-8, 0.0,
        );
        m = Deep::from_flat(cfg, &flat);
    }
    println!("deep overfit: loss {first:.4} -> best {best:.4} (last {last:.4}) over 80 steps");
    assert!(
        best < first * 0.85,
        "loss did not fall: first {first}, best {best}"
    );
}

#[test]
fn deep_gradients_match_finite_differences() {
    let cfg = DeepConfig {
        slots: 4,
        d: 8,
        heads: 2,
        layers: 2,
        d_ff: 12,
        enc_hops: 2,
    };
    let m = Deep::init(cfg, 3);
    let g0 = tiny_graph(cfg.slots, 17);
    let target = 1.0f32;
    let (logit, cache) = m.forward(&g0);
    let gr = m.backward(&cache, bce_grad(logit, target)).to_flat();
    let flat = m.to_flat();
    assert_eq!(gr.len(), flat.len(), "grad and param lengths");
    assert!(gr.iter().all(|v| v.is_finite()), "non-finite gradient");

    let eps = 1e-2f32;
    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for i in (0..flat.len()).step_by(29) {
        let mut p1 = flat.clone();
        p1[i] += eps;
        let mut p2 = flat.clone();
        p2[i] -= eps;
        let l1 = bce_with_logits(Deep::from_flat(cfg, &p1).forward(&g0).0, target);
        let l2 = bce_with_logits(Deep::from_flat(cfg, &p2).forward(&g0).0, target);
        let num = (l1 - l2) / (2.0 * eps);
        let d = (num - gr[i]).abs();
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    println!("deep finite diff: worst abs diff {worst:.2e} at param {worst_i}");
    assert!(worst < 2e-2, "gradient mismatch {worst} at {worst_i}");
}

#[test]
fn deep_parameter_roundtrip_and_forward() {
    let cfg = DeepConfig {
        slots: 32,
        d: 16,
        heads: 4,
        layers: 3,
        d_ff: 32,
        enc_hops: 4,
    };
    let m = Deep::init(cfg, 5);
    let flat = m.to_flat();
    assert_eq!(flat.len(), m.n_params(), "flat length equals n_params");
    let back = Deep::from_flat(cfg, &flat);
    assert_eq!(back.to_flat(), flat, "to_flat/from_flat round-trip");
    assert_eq!(back.layers.len(), 3, "three independent blocks");
    // the blocks must not be weight-shared: perturb one block and the logit changes
    let (s, map) = invariance_fixture();
    let g = data::encode_graph(&s, &map).unwrap();
    let (l0, _) = m.forward(&g);
    assert!(l0.is_finite());
    let mut flat2 = flat.clone();
    // first layer's wq starts after the encoder (wf 3d, bf d, ws hops*d*d, wn hops*d*d, bh hops*d)
    let d = cfg.d;
    let enc_len = 3 * d + d + 2 * cfg.enc_hops * d * d + cfg.enc_hops * d;
    let layer_len = 4 * d + 4 * d * d + d * cfg.d_ff + cfg.d_ff + cfg.d_ff * d + d;
    flat2[enc_len + 2 * d] += 0.5; // layer 0 ln1_w[0] -> layer 0 wq region starts at +2d
    let m2 = Deep::from_flat(cfg, &flat2);
    let (l1, _) = m2.forward(&g);
    assert!((l0 - l1).abs() > 0.0, "block 0 parameters affect the output");
    // and a change in the LAST block is independent of the first block's parameters
    let mut flat3 = flat.clone();
    flat3[enc_len + 2 * layer_len + 2 * d] += 0.5;
    let m3 = Deep::from_flat(cfg, &flat3);
    let (l3, _) = m3.forward(&g);
    assert!((l0 - l3).abs() > 0.0, "last block parameters affect the output");
}

#[test]
fn deep_is_invariant_to_slot_permutation() {
    let cfg = DeepConfig {
        slots: 32,
        d: 32,
        heads: 4,
        layers: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let m = Deep::init(cfg, 7);
    let (s, map) = invariance_fixture();
    let g = data::encode_graph(&s, &map).unwrap();
    let p = fixed_perm();
    let gp = permute_graph(&g, &p);
    let (l1, _) = m.forward(&g);
    let (l2, _) = m.forward(&gp);
    println!(
        "deep permutation: logit {l1:.6} vs {l2:.6}, |diff| {:.2e}",
        (l1 - l2).abs()
    );
    assert!(l1.is_finite() && l2.is_finite());
    assert!(
        (l1 - l2).abs() < 1e-4,
        "Deep logit must not change under a slot permutation (diff {:.2e})",
        (l1 - l2).abs()
    );
    // the shared encoder is the same one the recurrent models use
    let h1 = m.encode(&g);
    let h2 = m.encode(&gp);
    let d = cfg.d;
    let mut worst = 0f32;
    for i in 0..MAX_NODES {
        for t in 0..d {
            worst = worst.max((h2[p[i] * d + t] - h1[i * d + t]).abs());
        }
    }
    println!("deep encoder equivariance: worst |diff| {worst:.2e}");
    assert!(worst < 1e-5, "deep encoder must be equivariant (worst {worst:.2e})");
}

/// The looped Transformer's manual backward, checked the same way.
#[test]
fn looped_gradients_match_finite_differences() {
    let cfg = LoopedConfig {
        slots: 4,
        d: 8,
        heads: 2,
        cycles: 2,
        d_ff: 12,
        enc_hops: 2,
    };
    let m = Looped::init(cfg, 3);
    let g0 = tiny_graph(cfg.slots, 17);
    let target = 1.0f32;

    let (logit, cache) = m.forward(&g0);
    let g = m.backward(&cache, bce_grad(logit, target)).to_flat();
    let flat = m.to_flat();
    assert_eq!(g.len(), flat.len());
    assert!(g.iter().all(|v| v.is_finite()));

    let eps = 1e-2f32;
    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for i in (0..flat.len()).step_by(29) {
        let mut p1 = flat.clone();
        p1[i] += eps;
        let mut p2 = flat.clone();
        p2[i] -= eps;
        let l1 = bce_with_logits(Looped::from_flat(cfg, &p1).forward(&g0).0, target);
        let l2 = bce_with_logits(Looped::from_flat(cfg, &p2).forward(&g0).0, target);
        let num = (l1 - l2) / (2.0 * eps);
        let d = (num - g[i]).abs();
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    println!("looped finite diff: worst abs diff {worst:.2e} at param {worst_i}");
    assert!(worst < 2e-2, "gradient mismatch {worst} at {worst_i}");
}

// ---------------------------------------------------------------------------------------
// Cycle 002 — model-level node-permutation invariance (proof ledger R4).
//
// A permutation p of the 32 slots (old slot i -> new slot p[i]) is applied to an already
// encoded sample: adjacency columns follow the slot map, identity bits follow it too,
// the three flags are copied, and the mask moves with the slot. The same graph and query
// must then produce the same logit.
// ---------------------------------------------------------------------------------------

/// Permute an encoded sample: old slot `i` moves to new slot `p[i]` (a bijection of 0..32).
fn permute_encoded(x: &[f32], mask: &[u8], p: &[usize]) -> (Vec<f32>, Vec<u8>) {
    let f = data::FEATURES;
    assert_eq!(p.len(), MAX_NODES);
    let mut seen = [false; MAX_NODES];
    for &v in p {
        assert!(v < MAX_NODES && !seen[v], "p must be a bijection of 0..32");
        seen[v] = true;
    }
    let mut nx = vec![0f32; MAX_NODES * f];
    let mut nm = vec![0u8; MAX_NODES];
    for i in 0..MAX_NODES {
        let ni = p[i];
        nm[ni] = mask[i];
        for j in 0..MAX_NODES {
            nx[ni * f + p[j]] = x[i * f + j];
            nx[ni * f + data::F_ID + p[j]] = x[i * f + data::F_ID + j];
        }
        for k in [data::F_SRC, data::F_DST, data::F_ACTIVE] {
            nx[ni * f + k] = x[i * f + k];
        }
    }
    (nx, nm)
}

/// A nontrivial bijection of 0..32 (gcd(7, 32) = 1); it moves active and inactive slots.
fn fixed_perm() -> Vec<usize> {
    (0..MAX_NODES).map(|i| (i * 7 + 3) % MAX_NODES).collect()
}

/// A 4-node graph 0 -> 1 -> 2 -> 3, source 0, target 3, on scattered slots [5, 9, 30, 2].
fn invariance_fixture() -> (Sample, Vec<u32>) {
    let s = Sample {
        n: 4,
        adj: vec![0b0010, 0b0100, 0b1000, 0b0000],
        src: 0,
        dst: 3,
        label: true,
        dist: Some(3),
    };
    (s, vec![5u32, 9, 30, 2])
}

#[test]
fn permute_encoded_helper_is_consistent() {
    let (s, map) = invariance_fixture();
    let (x, mask) = data::encode(&s, &map).unwrap();
    let p = fixed_perm();
    let (xp, mp) = permute_encoded(&x, &mask, &p);
    let f = data::FEATURES;

    let before: usize = mask.iter().map(|&v| v as usize).sum();
    let after: usize = mp.iter().map(|&v| v as usize).sum();
    assert_eq!(before, 4);
    assert_eq!(before, after, "active-slot count is preserved");

    for i in 0..MAX_NODES {
        assert_eq!(mp[p[i]], mask[i], "mask moves with the slot");
        for j in 0..MAX_NODES {
            assert_eq!(xp[p[i] * f + p[j]], x[i * f + j], "adjacency column j -> p[j]");
            assert_eq!(
                xp[p[i] * f + data::F_ID + p[j]],
                x[i * f + data::F_ID + j],
                "identity bit j -> p[j]"
            );
        }
        for k in [data::F_SRC, data::F_DST, data::F_ACTIVE] {
            assert_eq!(xp[p[i] * f + k], x[i * f + k], "flag {k} is copied");
        }
    }
    // the active slots moved, and each active token's identity one-hot sits on its own slot
    let active: Vec<usize> = (0..MAX_NODES).filter(|&i| mp[i] == 1).collect();
    let mut expect = vec![p[5], p[9], p[30], p[2]];
    expect.sort_unstable();
    assert_eq!(active, expect);
    assert_ne!(active, vec![5, 9, 30, 2], "the permutation must move the active slots");
    for &a in &active {
        assert_eq!(xp[a * f + data::F_ID + a], 1.0, "identity one-hot of slot {a}");
    }
}

/// Permute a graph input: old slot `i` moves to new slot `p[i]`; the flags rows, both
/// adjacency axes and the mask follow the same permutation.
fn permute_graph(g: &data::GraphInput, p: &[usize]) -> data::GraphInput {
    let l = MAX_NODES;
    let mut flags = vec![0f32; l * data::FLAGS];
    let mut adj = vec![0f32; l * l];
    let mut mask = vec![0u8; l];
    for i in 0..l {
        let ni = p[i];
        mask[ni] = g.mask[i];
        for f in 0..data::FLAGS {
            flags[ni * data::FLAGS + f] = g.flags[i * data::FLAGS + f];
        }
        for j in 0..l {
            adj[ni * l + p[j]] = g.adj[i * l + j];
        }
    }
    data::GraphInput { flags, adj, mask }
}

#[test]
fn encoder_is_permutation_equivariant() {
    // Encode(P A P^T, P F, P m) = P Encode(A, F, m), for both models' shared encoder.
    let cfg = Cln0Config {
        slots: 32,
        d: 32,
        k: 4,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let m = Cln0::init(cfg, 7);
    let (s, map) = invariance_fixture();
    let g = data::encode_graph(&s, &map).unwrap();
    let p = fixed_perm();
    let gp = permute_graph(&g, &p);
    let h1 = m.encode(&g);
    let h2 = m.encode(&gp);
    let d = cfg.d;
    let mut worst = 0f32;
    for i in 0..MAX_NODES {
        for t in 0..d {
            worst = worst.max((h2[p[i] * d + t] - h1[i * d + t]).abs());
        }
    }
    println!("encoder equivariance: worst |diff| {worst:.2e}");
    assert!(
        worst < 1e-5,
        "encoder states must permute with the slots (worst {worst:.2e})"
    );
    // the same check through the looped model's encoder (same equations, same params shape)
    let lm = Looped::init(
        LoopedConfig {
            slots: 32,
            d: 32,
            heads: 4,
            cycles: 4,
            d_ff: 64,
            enc_hops: 4,
        },
        7,
    );
    let lh1 = lm.encode(&g);
    let lh2 = lm.encode(&gp);
    let mut worst2 = 0f32;
    for i in 0..MAX_NODES {
        for t in 0..d {
            worst2 = worst2.max((lh2[p[i] * d + t] - lh1[i * d + t]).abs());
        }
    }
    println!("looped encoder equivariance: worst |diff| {worst2:.2e}");
    assert!(worst2 < 1e-5, "looped encoder must be equivariant (worst {worst2:.2e})");
}

#[test]
fn cln0_is_invariant_to_slot_permutation() {
    let cfg = Cln0Config {
        slots: 32,
        d: 32,
        k: 4,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let m = Cln0::init(cfg, 7);
    let (s, map) = invariance_fixture();
    let g = data::encode_graph(&s, &map).unwrap();
    let p = fixed_perm();
    let gp = permute_graph(&g, &p);
    let (l1, _) = m.forward(&g, 0.0);
    let (l2, _) = m.forward(&gp, 0.0);
    println!(
        "cln0 permutation: logit {l1:.6} vs {l2:.6}, |diff| {:.2e}",
        (l1 - l2).abs()
    );
    assert!(l1.is_finite() && l2.is_finite());
    assert!(
        (l1 - l2).abs() < 1e-4,
        "CLN-0 logit must not change under a slot permutation (diff {:.2e})",
        (l1 - l2).abs()
    );
}

#[test]
fn looped_is_invariant_to_slot_permutation() {
    let cfg = LoopedConfig {
        slots: 32,
        d: 32,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    };
    let m = Looped::init(cfg, 7);
    let (s, map) = invariance_fixture();
    let g = data::encode_graph(&s, &map).unwrap();
    let p = fixed_perm();
    let gp = permute_graph(&g, &p);
    let (l1, _) = m.forward(&g);
    let (l2, _) = m.forward(&gp);
    println!(
        "looped permutation: logit {l1:.6} vs {l2:.6}, |diff| {:.2e}",
        (l1 - l2).abs()
    );
    assert!(l1.is_finite() && l2.is_finite());
    assert!(
        (l1 - l2).abs() < 1e-4,
        "Looped logit must not change under a slot permutation (diff {:.2e})",
        (l1 - l2).abs()
    );
}
