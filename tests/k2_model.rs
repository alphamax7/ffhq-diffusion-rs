//! CLN-0: a numerical gradient check and a tiny overfit run (procedure step 11).

use ffhq_diffusion_rs::k2::graph::{gen_split, TRAIN};
use ffhq_diffusion_rs::k2::model::{
    bce_grad, bce_with_logits, Cln0, Cln0Config, Looped, LoopedConfig,
};
use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::unet::Rng;

fn tiny_cfg() -> Cln0Config {
    Cln0Config {
        slots: 4,
        features: 6,
        d: 8,
        k: 3,
        heads: 2,
        cycles: 2,
        d_ff: 12,
    }
}

fn loss_of(m: &Cln0, x: &[f32], mask: &[u8], target: f32) -> f32 {
    let (logit, _) = m.forward(x, mask, target);
    bce_with_logits(logit, target)
}

#[test]
fn cln0_gradients_match_finite_differences() {
    let cfg = tiny_cfg();
    let m = Cln0::init(cfg, 3);
    let x: Vec<f32> = (0..cfg.slots * cfg.features)
        .map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5)
        .collect();
    let mask = vec![1u8, 1, 1, 0];
    let target = 1.0f32;

    let (logit, cache) = m.forward(&x, &mask, target);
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
        let l1 = loss_of(&Cln0::from_flat(cfg, &p1), &x, &mask, target);
        let l2 = loss_of(&Cln0::from_flat(cfg, &p2), &x, &mask, target);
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
        features: 67,
        d: 32,
        k: 4,
        heads: 4,
        cycles: 4,
        d_ff: 64,
    };
    let mut m = Cln0::init(cfg, 7);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut enc_rng = Rng::new(11);
    let encoded: Vec<(Vec<f32>, Vec<u8>, f32)> = samples
        .iter()
        .map(|s| {
            let map = data::random_slot_map(&mut enc_rng, s.n);
            let (x, mask) = data::encode(s, &map).unwrap();
            (x, mask, s.label as u8 as f32)
        })
        .collect();

    let mut first = 0f32;
    let mut best = f32::INFINITY;
    let mut last = 0f32;
    for step in 1..=80 {
        let mut acc = vec![0f32; flat.len()];
        let mut loss = 0f32;
        for (x, mask, y) in &encoded {
            let (logit, cache) = m.forward(x, mask, *y);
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

/// The looped Transformer's manual backward, checked the same way.
#[test]
fn looped_gradients_match_finite_differences() {
    let cfg = LoopedConfig {
        slots: 4,
        features: 6,
        d: 8,
        heads: 2,
        cycles: 2,
        d_ff: 12,
    };
    let m = Looped::init(cfg, 3);
    let x: Vec<f32> = (0..cfg.slots * cfg.features)
        .map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5)
        .collect();
    let mask = vec![1u8, 1, 1, 0];
    let target = 1.0f32;

    let (logit, cache) = m.forward(&x, &mask);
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
        let l1 = bce_with_logits(Looped::from_flat(cfg, &p1).forward(&x, &mask).0, target);
        let l2 = bce_with_logits(Looped::from_flat(cfg, &p2).forward(&x, &mask).0, target);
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
