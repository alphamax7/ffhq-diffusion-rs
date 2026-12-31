//! Cycle 007 — inference-cost accounting for the three K2 models.

use ffhq_diffusion_rs::k2::cost::{
    attn_macs, cln0_cost, deep_cost, encoder_edge_macs, encoder_macs, find_matched_triple,
    looped_cost, mlp_macs,
};
use ffhq_diffusion_rs::k2::model::{Cln0Config, DeepConfig, LoopedConfig};

fn cln0_cfg() -> Cln0Config {
    Cln0Config {
        slots: 32,
        d: 32,
        k: 4,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    }
}

fn looped_cfg() -> LoopedConfig {
    LoopedConfig {
        slots: 32,
        d: 32,
        heads: 4,
        cycles: 4,
        d_ff: 64,
        enc_hops: 4,
    }
}

fn deep_cfg() -> DeepConfig {
    DeepConfig {
        slots: 32,
        d: 32,
        heads: 4,
        layers: 4,
        d_ff: 64,
        enc_hops: 4,
    }
}

#[test]
fn costs_are_deterministic_nonzero_and_decomposed() {
    let cs = [cln0_cost(&cln0_cfg()), looped_cost(&looped_cfg()), deep_cost(&deep_cfg())];
    for c in cs {
        assert!(c.encoder > 0 && c.arch > 0 && c.head > 0);
        assert_eq!(c.total, c.encoder + c.arch + c.head, "total = encoder + arch + head");
        assert_eq!(c.flops, 2 * c.total, "1 MAC = 2 FLOPs");
    }
    assert_eq!(cln0_cost(&cln0_cfg()), cln0_cost(&cln0_cfg()), "deterministic");
    assert_eq!(looped_cost(&looped_cfg()), looped_cost(&looped_cfg()));
    assert_eq!(deep_cost(&deep_cfg()), deep_cost(&deep_cfg()));
}

#[test]
fn all_three_models_share_the_same_encoder_term() {
    // identical slots/d/hops must give the identical encoder MACs for all three families
    let a = cln0_cost(&cln0_cfg()).encoder;
    let b = looped_cost(&looped_cfg()).encoder;
    let c = deep_cost(&deep_cfg()).encoder;
    assert_eq!(a, b);
    assert_eq!(b, c);
    assert_eq!(a, encoder_macs(32, 32, 4));
}

#[test]
fn encoder_cost_scales_with_slots_and_hops() {
    let base = encoder_macs(32, 32, 4);
    assert!(encoder_macs(32, 32, 5) > base, "more hops costs more");
    assert!(encoder_macs(32, 64, 4) > base, "wider d costs more");
    assert!(encoder_macs(16, 32, 4) < base, "fewer slots costs less");
    // exact per-hop difference: L*L*d + 2*L*d*d
    assert_eq!(encoder_macs(32, 32, 5) - base, 32 * 32 * 32 + 2 * 32 * 32 * 32);
    // the edge-dependent bound is never above the dense one
    assert!(encoder_edge_macs(32, 32, 4, 32 * 32) <= base);
    assert_eq!(encoder_edge_macs(32, 32, 4, 32 * 32), base);
    assert!(encoder_edge_macs(32, 32, 4, 10) < base);
}

#[test]
fn looped_and_deep_scale_linearly_with_cycles_and_layers() {
    let mut l = looped_cfg();
    let l4 = looped_cost(&l);
    l.cycles = 5;
    let l5 = looped_cost(&l);
    let per_block = attn_macs(32, 32, 32) + mlp_macs(32, 32, 64);
    assert_eq!(l5.total - l4.total, per_block, "one more cycle adds one block");
    assert_eq!(l5.encoder, l4.encoder, "the encoder is unchanged");
    assert_eq!(l5.head, l4.head);

    let mut d = deep_cfg();
    let d4 = deep_cost(&d);
    d.layers = 5;
    let d5 = deep_cost(&d);
    assert_eq!(d5.total - d4.total, per_block, "one more layer adds one block");

    // at equal block count the looped and deep costs are identical by construction
    assert_eq!(l4.total, d4.total);
}

#[test]
fn cln0_scales_with_cycles_and_latent_count() {
    let mut c = cln0_cfg();
    let c4 = cln0_cost(&c);
    c.cycles = 5;
    let c5 = cln0_cost(&c);
    let ca = attn_macs(4, 32, 32);
    let sa = attn_macs(4, 4, 32);
    let mlp = mlp_macs(4, 32, 64);
    assert_eq!(c5.total - c4.total, ca + sa + mlp, "one more cycle adds cross+self+MLP");
    c.cycles = 4;
    c.k = 8;
    let c8 = cln0_cost(&c);
    assert!(c8.total > c4.total, "more latent slots costs more");
    assert_eq!(c8.encoder, c4.encoder);
}

#[test]
fn tiny_config_matches_a_hand_calculation() {
    // slots 4, d 2, heads 1, k 1, cycles 1, ff 2, hops 1
    let cfg = Cln0Config {
        slots: 4,
        d: 2,
        k: 1,
        heads: 1,
        cycles: 1,
        d_ff: 2,
        enc_hops: 1,
    };
    // encoder: flags 3*4*2 = 24; one round: agg 4*4*2 = 32, ws 4*2*2 = 16, wn 16 -> 64
    assert_eq!(encoder_macs(4, 2, 1), 24 + 64);
    // cross-attention (nq=1, nk=4, d=2): 2*1*2*2 + 2*4*2*2 + 2*1*4*2 = 8 + 32 + 16 = 56
    assert_eq!(attn_macs(1, 4, 2), 56);
    // self-attention (1, 1, 2): 8 + 8 + 4 = 20
    assert_eq!(attn_macs(1, 1, 2), 20);
    // MLP (1 row, d=2, ff=2): 2*1*2*2 = 8
    assert_eq!(mlp_macs(1, 2, 2), 8);
    // arch = latent init (56) + 1 cycle (56 + 20 + 8) = 140; head = d = 2
    let c = cln0_cost(&cfg);
    assert_eq!(c.encoder, 88);
    assert_eq!(c.arch, 140);
    assert_eq!(c.head, 2);
    assert_eq!(c.total, 230);
    assert_eq!(c.flops, 460);

    // looped with the same tiny dims: encoder 88 + 1 cycle (attn 4,4,2 + mlp 4,2,2) + head 2
    // attn(4,4,2) = 2*4*2*2 + 2*4*2*2 + 2*4*4*2 = 32 + 32 + 64 = 128; mlp = 2*4*2*2 = 32
    let l = LoopedConfig {
        slots: 4,
        d: 2,
        heads: 1,
        cycles: 1,
        d_ff: 2,
        enc_hops: 1,
    };
    let lc = looped_cost(&l);
    assert_eq!(lc.encoder, 88);
    assert_eq!(lc.arch, 160);
    assert_eq!(lc.total, 250);
    // deep with layers = 1 equals the looped cost with cycles = 1
    let dcfg = DeepConfig {
        slots: 4,
        d: 2,
        heads: 1,
        layers: 1,
        d_ff: 2,
        enc_hops: 1,
    };
    assert_eq!(deep_cost(&dcfg).total, lc.total);
}

#[test]
fn matched_triple_is_within_tolerance_and_deterministic() {
    let m = find_matched_triple(0.02).expect("a matched triple exists on the grid");
    let b = m.budget as f64;
    for c in [m.cln0_cost.total, m.looped_cost.total, m.deep_cost.total] {
        let rel = (c as f64 - b).abs() / b;
        assert!(rel <= 0.02, "cost {c} is {:.3}% from budget {b}", rel * 100.0);
    }
    assert_eq!(m.looped_cost.total, m.budget);
    assert_eq!(m.deep_cost.total, m.budget, "deep layers == looped cycles");
    assert_eq!(m.looped.cycles, m.deep.layers);
    assert_eq!(m.cln0.enc_hops, m.looped.enc_hops);
    assert_eq!(m.looped.enc_hops, m.deep.enc_hops, "same encoder hops across the triple");
    assert_eq!(m.cln0.d, m.looped.d);
    assert_eq!(m.looped.d, m.deep.d);
    assert_eq!(m.cln0.d_ff, m.looped.d_ff);
    assert_eq!(m.looped.d_ff, m.deep.d_ff);
    assert_eq!(m.cln0.heads, m.looped.heads);
    assert_eq!(m.looped.heads, m.deep.heads);
    let again = find_matched_triple(0.02).unwrap();
    assert_eq!(again.budget, m.budget);
    assert_eq!(again.cln0.cycles, m.cln0.cycles);
    assert_eq!(again.looped.cycles, m.looped.cycles);
    assert_eq!(again.deep.layers, m.deep.layers);
    println!(
        "matched triple: budget {} MACs; cln0 d{} k{} cycles{} | looped d{} cycles{} | deep d{} layers{}",
        m.budget, m.cln0.d, m.cln0.k, m.cln0.cycles, m.looped.d, m.looped.cycles, m.deep.d,
        m.deep.layers
    );
}
