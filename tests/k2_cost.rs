//! Cycle 007 — inference-cost accounting for the three K2 models.

use ffhq_diffusion_rs::k2::cost::{
    attn_macs, candidate_counts, cln0_cost, cln0_graph_cost, deep_cost, deep_graph_cost,
    encoder_edge_macs, encoder_exec_adds, encoder_exec_macs, encoder_macs, enumerate_matched,
    find_matched_triple, graph_cost, looped_cost, looped_graph_cost, mlp_macs, search_report,
    MAX_CYCLES, MAX_LAYERS,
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
fn graph_dependent_encoder_work_is_hand_computable() {
    // slots 4, d 2, hops 1, a 2-edge graph on 2 active nodes (nzflags = 2 + 2 = 4)
    // flags projection: 4 * 2 = 8 MACs; projections: 1 * 2 * 4 * 2 * 2 = 32 MACs
    assert_eq!(encoder_exec_macs(4, 2, 1, 4), 8 + 32);
    // aggregation: hops * edges * d = 1 * 2 * 2 = 4 additions
    assert_eq!(encoder_exec_adds(2, 1, 2), 4);
    // with every flag nonzero and every edge present the executed work equals the dense
    // bound once the aggregation additions are charged at the same 1-op rate (the dense
    // bound counts the aggregation as L*L*d MAC-equivalents; here it is an addition)
    assert_eq!(
        encoder_exec_macs(4, 2, 1, 4 * 3) + encoder_exec_adds(2, 1, 4 * 4),
        encoder_macs(4, 2, 1)
    );
    assert_eq!(encoder_exec_adds(2, 1, 4 * 4), 4 * 4 * 2);
}

#[test]
fn graph_dependent_boundaries_and_scaling() {
    // zero edges: no aggregation additions, MACs unaffected
    assert_eq!(encoder_exec_adds(32, 1, 0), 0);
    assert_eq!(encoder_exec_adds(32, 4, 0), 0);
    assert_eq!(encoder_exec_macs(32, 32, 4, 0), 4 * 2 * 32 * 32 * 32);
    // full edges: adds reach hops * L^2 * d
    assert_eq!(encoder_exec_adds(32, 4, 32 * 32), 4 * 32 * 32 * 32);
    // sparse flags: more nonzero flags costs more, up to the dense 3*L*d bound
    assert!(encoder_exec_macs(32, 32, 4, 20) < encoder_exec_macs(32, 32, 4, 40));
    assert_eq!(
        encoder_exec_macs(32, 32, 4, 3 * 32) + encoder_exec_adds(32, 4, 32 * 32),
        encoder_macs(32, 32, 4),
        "full flags + full edges: exec MACs + adds == the dense-equivalent bound"
    );
    // executed work never exceeds the dense-equivalent bound
    assert!(encoder_exec_macs(32, 32, 4, 34) <= encoder_macs(32, 32, 4));
    assert!(encoder_exec_adds(32, 4, 200) <= 4 * 32 * 32 * 32);
}

#[test]
fn graph_cost_decomposes_and_keeps_adds_separate() {
    let cfg = cln0_cfg();
    let dense = cln0_cost(&cfg);
    let gc = cln0_graph_cost(&cfg, 120, 18);
    assert_eq!(gc.encoder_macs, encoder_exec_macs(32, 32, 4, 18));
    assert_eq!(gc.encoder_adds, encoder_exec_adds(32, 4, 120));
    assert_eq!(gc.arch, dense.arch, "the architecture term is the same in both modes");
    assert_eq!(gc.head, dense.head);
    assert_eq!(gc.total_macs, gc.encoder_macs + gc.arch + gc.head);
    assert_eq!(gc.total_adds, gc.encoder_adds, "adds are not folded into the MAC total");
    assert_eq!(gc.flops, 2 * gc.total_macs);
    assert!(gc.total_macs < dense.total, "executed work is below the dense bound");

    // all three families use the same encoder accounting and the same arch term
    let lc = looped_graph_cost(&looped_cfg(), 120, 18);
    let dc = deep_graph_cost(&deep_cfg(), 120, 18);
    assert_eq!(lc.encoder_macs, gc.encoder_macs);
    assert_eq!(dc.encoder_macs, gc.encoder_macs);
    assert_eq!(lc.encoder_adds, gc.encoder_adds);
    assert_eq!(dc.encoder_adds, gc.encoder_adds);
    assert_eq!(lc.total_macs, looped_cost(&looped_cfg()).total - (dense.encoder - gc.encoder_macs));
    // graph_cost() is the generic form of the three helpers
    assert_eq!(graph_cost(dense, 32, 32, 4, 120, 18), gc);
}

#[test]
fn matched_triple_is_within_tolerance_and_deterministic() {
    let m = find_matched_triple(0.02).expect("a matched triple exists on the grid");
    let b = m.budget as f64;
    assert_eq!(m.looped_cost.total, m.budget, "the budget is the looped cost");
    for c in [m.cln0_cost.total, m.looped_cost.total, m.deep_cost.total] {
        let rel = (c as f64 - b).abs() / b;
        assert!(rel <= 0.02, "cost {c} is {:.3}% from budget {b}", rel * 100.0);
    }
    assert!(m.worst_rel <= 0.02);
    // the triple shares one encoder configuration
    assert_eq!(m.cln0.enc_hops, m.looped.enc_hops);
    assert_eq!(m.looped.enc_hops, m.deep.enc_hops);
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

#[test]
fn search_bounds_and_candidate_validity() {
    // declared bounds
    assert_eq!(MAX_CYCLES, 32);
    assert_eq!(MAX_LAYERS, 16);
    let (nc, nl, nd) = candidate_counts();
    assert!(nc > 0 && nl > 0 && nd > 0);
    // every candidate obeys the bounds and the model constraints
    for c in ffhq_diffusion_rs::k2::cost::cln0_candidates() {
        assert!(c.cycles >= 1 && c.cycles <= MAX_CYCLES);
        assert_eq!(c.d % c.heads, 0, "heads divide d");
        assert!(c.k >= 1 && c.d_ff >= 1 && c.enc_hops >= 1);
    }
    for c in ffhq_diffusion_rs::k2::cost::looped_candidates() {
        assert!(c.cycles >= 1 && c.cycles <= MAX_CYCLES);
        assert_eq!(c.d % c.heads, 0);
    }
    for c in ffhq_diffusion_rs::k2::cost::deep_candidates() {
        assert!(c.layers >= 1 && c.layers <= MAX_LAYERS, "deep layers stay within 1..=16");
        assert_eq!(c.d % c.heads, 0);
    }
    // every feasible triple obeys the bounds too
    let all = enumerate_matched(0.02);
    assert!(!all.is_empty(), "feasible triples exist within 2%");
    for m in &all {
        assert!(m.cln0.cycles <= MAX_CYCLES);
        assert!(m.looped.cycles <= MAX_CYCLES);
        assert!(m.deep.layers <= MAX_LAYERS);
        assert!(m.worst_rel <= 0.02);
        assert_eq!(m.cln0.d, m.looped.d);
        assert_eq!(m.looped.d, m.deep.d);
    }
    println!("feasible triples within 2%: {}", all.len());
}

#[test]
fn search_report_is_deterministic_and_matches_the_enumeration() {
    let tol = 0.02;
    let all = enumerate_matched(tol);
    let r1 = search_report(tol);
    let r2 = search_report(tol);
    assert_eq!(r1, r2, "the report is deterministic");
    assert!(r1.contains("\"mode\": \"dense-equivalent\""), "the cost mode is named");
    assert!(r1.contains(&format!("\"feasible_triples\": {}", all.len())), "count matches the enumeration");
    assert!(r1.contains(&format!("\"deep_layers\": [1, {}]", MAX_LAYERS)), "bounds are reported");
    assert!(r1.contains("\"selected\": {"), "a selected triple is reported");
    let (nc, nl, nd) = candidate_counts();
    assert!(r1.contains(&format!("\"candidates\": {{\"cln0\": {}, \"looped\": {}, \"deep\": {}}}", nc, nl, nd)));
    // one JSON object per feasible triple in the triples array, plus the selected one
    let triple_lines = r1.matches("\"worst_rel\":").count();
    assert_eq!(triple_lines, all.len() + 1, "selected + every feasible triple");
}
