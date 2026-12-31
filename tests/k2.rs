//! k2 (MicroMind): the BFS oracle, the generator invariants, the encoding and the file.

use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::k2::graph::{
    bfs, gen_negative, gen_positive, gen_split, permute, Sample, MAX_NODES, TEST, TRAIN, VAL,
};
use ffhq_diffusion_rs::unet::Rng;

/// The six oracle cases from MICROMIND-PROCEDURE-001 step 3.
#[test]
fn bfs_oracle_hand_built_graphs() {
    // 0 -> 1: direct edge, distance 1
    let g = vec![0b10u32, 0];
    assert_eq!(bfs(&g, 0, 1), Some(1));

    // 0 -> 1 -> 2: chain, distance 2
    let g = vec![0b010u32, 0b100, 0];
    assert_eq!(bfs(&g, 0, 2), Some(2));

    // chain with a cycle: 0 -> 1 -> 2 -> 1, shortest 0 -> 2 is 2
    let g = vec![0b010u32, 0b110, 0b010];
    assert_eq!(bfs(&g, 0, 2), Some(2));
    assert_eq!(bfs(&g, 2, 0), None);

    // disconnected target
    let g = vec![0b010u32, 0, 0];
    assert_eq!(bfs(&g, 0, 2), None);

    // directed one-way edge: reachability is not symmetric
    let g = vec![0b010u32, 0];
    assert_eq!(bfs(&g, 0, 1), Some(1));
    assert_eq!(bfs(&g, 1, 0), None);

    // source == target
    let g = vec![0u32, 0];
    assert_eq!(bfs(&g, 1, 1), Some(0));
}

#[test]
fn generator_positive_has_exact_shortest_path() {
    let mut rng = Rng::new(7);
    for n in [8usize, 12, 16, 24, 32] {
        for p in [2usize, 4, 6, 8] {
            if p + 1 > n {
                continue;
            }
            let mut got = 0;
            for _ in 0..50 {
                let Some(s) = gen_positive(&mut rng, n, p, 0.8) else {
                    continue;
                };
                got += 1;
                assert_eq!(s.n, n);
                assert_eq!(s.adj.len(), n);
                assert_ne!(s.src, s.dst);
                assert!(s.label);
                assert_eq!(s.dist, Some(p));
                assert_eq!(bfs(&s.adj, s.src, s.dst), Some(p), "shortest path must be {p}");
                // no self-loops
                for (i, m) in s.adj.iter().enumerate() {
                    assert_eq!((m >> i) & 1, 0, "self-loop at {i}");
                }
            }
            assert!(got > 0, "no positive generated for n={n} p={p}");
        }
    }
}

#[test]
fn negative_is_degree_matched_and_unreachable() {
    let mut rng = Rng::new(11);
    let mut made = 0;
    for _ in 0..200 {
        let Some(pos) = gen_positive(&mut rng, 16, 4, 0.8) else {
            continue;
        };
        let Some(neg) = gen_negative(&mut rng, &pos) else {
            continue;
        };
        made += 1;
        assert!(!neg.label);
        assert_eq!(neg.dist, None);
        assert_eq!(bfs(&neg.adj, neg.src, neg.dst), None, "negative must be unreachable");
        assert_eq!(neg.n, pos.n);
        assert_eq!(neg.src, pos.src);
        assert_eq!(neg.dst, pos.dst);
        assert_eq!(neg.out_deg(), pos.out_deg(), "out-degrees must match");
        assert_eq!(neg.in_deg(), pos.in_deg(), "in-degrees must match");
        assert_eq!(neg.edges(), pos.edges());
        for (i, m) in neg.adj.iter().enumerate() {
            assert_eq!((m >> i) & 1, 0, "self-loop at {i}");
        }
    }
    assert!(made > 100, "only {made} negatives built");
}

#[test]
fn permutation_preserves_the_answer() {
    let mut rng = Rng::new(13);
    for _ in 0..50 {
        let Some(s) = gen_positive(&mut rng, 12, 4, 0.8) else {
            continue;
        };
        let t = permute(&mut rng, &s);
        assert_eq!(t.n, s.n);
        assert_eq!(t.label, s.label);
        assert_eq!(t.dist, s.dist);
        assert_eq!(bfs(&t.adj, t.src, t.dst), bfs(&s.adj, s.src, s.dst));
        assert_eq!(t.edges(), s.edges());
    }
}

#[test]
fn split_is_balanced_and_in_range() {
    let mut rng = Rng::new(17);
    for (spec, lo, hi, paths) in [
        (TRAIN, 8usize, 16usize, &[2usize, 4, 6, 8][..]),
        (VAL, 17, 23, &[2, 4, 6, 8][..]),
        (TEST, 24, 32, &[2, 4, 6, 8][..]),
    ] {
        let (s, _rej) = gen_split(&mut rng, &spec, 2000);
        assert_eq!(s.len(), 2000);
        let pos = s.iter().filter(|x| x.label).count();
        assert_eq!(pos, 1000, "balanced labels");
        for x in &s {
            assert!(x.n >= lo && x.n <= hi, "n {} out of [{lo},{hi}]", x.n);
            assert!(x.n <= MAX_NODES);
            if x.label {
                assert!(paths.contains(&x.dist.unwrap()), "path {} not in buckets", x.dist.unwrap());
                assert_eq!(bfs(&x.adj, x.src, x.dst), x.dist);
            } else {
                assert_eq!(bfs(&x.adj, x.src, x.dst), None);
            }
        }
        // each negative is the degree-matched twin of the positive before it
        for pair in s.chunks(2) {
            assert!(pair[0].label && !pair[1].label);
            assert_eq!(pair[0].out_deg(), pair[1].out_deg());
            assert_eq!(pair[0].in_deg(), pair[1].in_deg());
        }
    }
}

#[test]
fn encoding_layout_and_mask() {
    // 0 -> 2 -> 1, source 0, target 1
    let s = Sample {
        n: 3,
        adj: vec![0b100, 0b010, 0b010],
        src: 0,
        dst: 1,
        label: true,
        dist: Some(2),
    };
    let (x, mask) = data::encode(&s);
    assert_eq!(x.len(), MAX_NODES * data::FEATURES);
    assert_eq!(mask.len(), MAX_NODES);
    assert_eq!(&mask[..4], &[1, 1, 1, 0]);
    // node 0: adjacency bit 2 set, source flag, active flag
    let f = data::FEATURES;
    assert_eq!(x[2], 1.0);
    assert_eq!(x[0], 0.0);
    assert_eq!(x[MAX_NODES], 1.0, "source flag");
    assert_eq!(x[MAX_NODES + 1], 0.0, "target flag");
    assert_eq!(x[MAX_NODES + 2], 1.0, "active flag");
    // node 1: adjacency bit 1, target flag
    assert_eq!(x[f + 1], 1.0);
    assert_eq!(x[f + MAX_NODES], 0.0);
    assert_eq!(x[f + MAX_NODES + 1], 1.0);
    // inactive slots are zero
    for i in 3..MAX_NODES {
        assert!(x[i * f..(i + 1) * f].iter().all(|v| *v == 0.0));
    }
}

#[test]
fn dataset_roundtrip() {
    let mut rng = Rng::new(19);
    let (s, _) = gen_split(&mut rng, &TRAIN, 40);
    let path = std::env::temp_dir().join("k2_test.bin");
    let p = path.to_str().unwrap().to_string();
    data::save(&p, &s).unwrap();
    let back = data::load(&p).unwrap();
    assert_eq!(back.len(), s.len());
    for (a, b) in s.iter().zip(&back) {
        assert_eq!(a, b);
    }
    let _ = std::fs::remove_file(&p);
}
