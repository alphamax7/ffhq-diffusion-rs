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
fn encoding_layout_is_67_features() {
    // 0 -> 2 -> 1, source 0, target 1; nodes mapped to scattered slots 5, 9, 30
    let s = Sample {
        n: 3,
        adj: vec![0b100, 0b000, 0b010],
        src: 0,
        dst: 1,
        label: true,
        dist: Some(2),
    };
    let map = [5u32, 9, 30];
    let (x, mask) = data::encode(&s, &map).unwrap();
    assert_eq!(data::FEATURES, 67);
    assert_eq!(data::FEATURES, MAX_NODES * 2 + 3);
    assert_eq!(x.len(), MAX_NODES * 67);
    assert_eq!(mask.len(), MAX_NODES);
    let active: Vec<usize> = (0..MAX_NODES).filter(|&i| mask[i] == 1).collect();
    assert_eq!(active, vec![5, 9, 30]);
    let f = data::FEATURES;
    for i in 0..MAX_NODES {
        let row = &x[i * f..(i + 1) * f];
        if mask[i] == 0 {
            assert!(row.iter().all(|v| *v == 0.0), "inactive slot {i} must be all zero");
        } else {
            // exactly one identity bit, and it is the token's own slot
            let ids: Vec<usize> = (MAX_NODES..2 * MAX_NODES)
                .filter(|&j| row[j] == 1.0)
                .map(|j| j - MAX_NODES)
                .collect();
            assert_eq!(ids, vec![i], "identity one-hot of slot {i}");
            assert_eq!(row[data::F_ACTIVE], 1.0, "active flag of slot {i}");
        }
    }
    // adjacency: 0 -> 2 is row 5 bit 30; 2 -> 1 is row 30 bit 9; node 1 has no edges
    assert_eq!(x[5 * f + 30], 1.0);
    assert_eq!(x[30 * f + 9], 1.0);
    assert!(x[9 * f..9 * f + MAX_NODES].iter().all(|v| *v == 0.0));
    // flags follow the mapping: source is node 0 (slot 5), target is node 1 (slot 9)
    assert_eq!(x[5 * f + data::F_SRC], 1.0);
    assert_eq!(x[5 * f + data::F_DST], 0.0);
    assert_eq!(x[9 * f + data::F_DST], 1.0);
    assert_eq!(x[9 * f + data::F_SRC], 0.0);
    assert_eq!(x[30 * f + data::F_SRC], 0.0);
    assert_eq!(x[30 * f + data::F_DST], 0.0);
}

#[test]
fn encoding_adjacency_matches_edges_and_non_edges() {
    let mut rng = Rng::new(101);
    let (samples, _) = gen_split(&mut rng, &TRAIN, 20);
    for s in &samples {
        let map = data::random_slot_map(&mut rng, s.n);
        let (x, mask) = data::encode(s, &map).unwrap();
        let f = data::FEATURES;
        let slot_active: Vec<usize> = (0..MAX_NODES).filter(|&i| mask[i] == 1).collect();
        assert_eq!(slot_active.len(), s.n);
        for u in 0..s.n {
            let row = map[u] as usize;
            for v in 0..s.n {
                let col = map[v] as usize;
                let edge = (s.adj[u] >> v) & 1 == 1;
                assert_eq!(
                    x[row * f + col] == 1.0,
                    edge,
                    "edge {u}->{v} must be bit {col} of row {row}"
                );
            }
            // no adjacency bit outside the active slots
            for col in 0..MAX_NODES {
                if mask[col] == 0 {
                    assert_eq!(x[row * f + col], 0.0, "inactive column {col} must be 0");
                }
            }
        }
    }
}

#[test]
fn slot_map_validation_rejects_bad_maps() {
    let s = Sample {
        n: 3,
        adj: vec![0b100, 0b000, 0b010],
        src: 0,
        dst: 1,
        label: true,
        dist: Some(2),
    };
    assert!(data::encode(&s, &[1u32, 2]).is_err(), "wrong length");
    assert!(data::encode(&s, &[1u32, 1, 2]).is_err(), "duplicate slot");
    assert!(data::encode(&s, &[0u32, 1, 32]).is_err(), "slot out of range");
    assert!(data::validate_slot_map(&[0u32, 1, 2], 3).is_ok());
    assert!(data::validate_slot_map(&[0u32, 1, 2, 3], 3).is_err());
}

#[test]
fn random_slot_map_is_a_reproducible_bijection() {
    let n = 12;
    let mut a = Rng::new(77);
    let mut b = Rng::new(77);
    let m1 = data::random_slot_map(&mut a, n);
    let m2 = data::random_slot_map(&mut b, n);
    assert_eq!(m1, m2, "same seed -> same mapping");
    assert!(data::validate_slot_map(&m1, n).is_ok());
    let mut sorted = m1.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), n, "slots must be distinct");
    // across seeds the mapping varies and reaches past the first n slots
    let mut seen = std::collections::BTreeSet::new();
    let mut rng = Rng::new(5);
    for _ in 0..40 {
        let m = data::random_slot_map(&mut rng, n);
        assert!(m.iter().any(|&slot| slot as usize >= n), "slots must reach past the prefix");
        seen.insert(m);
    }
    assert!(seen.len() > 30, "the mapping must vary across seeds");
}

#[test]
fn encoding_permutation_roundtrip() {
    // Relabel the nodes by a permutation and transform the slot mapping the same way:
    // the encoded tensors must be identical (same represented graph and query).
    let mut rng = Rng::new(202);
    let (samples, _) = gen_split(&mut rng, &TRAIN, 10);
    for s in &samples {
        let map = data::random_slot_map(&mut rng, s.n);
        let (x1, m1) = data::encode(s, &map).unwrap();
        let mut perm: Vec<usize> = (0..s.n).collect();
        for i in (1..s.n).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        let mut adj = vec![0u32; s.n];
        for u in 0..s.n {
            for v in 0..s.n {
                if (s.adj[u] >> v) & 1 == 1 {
                    adj[perm[u]] |= 1 << perm[v];
                }
            }
        }
        let relabeled = Sample {
            n: s.n,
            adj,
            src: perm[s.src],
            dst: perm[s.dst],
            label: s.label,
            dist: s.dist,
        };
        let mut map2 = vec![0u32; s.n];
        for u in 0..s.n {
            map2[perm[u]] = map[u];
        }
        let (x2, m2) = data::encode(&relabeled, &map2).unwrap();
        assert_eq!(x1, x2, "relabelling + transformed mapping must give the same tensor");
        assert_eq!(m1, m2);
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
