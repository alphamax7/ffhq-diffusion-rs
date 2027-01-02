//! R2-14 — focused tests for the continual-learning protocol: the domain order, the
//! no-future-data rule, the equal-budget accounting, the replay accounting, the
//! deterministic evaluation and the continual-learning metrics.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::continual::{self as cl, Matrix, Suite};
use ffhq_diffusion_rs::r2::transfer::{Domain, Net};

static SUITE: OnceLock<Suite> = OnceLock::new();

fn suite() -> &'static Suite {
    SUITE.get_or_init(cl::build_suite)
}

const TINY: usize = 2;

#[test]
fn domain_order_is_fixed() {
    assert_eq!(cl::ORDER.len(), 3);
    assert_eq!(cl::ORDER[0], Domain::Algo);
    assert_eq!(cl::ORDER[1], Domain::Proof);
    assert_eq!(cl::ORDER[2], Domain::Algebra);
    // the three domains are distinct and cover the R2-09 domain set
    assert_eq!(cl::ORDER[0].id(), 0);
    assert_eq!(cl::ORDER[1].id(), 1);
    assert_eq!(cl::ORDER[2].id(), 2);
    let run = cl::sequential(1, suite(), TINY, cl::LR);
    // the sequential log follows the order, step by step
    assert_eq!(run.log.len(), 3);
    for (step, l) in run.log.iter().enumerate() {
        assert_eq!(l.step, step);
        assert_eq!(l.domain, cl::ORDER[step].id());
    }
}

#[test]
fn no_future_domain_data_in_the_sequential_condition() {
    let s = suite();
    let run = cl::sequential(1, s, TINY, cl::LR);
    for (step, l) in run.log.iter().enumerate() {
        // only the domain learned at this step was seen
        assert_eq!(
            l.domains_seen,
            vec![cl::ORDER[step].id()],
            "step {} saw {:?}",
            step,
            l.domains_seen
        );
        // and it is a subset of the domains already learned
        for d in l.domains_seen.iter() {
            assert!(*d <= step);
        }
    }
    // the training sets are disjoint by domain: every sample carries its own domain
    for d in 0..cl::NDOM {
        for sample in s.train[d].iter() {
            assert_eq!(sample.domain.id(), d);
        }
    }
    // and the three digests differ (three different training sets)
    assert_ne!(s.digests[0], s.digests[1]);
    assert_ne!(s.digests[1], s.digests[2]);
    assert_ne!(s.digests[0], s.digests[2]);
}

#[test]
fn equal_budget_accounting() {
    let s = suite();
    let seq = cl::sequential(1, s, TINY, cl::LR);
    let joi = cl::joint(1, s, TINY, cl::LR);
    // the joint model performs exactly the same number of sample updates as the three
    // sequential steps together
    assert_eq!(joi.updates, seq.updates, "joint {} vs sequential {}", joi.updates, seq.updates);
    assert_eq!(joi.log[0].updates, seq.updates);
    // the joint model sees all three domains
    assert_eq!(joi.log[0].domains_seen, vec![0, 1, 2]);
    // the parameter budget is identical in every condition
    let p = Net::init(1, false).parameters();
    assert_eq!(p, 2979);
    assert_eq!(seq.net.parameters(), p);
    assert_eq!(joi.net.parameters(), p);
    for d in 0..cl::NDOM {
        let sp = cl::specialist(1, s, d, TINY, cl::LR);
        assert_eq!(sp.net.parameters(), p, "the specialist uses the same budget");
        // the specialist sees only its own domain
        assert_eq!(sp.log[0].domains_seen, vec![d]);
        // its update count is epochs x the size of that domain's training set
        assert_eq!(sp.updates, TINY * s.train[d].len());
    }
    // the sequential update count is the sum of the three domains
    let expect: usize = (0..cl::NDOM).map(|d| TINY * s.train[d].len()).sum();
    assert_eq!(seq.updates, expect);
}

#[test]
fn replay_accounting() {
    let s = suite();
    let r = 50usize;
    let seq = cl::sequential(1, s, TINY, cl::LR);
    let rep = cl::replay(1, s, TINY, cl::LR, r);
    // the replay counts of the three steps: none, one buffer, two buffers
    assert_eq!(rep.log[0].replay, 0);
    assert_eq!(rep.log[1].replay, r);
    assert_eq!(rep.log[2].replay, 2 * r);
    // the replay buffer only ever holds already-seen domains
    for (step, l) in rep.log.iter().enumerate() {
        for d in l.domains_seen.iter() {
            assert!(*d <= step, "step {} saw domain {}", step, d);
        }
    }
    // the replay condition performs strictly more updates than the sequential one, and the
    // extra is exactly epochs x (0 + r + 2r)
    assert!(rep.updates > seq.updates);
    assert_eq!(rep.updates - seq.updates, TINY * 3 * r);
    assert_eq!(rep.replay_used, TINY * 3 * r);
    // the storage cost is the bytes of the two buffers that were actually held
    let expect_bytes: usize = (0..2)
        .map(|d| {
            cl::replay_buffer(s, d, r)
                .iter()
                .map(cl::sample_bytes)
                .sum::<usize>()
        })
        .sum();
    assert_eq!(rep.replay_bytes, expect_bytes);
    assert!(rep.replay_bytes > 0);
    // a replay buffer holds samples of one domain only
    for d in 0..cl::NDOM {
        let buf = cl::replay_buffer(s, d, r);
        assert!(buf.len() <= r);
        for sample in buf.iter() {
            assert_eq!(sample.domain.id(), d);
        }
    }
}

#[test]
fn deterministic_evaluation() {
    let s = suite();
    let a = cl::sequential(3, s, TINY, cl::LR);
    let b = cl::sequential(3, s, TINY, cl::LR);
    assert_eq!(a.matrix, b.matrix, "the same seed must give the same matrix");
    assert_eq!(a.updates, b.updates);
    for i in 0..a.net.w1.len() {
        assert_eq!(a.net.w1[i], b.net.w1[i], "the same seed must give the same weights");
    }
    // the evaluation of a fixed model is deterministic
    let e1 = s.test.eval(&a.net, false);
    let e2 = s.test.eval(&a.net, false);
    assert_eq!(e1, e2);
    let h1 = s.test.eval(&a.net, true);
    let h2 = s.test.eval(&a.net, true);
    assert_eq!(h1, h2);
    // a different seed gives a different model
    let c = cl::sequential(4, s, TINY, cl::LR);
    assert!(c.net.w1 != a.net.w1);
}

#[test]
fn the_untrained_baseline_is_the_same_in_every_condition() {
    let s = suite();
    let seq = cl::sequential(1, s, TINY, cl::LR);
    let rep = cl::replay(1, s, TINY, cl::LR, 20);
    let joi = cl::joint(1, s, TINY, cl::LR);
    let sp = cl::specialist(1, s, 0, TINY, cl::LR);
    assert_eq!(seq.matrix[0], rep.matrix[0]);
    assert_eq!(seq.matrix[0], joi.matrix[0]);
    assert_eq!(seq.matrix[0], sp.matrix[0]);
    // the untrained model is the same network in every condition
    let fresh = Net::init(1, false);
    let row = s.test.eval(&fresh, false);
    assert_eq!(seq.matrix[0], row);
}

#[test]
fn metrics_are_correct_on_a_hand_built_matrix() {
    // a synthetic 4x3 matrix: domain 0 learned at step 1, domain 1 at step 2, domain 2
    // at step 3; the final row shows domain 0 forgotten from 1.0 to 0.4
    let m: Matrix = [
        [0.0, 0.1, 0.2],
        [1.0, 0.1, 0.2],
        [0.7, 0.9, 0.2],
        [0.4, 0.8, 1.0],
    ];
    // ACC = mean of the final row
    assert!((cl::acc(&m) - (0.4 + 0.8 + 1.0) / 3.0).abs() < 1e-12);
    // BWT = mean over j<2 of (R[3][j] - R[j+1][j]) = ((0.4-1.0) + (0.8-0.9))/2
    assert!((cl::bwt(&m) - ((0.4 - 1.0) + (0.8 - 0.9)) / 2.0).abs() < 1e-12);
    // FWT = mean over j>0 of (R[j][j] - R[0][j]) = ((0.1-0.1) + (0.2-0.2))/2 = 0
    assert!((cl::fwt(&m) - 0.0).abs() < 1e-12);
    // forgetting = mean over j<2 of (max_i R[i][j] - R[3][j]) = ((1.0-0.4)+(0.9-0.8))/2
    assert!((cl::forgetting(&m) - ((1.0 - 0.4) + (0.9 - 0.8)) / 2.0).abs() < 1e-12);
    // the diagonal is the accuracy right after each domain is learned
    assert_eq!(cl::diagonal(&m), [1.0, 0.9, 1.0]);
    // a model that never forgets has BWT 0 and forgetting 0
    let flat: Matrix = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ];
    assert!((cl::bwt(&flat) - 0.0).abs() < 1e-12);
    assert!((cl::forgetting(&flat) - 0.0).abs() < 1e-12);
    assert!((cl::acc(&flat) - 1.0).abs() < 1e-12);
    // nothing is learned before a domain is learned, so the forward transfer is zero
    assert!((cl::fwt(&flat) - 0.0).abs() < 1e-12);
}

#[test]
fn the_suite_is_well_formed() {
    let s = suite();
    // every domain has a non-empty training set and a non-empty held-out set
    for d in 0..cl::NDOM {
        assert!(!s.train[d].is_empty(), "domain {} has no training samples", d);
    }
    let sizes = s.test.sizes();
    for (k, n) in sizes.iter().enumerate() {
        assert!(*n > 0, "evaluation set {} is empty", k);
    }
    // every training sample has a legal feature width and a non-empty target
    for d in 0..cl::NDOM {
        for sample in s.train[d].iter() {
            assert!(!sample.feats.is_empty());
            assert!(!sample.target.is_empty());
            for row in sample.feats.iter() {
                assert_eq!(row.len(), ffhq_diffusion_rs::r2::transfer::D_IN);
            }
        }
    }
    // the features carry the domain one-hot in the first three slots (the documented
    // task-identity input) and nothing else domain-specific in those slots
    for d in 0..cl::NDOM {
        for sample in s.train[d].iter() {
            let row = &sample.feats[0];
            for k in 0..cl::NDOM {
                assert_eq!(row[k], if k == d { 1.0 } else { 0.0 });
            }
        }
    }
}
