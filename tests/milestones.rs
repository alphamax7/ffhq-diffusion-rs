//! m0 (zero dependencies) and m3 (the cosine schedule parity anchor).

mod common;

use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas};

use common::*;

#[test]
fn m0_zero_dependencies() {
    announce();
    let manifest = include_str!("../Cargo.toml");
    let mut in_deps = false;
    for line in manifest.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_deps = l == "[dependencies]";
            continue;
        }
        if in_deps && !l.is_empty() && !l.starts_with('#') {
            panic!("dependency found in Cargo.toml: {l}");
        }
    }
}

#[test]
fn m3_cosine_schedule_matches_pytorch() {
    announce();
    let betas = cosine_betas(1000, 0.008);
    assert_eq!(betas.len(), 1000);

    let close = |got: f64, want: f64, name: &str| {
        assert!((got - want).abs() < 1e-12, "{name}: got {got}, want {want}");
    };
    close(betas[0], 4.128422482196914e-05, "beta[0]");
    close(betas[1], 4.614175273665033e-05, "beta[1]");
    close(betas[500], 0.003155691441585007, "beta[500]");
    close(betas[999], 0.999, "beta[999]");
    close(betas.iter().sum::<f64>(), 12.441496417056296, "sum(betas)");

    let abc = alphas_cumprod(&betas);
    close(abc[0], 0.999958715775178, "alpha_bar[0]");
    close(abc[500], 0.4922851724488026, "alpha_bar[500]");
    close(abc[999], 2.4287669070348542e-09, "alpha_bar[999]");
}
