//! Shared helpers for the integration tests.

#![allow(dead_code)]

use std::sync::Once;

use ffhq_diffusion_rs::gpu::Gpu;

static ANNOUNCE: Once = Once::new();

/// Print the build line once per test process: `ffhq-diffusion-rs 0.1.0 (built ...)`.
pub fn announce() {
    ANNOUNCE.call_once(ffhq_diffusion_rs::print_version);
}

pub fn gpu_or_skip(what: &str) -> Option<Gpu> {
    announce();
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            println!("SKIP {what}: no CUDA driver here ({e})");
            None
        }
    }
}

pub fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

pub struct BinReader<'a> {
    pub d: &'a [u8],
    pub p: usize,
}

impl<'a> BinReader<'a> {
    pub fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap()) as usize;
        self.p += 4;
        v
    }
    pub fn f32s(&mut self) -> Vec<f32> {
        let n = self.u32();
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(f32::from_le_bytes(
                self.d[self.p + i * 4..self.p + i * 4 + 4].try_into().unwrap(),
            ));
        }
        self.p += n * 4;
        v
    }
}
