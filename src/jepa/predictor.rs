//! The JEPA predictor: a two-layer MLP mapping `h_t` to a guess of `h_{t+horizon}`.
//!
//! Host (CPU) maths on `[rows, d]` row-major slices, so it runs anywhere and is easy to
//! test. The parameter vector is flat (`to_flat` / `from_flat`) in the order
//! `w1, b1, w2, b2`, so it can be appended to the model's flat parameters and share the
//! AdamW step and the checkpoint.

use crate::unet::Rng;

/// `hidden = silu(x @ w1 + b1) @ w2 + b2` with `x: [rows, d]`, `w1: [d, hidden]`,
/// `w2: [hidden, d]`.
pub struct JepaPredictor {
    pub d: usize,
    pub hidden: usize,
    pub w1: Vec<f32>, // [d, hidden]
    pub b1: Vec<f32>, // [hidden]
    pub w2: Vec<f32>, // [hidden, d]
    pub b2: Vec<f32>, // [d]
}

fn silu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    x * s
}

/// `silu'(x) = s * (1 + x * (1 - s))`
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

impl JepaPredictor {
    pub fn n_params(&self) -> usize {
        self.d * self.hidden + self.hidden + self.hidden * self.d + self.d
    }

    /// Small random weights (std ~0.02), zero biases.
    pub fn init(d: usize, hidden: usize, seed: u64) -> JepaPredictor {
        let mut rng = Rng::new(seed);
        let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.normal() * 0.02).collect() };
        let w1 = rand(d * hidden);
        let b1 = vec![0.0; hidden];
        let w2 = rand(hidden * d);
        let b2 = vec![0.0; d];
        JepaPredictor {
            d,
            hidden,
            w1,
            b1,
            w2,
            b2,
        }
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        v.extend_from_slice(&self.w1);
        v.extend_from_slice(&self.b1);
        v.extend_from_slice(&self.w2);
        v.extend_from_slice(&self.b2);
        v
    }

    pub fn from_flat(d: usize, hidden: usize, flat: &[f32]) -> Result<JepaPredictor, String> {
        let n = d * hidden + hidden + hidden * d + d;
        if flat.len() != n {
            return Err(format!("jepa predictor: {} values, expected {n}", flat.len()));
        }
        let mut i = 0usize;
        let mut take = |k: usize| -> Vec<f32> {
            let v = flat[i..i + k].to_vec();
            i += k;
            v
        };
        Ok(JepaPredictor {
            d,
            hidden,
            w1: take(d * hidden),
            b1: take(hidden),
            w2: take(hidden * d),
            b2: take(d),
        })
    }

    /// `x: [rows, d]` -> `[rows, d]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        self.forward_cached(x, rows).0
    }

    /// Forward that also returns the pre-activations `z: [rows, hidden]` for backward.
    pub fn forward_cached(&self, x: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>) {
        let (d, h) = (self.d, self.hidden);
        let mut out = vec![0f32; rows * d];
        let mut z = vec![0f32; rows * h];
        for ((xr, or), zr) in x
            .chunks_exact(d)
            .zip(out.chunks_exact_mut(d))
            .zip(z.chunks_exact_mut(h))
            .take(rows)
        {
            zr.copy_from_slice(&self.b1);
            for (&xj, wr) in xr.iter().zip(self.w1.chunks_exact(h)) {
                axpy(zr, xj, wr);
            }
            or.copy_from_slice(&self.b2);
            for (&zk, wr) in zr.iter().zip(self.w2.chunks_exact(d)) {
                axpy(or, silu(zk), wr);
            }
        }
        (out, z)
    }

    /// Backward: `(dx, dparams)` where `dx` is `[rows, d]` and `dparams` is flat in
    /// `to_flat` order (`w1, b1, w2, b2`).
    pub fn backward(&self, x: &[f32], rows: usize, dy: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let z = self.forward_cached(x, rows).1;
        self.backward_cached(x, &z, rows, dy)
    }

    /// [`Self::backward`] reusing the `z` from [`Self::forward_cached`].
    pub fn backward_cached(
        &self,
        x: &[f32],
        z: &[f32],
        rows: usize,
        dy: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let (d, h) = (self.d, self.hidden);
        let mut params = vec![0f32; self.n_params()];
        let (dw1, rest) = params.split_at_mut(d * h);
        let (db1, rest) = rest.split_at_mut(h);
        let (dw2, db2) = rest.split_at_mut(h * d);
        let mut dx = vec![0f32; rows * d];
        let mut dz = vec![0f32; h];

        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let dyr = &dy[r * d..(r + 1) * d];
            let zr = &z[r * h..(r + 1) * h];
            for (k, (w2r, g2r)) in self.w2.chunks_exact(d).zip(dw2.chunks_exact_mut(d)).enumerate() {
                dz[k] = dot(dyr, w2r) * silu_grad(zr[k]);
                axpy(g2r, silu(zr[k]), dyr);
            }
            axpy(db1, 1.0, &dz);
            axpy(db2, 1.0, dyr);
            let dxr = &mut dx[r * d..(r + 1) * d];
            for (j, (w1r, g1r)) in self.w1.chunks_exact(h).zip(dw1.chunks_exact_mut(h)).enumerate() {
                dxr[j] = dot(&dz, w1r);
                axpy(g1r, xr[j], &dz);
            }
        }
        (dx, params)
    }
}

/// `y += a * x`
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// Dot product in 8 lanes, so the compiler can vectorise it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    let mut acc = [0f32; 8];
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_backward_matches_finite_difference() {
        let (rows, d, hidden) = (5usize, 6usize, 9usize);
        let p = JepaPredictor::init(d, hidden, 5);
        let mut rng = Rng::new(9);
        let x: Vec<f32> = (0..rows * d).map(|_| rng.normal() * 0.3).collect();
        let dy: Vec<f32> = (0..rows * d).map(|_| rng.normal() * 0.3).collect();

        // scalar objective: sum(dy * forward(x))
        let obj = |x: &[f32], p: &JepaPredictor| -> f32 {
            p.forward(x, rows).iter().zip(&dy).map(|(a, b)| a * b).sum()
        };

        let (dx, dparams) = p.backward(&x, rows, &dy);
        let eps = 1e-3f32;

        // dx check
        let n = dx.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(n > 0.0);
        let mut xu = x.clone();
        let mut xd = x.clone();
        for i in 0..x.len() {
            xu[i] += eps * dx[i] / n;
            xd[i] -= eps * dx[i] / n;
        }
        let num = (obj(&xu, &p) - obj(&xd, &p)) / (2.0 * eps);
        assert!((num - n).abs() < 0.02 * n, "dx: numeric {num} vs analytic {n}");

        // dparams check
        let flat = p.to_flat();
        let gn = dparams.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(gn > 0.0);
        let mut fu = flat.clone();
        let mut fd = flat.clone();
        for i in 0..flat.len() {
            fu[i] += eps * dparams[i] / gn;
            fd[i] -= eps * dparams[i] / gn;
        }
        let pu = JepaPredictor::from_flat(d, hidden, &fu).unwrap();
        let pd = JepaPredictor::from_flat(d, hidden, &fd).unwrap();
        let num2 = (obj(&x, &pu) - obj(&x, &pd)) / (2.0 * eps);
        assert!(
            (num2 - gn).abs() < 0.02 * gn,
            "dparams: numeric {num2} vs analytic {gn}"
        );
    }

    #[test]
    fn flat_round_trip() {
        let p = JepaPredictor::init(4, 7, 1);
        let flat = p.to_flat();
        let q = JepaPredictor::from_flat(4, 7, &flat).unwrap();
        assert_eq!(flat.len(), p.n_params());
        let x: Vec<f32> = (0..2 * 4).map(|i| i as f32 * 0.1).collect();
        assert_eq!(p.forward(&x, 2), q.forward(&x, 2));
        assert!(JepaPredictor::from_flat(4, 7, &flat[..flat.len() - 1]).is_err());
    }
}
