//! Device (CUDA) path of the functional layer: parity against the host reference and
//! the source rules of `src/device_ops.rs`.
//!
//! Every GPU check self-skips with an explicit `SKIP ...` line when no CUDA driver is
//! present, so the suite is safe to run anywhere. On the RTX 3050 these are the tests
//! that prove the device kernels compute the same numbers as the host loops.

use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::tensor::{Device, Tensor};

/// The CUDA device, or `None` after printing the SKIP line.
fn cuda(test: &str) -> Option<Device> {
    match Device::cuda() {
        Ok(d) => Some(d),
        Err(e) => {
            println!("SKIP {test}: no CUDA driver here ({e})");
            None
        }
    }
}

/// Download a tensor to a plain Vec for comparison.
fn host(t: &Tensor<'_>) -> Vec<f32> {
    t.to_host().expect("to_host").host_data().expect("host data").to_vec()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for i in 0..want.len() {
        let d = (got[i] - want[i]).abs();
        assert!(
            d <= tol * (1.0 + want[i].abs()),
            "{what}[{i}]: device {} vs host {} (diff {d})",
            got[i],
            want[i]
        );
    }
}

#[test]
fn device_add_mul_scalar_silu_match_host() {
    let Some(dev) = cuda("device_add_mul_scalar_silu_match_host") else { return };
    let shape = Shape::new(vec![2, 3]);
    let a = vec![0.5f32, -1.25, 2.0, 3.5, -0.75, 4.0];
    let b = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ha = Tensor::from_slice(shape.clone(), &a).unwrap();
    let hb = Tensor::from_slice(shape.clone(), &b).unwrap();
    let da = ha.to_device(&dev).unwrap();
    let db = hb.to_device(&dev).unwrap();
    assert!(da.is_cuda(), "to_device must give a device tensor");

    // add
    let out = F::add(&da, &db).unwrap();
    assert!(out.is_cuda(), "add must return a device tensor");
    assert_eq!(out.shape().as_slice(), &[2, 3]);
    assert_close(&host(&out), &host(&F::add(&ha, &hb).unwrap()), 1e-5, "add");

    // mul_scalar
    let out = F::mul_scalar(&da, 0.25).unwrap();
    assert!(out.is_cuda(), "mul_scalar must return a device tensor");
    assert_close(&host(&out), &host(&F::mul_scalar(&ha, 0.25).unwrap()), 1e-6, "mul_scalar");

    // silu
    let out = F::silu(&da).unwrap();
    assert!(out.is_cuda(), "silu must return a device tensor");
    assert_close(&host(&out), &host(&F::silu(&ha).unwrap()), 1e-5, "silu");
}

#[test]
fn device_matmul_matches_host() {
    let Some(dev) = cuda("device_matmul_matches_host") else { return };
    let (m, k, n) = (3usize, 4usize, 2usize);
    let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.25 - 1.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| 0.5 - i as f32 * 0.125).collect();
    let ha = Tensor::from_slice(Shape::new(vec![m, k]), &a).unwrap();
    let hb = Tensor::from_slice(Shape::new(vec![k, n]), &b).unwrap();
    let da = ha.to_device(&dev).unwrap();
    let db = hb.to_device(&dev).unwrap();

    let out = F::matmul(&da, &db).unwrap();
    assert!(out.is_cuda(), "matmul must return a device tensor");
    assert_eq!(out.shape().as_slice(), &[m, n]);
    assert_close(&host(&out), &host(&F::matmul(&ha, &hb).unwrap()), 1e-4, "matmul");
}

#[test]
fn device_transpose_reshape_contiguous_match_host() {
    let Some(dev) = cuda("device_transpose_reshape_contiguous_match_host") else { return };
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let h = Tensor::from_slice(Shape::new(vec![2, 3]), &data).unwrap();
    let d = h.to_device(&dev).unwrap();

    // transpose of a rank-2 device tensor
    let dt = F::transpose(&d, 0, 1).unwrap();
    assert!(dt.is_cuda(), "transpose must return a device tensor");
    assert_eq!(dt.shape().as_slice(), &[3, 2]);
    assert_eq!(host(&dt), host(&F::transpose(&h, 0, 1).unwrap()), "transpose values");

    // reshape: a device-to-device copy with a new shape
    let dr = F::reshape(&d, Shape::new(vec![3, 2])).unwrap();
    assert!(dr.is_cuda());
    assert_eq!(dr.shape().as_slice(), &[3, 2]);
    assert_eq!(host(&dr), data, "reshape values");

    // contiguous: a fresh device copy, same values
    let dc = F::contiguous(&d).unwrap();
    assert!(dc.is_cuda());
    assert_eq!(host(&dc), data, "contiguous values");
}

#[test]
fn device_paths_refuse_what_they_do_not_cover() {
    let Some(dev) = cuda("device_paths_refuse_what_they_do_not_cover") else { return };
    let h = Tensor::from_slice(Shape::new(vec![2, 2]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let d = h.to_device(&dev).unwrap();

    // mixed host / device operands are a device error, never an implicit copy
    let e = F::add(&d, &h).unwrap_err();
    assert_eq!(e.kind(), "device", "mixed add: {e}");

    // a shape mismatch is still a shape error before any launch
    let other = Tensor::zeros(Shape::new(vec![3]), &dev).unwrap();
    let e = F::add(&d, &other).unwrap_err();
    assert_eq!(e.kind(), "shape", "shape mismatch: {e}");

    // a rank-3 transpose has no device kernel yet: refused, not downloaded
    let d3 = Tensor::zeros(Shape::new(vec![2, 2, 2]), &dev).unwrap();
    let e = F::transpose(&d3, 0, 1).unwrap_err();
    assert_eq!(e.kind(), "unsupported", "rank-3 transpose: {e}");

    // an op with no device kernel is still refused
    let e = F::exp(&d).unwrap_err();
    assert_eq!(e.kind(), "unsupported", "exp: {e}");
}

#[test]
fn a_device_tensor_outlives_its_device_handle() {
    if cuda("a_device_tensor_outlives_its_device_handle").is_none() {
        return;
    }
    // the buffer owns a handle to its device, so the tensor stays valid after every
    // `Device` value in the caller's scope is dropped (this did not compile before:
    // `Tensor<'_>` borrowed the `Device`)
    let t = {
        let dev = Device::cuda().unwrap();
        Tensor::zeros(Shape::new(vec![4]), &dev).unwrap()
    };
    assert!(t.is_cuda(), "a device tensor must survive its Device handle");
    let h = t.to_host().unwrap();
    assert_eq!(h.host_data().unwrap().len(), 4);
}

#[test]
fn device_ops_source_rules() {
    let path = "src/device_ops.rs";
    let text = std::fs::read_to_string(path).expect("read src/device_ops.rs");
    // code lines only: the doc comments name the layers it is allowed to use
    let code: String = text
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    for forbidden in ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("] {
        assert!(!code.contains(forbidden), "{path} contains `{forbidden}`");
    }
    // it may only reach down: core, tensor, gpu, kernels
    let mut rest = code.as_str();
    while let Some(i) = rest.find("crate::") {
        let after = &rest[i + "crate::".len()..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        assert!(
            ["core", "tensor", "gpu", "kernels"].contains(&name.as_str()),
            "{path} refers to crate::{name}; device_ops may only use core, tensor, gpu and kernels"
        );
        rest = after;
    }
}
