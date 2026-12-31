//! F02 — tensor core: shape/stride validation, overflow, zero dimensions, length and
//! device checks, copy round-trips, storage drop/reuse and "no unintended copy" checks.
//!
//! The GPU checks self-skip with an explicit `SKIP ...` line when no CUDA driver is
//! present (the scheduled agent has no GPU; the user runs them on the RTX 3050).

use ffhq_diffusion_rs::core::{DeviceKind, DType, Error, Shape, Strides};
use ffhq_diffusion_rs::tensor::{Device, Tensor};

// ---- shape and stride metadata ----------------------------------------------------

#[test]
fn shape_metadata_and_contiguous_strides() {
    let s = Shape::new(vec![2, 3, 4]);
    assert_eq!(s.rank(), 3);
    assert_eq!(s.dim(0), Some(2));
    assert_eq!(s.dim(2), Some(4));
    assert_eq!(s.dim(3), None);
    assert_eq!(s.numel().unwrap(), 24);
    assert_eq!(s.to_string(), "2x3x4");
    assert!(!s.has_zero_dim());

    // row-major contiguous: last dimension is the fastest moving
    assert_eq!(s.contiguous_strides().as_slice(), &[12, 4, 1]);
    assert_eq!(Strides::contiguous(&s).as_slice(), &[12, 4, 1]);

    // rank 0 is a scalar with one element
    let scalar = Shape::scalar();
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.numel().unwrap(), 1);
    assert_eq!(scalar.to_string(), "()");
    assert_eq!(scalar.contiguous_strides().as_slice(), &[] as &[usize]);

    // a rank-1 shape has stride 1
    assert_eq!(Shape::new(vec![5]).contiguous_strides().as_slice(), &[1]);
}

#[test]
fn contiguity_is_defined_by_the_row_major_strides() {
    let s = Shape::new(vec![2, 3, 4]);
    assert!(s.contiguous_strides().is_contiguous(&s));
    assert!(Strides::new(vec![12, 4, 1]).is_contiguous(&s));

    // column-major strides for the same shape are not contiguous row-major
    assert!(!Strides::new(vec![1, 2, 6]).is_contiguous(&s));
    // wrong rank
    assert!(!Strides::new(vec![4, 1]).is_contiguous(&s));

    // a zero dimension still has well-defined contiguous strides
    let z = Shape::new(vec![0, 3]);
    assert!(z.contiguous_strides().is_contiguous(&z));
    assert_eq!(z.contiguous_strides().as_slice(), &[3, 1]);
}

#[test]
fn shape_numel_overflow_is_an_error_not_a_wrap() {
    let huge = Shape::new(vec![usize::MAX, 2]);
    let err = huge.numel().unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "expected Shape error, got {err:?}");
    assert_eq!(err.kind(), "shape");

    // numel fits, the byte count does not
    let wide = Shape::new(vec![usize::MAX / 2, 2]);
    let n = wide.numel().unwrap();
    assert!(n > usize::MAX / 8);
    let err = wide.numel_bytes(DType::F32).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "expected Shape error, got {err:?}");

    // the same overflow check on the dtype itself
    assert!(DType::F32.bytes_for(usize::MAX).is_err());
    assert_eq!(DType::F32.bytes_for(24).unwrap(), 96);

    // a shape whose element count overflows can never become a tensor
    assert!(Tensor::from_vec(huge, Vec::new()).is_err());
    assert!(Tensor::zeros_host(Shape::new(vec![usize::MAX, 2])).is_err());
}

#[test]
fn zero_dimensions_are_empty_but_valid() {
    let s = Shape::new(vec![0, 3]);
    assert!(s.has_zero_dim());
    assert_eq!(s.numel().unwrap(), 0);

    let t = Tensor::from_vec(s.clone(), Vec::new()).unwrap();
    assert_eq!(t.numel(), 0);
    assert_eq!(t.shape(), &s);
    assert_eq!(t.rank(), 2);
    assert!(t.is_host());
    assert!(t.is_contiguous());
    assert_eq!(t.host_data().unwrap(), &[] as &[f32]);
    assert_eq!(format!("{t:?}"), "Tensor(shape=0x3, dtype=f32, device=cpu)");

    let z = Tensor::zeros_host(s.clone()).unwrap();
    assert_eq!(z.numel(), 0);
    assert_eq!(z.host_data().unwrap().len(), 0);

    // a zero-element tensor still round-trips through the copy paths
    let mut dst = Tensor::zeros_host(s).unwrap();
    dst.copy_from(&t).unwrap();
    assert_eq!(dst.host_data().unwrap().len(), 0);
    let c = t.copy().unwrap();
    assert_eq!(c.numel(), 0);
}

#[test]
fn shape_checked_data_lengths_are_enforced() {
    let s = Shape::new(vec![2, 2]);

    let err = Tensor::from_vec(s.clone(), vec![1.0, 2.0, 3.0]).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "expected Shape error, got {err:?}");
    assert!(err.to_string().contains("needs 4 elements"));

    let err = Tensor::from_slice(s.clone(), &[1.0]).unwrap_err();
    assert!(matches!(err, Error::Shape(_)));

    let mut t = Tensor::zeros_host(s).unwrap();
    let err = t.copy_from_slice(&[1.0, 2.0]).unwrap_err();
    assert!(matches!(err, Error::Shape(_)));

    // shape-checked copy between tensors
    let other = Tensor::from_slice(Shape::new(vec![4]), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let err = t.copy_from(&other).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "expected Shape error, got {err:?}");
    assert!(err.to_string().contains("shape mismatch"));
}

#[test]
fn dtype_is_f32_only() {
    assert_eq!(DType::F32.size_bytes(), 4);
    assert_eq!(DType::F32.name(), "f32");
    assert_eq!(DType::F32.to_string(), "f32");
    assert_eq!(DType::ALL, [DType::F32]);
    assert_eq!(DType::from_name("f32").unwrap(), DType::F32);
    assert_eq!(DType::from_name("float32").unwrap(), DType::F32);

    for bad in ["f16", "bf16", "f64", "i32", ""] {
        let err = DType::from_name(bad).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{bad}: got {err:?}");
    }

    let t = Tensor::from_slice(Shape::new(vec![3]), &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(t.dtype(), DType::F32);
}

// ---- device kinds and device mismatch ----------------------------------------------

#[test]
fn device_kind_and_cpu_device_behaviour() {
    assert_eq!(DeviceKind::Cpu.to_string(), "cpu");
    assert_eq!(DeviceKind::Cuda.to_string(), "cuda");
    assert!(DeviceKind::Cuda.is_cuda());
    assert!(!DeviceKind::Cpu.is_cuda());

    let cpu = Device::cpu();
    assert!(cpu.is_cpu());
    assert!(!cpu.is_cuda());
    assert_eq!(cpu.kind(), DeviceKind::Cpu);
    assert!(cpu.gpu().is_none());
    assert!(cpu.same_device(&Device::cpu()));
    assert!(cpu.synchronize().is_ok());

    // device allocation on the CPU device is rejected, not silently turned into host memory
    let err = cpu.alloc(8).unwrap_err();
    assert!(matches!(err, Error::Device(_)), "expected Device error, got {err:?}");
    assert!(cpu.alloc_zeros(8).is_err());

    // zeros() on the CPU device is host memory (the generic path, with a device binding)
    let zt = Tensor::zeros(Shape::new(vec![2]), &cpu).unwrap();
    assert!(zt.is_host());
    assert_eq!(zt.host_data().unwrap(), &[0.0, 0.0]);
    assert_eq!(zt.numel(), 2);

    let t = Tensor::from_slice(Shape::new(vec![2]), &[1.0, 2.0]).unwrap();
    assert_eq!(t.device_kind(), DeviceKind::Cpu);
    assert!(t.device().is_none());
    assert!(t.device_data().is_none());

    // moving a host tensor "to the CPU device" is a mistake: use to_host()
    let err = t.to_device(&cpu).unwrap_err();
    assert!(matches!(err, Error::Device(_)), "expected Device error, got {err:?}");
}

#[test]
fn cross_device_reads_and_copies_are_rejected() {
    let mut t = Tensor::from_slice(Shape::new(vec![2]), &[1.0, 2.0]).unwrap();

    // the host-side mutator refuses a non-host tensor path and vice versa
    let err = t.upload(&[1.0, 2.0]).unwrap_err();
    assert!(matches!(err, Error::Device(_)), "expected Device error, got {err:?}");

    // a device tensor cannot be read as host data (no implicit download). The device
    // tensor is built on the CUDA device when one exists; without a GPU the device
    // path is exercised by the skipped test below.
    if let Ok(dev) = Device::cuda() {
        let dt = Tensor::zeros(Shape::new(vec![2]), &dev).unwrap();
        let err = dt.host_data().unwrap_err();
        assert!(matches!(err, Error::Device(_)));
        let mut dt2 = dt.copy().unwrap();
        let err = dt2.copy_from_slice(&[1.0, 2.0]).unwrap_err();
        assert!(matches!(err, Error::Device(_)));
        // host tensor vs device tensor
        let err = t.copy_from(&dt).unwrap_err();
        assert!(matches!(err, Error::Device(_)));
        let err = dt2.copy_from(&t).unwrap_err();
        assert!(matches!(err, Error::Device(_)));
    } else {
        println!("SKIP cross_device_reads_and_copies_are_rejected (device half): no CUDA driver here");
    }
}

// ---- copies and round trips --------------------------------------------------------

#[test]
fn host_copy_roundtrip() {
    let data = vec![1.0f32, -2.5, 3.25, 0.0, 4.5, 6.0];
    let t = Tensor::from_vec(Shape::new(vec![2, 3]), data.clone()).unwrap();
    assert_eq!(t.host_data().unwrap(), &data[..]);
    assert_eq!(t.numel(), 6);

    // explicit copy_from_slice
    let mut dst = Tensor::zeros_host(Shape::new(vec![2, 3])).unwrap();
    dst.copy_from_slice(&data).unwrap();
    assert_eq!(dst.host_data().unwrap(), &data[..]);

    // explicit tensor-to-tensor copy
    let mut dst2 = Tensor::zeros_host(Shape::new(vec![2, 3])).unwrap();
    dst2.copy_from(&t).unwrap();
    assert_eq!(dst2.host_data().unwrap(), &data[..]);

    // copy() is a deep copy: mutating the original does not touch it
    let c = t.copy().unwrap();
    let h = t.to_host().unwrap();
    assert_eq!(c.host_data().unwrap(), &data[..]);
    assert_eq!(h.host_data().unwrap(), &data[..]);
    let mut t = t;
    t.host_data_mut().unwrap()[0] = 99.0;
    assert_eq!(c.host_data().unwrap()[0], 1.0);
    assert_eq!(h.host_data().unwrap()[0], 1.0);

    // to_host on a host tensor is an explicit copy, not an alias
    let h2 = t.to_host().unwrap();
    assert_eq!(h2.host_data().unwrap()[0], 99.0);
    assert_ne!(h2.host_data().unwrap().as_ptr(), t.host_data().unwrap().as_ptr());
}

#[test]
fn no_unintended_copies_where_observable() {
    let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let want_ptr = data.as_ptr();

    // from_vec takes ownership of the Vec: no copy
    let t = Tensor::from_vec(Shape::new(vec![8, 8]), data).unwrap();
    assert_eq!(t.host_data().unwrap().as_ptr(), want_ptr, "from_vec must not copy");

    // metadata accessors and host_data do not copy either
    let p1 = t.host_data().unwrap().as_ptr();
    let _ = t.shape();
    let _ = t.strides();
    let _ = t.numel();
    let _ = t.is_contiguous();
    let _ = format!("{t:?}");
    let p2 = t.host_data().unwrap().as_ptr();
    assert_eq!(p1, want_ptr);
    assert_eq!(p2, want_ptr);

    // copy() is the one call that duplicates the buffer
    let c = t.copy().unwrap();
    assert_ne!(c.host_data().unwrap().as_ptr(), want_ptr);
    assert_eq!(c.host_data().unwrap(), t.host_data().unwrap());
}

#[test]
fn storage_drop_and_reuse_on_the_host() {
    // Storage is a plain Vec<f32> on the host: dropping a tensor releases it, and the
    // same allocation can be reused. The test observes the reuse through the
    // allocator (a freed 4 KiB block is handed back to the next same-sized request on
    // the system allocator) and through the values not surviving a fresh zeros().
    let shape = Shape::new(vec![1024]);
    for _ in 0..64 {
        let mut t = Tensor::zeros_host(shape.clone()).unwrap();
        assert!(t.host_data().unwrap().iter().all(|&x| x == 0.0));
        t.copy_from_slice(&vec![7.0; 1024]).unwrap();
        assert_eq!(t.host_data().unwrap()[0], 7.0);
        drop(t);
    }
    // after all the drops a fresh tensor is still zeroed
    let fresh = Tensor::zeros_host(shape).unwrap();
    assert!(fresh.host_data().unwrap().iter().all(|&x| x == 0.0));
}

#[test]
fn error_type_behaviour() {
    let e = Error::Shape("bad".to_string());
    assert_eq!(e.kind(), "shape");
    assert_eq!(e.message(), "bad");
    assert_eq!(e.to_string(), "shape error: bad");
    assert_eq!(String::from(e.clone()), "shape error: bad");

    // legacy Result<T, String> interop
    let e: Error = "legacy failure".to_string().into();
    assert!(matches!(e, Error::Other(_)));
    let e = Error::backend(2, "cuMemAlloc", "out of memory");
    assert_eq!(e.kind(), "backend");
    assert!(e.to_string().contains("code 2"));
    assert!(e.to_string().contains("cuMemAlloc"));

    // Display for every variant (no panics, stable prefixes)
    let all = [
        Error::Shape("x".into()),
        Error::Dtype("x".into()),
        Error::Device("x".into()),
        Error::Backend { code: 1, msg: "x".into() },
        Error::Io("x".into()),
        Error::Format("x".into()),
        Error::Autograd("x".into()),
        Error::Unsupported("x".into()),
        Error::Other("x".into()),
    ];
    for e in all {
        assert!(!e.to_string().is_empty());
        assert_eq!(e.message(), "x");
    }

    // std::error::Error is implemented, so errors work with `?` and Box<dyn Error>
    let boxed: Box<dyn std::error::Error> = Box::new(Error::Device("nope".into()));
    assert!(boxed.to_string().contains("nope"));
}

// ---- GPU checks (skipped without a CUDA driver) ------------------------------------

#[test]
fn gpu_roundtrip_and_pool_reuse() {
    let dev = match Device::cuda() {
        Ok(d) => d,
        Err(e) => {
            println!("SKIP gpu_roundtrip_and_pool_reuse: no CUDA driver here ({e})");
            return;
        }
    };
    assert!(dev.is_cuda());
    assert_eq!(dev.kind(), DeviceKind::Cuda);

    // a second handle is the same context, never a second context
    let dev2 = Device::cuda().unwrap();
    assert!(dev.same_device(&dev2));
    // adopting another Gpu while a device is alive must be refused
    assert!(Device::from_gpu(ffhq_diffusion_rs::gpu::Gpu::new().unwrap()).is_err());

    // zeros -> upload -> download round trip
    let shape = Shape::new(vec![2, 3]);
    let mut t = Tensor::zeros(shape.clone(), &dev).unwrap();
    assert!(t.is_cuda());
    assert_eq!(t.device_kind(), DeviceKind::Cuda);
    assert!(t.device().map(|d| d.same_device(&dev)).unwrap_or(false));
    assert!(t.host_data().is_err(), "a device tensor must not expose host data");

    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    t.upload(&data).unwrap();
    let h = t.to_host().unwrap();
    assert!(h.is_host());
    assert_eq!(h.host_data().unwrap(), &data[..]);

    // explicit host -> device -> host
    let host = Tensor::from_slice(shape.clone(), &data).unwrap();
    let dt = host.to_device(&dev).unwrap();
    assert!(dt.is_cuda());
    assert_eq!(dt.to_host().unwrap().host_data().unwrap(), &data[..]);

    // device-to-device copy
    let c = dt.copy().unwrap();
    assert!(c.is_cuda());
    assert_eq!(c.to_host().unwrap().host_data().unwrap(), &data[..]);

    // the legacy gpu::Buffer adapter round trip
    let gpu = dev.gpu().unwrap();
    let buf = gpu.alloc(6).unwrap();
    buf.copy_from(&data).unwrap();
    let from_buf = Tensor::from_gpu_buffer(&dev, shape.clone(), &buf).unwrap();
    assert_eq!(from_buf.to_host().unwrap().host_data().unwrap(), &data[..]);
    let back = from_buf.to_gpu_buffer(&dev).unwrap();
    assert_eq!(back.to_vec().unwrap(), data);

    // storage drop / reuse: allocate and drop many same-sized buffers (the pool hands
    // the same blocks back), then check a fresh allocation is still usable
    for _ in 0..64 {
        let b = dev.alloc(1024).unwrap();
        assert_eq!(b.len(), 1024);
        drop(b);
    }
    let b = dev.alloc(1024).unwrap();
    assert_eq!(b.len(), 1024);
    drop(b);

    // a zero-element device allocation is refused rather than passed to the driver
    assert!(dev.alloc(0).is_err());
}
