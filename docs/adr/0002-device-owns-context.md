# ADR-0002: The Device owns the CUDA context; device buffers borrow it

- Status: Accepted (F01, 2027-01-01); implemented in F02
- Related: `FRAMEWORK_ARCHITECTURE.md` §6; F00 audit §3, §4, §10.2

## Context

`Gpu::new()` creates the only CUDA context (device 0). `Buffer { cuda: Rc<Cuda>, ptr, len }`
(`src/gpu.rs:366`) holds an `Rc<Cuda>` rather than the `Gpu`, so a `Buffer` can outlive the
`Gpu` whose `Drop` calls `cuCtxDestroy`; the later `Buffer::drop` then returns a pointer
from a destroyed context to the pool. `Gpu` is `!Send`/`!Sync` (`Rc`, `RefCell` pool).
There are no streams and no second device.

## Decision

1. A `Device` value **owns** the CUDA context and the allocation pool; `Drop` destroys them.
2. Device buffers (`DeviceBuf<'d>`) hold a borrow of their `Device`; the compiler prevents
   a buffer outliving it. No `Rc<Cuda>` in buffer types.
3. One device per process (device 0) stays the only supported case; `Device::cuda()`
   returns the shared handle for it. Multi-GPU, multiple contexts, streams and async
   execution are non-goals.
4. `Device` stays `!Send`/`!Sync`; host tensors are `Send` and are the supported way to do
   multi-threaded host work.

## Why

- It fixes a real use-after-free hazard (F00 §10.2) at compile time instead of by a
  runtime check.
- It costs no new capability assumption: the backend already has exactly one context, one
  device and synchronous copies, so the ownership model does not overstate what exists.
- The lifetime parameter is the only breaking internal change; `gpu::Buffer` keeps its
  current shape until F11, with conversion helpers as the bridge.

## Consequences

- Code holding a device tensor must also keep the `Device` alive; this is enforced by the
  compiler, so no runtime error path is needed.
- Autograd graphs borrow one device for their lifetime, so `backward()` needs no device
  argument.
- `gpu::Gpu` and `Device` coexist during F02–F10; only one of them may create the context
  in a process (F02 test).
- Not easily reversible later without reintroducing the dangling-pointer hazard, so the
  decision is recorded now.
