//! F10 — versioned checkpoints and state-dict serialization.
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor
//! (F04) and every layer is host-only (F06), so no test in this file touches the driver.
//! The GPU checks of F10 are SKIPPED in the scheduled environment (they need the user's
//! RTX 3050); `docs/CHECKPOINT_FORMAT.md` §9 lists the commands the user can run.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::checkpoint::legacy;
use ffhq_diffusion_rs::checkpoint::load::{DeviceMap, LoadOptions};
use ffhq_diffusion_rs::checkpoint::{
    crc32, encode, load_state_dict, load_state_dict_partial, Checkpoint, StateDict, TrainingState,
    MAGIC, VERSION,
};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::core::DeviceKind;
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use ffhq_diffusion_rs::nn::{named_parameters, Parameter};
use ffhq_diffusion_rs::optim::{
    AdamW, AdamWConfig, AdamWSlot, AdamWState, Gradients, LrSchedule, WarmupCosine,
};
use ffhq_diffusion_rs::tensor::Tensor;

// =====================================================================================
// helpers
// =====================================================================================

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh, empty directory for one test, under the system temp dir.
fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ffhq_ckpt_{}_{}_{}", std::process::id(), tag, n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn path_str(p: &PathBuf) -> String {
    p.to_string_lossy().to_string()
}

fn model(seed: u64) -> Sequential {
    Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 4), seed).expect("linear 1")))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(4, 1), seed + 1).expect("linear 2")))
}

fn sample_checkpoint() -> Checkpoint {
    let mut ck = Checkpoint::new();
    ck.set_metadata("optimizer.step", "7");
    ck.set_metadata("rng.state", "1234567890123");
    ck.set_config("d_model", "4");
    ck.set_config("n_layers", "2");
    ck.state
        .insert("layers.0.weight", Shape::new(vec![4, 2]), (0..8).map(|i| i as f32).collect())
        .expect("insert");
    ck.state
        .insert("layers.0.bias", Shape::new(vec![4]), vec![0.5, -0.5, 1.25, 2.0])
        .expect("insert");
    ck.state
        .insert("layers.2.weight", Shape::new(vec![1, 4]), vec![3.0, -2.0, 0.25, 0.125])
        .expect("insert");
    ck
}

/// The envelope sorts metadata and config by key on write, so equality of a document
/// read back from a file is up to that order.
fn canonical(mut ck: Checkpoint) -> Checkpoint {
    ck.metadata.sort();
    ck.config.sort();
    ck
}

/// Recompute the envelope's CRC-32 trailer after a test has patched the body.
fn re_crc(mut bytes: Vec<u8>) -> Vec<u8> {
    let n = bytes.len();
    let crc = crc32(&bytes[..n - 4]);
    bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
    bytes
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    (0..=haystack.len() - needle.len()).find(|&i| &haystack[i..i + needle.len()] == needle)
}

fn adamw(lr: f32) -> AdamW {
    AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) }).expect("optimizer")
}

// =====================================================================================
// 1. The envelope: magic, version, endianness, checksum, determinism
// =====================================================================================

#[test]
fn crc32_matches_the_standard_test_vector() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b""), 0);
}

#[test]
fn the_envelope_has_the_documented_header_and_trailer() {
    let bytes = encode(&sample_checkpoint()).expect("encode");
    assert_eq!(&bytes[0..8], &MAGIC, "the file starts with the magic");
    assert_eq!(&bytes[0..8], b"MICROCHK");
    assert_eq!(
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        VERSION,
        "version is a little-endian u32 at offset 8"
    );
    assert_eq!(VERSION, 1);
    assert_eq!(
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        0,
        "flags are zero"
    );
    assert_eq!(
        u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
        3,
        "three sections: metadata, config, state"
    );
    let n = bytes.len();
    let stored = u32::from_le_bytes([bytes[n - 4], bytes[n - 3], bytes[n - 2], bytes[n - 1]]);
    assert_eq!(stored, crc32(&bytes[..n - 4]), "the trailer is the CRC-32 of the body");
}

#[test]
fn a_checkpoint_round_trips_through_the_envelope() {
    let ck = sample_checkpoint();
    let bytes = encode(&ck).expect("encode");
    let back = Checkpoint::from_bytes(&bytes).expect("decode");
    assert_eq!(back, ck, "the document survives encode -> decode unchanged");
    assert_eq!(back.format_version, VERSION);
    assert_eq!(back.state.len(), 3);
    assert_eq!(back.metadata_value("optimizer.step"), Some("7"));
    assert_eq!(back.config_value("d_model"), Some("4"));

    // a scalar (rank 0) tensor and an empty dict round-trip too
    let mut odd = Checkpoint::new();
    odd.state.insert("scalar", Shape::scalar(), vec![42.0]).expect("insert");
    let back = Checkpoint::from_bytes(&encode(&odd).expect("encode")).expect("decode");
    assert_eq!(back, odd);

    let empty = Checkpoint::new();
    let back = Checkpoint::from_bytes(&encode(&empty).expect("encode")).expect("decode");
    assert_eq!(back, empty);
    assert!(back.state.is_empty());
}

#[test]
fn the_bytes_are_deterministic_and_key_order_does_not_matter() {
    let a = sample_checkpoint();
    let b = {
        let mut ck = Checkpoint::new();
        ck.set_config("n_layers", "2");
        ck.set_config("d_model", "4");
        ck.set_metadata("rng.state", "1234567890123");
        ck.set_metadata("optimizer.step", "7");
        ck.state
            .insert("layers.0.weight", Shape::new(vec![4, 2]), (0..8).map(|i| i as f32).collect())
            .expect("insert");
        ck.state
            .insert("layers.0.bias", Shape::new(vec![4]), vec![0.5, -0.5, 1.25, 2.0])
            .expect("insert");
        ck.state
            .insert("layers.2.weight", Shape::new(vec![1, 4]), vec![3.0, -2.0, 0.25, 0.125])
            .expect("insert");
        ck
    };
    assert_eq!(encode(&a).expect("encode"), encode(&a).expect("encode"));
    assert_eq!(
        encode(&a).expect("encode"),
        encode(&b).expect("encode"),
        "metadata and config are sorted by key, so insertion order does not change the file"
    );
}

#[test]
fn a_float_is_stored_little_endian() {
    // 1.5f32 == 0x3FC00000 -> LE bytes 00 00 C0 3F
    let mut ck = Checkpoint::new();
    ck.state.insert("zz", Shape::new(vec![1]), vec![1.5]).expect("insert");
    let bytes = encode(&ck).expect("encode");
    let at = find_subslice(&bytes, b"zz").expect("the name is in the file");
    // name(2) + dtype(4) + rank(4) + one dim(4) + crc(4), then the f32
    let start = at + 2 + 4 + 4 + 4 + 4;
    assert_eq!(
        &bytes[start..start + 4],
        &[0x00, 0x00, 0xC0, 0x3F],
        "f32 is stored as its LE bit pattern"
    );
}

// =====================================================================================
// 2. Files: round trip, atomic write, interrupted write
// =====================================================================================

#[test]
fn a_checkpoint_round_trips_through_a_file() {
    let dir = scratch_dir("roundtrip");
    let path = path_str(&dir.join("model.ckpt"));
    let ck = sample_checkpoint();
    ck.write_to(&path).expect("write");
    let back = Checkpoint::read_from(&path).expect("read");
    assert_eq!(back, ck);
    assert!(
        !PathBuf::from(format!("{path}.tmp")).exists(),
        "no temporary file is left behind"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_interrupted_write_leaves_the_previous_checkpoint_intact() {
    let dir = scratch_dir("interrupted");
    let path = path_str(&dir.join("model.ckpt"));
    let tmp = path_str(&dir.join("model.ckpt.tmp"));

    let first = sample_checkpoint();
    first.write_to(&path).expect("first write");
    let first_bytes = fs::read(&path).expect("read");

    // A crash between "temporary file written" and "rename": the .tmp is left behind
    // with partial content and the real checkpoint is untouched.
    fs::write(&tmp, b"MICROCHK\x01\x00").expect("write a partial tmp");
    assert_eq!(
        Checkpoint::read_from(&path).expect("read").state,
        first.state,
        "a leftover .tmp never affects a read of the real checkpoint"
    );
    assert_eq!(fs::read(&path).expect("read"), first_bytes);

    // The next save overwrites the leftover, and the result is complete and readable.
    let mut second = sample_checkpoint();
    second.set_metadata("optimizer.step", "8");
    second.write_to(&path).expect("second write");
    let back = Checkpoint::read_from(&path).expect("read");
    assert_eq!(back.metadata_value("optimizer.step"), Some("8"));
    assert!(!PathBuf::from(&tmp).exists(), "the save cleaned up its temporary file");
    assert_ne!(fs::read(&path).expect("read"), first_bytes);

    // A save that cannot create its temporary file fails and changes nothing: a
    // directory in the way of the temporary path is the cheapest way to force that.
    let blocked = path_str(&dir.join("blocked.ckpt"));
    first.write_to(&blocked).expect("write the original");
    let blocked_bytes = fs::read(&blocked).expect("read");
    let blocked_tmp = format!("{blocked}.tmp");
    fs::create_dir(&blocked_tmp).expect("a directory where the tmp file goes");
    let err = second.write_to(&blocked).expect_err("create must fail");
    assert_eq!(err.kind(), "io", "a failed save is an io error: {err}");
    assert_eq!(
        fs::read(&blocked).expect("read"),
        blocked_bytes,
        "the original checkpoint is untouched by the failed save"
    );
    fs::remove_dir(&blocked_tmp).expect("cleanup");

    // Saving into a directory that does not exist fails cleanly and creates nothing.
    let missing = path_str(&dir.join("nope").join("x.ckpt"));
    let err = second.write_to(&missing).expect_err("no such directory");
    assert_eq!(err.kind(), "io");
    assert!(!PathBuf::from(&missing).exists());
    assert!(!PathBuf::from(format!("{missing}.tmp")).exists());

    let _ = fs::remove_dir_all(&dir);
}

// =====================================================================================
// 3. Corruption, truncation, checksum mismatch
// =====================================================================================

#[test]
fn a_corrupted_byte_is_a_checksum_error() {
    let mut bytes = encode(&sample_checkpoint()).expect("encode");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    let err = Checkpoint::from_bytes(&bytes).expect_err("corrupted");
    assert_eq!(err.kind(), "format");
    assert!(
        err.message().contains("checksum mismatch"),
        "the error names the checksum: {err}"
    );
}

#[test]
fn a_truncated_file_is_rejected_at_every_length() {
    let bytes = encode(&sample_checkpoint()).expect("encode");
    let mut checked = 0;
    for cut in [0usize, 1, 4, 7, 8, 12, 16, 23, 24, 25, 40, bytes.len() / 2, bytes.len() - 5, bytes.len() - 1]
    {
        let err = Checkpoint::from_bytes(&bytes[..cut]).expect_err("truncated");
        assert_eq!(err.kind(), "format", "cut at {cut}: {err}");
        checked += 1;
    }
    assert_eq!(checked, 14);
    assert!(Checkpoint::from_bytes(&bytes).is_ok(), "the whole file still reads");
}

#[test]
fn a_corrupted_tensor_is_named_by_its_own_checksum() {
    let mut ck = Checkpoint::new();
    let poison = f32::from_bits(0xDEAD_BEEF);
    ck.state.insert("probe", Shape::new(vec![4]), vec![poison; 4]).expect("insert");
    let bytes = encode(&ck).expect("encode");
    let pattern = 0xDEAD_BEEFu32.to_le_bytes();
    let at = find_subslice(&bytes, &pattern).expect("the data is in the file");
    let mut patched = bytes.clone();
    patched[at] ^= 0xFF;
    // Recompute the whole-file CRC so only the per-tensor checksum can catch this.
    let patched = re_crc(patched);
    let err = Checkpoint::from_bytes(&patched).expect_err("corrupted tensor");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("probe"), "the error names the tensor: {err}");
    assert!(err.message().contains("checksum mismatch"), "{err}");
}

#[test]
fn unknown_version_flags_and_section_kinds_are_rejected() {
    let bytes = encode(&sample_checkpoint()).expect("encode");

    let mut v = bytes.clone();
    v[8..12].copy_from_slice(&2u32.to_le_bytes());
    let err = Checkpoint::from_bytes(&re_crc(v)).expect_err("version 2");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("unsupported checkpoint version 2"), "{err}");

    let mut f = bytes.clone();
    f[12..16].copy_from_slice(&1u32.to_le_bytes());
    let err = Checkpoint::from_bytes(&re_crc(f)).expect_err("flags");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("flags"), "{err}");

    // the first section starts at offset 20: kind u32
    let mut k = bytes.clone();
    k[20..24].copy_from_slice(&9u32.to_le_bytes());
    let err = Checkpoint::from_bytes(&re_crc(k)).expect_err("section kind");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("unknown section kind 9"), "{err}");
}

#[test]
fn trailing_bytes_after_the_last_section_are_rejected() {
    let bytes = encode(&sample_checkpoint()).expect("encode");
    let n = bytes.len();
    let mut padded = Vec::new();
    padded.extend_from_slice(&bytes[..n - 4]);
    padded.extend_from_slice(&[0xAA, 0xAA, 0xAA, 0xAA]);
    padded.extend_from_slice(&bytes[n - 4..]);
    let err = Checkpoint::from_bytes(&re_crc(padded)).expect_err("trailing bytes");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("trailing bytes"), "{err}");
}

#[test]
fn a_wrong_shape_is_rejected_by_the_dict_the_reader_and_the_module() {
    // (a) the state dict refuses data that does not match the shape
    let mut dict = StateDict::new();
    let err = dict.insert("x", Shape::new(vec![2, 3]), vec![1.0; 5]).expect_err("5 != 6");
    assert_eq!(err.kind(), "shape");
    assert!(err.message().contains("needs 6 elements"), "{err}");
    assert!(dict.is_empty(), "a rejected insert changes nothing");

    // (b) a file whose dims were rewritten (same element count, recomputed checksum)
    //     decodes, and the module's shape is then what rejects it.
    let mut ck = Checkpoint::new();
    ck.state.insert("probe", Shape::new(vec![2, 3]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("insert");
    let bytes = encode(&ck).expect("encode");
    let at = find_subslice(&bytes, b"probe").expect("name");
    let dims = at + 5 + 4 + 4;
    assert_eq!(u32::from_le_bytes([bytes[dims], bytes[dims + 1], bytes[dims + 2], bytes[dims + 3]]), 2);
    let mut patched = bytes.clone();
    patched[dims..dims + 4].copy_from_slice(&3u32.to_le_bytes());
    patched[dims + 4..dims + 8].copy_from_slice(&2u32.to_le_bytes());
    let decoded = Checkpoint::from_bytes(&re_crc(patched)).expect("the rewritten file is valid");
    assert_eq!(decoded.state.get("probe").expect("probe").shape, Shape::new(vec![3, 2]));

    let probe = Probe::new(&[2, 3], vec![0.0; 6]);
    let err = load_state_dict(&probe, &decoded.state, &LoadOptions::strict()).expect_err("shape");
    assert_eq!(err.kind(), "shape");
    assert!(
        err.message().contains("the module has shape 2x3, the checkpoint has 3x2"),
        "{err}"
    );
    assert_eq!(probe.p.data().expect("data"), vec![0.0; 6], "nothing was written");
}

// =====================================================================================
// 4. Missing and extra keys: strict vs the explicit partial load
// =====================================================================================

struct Probe {
    p: Parameter,
    mode: ModeCell,
}

impl Probe {
    fn new(shape: &[usize], data: Vec<f32>) -> Probe {
        let t = Tensor::from_vec(Shape::new(shape.to_vec()), data).expect("tensor");
        Probe { p: Parameter::new(t).expect("parameter"), mode: ModeCell::new() }
    }
}

impl Module for Probe {
    fn module_type(&self) -> &'static str {
        "Probe"
    }
    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }
    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("probe", &self.p)
    }
}

#[test]
fn a_missing_key_and_an_extra_key_are_reported_and_strict_load_refuses() {
    let m = model(3);
    let before: Vec<Vec<f32>> = named_parameters(&m)
        .expect("params")
        .iter()
        .map(|(_, p)| p.data().expect("data"))
        .collect();

    let mut dict = StateDict::from_module(&m).expect("snapshot");
    let names = dict.names().into_iter().map(|s| s.to_string()).collect::<Vec<_>>();
    dict.remove(&names[0]).expect("remove the first weight");
    dict.insert("not.a.module.key", Shape::new(vec![1]), vec![9.0]).expect("extra");

    // strict: an error, naming both sides, and the module is untouched
    let err = load_state_dict(&m, &dict, &LoadOptions::strict()).expect_err("strict");
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains(&names[0]), "the missing key is named: {err}");
    assert!(err.message().contains("not.a.module.key"), "the extra key is named: {err}");
    let after: Vec<Vec<f32>> = named_parameters(&m)
        .expect("params")
        .iter()
        .map(|(_, p)| p.data().expect("data"))
        .collect();
    assert_eq!(after, before, "a refused load writes nothing");

    // partial: the shared keys are written, the report names the rest
    let report = load_state_dict_partial(&m, &dict, &DeviceMap::cpu()).expect("partial");
    assert_eq!(report.missing, vec![names[0].clone()]);
    assert_eq!(report.unexpected, vec!["not.a.module.key".to_string()]);
    assert_eq!(report.loaded.len(), names.len() - 1);
    assert!(!report.is_complete());

    // a complete load reports complete
    let full = StateDict::from_module(&m).expect("snapshot");
    let report = load_state_dict(&m, &full, &LoadOptions::strict()).expect("strict ok");
    assert!(report.is_complete());
    assert_eq!(report.loaded.len(), names.len());
}

#[test]
fn a_tied_parameter_must_have_the_same_value_under_both_names() {
    let tied = Tied::new();
    let mut dict = StateDict::new();
    dict.insert("a", Shape::new(vec![2]), vec![1.0, 2.0]).expect("a");
    dict.insert("b", Shape::new(vec![2]), vec![1.0, 2.0]).expect("b");
    load_state_dict(&tied, &dict, &LoadOptions::strict()).expect("equal values are fine");
    assert_eq!(tied.p.data().expect("data"), vec![1.0, 2.0]);

    let mut dict = StateDict::new();
    dict.insert("a", Shape::new(vec![2]), vec![1.0, 2.0]).expect("a");
    dict.insert("b", Shape::new(vec![2]), vec![3.0, 4.0]).expect("b");
    let err = load_state_dict(&tied, &dict, &LoadOptions::strict()).expect_err("two values");
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("same tensor"), "{err}");
    assert_eq!(tied.p.data().expect("data"), vec![1.0, 2.0], "nothing was written");
}

struct Tied {
    p: Parameter,
    mode: ModeCell,
}

impl Tied {
    fn new() -> Tied {
        let t = Tensor::from_vec(Shape::new(vec![2]), vec![0.0, 0.0]).expect("tensor");
        Tied { p: Parameter::new(t).expect("parameter"), mode: ModeCell::new() }
    }
}

impl Module for Tied {
    fn module_type(&self) -> &'static str {
        "Tied"
    }
    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }
    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("a", &self.p)?;
        reg.parameter("b", &self.p)
    }
}

// =====================================================================================
// 5. The device map: explicit, and honest about what this layer cannot do
// =====================================================================================

#[test]
fn the_device_map_is_explicit_and_refuses_a_device_it_cannot_reach() {
    assert_eq!(DeviceMap::parse("cpu").expect("cpu").resolve("x"), DeviceKind::Cpu);
    assert_eq!(DeviceMap::parse("cpu:0").expect("cpu:0").resolve("x"), DeviceKind::Cpu);
    assert_eq!(DeviceMap::parse("cuda").expect("cuda").resolve("x"), DeviceKind::Cuda);
    assert_eq!(DeviceMap::parse("cuda:0").expect("cuda:0").resolve("x"), DeviceKind::Cuda);
    assert_eq!(DeviceMap::parse("tpu").expect_err("unknown").kind(), "device");
    assert_eq!(DeviceMap::parse("cuda:x").expect_err("bad index").kind(), "device");

    let mapped = DeviceMap::cpu().with("layers.0", DeviceKind::Cuda);
    assert_eq!(mapped.resolve("layers.0.weight"), DeviceKind::Cuda);
    assert_eq!(mapped.resolve("layers.2.weight"), DeviceKind::Cpu);
    assert!(mapped.check("layers.2.weight").is_ok());
    let err = mapped.check("layers.0.weight").expect_err("cuda is not available here");
    assert_eq!(err.kind(), "unsupported");
    assert!(err.message().contains("layers.0.weight"), "{err}");
    assert!(err.message().contains("cuda"), "{err}");

    // a load aimed at cuda is refused before anything is written
    let m = model(5);
    let dict = StateDict::from_module(&m).expect("snapshot");
    let before = named_parameters(&m).expect("params")[0].1.data().expect("data");
    let opts = LoadOptions::strict().with_device_map(DeviceMap::parse("cuda:0").expect("spec"));
    let err = load_state_dict(&m, &dict, &opts).expect_err("cuda load");
    assert_eq!(err.kind(), "unsupported");
    assert_eq!(named_parameters(&m).expect("params")[0].1.data().expect("data"), before);
}

// =====================================================================================
// 6. Legacy FFHQCHK1 / FFHQCHK2: readable, byte-for-byte, and migratable
// =====================================================================================

fn legacy_sample() -> legacy::FfhqLegacy {
    legacy::FfhqLegacy {
        version: 2,
        step: 1234,
        rng: 0x0102_0304_0506_0708,
        weights: vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0]],
        m: vec![vec![0.1, 0.2, 0.3], vec![0.4, 0.5]],
        v: vec![vec![0.01, 0.02, 0.03], vec![0.04, 0.05]],
        ema: vec![vec![9.0, 8.0, 7.0], vec![6.0, 5.0]],
    }
}

#[test]
fn the_legacy_format_round_trips_byte_for_byte_against_the_old_writer() {
    let dir = scratch_dir("legacy");
    let path = path_str(&dir.join("last.bin"));
    let l = legacy_sample();
    ffhq_diffusion_rs::ckpt::save(&path, l.step, l.rng, &l.weights, &l.m, &l.v, &l.ema)
        .expect("the legacy writer");
    let bytes = fs::read(&path).expect("read");

    assert!(legacy::is_legacy_ffhq(&bytes));
    let parsed = legacy::parse_ffhq(&bytes).expect("parse");
    assert_eq!(parsed, l, "the adapter reads what the old writer wrote");
    assert_eq!(parsed.version, 2);
    assert_eq!(
        legacy::encode_ffhq(&parsed).expect("encode"),
        bytes,
        "re-encoding is byte-for-byte identical to the legacy writer"
    );

    // the old reader is untouched and still reads the same file
    let (step, rng, w, m, v, e) = ffhq_diffusion_rs::ckpt::load(&path).expect("legacy load");
    assert_eq!(step, l.step);
    assert_eq!(rng, l.rng);
    assert_eq!((w, m, v, e), (l.weights.clone(), l.m.clone(), l.v.clone(), l.ema.clone()));

    // FFHQCHK1 (no rng) is read too, with the rng reported as 0
    let mut v1 = l.clone();
    v1.version = 1;
    let bytes_v1 = legacy::encode_ffhq(&v1).expect("encode v1");
    assert_eq!(&bytes_v1[0..8], b"FFHQCHK1");
    let path1 = path_str(&dir.join("v1.bin"));
    fs::write(&path1, &bytes_v1).expect("write v1");
    let parsed1 = legacy::parse_ffhq(&bytes_v1).expect("parse v1");
    assert_eq!(parsed1.version, 1);
    assert_eq!(parsed1.rng, 0);
    assert_eq!(parsed1.weights, l.weights);
    let (step1, rng1, w1, _, _, _) = ffhq_diffusion_rs::ckpt::load(&path1).expect("legacy load v1");
    assert_eq!(step1, l.step);
    assert_eq!(rng1, 0);
    assert_eq!(w1, l.weights);

    // a truncated legacy file is an error, not a panic
    assert_eq!(legacy::parse_ffhq(&bytes[..bytes.len() - 3]).expect_err("truncated").kind(), "format");
    assert_eq!(legacy::parse_ffhq(b"nope").expect_err("short").kind(), "format");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_legacy_checkpoint_migrates_into_the_new_format_and_back() {
    let dir = scratch_dir("migrate");
    let old_path = path_str(&dir.join("last.bin"));
    let new_path = path_str(&dir.join("last.mmckpt"));
    let l = legacy_sample();
    ffhq_diffusion_rs::ckpt::save(&old_path, l.step, l.rng, &l.weights, &l.m, &l.v, &l.ema)
        .expect("the legacy writer");
    let old_bytes = fs::read(&old_path).expect("read");

    // the new reader refuses a legacy file and says how to migrate it
    let err = Checkpoint::from_bytes(&old_bytes).expect_err("legacy magic");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("FFHQCHK2"), "{err}");
    assert!(err.message().contains("migrate_ffhq_file"), "{err}");

    let names = legacy::default_ffhq_names(2);
    assert_eq!(names, vec!["weight_0".to_string(), "weight_1".to_string()]);
    let ckpt = legacy::migrate_ffhq_file(&old_path, &new_path, &names).expect("migrate");
    assert_eq!(fs::read(&old_path).expect("read"), old_bytes, "the legacy file is untouched");

    // the migrated file is a normal MICROCHK file with the four named sets
    let back = Checkpoint::read_from(&new_path).expect("read the migrated file");
    assert_eq!(canonical(back.clone()), canonical(ckpt));
    assert_eq!(back.metadata_value("optimizer.step"), Some("1234"));
    assert_eq!(back.metadata_value("rng.state"), Some("72623859790382856"));
    assert_eq!(back.metadata_value("legacy.version"), Some("2"));
    assert_eq!(back.state.get("model.weight_0").expect("w0").data, l.weights[0]);
    assert_eq!(back.state.get("optimizer.m.weight_0").expect("m0").data, l.m[0]);
    assert_eq!(back.state.get("optimizer.v.weight_1").expect("v1").data, l.v[1]);
    assert_eq!(back.state.get("ema.weight_1").expect("e1").data, l.ema[1]);
    assert_eq!(back.state.len(), 8);

    // and it converts back to the exact legacy bytes
    let back_legacy = legacy::from_checkpoint(&back).expect("back to legacy");
    assert_eq!(back_legacy, l);
    assert_eq!(legacy::encode_ffhq(&back_legacy).expect("encode"), old_bytes);

    // a name count that does not match the tensors is an error
    let err = legacy::to_checkpoint(&l, &["only_one".to_string()]).expect_err("names");
    assert_eq!(err.kind(), "state");
    let _ = fs::remove_dir_all(&dir);
}

// =====================================================================================
// 7. The scalar side: optimizer, scheduler, RNG, step/epoch, data cursor
// =====================================================================================

#[test]
fn the_training_state_round_trips_through_the_metadata() {
    let st = TrainingState {
        epoch: 5,
        global_step: 40,
        best_epoch: Some(4),
        best_metric: Some("loss".to_string()),
        best_value: Some(0.125),
        epochs_without_improvement: 1,
        optimizer_step: 40,
        optimizer_lr: 0.001,
        rng_state: 0xDEAD_BEEF_CAFE_1234,
        data_epoch: 5,
        data_cursor: 12,
        seed: 7,
        scheduler: None,
    }
    .with_scheduler(
        "warmup_cosine",
        &[("lr", "0.001".to_string()), ("warmup_steps", "10".to_string())],
    );

    let mut ck = Checkpoint::new();
    st.write_into(&mut ck).expect("write");
    assert_eq!(ck.metadata_value("trainer.epoch"), Some("5"));
    assert_eq!(ck.metadata_value("optimizer.lr"), Some("0.001"));
    assert_eq!(ck.metadata_value("data.cursor"), Some("12"));
    assert_eq!(
        ck.metadata_value("scheduler.descriptor"),
        Some("warmup_cosine(lr=0.001,warmup_steps=10)")
    );

    let back = Checkpoint::from_bytes(&encode(&ck).expect("encode")).expect("decode");
    let read = TrainingState::read_from(&back).expect("read");
    assert_eq!(read, st);

    // a state without a best epoch writes no best keys, and reads back the same
    let plain = TrainingState { epoch: 1, ..TrainingState::new() };
    let mut ck = Checkpoint::new();
    plain.write_into(&mut ck).expect("write");
    assert!(ck.metadata_value("trainer.best_epoch").is_none());
    assert_eq!(TrainingState::read_from(&ck).expect("read"), plain);

    // a missing required key is a format error naming the key
    let mut broken = ck.clone();
    broken.metadata.retain(|(k, _)| k != "trainer.epoch");
    let err = TrainingState::read_from(&broken).expect_err("missing key");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("trainer.epoch"), "{err}");

    // an unparsable value is a format error naming the key
    let mut broken = ck.clone();
    broken.set_metadata("optimizer.step", "many");
    let err = TrainingState::read_from(&broken).expect_err("not a number");
    assert_eq!(err.kind(), "format");
    assert!(err.message().contains("optimizer.step"), "{err}");

    // a half-filled best record and a negative learning rate are refused on write
    let mut half = TrainingState::new();
    half.best_epoch = Some(1);
    assert_eq!(half.validate().expect_err("half").kind(), "state");
    let mut bad_lr = TrainingState::new();
    bad_lr.optimizer_lr = -0.1;
    assert_eq!(bad_lr.validate().expect_err("negative lr").kind(), "state");
}

// =====================================================================================
// 8. A whole training run: save, restore, resume bit-identically
// =====================================================================================

const X: [f32; 12] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, -0.5, 0.5, -1.0, -0.25, 0.75];
const Y: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

/// One training step on all six rows: forward, MSE, backward, AdamW update.
fn train_step(m: &Sequential, opt: &mut AdamW, lr: f32) -> f32 {
    opt.set_lr(lr).expect("set lr");
    let named = named_parameters(m).expect("params");
    let mut graph = Graph::new();
    let x = graph.leaf(
        Tensor::from_vec(Shape::new(vec![6, 2]), X.to_vec()).expect("x"),
        false,
    );
    let out: Var = {
        let mut ctx = ForwardCtx::new(&mut graph);
        m.forward_var(&mut ctx, &x).expect("forward")
    };
    let target = graph.leaf(
        Tensor::from_vec(Shape::new(vec![6, 1]), Y.to_vec()).expect("y"),
        false,
    );
    let neg = graph.mul_scalar(&target, -1.0).expect("neg");
    let diff = graph.add(&out, &neg).expect("diff");
    let sq = graph.mul(&diff, &diff).expect("sq");
    let loss = graph.mean(&sq).expect("mean");
    graph.backward(&loss).expect("backward");
    let grads = Gradients::from_graph(&graph, &named).expect("grads");
    opt.step(&named, &grads).expect("step");
    loss.host_data().expect("loss")[0]
}

fn weights_of(m: &Sequential) -> Vec<Vec<f32>> {
    named_parameters(m)
        .expect("params")
        .iter()
        .map(|(_, p)| p.data().expect("data"))
        .collect()
}

/// Write model tensors + optimizer moments + the scalar training state.
fn save_training(path: &str, m: &Sequential, opt: &AdamW, st: &TrainingState) -> Checkpoint {
    let mut ck = Checkpoint::new();
    ck.set_config("d_model", "4");
    ck.set_config("n_layers", "2");
    ck.state = StateDict::from_module(m).expect("model state");
    let opt_state = opt.state();
    for slot in &opt_state.slots {
        ck.state
            .insert(&format!("optimizer.m.{}", slot.name), slot.shape.clone(), slot.m.clone())
            .expect("insert m");
        ck.state
            .insert(&format!("optimizer.v.{}", slot.name), slot.shape.clone(), slot.v.clone())
            .expect("insert v");
    }
    let mut st = st.clone();
    st.optimizer_step = opt_state.step;
    st.optimizer_lr = opt_state.lr;
    st.write_into(&mut ck).expect("write the scalars");
    ck.write_to(path).expect("write the file");
    ck
}

/// Read it back: the model tensors go in through the partial load (the optimizer keys
/// are not module keys), the moments are rebuilt into an `AdamWState`.
fn restore_training(path: &str, m: &Sequential, opt: &mut AdamW) -> (TrainingState, Vec<String>) {
    let ck = Checkpoint::read_from(path).expect("read");
    let report = load_state_dict_partial(m, &ck.state, &DeviceMap::cpu()).expect("partial load");
    assert!(report.missing.is_empty(), "every module tensor is in the checkpoint: {:?}", report.missing);
    assert!(
        report.unexpected.iter().all(|k| k.starts_with("optimizer.")),
        "only the optimizer moments are unexpected: {:?}",
        report.unexpected
    );
    let mut slots = Vec::new();
    for (name, _) in named_parameters(m).expect("params") {
        let m_t = ck.state.get(&format!("optimizer.m.{name}")).expect("a first moment");
        let v_t = ck.state.get(&format!("optimizer.v.{name}")).expect("a second moment");
        assert_eq!(m_t.shape, v_t.shape);
        slots.push(AdamWSlot {
            name,
            shape: m_t.shape.clone(),
            m: m_t.data.clone(),
            v: v_t.data.clone(),
        });
    }
    let st = TrainingState::read_from(&ck).expect("the scalar state");
    opt.load_state(&AdamWState { step: st.optimizer_step, lr: st.optimizer_lr, slots })
        .expect("load the optimizer state");
    (st, report.unexpected)
}

#[test]
fn a_training_run_saves_restores_and_resumes_bit_identically() {
    let dir = scratch_dir("training");
    let path = path_str(&dir.join("run.ckpt"));
    let sched = WarmupCosine::legacy(0.05, 4, 40).expect("schedule");
    let descriptor = [("lr", "0.05".to_string()), ("warmup_steps", "4".to_string())];

    // 1. run three steps
    let m = model(7);
    let mut opt = adamw(0.05);
    let mut losses = Vec::new();
    for step in 0..3 {
        losses.push(train_step(&m, &mut opt, sched.lr_at(step)));
    }
    assert_eq!(opt.step_count(), 3);
    let st = TrainingState {
        epoch: 3,
        global_step: 3,
        best_epoch: Some(2),
        best_metric: Some("loss".to_string()),
        best_value: Some(losses[2] as f64),
        epochs_without_improvement: 0,
        optimizer_step: opt.step_count(),
        optimizer_lr: opt.state().lr,
        rng_state: 0x1234_5678_9ABC_DEF0,
        data_epoch: 0,
        data_cursor: 6,
        seed: 7,
        scheduler: None,
    }
    .with_scheduler("warmup_cosine", &descriptor);

    // 2. save
    let ck = save_training(&path, &m, &opt, &st);
    assert_eq!(ck.config_value("d_model"), Some("4"));
    assert!(
        ck.state.get("d_model").is_none(),
        "the model config is not a learned tensor"
    );
    let first_name = named_parameters(&m).expect("params")[0].0.clone();
    assert!(
        ck.state.get(&format!("optimizer.m.{first_name}")).is_some(),
        "the optimizer moments are stored under optimizer.m.<name>"
    );

    // 3. restore into a *different* initial model and a fresh optimizer
    let m2 = model(99);
    let mut opt2 = adamw(0.01);
    assert_ne!(weights_of(&m2), weights_of(&m));
    let (st2, unexpected) = restore_training(&path, &m2, &mut opt2);
    assert_eq!(unexpected.len(), 8, "two moments for each of four parameters");
    assert_eq!(st2, st, "the scalar state survives the round trip");
    assert_eq!(weights_of(&m2), weights_of(&m), "the weights are restored bit-identically");
    assert_eq!(opt2.state(), opt.state(), "the optimizer moments and counters are restored");
    assert_eq!(opt2.step_count(), 3);
    assert_eq!(st2.optimizer_lr, sched.lr_at(2));

    // 4. the schedule is a pure function of the step, so a resume needs only the step
    assert_eq!(sched.lr_at(st2.optimizer_step), sched.lr_at(3));

    // 5. continue both runs and compare: the resumed run is bit-identical
    let mut cont = Vec::new();
    for step in 3..5 {
        cont.push(train_step(&m, &mut opt, sched.lr_at(step)));
    }
    let mut resumed = Vec::new();
    for step in 3..5 {
        resumed.push(train_step(&m2, &mut opt2, sched.lr_at(step)));
    }
    assert_eq!(cont, resumed, "the resumed losses match the continuous run exactly");
    assert_eq!(weights_of(&m), weights_of(&m2));
    assert_eq!(opt.state(), opt2.state());
    assert_eq!(opt2.step_count(), 5);
    let _ = fs::remove_dir_all(&dir);
}

// =====================================================================================
// 9. Source rules: the layer's dependency and safety contract
// =====================================================================================

#[test]
fn checkpoint_source_rules() {
    fn walk(dir: &str, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk("src/checkpoint", &mut files);
    files.sort();
    assert!(files.len() >= 6, "expected the checkpoint modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = fs::read_to_string(p).expect("read");
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "tensor", "nn", "checkpoint"].contains(&name.as_str()),
                "{path} refers to crate::{name}; checkpoint (L8) may only use core, tensor, nn \
                 and itself (FRAMEWORK_ARCHITECTURE.md §3.1)"
            );
            rest = after;
        }
        for forbidden in
            ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("]
        {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult", "crate::gpu"] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
        for line in text.lines() {
            let t = line.trim_start();
            assert!(
                !t.starts_with("static ") && !t.starts_with("pub static "),
                "{} holds a static item (`{}`) — the checkpoint layer holds no global state",
                p.to_string_lossy(),
                t
            );
        }
    }
}
