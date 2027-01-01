# FRAMEWORK_FINAL_AUDIT — F17 final integration audit

**Task:** `research/framework/tasks/F17_FINAL_INTEGRATION_AUDIT.md`
**Repository audited:** `alphamax7/ffhq-diffusion-rs`, branch `main`
**Audited tree:** `aa0df5b4692ed57c3d83178e46caba03a36d2861` (F16 VERIFIED) — HEAD at audit time was
`bfc967e6670717ec87985fcd3ccbc5a3c57aab0d`, which adds only the F17 agent lock
(`research/AGENT_LOCK.md`). This audit adds this one document and no source change.
**Audit date:** 2027-01-01
**Audit scope:** the completed framework (F00–F16) and its applications. No feature expansion was
performed; no source file, test file, manifest, PTX file or frozen research artifact was modified.

---

## 0. Method, labels and limits

Every claim below is labelled with how it was established:

| label | meaning |
| --- | --- |
| **TESTED** | a command was executed in this audit on the audited tree and its output inspected |
| **INSPECTED** | a source file, contract or test was read; no execution involved |
| **SKIPPED** | the check needs the user's NVIDIA RTX 3050 (sm_86); unavailable to the scheduled agent. Not a FAIL — the exact user command is given |
| **NOT RUN** | a check that could not be executed here for a reason other than hardware (e.g. sandbox command limit) |

**Limits of this audit, stated up front**

* The scheduled environment is **CPU only**. No CUDA driver is present
  (`CUDA driver library not found (nvcuda.dll / libcuda.so.1)`), so **no GPU kernel was executed**.
  Every GPU statement in this document is either INSPECTED in the source, TESTED as a self-skip, or
  quoted from an earlier RTX 3050 run recorded in `FINDINGS.md` / `research/framework/PROGRESS.md`.
* `cargo test --release` was **NOT RUN**: the release profile is `lto = "fat"`, `codegen-units = 1`
  and does not finish inside the sandbox's 290 s command limit (unchanged since F02). The debug
  suite is the executed one. The two long experiment examples were built and run in release with
  `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2` (the documented fallback in
  `docs/REPRODUCIBILITY.md`), and the user command for a full release run is given in §5.
* This audit is a self-audit by the implementing agent. It is evidence for a reviewer, not a
  substitute for reviewer/user evidence — see §11.

---

## 1. Audited revision and environment

| item | value |
| --- | --- |
| implementation repo | `https://github.com/alphamax7/ffhq-diffusion-rs`, branch `main` |
| audited commit | `aa0df5b4692ed57c3d83178e46caba03a36d2861` (F16 VERIFIED: mark F16 complete, point at F17) |
| HEAD at audit time | `bfc967e6670717ec87985fcd3ccbc5a3c57aab0d` (agent lock only) |
| instruction mirror | `research/` in the same repository; upstream `unknown-xenon-star/ai_research` fetched, only `framework/PROGRESS.md` differs (local authoritative, kept) |
| OS | Debian GNU/Linux 12 (bookworm), x86_64 |
| toolchain | rustc 1.76.0 (07dca489a 2024-02-04), cargo 1.76.0, gcc-11 (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0 |
| toolchain provenance | the sandbox ships no Rust and `static.rust-lang.org` is not allowlisted; Rust 1.76.0 and gcc-11 were installed for this run from Ubuntu jammy `.deb`s fetched from the allowlisted `archive.ubuntu.com` into `/scratch/work/sysroot`, with `cc`/`rustc`/`cargo`/`rustdoc` wrappers on `PATH` and `RUSTFLAGS` carrying `-C linker=gcc-11 -C link-arg=-B/-L <sysroot>/usr/lib/x86_64-linux-gnu` |
| hardware | no GPU. CPU only, 1 thread reported by `scaling::hardware`, ~1.9 GiB host memory |
| benchmark hardware for the numbers quoted below | **not this machine** — the RTX 3050 Laptop (sm_86) runs recorded in `FINDINGS.md`; nothing in this audit re-measures a GPU number |

**Repository size (INSPECTED):** 149 `.rs` files under `src/` (48 127 lines), 37 test files
(19 323 lines), 11 examples, 20 documents under `docs/` (plus 3 ADRs), 97 `.ptx` files
(101 registry kernel entries), zero crate dependencies (`Cargo.toml` `[dependencies]` is empty).

---

## 2. Programme status at audit time

`research/framework/PROGRESS.md` records F00–F16 VERIFIED (F12 CLOSED: families 1, 3 and 5
migrated and parity-run on the RTX 3050; families 2 and 4 — the LLM decoder and the U-Net — closed
blocked-by-design by the user's decision of 2027-01-01, legacy code retained untouched).

| task | status in `PROGRESS.md` | evidence present |
| --- | --- | --- |
| F00 repository audit | VERIFIED | `FRAMEWORK_AUDIT.md` |
| F01 architecture boundaries | VERIFIED | `tests/architecture.rs` (5), `FRAMEWORK_ARCHITECTURE.md` |
| F02 tensor core | VERIFIED | `src/core`, `src/tensor`, `tests/tensor.rs` (13) |
| F03 autograd | VERIFIED | `src/autograd`, `tests/autograd.rs` (26) |
| F04 module/parameter/state | VERIFIED | `src/nn`, `tests/nn_module.rs` (15) |
| F05 functional ops | VERIFIED | `src/functional`, `tests/functional.rs` (41) |
| F06 layers and models | VERIFIED | `src/nn/layers`, `src/models`, `tests/layers.rs` (22), `tests/models_*.rs` (38) |
| F07 optimizers/schedulers | VERIFIED | `src/optim`, `tests/optim_framework.rs` (33) |
| F08 data pipeline | VERIFIED | `src/data`, `tests/data_pipeline.rs` (36) |
| F09 training engine | VERIFIED | `src/train`, `tests/training_engine.rs` (25) |
| F10 checkpoints | VERIFIED | `src/checkpoint`, `tests/checkpoint.rs` (21) |
| F11 kernel backend | VERIFIED | `src/backend`, `src/kernels`, `tests/backend.rs` (20) |
| F12 migrate existing models | CLOSED (2 families blocked-by-design) | `tests/models_k2.rs` (17), `tests/models_jepa.rs` (11), `tests/models_mlp.rs` (10) |
| F13 reasoning data | VERIFIED | `src/reasoning`, `tests/reasoning_data.rs` (49) |
| F14 reasoning architecture | VERIFIED | `src/reasoning_arch`, `tests/reasoning_arch.rs` (25) |
| F15 evaluation and scaling | VERIFIED | `src/scaling`, `tests/scaling.rs` (19) |
| F16 public API and examples | VERIFIED | `docs/*.md`, `examples/*.rs`, `src/lib.rs` docs |
| F17 final integration audit | this document | — |

---

## 3. Verification matrix (the F17 "Verify" list)

### 3.1 Module boundaries and public API stability — **PASS**

* **TESTED** `cargo test --test architecture` → 5 passed, 0 failed. The rules are source-text
  checks over `src/` (comments stripped): `core_is_a_leaf_layer`,
  `tensor_may_only_use_core_and_the_gpu_shim`, `tensor_is_not_clone`,
  `tensor_public_api_does_not_leak_raw_pointers`, `framework_layers_have_no_unsafe_and_no_globals`.
* **TESTED** `cargo test --test backend` → 20 passed, 0 failed, including
  `the_backend_layer_imports_nothing_above_it`, `unsafe_is_confined_to_the_cuda_shim`,
  `no_module_declares_send_or_sync_unsafely`, `the_raw_ffi_surface_is_one_private_module`,
  `the_library_reads_the_environment_only_in_the_plan`, `the_process_global_kernel_mode_statics_are_gone`,
  `gpu_is_a_reexport_shim_and_the_kernels_keep_their_public_paths`.
* **TESTED** `cargo test --test reasoning_data reasoning_arch scaling layers data_pipeline nn_module optim_framework checkpoint train models_mlp` — every module carries its own `*_source_rules` test
  (e.g. `reasoning_layer_source_rules`, `layers_are_host_only_and_keep_no_global_state`,
  `data_layer_source_rules`, `train_source_rules`, `checkpoint_source_rules`, `optim_source_rules`,
  `models_layer_source_rules`, `functional_layer_source_rules`, `nn_layer_source_rules`,
  `autograd_layer_source_rules`, `scaling_source_rules`, `reasoning_arch_source_rules`).
* **INSPECTED** `src/lib.rs` exposes 27 `pub mod` modules (`autograd`, `bpe`, `checkpoint`,
  `backend`, `cli`, `ckpt`, `core`, `data`, `diffusion`, `functional`, `gpu`, `jepa`, `k2`,
  `kernels`, `llm`, `llm_model`, `models`, `nn`, `optim`, `prof`, `progress`, `reasoning`,
  `reasoning_arch`, `scaling`, `tensor`, `train`, `unet`), each documented with intra-doc links.
  1 379 `pub fn` items across `src/`.
* **TESTED** `cargo doc --no-deps` → exits 0, **36 warnings**, all pre-existing doc-comment issues in
  `src/llm.rs` (6), `src/kernels/*.rs` (19), `src/scaling/*.rs` (3), `src/reasoning/**` (5),
  `src/models/k2.rs` (1), `src/functional/attn.rs` (1) and others — none in `src/lib.rs`, none
  introduced by F16/F17. Recorded in §8.
* **INSPECTED** no public signature was changed by F17 (this audit changes no source).

**Stability caveat:** "stability" here means the documented public surface of `docs/API_GUIDE.md`
plus the enforced layer rules — there is no versioned API-compatibility guarantee and no external
consumer to break, since the crate has zero dependencies and no downstream crates.

### 3.2 Tensor / device / dtype / shape invariants — **PASS (GPU half SKIPPED)**

* **TESTED** `cargo test --test tensor` → 13 passed, 0 failed. Covers
  `shape_metadata_and_contiguous_strides`, `contiguity_is_defined_by_the_row_major_strides`,
  `dtype_is_f32_only`, `device_kind_and_cpu_device_behaviour`, `shape_checked_data_lengths_are_enforced`,
  `shape_numel_overflow_is_an_error_not_a_wrap`, `zero_dimensions_are_empty_but_valid`,
  `host_copy_roundtrip`, `storage_drop_and_reuse_on_the_host`, `no_unintended_copies_where_observable`,
  `error_type_behaviour`, `cross_device_reads_and_copies_are_rejected`.
* **SKIPPED (GPU half)** `gpu_roundtrip_and_pool_reuse` and the device half of
  `cross_device_reads_and_copies_are_rejected` printed
  `SKIP ... no CUDA driver here (CUDA device unavailable: ...)`; the host halves ran and passed.
  User command: `cargo test --test tensor -- --nocapture`.
* **INSPECTED** `docs/TENSOR_CONTRACT.md` states the row-major contiguous f32 contract, explicit
  rank, no implicit broadcasting, and the five named layouts.

### 3.3 Autograd correctness and finite differences — **PASS (GPU parity SKIPPED)**

* **TESTED** `cargo test --test autograd` → 26 passed, 0 failed, including the seven
  finite-difference tests `finite_difference_add`, `_mul`, `_matmul`, `_relu`, `_silu`,
  `_reshape`, `_sum_and_mean`, plus `diamond_graph_accumulates_through_two_paths`,
  `shared_subgraph_accumulates_both_contributions`, `gradient_accumulation_over_three_consumers`,
  `backward_is_deterministic`, `backward_releases_saved_context_and_intermediate_gradients`,
  `a_graph_is_backwarded_once_and_then_spent`, `non_scalar_root_requires_an_explicit_reduction`.
* **SKIPPED (GPU)** `cuda_parity_of_autograd_ops` printed
  `SKIP autograd CUDA parity: F03 differentiable ops are host-only` — F03 has no device op to
  compare against (documented in the test header).
* **TESTED** the functional/layer/model suites re-check gradients against finite differences:
  `tests/functional.rs` (`softmax_backward_matches_finite_differences`,
  `log_softmax_vjp_matches_finite_differences`, `cross_entropy_matches_reference_and_its_gradient`),
  `tests/layers.rs` (`grad_linear_and_norms_match_finite_differences`,
  `grad_norms_match_finite_differences`, `grad_new_autograd_ops_match_finite_differences`,
  `grad_embedding_scatter_adds_repeated_rows`, `tiny_decoder_block_has_finite_gradients_that_match_finite_differences`),
  `tests/models_k2.rs` (`the_framework_gradients_match_finite_differences_of_the_loss`,
  `the_functional_bce_grad_matches_finite_differences`),
  `tests/models_jepa.rs` (`the_functional_cosine_loss_grad_matches_finite_differences`).

### 3.4 Parameter naming, tied weights, state traversal — **PASS**

* **TESTED** `cargo test --test nn_module` → 15 passed, 0 failed:
  `nested_state_has_stable_hierarchical_names_and_order`, `names_and_order_are_identical_across_two_builds`,
  `tied_weights_keep_identity_and_update_once`, `distinct_parameters_of_the_same_shape_are_not_confused`,
  `buffers_are_excluded_from_named_parameters`, `duplicate_names_are_rejected`, `invalid_names_are_rejected`,
  `state_iteration_is_serialization_ready`, `the_module_tree_is_the_only_registry`,
  `a_borrow_conflict_is_an_error_not_a_panic`, `mode_propagates_to_every_submodule_and_changes_behaviour`.
* **TESTED** `tests/layers.rs` (`state_names_are_stable_and_a_tied_weight_is_reported_once`,
  `a_parameter_is_registered_once_and_only_once`, `sequential_composes_in_order_and_names_its_children`)
  and `tests/checkpoint.rs` (`a_tied_parameter_must_have_the_same_value_under_both_names`).
* **TESTED** `tests/models_k2.rs::the_models_name_their_parameters_like_the_traversal_specifies`,
  `tests/models_jepa.rs::the_model_names_its_parameters_like_the_traversal_specifies`,
  `tests/models_mlp.rs::the_model_names_its_parameters_like_the_traversal_specifies`.

### 3.5 Functional op parity and kernel coverage — **PASS (GPU execution SKIPPED)**

* **TESTED** `cargo test --test functional` → 41 passed, 0 failed. Reference-value parity for
  matmul/bmm, elementwise unary+binary, softmax/log-softmax, layer-norm/rms-norm/group-norm,
  conv2d, attention + causal mask + SDPA, embedding gather/scatter, losses (mse, cross-entropy),
  reductions, reshape/transpose/permute/squeeze/unsqueeze/cat/narrow, upsample and layout
  round-trip; plus `shape_contract_table_covers_the_public_api`,
  `randomized_small_shapes_preserve_contracts`, `functional_matches_the_f03_autograd_kernels_bit_for_bit`.
* **TESTED** `cargo test --test backend` → 20 passed: `every_declared_op_names_kernels_that_are_in_the_registry`,
  `the_registry_covers_every_ptx_entry_point`, `every_registry_row_names_a_real_file_and_entry`.
* **TESTED** capability query (`backend::capability::declared()`): **32 op families**,
  dtypes `[F32]`, layouts `[Nchw, Nhwc, Bhnd, RowMajor, Col]`; registry: **97 PTX files,
  101 kernel entries**; `ls ptx/*.ptx | wc -l` = 97.
* **TESTED** `cargo test --test ptx_lint` → 1 passed (`every_ptx_kernel_is_well_formed`).
* **SKIPPED (GPU)** the kernel-level parity tests (`m6_conv3x3_forward_and_backward`,
  `m7_groupnorm_and_silu`, `m8_attention_forward_and_backward`, `m10_adamw_and_ema`,
  `m11_ddim_sampler`, `gemm_tf32_matches_fp32`, `unet_tc_matches_fp32`) all printed `SKIP ... no
  CUDA driver here`. User command: `cargo test --release -- --nocapture`.

### 3.6 Optimizer / scheduler correctness — **PASS**

* **TESTED** `cargo test --test optim_framework` → 33 passed, 0 failed:
  `adamw_single_step_matches_the_hand_computed_value`, `adamw_matches_the_legacy_update_rule`,
  `the_update_is_deterministic`, `clip_grad_norm_scales_by_the_global_norm`,
  `clipping_below_the_threshold_changes_nothing`, `clipping_rejects_a_bad_threshold`,
  `the_global_norm_survives_extreme_scales`, `the_optimizer_clips_a_copy_of_the_gradients`,
  `constant_schedule_returns_the_same_rate_everywhere`, `linear_warmup_boundaries`,
  `cosine_decay_boundaries`, `warmup_cosine_boundaries`,
  `the_warmup_cosine_schedule_reproduces_the_legacy_formula`, `a_schedule_drives_the_optimizer_through_step_scheduled`,
  `the_optimizer_state_round_trips_and_resumes_exactly`, `micro_batch_accumulation_matches_one_full_batch`,
  `the_optimizer_trait_is_object_safe`, `a_missing_gradient_is_an_error_by_default`,
  `the_skip_missing_policy_skips_only_that_parameter`, `ema_averages_the_parameters`,
  `a_non_finite_gradient_is_reported_and_never_scaled`.
* **TESTED** `cargo test --test optim` → 1 passed (`m10_adamw_and_ema`, CPU half; the GPU half is
  inside the skipped `m10` print above).

### 3.7 Dataset determinism and split isolation — **PASS**

* **TESTED** `cargo test --test data_pipeline` → 36 passed, 0 failed:
  `two_loaders_with_the_same_seed_produce_identical_batches`, `seeded_shuffle_is_a_reproducible_permutation`,
  `sequential_sampler_is_the_identity_order`, `split_plan_partitions_disjointly_and_completely`,
  `the_loader_refuses_cross_split_mixing_and_misaligned_indices`,
  `the_dataloader_does_not_spawn_threads_or_read_the_environment`, `resume_cursor_continues_exactly_where_it_stopped`,
  `batch_indices_follow_the_epoch_order_and_stay_aligned`, `switching_epoch_resets_the_cursor_and_reorders`,
  `splitmix64_is_a_fixed_deterministic_stream`, `content_and_file_digests_are_stable_and_content_sensitive`.
* **TESTED** `cargo test --test reasoning_data` → 49 passed, 0 failed, including
  `the_generated_corpus_has_no_leakage`, `the_leakage_check_detects_a_shared_template_and_a_duplicate`,
  `the_leakage_check_refuses_a_mislabelled_record`, `the_split_profiles_partition_templates_and_seeds`,
  `a_generator_refuses_a_template_the_split_forbids`, `the_test_split_extrapolates_the_value_range_and_the_depth`,
  `the_arithmetic_generator_is_deterministic`, `a_verified_record_is_accepted_and_a_wrong_answer_is_rejected`.

### 3.8 Trainer resume / reproducibility — **PASS**

* **TESTED** `cargo test --test training_engine` → 25 passed, 0 failed:
  `a_resumed_run_continues_exactly_where_it_stopped`, `the_same_seed_reproduces_the_run_exactly`,
  `gradient_accumulation_matches_one_full_batch`, `clipping_scales_the_gradients_before_the_optimizer_sees_them`,
  `the_step_order_is_forward_loss_backward_clip_step_zero_grad`,
  `validation_never_records_a_gradient_and_never_moves_a_parameter`,
  `profiling_is_opt_in_and_does_not_change_the_result`,
  `a_non_finite_gradient_stops_the_run_before_the_update`, `out_of_memory_errors_are_classified_and_reported_with_the_phase`,
  `early_stopping_stops_after_the_patience_is_spent`, `callbacks_fire_in_registration_order_and_at_the_documented_points`.
* **TESTED** `cargo run --example checkpoint_resume` → exit 0; the example asserts the uninterrupted
  6-epoch run and the 3+3 resumed run produce the identical six losses.

### 3.9 Checkpoint compatibility and corruption handling — **PASS**

* **TESTED** `cargo test --test checkpoint` → 21 passed, 0 failed:
  `a_corrupted_byte_is_a_checksum_error`, `a_corrupted_tensor_is_named_by_its_own_checksum`,
  `a_truncated_file_is_rejected_at_every_length`, `trailing_bytes_after_the_last_section_are_rejected`,
  `unknown_version_flags_and_section_kinds_are_rejected`,
  `the_envelope_has_the_documented_header_and_trailer`, `crc32_matches_the_standard_test_vector`,
  `the_legacy_format_round_trips_byte_for_byte_against_the_old_writer`,
  `a_legacy_checkpoint_migrates_into_the_new_format_and_back`,
  `a_wrong_shape_is_rejected_by_the_dict_the_reader_and_the_module`,
  `a_missing_key_and_an_extra_key_are_reported_and_strict_load_refuses`,
  `an_interrupted_write_leaves_the_previous_checkpoint_intact`,
  `the_device_map_is_explicit_and_refuses_a_device_it_cannot_reach`,
  `a_training_run_saves_restores_and_resumes_bit_identically`,
  `the_bytes_are_deterministic_and_key_order_does_not_matter`.

### 3.10 LLM, JEPA, U-Net/diffusion and K2 behaviour — **PASS (GPU halves SKIPPED)**

* **TESTED** `cargo test --test llm` (5), `--test llm_model` (10), `--test unet` (4),
  `--test bpe` (2), `--test sampler` (1), `--test conv` (1), `--test norm` (1), `--test attn` (1),
  `--test device_train` (1), `--test milestones` (2) → all passed, 0 failed. These files hold the
  pre-framework behavioural anchors (`m0_zero_dependencies`, `m3_cosine_schedule_matches_pytorch`,
  `pretoken_matches_the_gpt2_pattern`, `train_encode_decode_roundtrip`, `layer_gradients_match_finite_difference`,
  `llm_model_forward_backward_and_overfit`, `batched_forward_backward_matches_single_sequences`,
  `ckpt_round_trip_keeps_moments_rng_and_schedule`).
* **SKIPPED (GPU)** every device half self-skipped in this environment (listed in §5):
  `m6`, `m7`, `m8`, `m10`, `m11`, `gemm_tc`, `m12_training_step_parity`, `m9_unet_forward_parity`,
  `unet_tc_matches_fp32`, `device_training_path_matches_host`, all five `llm_*` GPU tests, all nine
  `llm_model` device tests. User command: `cargo test --release -- --nocapture`.
* **TESTED** K2 (the historical Cycle-010 experiment): `cargo test --test k2 k2_audit k2_cost k2_final k2_manifest k2_model`
  → 11 + 13 + 12 + 12 + 10 + 12 = 70 passed, 0 failed.
* **TESTED** frozen artifacts: `cargo test --test frozen_artifacts` → 2 passed
  (`frozen_research_artifacts_exist`, `cycle010_manifest_digests_match`) — the K2 protocol,
  manifests and data digests are unchanged.
* **TESTED** `cargo test --test models_jepa models_k2 models_mlp` → 11 + 17 + 10 = 38 passed:
  forward, gradient, loss and optimizer-update parity with the legacy JEPA predictor and the three
  legacy K2 models, plus checkpoint round-trips and slot-permutation invariance.
* **INSPECTED** `src/llm_model.rs`, `src/unet.rs`, `src/diffusion.rs`, `src/gpu.rs` are untouched
  by F01–F16 except for the `src/gpu.rs` re-export shim (F11); the LLM decoder and the U-Net remain
  on their legacy CUDA path by the user's 2027-01-01 decision (`docs/MODELS_CONTRACT.md` §7.1).

### 3.11 Math/reasoning generator correctness and benchmark isolation — **PASS**

* **TESTED** `cargo test --test reasoning_data` → 49 passed (see §3.7): every arithmetic record is
  recomputed by the independent oracle (`every_arithmetic_record_is_recomputed_by_the_oracle`,
  `the_oracle_agrees_with_the_tree_evaluation`, `the_oracle_rejects_a_non_exact_division`,
  `the_oracle_rejects_integer_overflow`), canonical forms are deduplicated, difficulty is a
  deterministic function of the form, and the split profiles partition templates and seeds.
* **TESTED** `cargo test --test reasoning_arch` → 25 passed, 0 failed:
  `examples_carry_the_oracle_answer`, `problem_encoding_is_lossless_and_bounded`,
  `answer_encoding_round_trips`, `the_task_batches_are_deterministic_in_split_epoch_and_index`,
  `the_baseline_has_the_documented_shape_and_is_deterministic`,
  `training_reduces_the_loss_and_raises_the_training_accuracy`.
* **TESTED** `cargo test --test scaling` → 19 passed, 0 failed, including
  `the_frozen_benchmark_is_the_same_suite_on_every_call`,
  `the_permutation_keeps_the_answer_and_changes_the_problem`,
  `a_paired_difference_of_identical_runs_is_zero_and_a_real_gap_excludes_zero`,
  `the_bootstrap_interval_is_deterministic_and_brackets_the_mean`.
* **TESTED** the frozen benchmark is identical across runs:
  `cargo run --release --example scaling_report` printed
  `fingerprint=5557e7a7aee7ed5a147760a70dfdca3d650d55547a580e6e36fd94943c086730`,
  `records=48`, `templates=["arith.exact_div", "lin.negative_root"]` — the same fingerprint as
  recorded in `docs/SCALING_CONTRACT.md`.
* **TESTED** the recorded F14/F15 numbers reproduce exactly on the audited tree (no drift):
  `cargo run --release --example reasoning_arch` →
  `baseline: params=8670 macs/example=2400 epochs=300 train_exact=0.604`, `test n=28 exact=0.000
  well_formed=1.000 slot_acc=0.234`; `hybrid: params=16668 macs/example=45648 epochs=300
  train_exact=0.491`, `test n=28 exact=0.036 well_formed=1.000 slot_acc=0.298` — identical to the
  table in `docs/REASONING_ARCH_CONTRACT.md` §7 (0.604 / 0.000 / 0.234 and 0.491 / 0.036 / 0.298).
  `scaling_report` printed `test_exact=0.000 test_slot_accuracy=0.056 well_formed=1.000`,
  `ece=0.3073 brier=0.1058 mean_confidence=0.3073`, `permutation consistency: n=48 same_answer=6
  agreement_rate=0.125` — identical to `docs/SCALING_CONTRACT.md` §5.6.

### 3.12 GPU memory behaviour, resource estimator and performance — **PASS for the estimator, SKIPPED for GPU**

* **TESTED** `cargo test --test scaling` → 19 passed: `the_memory_arithmetic_is_exact`,
  `the_resource_report_lists_every_measured_point_and_the_host`,
  `safe_defaults_fit_the_detected_memory_and_scale_with_it`,
  `hardware_detection_reports_the_host_and_never_guesses_gpu_memory`,
  `the_estimator_matches_the_built_model`, `the_measured_forward_time_is_positive`,
  `a_sweep_point_reports_its_resources_and_its_measurements`.
* **TESTED** `cargo run --release --example scaling_report` → exit 0; it printed
  `no cuda device (CUDA driver library not found ...) peak_gpu_memory=not measured` and the
  resource columns (`param_B`, `optimizer_B`, `activation_B`, `macs/ex`, `train_s`, `ex/s`,
  `step_ms`, `infer_ms`) for every sweep point. **Peak GPU memory is `None` with a recorded reason**
  (host-only models, no CUDA memory-query binding) — it is not estimated and not guessed.
* **SKIPPED (GPU)** the performance benchmarks: the eight `#[ignore]` tests in `tests/bench.rs`
  (`bench_ops`, `bench_unet_64`, `bench_sweep`, `bench_sample`, `bench_dw_split`, `diag_f16`,
  `diag_occupancy`, `diag_shapes`) and the legacy GPU training/sampling paths. User command:
  `cargo test --release --test bench -- --ignored --nocapture`.
* **INSPECTED** `docs/PERFORMANCE_GUIDE.md` §6 states what the quoted numbers are and are not; this
  audit re-measured none of them.

### 3.13 Full test suite, targeted GPU suite and documented skips — **PASS**

* **TESTED** `cargo test --no-fail-fast` (debug profile, from a fresh clone) →
  **504 passed, 0 failed, 9 ignored**, exit code 0. Per-target table in §4.
* **TESTED** `cargo build --all-targets` → clean; one pre-existing warning (unused import in
  `tests/functional.rs`).
* **TESTED** `cargo doc --no-deps` → exit 0, 36 pre-existing doc warnings (§8).
* **TESTED** all 11 examples: 9 in debug (`getting_started`, `decoder_block`, `dataset_trainer`,
  `checkpoint_resume`, `math_task`, `graph_reasoning`, `tiny_mlp`, `jepa_predictor`, `k2_models`)
  and 2 in release with `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2`
  (`reasoning_arch` 16 s, `scaling_report` 132 s) — every one exited 0.
* **SKIPPED (GPU)** the targeted GPU suite (see §5 for the exact commands).
* **NOT RUN** `cargo test --release -- --nocapture` — the `lto = "fat"` release build does not fit
  in the sandbox command limit. User command: `cargo test --release -- --nocapture`.

---

## 4. Full test suite — results by target

`cargo test --no-fail-fast` on `aa0df5b`, Debian 12 x86_64, rustc 1.76.0, CPU only, debug profile.

| target | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| `unittests src/lib.rs` | 12 | 0 | 0 |
| `tests/architecture.rs` | 5 | 0 | 0 |
| `tests/attn.rs` | 1 | 0 | 0 |
| `tests/autograd.rs` | 26 | 0 | 0 |
| `tests/backend.rs` | 20 | 0 | 0 |
| `tests/bench.rs` | 0 | 0 | 8 |
| `tests/bpe.rs` | 2 | 0 | 0 |
| `tests/checkpoint.rs` | 21 | 0 | 0 |
| `tests/conv.rs` | 1 | 0 | 0 |
| `tests/data_pipeline.rs` | 36 | 0 | 0 |
| `tests/device_train.rs` | 1 | 0 | 0 |
| `tests/frozen_artifacts.rs` | 2 | 0 | 0 |
| `tests/functional.rs` | 41 | 0 | 0 |
| `tests/k2.rs` | 11 | 0 | 0 |
| `tests/k2_audit.rs` | 13 | 0 | 0 |
| `tests/k2_cost.rs` | 12 | 0 | 0 |
| `tests/k2_final.rs` | 12 | 0 | 0 |
| `tests/k2_manifest.rs` | 10 | 0 | 0 |
| `tests/k2_model.rs` | 12 | 0 | 0 |
| `tests/layers.rs` | 22 | 0 | 0 |
| `tests/llm.rs` | 5 | 0 | 0 |
| `tests/llm_model.rs` | 10 | 0 | 0 |
| `tests/milestones.rs` | 2 | 0 | 0 |
| `tests/models_jepa.rs` | 11 | 0 | 0 |
| `tests/models_k2.rs` | 17 | 0 | 0 |
| `tests/models_mlp.rs` | 10 | 0 | 0 |
| `tests/nn_module.rs` | 15 | 0 | 0 |
| `tests/norm.rs` | 1 | 0 | 0 |
| `tests/optim.rs` | 1 | 0 | 0 |
| `tests/optim_framework.rs` | 33 | 0 | 0 |
| `tests/ptx_lint.rs` | 1 | 0 | 0 |
| `tests/reasoning_arch.rs` | 25 | 0 | 0 |
| `tests/reasoning_data.rs` | 49 | 0 | 0 |
| `tests/sampler.rs` | 1 | 0 | 0 |
| `tests/scaling.rs` | 19 | 0 | 0 |
| `tests/tensor.rs` | 13 | 0 | 0 |
| `tests/training_engine.rs` | 25 | 0 | 0 |
| `tests/unet.rs` | 4 | 0 | 0 |
| `Doc-tests ffhq_diffusion_rs` | 2 | 0 | 1 |
| **total** | **504** | **0** | **9** |

`cargo test --all-targets -- --list` lists 510 non-documentation tests: 502 run and 8 are
`#[ignore]` (all in `tests/bench.rs`); the 3 doctests are 2 run + 1 `ignore`
(`src/nn/module.rs` illustrative block).

---

## 5. Documented skips

### 5.1 `#[ignore]` tests (8) — GPU benchmarks

`tests/bench.rs`: `bench_ops`, `bench_unet_64`, `bench_sweep`, `bench_sample`, `bench_dw_split`,
`diag_f16`, `diag_occupancy`, `diag_shapes`. All need a CUDA device.
User command: `cargo test --release --test bench -- --ignored --nocapture`.

### 5.2 Tests that self-skip their GPU half (28) — printed `SKIP ... no CUDA driver here`

| test | file |
| --- | --- |
| `m6_conv3x3_forward_and_backward` | `tests/conv.rs` |
| `m7_groupnorm_and_silu` | `tests/norm.rs` |
| `m8_attention_forward_and_backward` | `tests/attn.rs` |
| `m10_adamw_and_ema` | `tests/optim.rs` |
| `m11_ddim_sampler` | `tests/sampler.rs` |
| `gemm_tf32_matches_fp32`, `m12_training_step_parity`, `m9_unet_forward_parity`, `unet_tc_matches_fp32` | `tests/unet.rs` |
| `device_training_path_matches_host` | `tests/device_train.rs` |
| `cuda_parity_of_autograd_ops` | `tests/autograd.rs` |
| `cross_device_reads_and_copies_are_rejected` (device half), `gpu_roundtrip_and_pool_reuse` | `tests/tensor.rs` |
| `device_tensors_are_rejected_not_downloaded` | `tests/functional.rs` |
| `llm_cross_entropy_matches_cpu`, `llm_rmsnorm_forward_and_backward`, `llm_rope_forward_and_backward`, `llm_softmax_rows_matches_cpu`, `llm_swiglu_forward_and_backward` | `tests/llm.rs` |
| `batched_forward_backward_matches_single_sequences`, `device_adamw_matches_host`, `device_backward_is_stable_across_repeated_calls`, `device_path_matches_host`, `fill_and_sumsq_kernels`, `jepa_device_matches_host`, `jepa_hook_reaches_the_model_gradients`, `layer_gradients_match_finite_difference`, `llm_model_forward_backward_and_overfit` | `tests/llm_model.rs` |

These tests are not "ignored": they run their host assertions and return early on the device half,
so in this environment they establish the host path only. On the RTX 3050 they exercise the device path.

### 5.3 GPU checks that were not attempted (GPU override)

| check | reason | user command |
| --- | --- | --- |
| full release suite | needs the RTX 3050; also the `lto = "fat"` release build does not fit the sandbox limit | `cargo test --release -- --nocapture` |
| GPU benchmarks / diagnostics | needs the RTX 3050 | `cargo test --release --test bench -- --ignored --nocapture` |
| legacy GPU training and sampling (`train`, `sample`, `llmtrain`, `llmsample`, `k2` binaries) | needs the RTX 3050 | see `USAGE.md`; e.g. `cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 10000 --autotune` |
| F12 parity for families 2 (LLM decoder) and 4 (U-Net) | blocked-by-design, user decision 2027-01-01; no framework adapter exists | revisit as its own task |

---

## 6. Unsupported capabilities (stated plainly)

From `docs/CAPABILITIES.md` §6, cross-checked against the source in this audit:

1. No device-resident framework ops — `functional`, `autograd`, `nn`, `optim`, `train`,
   `checkpoint` are host-only; a device tensor is `Error::Unsupported` naming the op.
2. No dtype other than f32 in `Tensor` (f16 exists only as a legacy storage choice).
3. No non-contiguous tensors, no strided views, no zero-copy slices.
4. No implicit broadcasting (`functional::shape::broadcast_to` is explicit).
5. No `Clone` on `Tensor` — a copy is `Tensor::copy()`.
6. No conv / group-norm layers in `nn::layers` (they exist as `functional` ops and in the legacy
   `unet`).
7. No dropout, no pooling, no batch norm in the layer set.
8. No optimizers other than AdamW (no SGD, no parameter groups).
9. No higher-order gradients, no sparse gradients, no custom autograd functions.
10. No autograd broadcasting and no `dim`-argument reductions on the tape (the tape's `sum`/`mean`
    reduce fully to a rank-0 scalar).
11. No batched multi-device execution, no streams, no asynchronous queues; `Device` wraps one CUDA
    context and `synchronize()` is explicit.
12. The LLM decoder (`llm_model`) and the U-Net (`unet`) are **not** migrated to the framework.
13. No GPU test can run in the scheduled agent environment.
14. Peak GPU memory is not measured anywhere (`ResourceReport.peak_gpu_memory = None` with a reason).
15. No step-accuracy metric for the reasoning models — the model predicts answer slots only, so no
    valid step rubric exists (documented in `docs/SCALING_CONTRACT.md`, not invented).

---

## 7. Safety of the unsafe FFI

* **TESTED** `cargo test --test backend` → `unsafe_is_confined_to_the_cuda_shim` passes; a source
  scan agrees: the only non-comment `unsafe` occurrences in `src/` are in
  `src/backend/cuda/mod.rs` (27 lines) and `src/backend/cuda/ffi.rs` (26 lines). Every other
  framework module contains no `unsafe` (also enforced by
  `tests/architecture.rs::framework_layers_have_no_unsafe_and_no_globals`).
* **INSPECTED** the FFI design: the driver library is opened at runtime (`dlopen("libcuda.so.1")`
  on unix, `LoadLibraryA("nvcuda.dll")` on Windows), so there is **no link-time dependency** and a
  machine without a driver gets an error value, not a crash — observed here as
  `CUDA driver library not found (nvcuda.dll / libcuda.so.1)` reported through `Error`/`BackendError`.
  Symbols are resolved once and transmuted into typed `unsafe extern "system" fn` pointers
  (`load_fn!`); every call site wraps the call in `unsafe` and passes the result through
  `Cuda::check`, which converts a non-zero `CUresult` into a `BackendError` carrying the driver's
  own `cuGetErrorString` text.
* **INSPECTED** ownership: `Gpu` owns the single context and the module/function caches and is
  `!Send`/`!Sync` by construction (`Rc`, `RefCell`); `tests/backend.rs::no_module_declares_send_or_sync_unsafely`
  enforces that no hand-written `Send`/`Sync` impl exists. `Gpu::drop` unloads modules before
  `cuCtxDestroy`. `Buffer::drop` returns its block to the pool.
* **INSPECTED, known hazard (pre-existing, documented):** the legacy `gpu::Buffer` holds an
  `Rc<Cuda>` and can outlive its `Gpu`, so its `Drop` may return a block to a pool whose context
  has been destroyed. This is stated in `src/backend/cuda/mod.rs` and in `src/tensor/device.rs`;
  the F02 `Device`/`DeviceBuf` API makes the same mistake a compile error (the buffer borrows its
  device). It is a limitation of the legacy API only, it is not new, and it is not reachable from
  the framework API.
* **INSPECTED, documentation gap:** `loader::sym` in `ffi.rs` is `pub unsafe fn` with no
  `# Safety` section, and the `FnCu*` type aliases carry no per-signature safety notes. The module
  is private (`pub(crate) mod loader` inside a private `mod ffi`) and the crate's module header
  documents the ownership rules, so the risk is bounded — recorded as a cosmetic defect in §8,
  not a release blocker.
* **TESTED** the PTX text that these calls load is linted without a GPU:
  `cargo test --test ptx_lint` → 1 passed (`every_ptx_kernel_is_well_formed`), and
  `tests/backend.rs::every_registry_row_names_a_real_file_and_entry` /
  `the_registry_covers_every_ptx_entry_point` tie the 101 registry entries to the 97 shipped files.

---

## 8. Unresolved defects and limitations

No release-blocking defect was found. The following are known, pre-existing and recorded here
rather than fixed, because F17 permits a change only for a release-blocking defect:

| # | item | severity | evidence |
| --- | --- | --- | --- |
| 1 | 36 rustdoc warnings (broken/redundant intra-doc links in `src/llm.rs`, `src/kernels/*.rs`, `src/scaling/*.rs`, `src/reasoning/**`, `src/models/k2.rs`, `src/functional/attn.rs`) | cosmetic | `cargo doc --no-deps` in this audit |
| 2 | one build warning: unused import in `tests/functional.rs` | cosmetic | `cargo build --all-targets` in this audit |
| 3 | legacy `gpu::Buffer` may outlive its `Gpu` (pool return after context destroy) — documented; the framework `DeviceBuf` API cannot make this mistake | legacy-API only | `src/backend/cuda/mod.rs`, `src/tensor/device.rs` |
| 4 | `loader::sym` has no `# Safety` doc; `FnCu*` aliases have no per-signature safety notes | documentation | `src/backend/cuda/ffi.rs` |
| 5 | LLM decoder and U-Net not migrated to the framework (blocked-by-design, user decision 2027-01-01) | scope | `docs/MODELS_CONTRACT.md` §7.1 |
| 6 | peak GPU memory not measured (`ResourceReport.peak_gpu_memory = None` with a reason) | measurement gap | `tests/scaling.rs::the_resource_report_lists_every_measured_point_and_the_host` |
| 7 | `cargo test --release` not run in the scheduled environment (`lto = "fat"` exceeds the sandbox limit) | environment | this audit §0 |
| 8 | GPU behaviour (kernel parity, device training, sampling) not executed here — the device halves self-skip | environment | §5.2, §5.3 |
| 9 | the reasoning models do not generalise: held-out exact match 0.000–0.036 at 16 668 parameters; the models memorise | research result, not a defect | `docs/REASONING_ARCH_CONTRACT.md` §7, `docs/SCALING_CONTRACT.md` §5.6, reproduced in this audit (§3.11) |
| 10 | no step-accuracy metric for the reasoning models (no valid rubric) | by design | `docs/SCALING_CONTRACT.md` |

---

## 9. Recommendation for next research work

Ranked, each grounded in a number measured on this tree:

1. **Do not scale the current reasoning model further on data or width.** The F15 evidence
   reproduced here shows the held-out exact match stays at 0.000 for every dataset volume
   (v1→v4: 0.000 at each), at every width (0.000 for width 12/24/96; 0.007 for width 48, inside its
   interval), and for every depth, recurrence and memory-slot setting. Training accuracy rises
   (baseline 0.604, hybrid 0.491) while test accuracy does not — the model memorises the training
   templates. More of the same compute is not the next experiment.
2. **Change what is supervised, not how much.** The model emits answer slots only, so there is no
   step-level signal and no step rubric. The most informative next task is a data/format change
   that exposes intermediate steps (the F13 corpus already stores verified traces — see
   `reasoning_data` `a_valid_trace_verifies_and_a_corrupted_step_does_not`) and a loss that uses
   them, with the oracle still computing every answer.
3. **Treat template generalisation as the target metric.** The strict partition (validation and
   test use templates that never occur in train) reads 0.000 for both models. Any architectural
   claim should be judged on that number, not on the in-distribution arithmetic split.
4. **Revisit the two blocked-by-design model families as their own task.** The LLM decoder and the
   U-Net stay on legacy CUDA. If the framework is meant to be the single path, migrating them needs
   a GPU-verified parity run on the RTX 3050 (`cargo test --release -- --nocapture`).
5. **Run the GPU suite before any performance claim.** Every GPU number in `FINDINGS.md` predates
   F11–F16; this audit re-measured none of them.
6. **Keep the K2/Cycle-010 experiment historical.** It is frozen and its digests are verified
   (`cycle010_manifest_digests_match`); it did not demonstrate general reasoning and nothing in
   this audit claims it did.

---

## 10. Readiness statement

**The framework is not labelled production-ready by this audit.** What the evidence supports is:

* a self-contained, zero-dependency, CPU-executable framework with 504 passing tests, enforced
  module boundaries, documented contracts for every layer, 11 runnable examples and a public API
  guide;
* a legacy CUDA path whose kernels are lint-checked and whose GPU behaviour was last exercised on
  the user's RTX 3050 in the F12 parity run, **not** in this audit.

What it does not support: any claim of GPU correctness or performance from this run; any claim of
production hardening (no fuzzing, no long-running soak, no multi-threaded stress, no external
consumers, no versioned API guarantee); any claim of reasoning capability (held-out exact match is
0.000–0.036).

---

## 11. Programme completion

F17 is the final task in `research/framework/tasks/README.md`. This audit satisfies F17's
acceptance criteria (checklist below). Per F17's own acceptance wording — *"Mark programme
complete only after reviewer/user evidence is available"* — **this document does not mark the
programme complete**: the reviewer/user evidence is still outstanding. `research/framework/PROGRESS.md`
records F17 VERIFIED and states that the task sequence is exhausted and that programme completion
awaits that evidence.

---

## 12. Acceptance checklist for F17

| criterion | verdict | evidence |
| --- | --- | --- |
| *"No unreported regression"* | **PASS** | full suite 504 passed / 0 failed / 9 ignored on `aa0df5b`; all 11 examples exit 0; F14/F15 recorded numbers reproduce exactly (§3.11); frozen artifacts intact (`frozen_artifacts` 2 passed); F17 changed no source or test file |
| *"all critical failures fixed or explicitly block release"* | **PASS** | no critical failure found; the 10 known limitations are listed in §8 with severity, none release-blocking |
| *"Do not label the framework production-ready without evidence"* | **PASS** | §10 states it is not production-ready and separates what is evidenced from what is not |
| *"Mark programme complete only after reviewer/user evidence is available"* | **PASS** | §11 and `research/framework/PROGRESS.md`: F17 VERIFIED, programme completion explicitly not declared |

Deliverables required by the task and present here: evidence (§3, §4), exact HEAD (§1),
test commands and results (§3, §4), benchmark hardware (§1, §3.12), unsupported capabilities (§6),
unresolved defects (§8), safety of the unsafe FFI (§7), recommendation for next research work (§9).
