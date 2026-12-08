//! Device/provider selection, probing and strict-mode acceleration.
//!
//! A requested accelerator is a hard requirement, never a silent fallback:
//! [`load_with_device`] returns [`InferenceError::DeviceUnavailable`] when a
//! CUDA/CoreML request cannot be satisfied by this build or this machine.
//! `Auto` is the only policy that may settle for CPU.

#[cfg(any(feature = "cuda", feature = "coreml"))]
use ort::ep;
#[cfg(any(feature = "cuda", feature = "coreml"))]
use ort::ep::ExecutionProvider;
use ort::session::builder::SessionBuilder;

use crate::{InferenceError, InferenceResult};

/// Which acceleration the caller wants for a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    /// CPU execution provider.
    Cpu,
    /// NVIDIA CUDA execution provider (Windows/Linux builds compiled with the
    /// `cuda` feature).
    Cuda { device_id: u32 },
    /// Apple CoreML execution provider (macOS builds compiled with the
    /// `coreml` feature).
    CoreMl {
        /// Optional cap on compute units. `None` uses the provider default
        /// (all compatible units); `Some(0)` restricts to CPU only; other
        /// values map to the closest supported CoreML profile.
        max_compute_units: Option<u32>,
    },
    /// Prefer the fastest available accelerator, fall back to CPU.
    Auto,
}

/// Report of what a session (or the machine, for [`probe_devices`]) actually
/// uses, surfaced to diagnostics and the F08 acceleration gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReport {
    /// The choice that was requested.
    pub requested: DeviceChoice,
    /// ONNX Runtime execution provider actually backing the session.
    pub actual_provider: String,
    /// True when the provider is an accelerator (not plain CPU).
    pub accelerated: bool,
    /// Human-readable detail (probe results, fallback reasons, caveats).
    pub detail: String,
}

impl DeviceChoice {
    /// True when this choice names an accelerator rather than CPU/Auto.
    pub fn is_strict(self) -> bool {
        matches!(
            self,
            DeviceChoice::Cuda { .. } | DeviceChoice::CoreMl { .. }
        )
    }
}

/// The process-wide ONNX Runtime environment (ort allows exactly one per
/// process). Every session builder is created from this shared environment.
pub(crate) fn ort_environment() -> &'static ort::environment::Environment {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    ENV.get_or_init(|| ort::environment::init().build().expect("ort environment"))
}

/// List the devices this build and machine can offer.
///
/// CPU is always present. Accelerators appear when their ort feature is
/// compiled into this binary AND their runtime dependency can be loaded;
/// `detail` explains what was measured. This probe does not execute a model —
/// [`load_with_device`] (via `load_detector`) performs the authoritative
/// graph-level check.
pub fn probe_devices() -> Vec<DeviceReport> {
    let mut reports = vec![DeviceReport {
        requested: DeviceChoice::Cpu,
        actual_provider: "CPUExecutionProvider".into(),
        accelerated: false,
        detail: "always available".into(),
    }];

    #[cfg(feature = "cuda")]
    {
        let (available, detail) = cuda_runtime_probe();
        reports.push(DeviceReport {
            requested: DeviceChoice::Cuda { device_id: 0 },
            actual_provider: if available {
                "CUDAExecutionProvider".into()
            } else {
                "CPUExecutionProvider".into()
            },
            accelerated: available,
            detail,
        });
    }
    #[cfg(not(feature = "cuda"))]
    {
        reports.push(DeviceReport {
            requested: DeviceChoice::Cuda { device_id: 0 },
            actual_provider: "CPUExecutionProvider".into(),
            accelerated: false,
            detail: "cuda feature not compiled into this build".into(),
        });
    }

    #[cfg(feature = "coreml")]
    {
        let available = ep::CoreML::is_available().unwrap_or(false);
        reports.push(DeviceReport {
            requested: DeviceChoice::CoreMl {
                max_compute_units: None,
            },
            actual_provider: "CoreMLExecutionProvider".into(),
            accelerated: available,
            detail: if available {
                "CoreML runtime loadable; graph-level support verified at session load".into()
            } else {
                "CoreML feature compiled in, but CoreML is not usable on this machine".into()
            },
        });
    }
    #[cfg(not(feature = "coreml"))]
    {
        reports.push(DeviceReport {
            requested: DeviceChoice::CoreMl {
                max_compute_units: None,
            },
            actual_provider: "CPUExecutionProvider".into(),
            accelerated: false,
            detail: "coreml feature not compiled into this build".into(),
        });
    }

    reports
}

#[cfg(feature = "tensorrt")]
fn tensorrt_cache_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("BLURCUE_TRT_CACHE_DIR")
        && !dir.trim().is_empty()
    {
        return std::path::PathBuf::from(dir);
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return std::path::PathBuf::from(local)
            .join("BlurCue")
            .join("trt-cache");
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        return std::path::PathBuf::from(xdg)
            .join("blurcue")
            .join("trt-cache");
    }
    if let Ok(home) = std::env::var("HOME") {
        return std::path::PathBuf::from(home)
            .join(".cache")
            .join("blurcue")
            .join("trt-cache");
    }
    std::env::temp_dir().join("blurcue-trt-cache")
}

/// CoreML model format: ML Program (the modern format: more operators, fp16
/// on the GPU/Neural Engine) unless `BLURCUE_COREML_FORMAT=neuralnetwork`
/// asks for the legacy one.
#[cfg(feature = "coreml")]
fn coreml_model_format() -> (ep::coreml::ModelFormat, &'static str, &'static str) {
    match std::env::var("BLURCUE_COREML_FORMAT") {
        Ok(v) if v.eq_ignore_ascii_case("neuralnetwork") => (
            ep::coreml::ModelFormat::NeuralNetwork,
            "NeuralNetwork format",
            "neuralnetwork",
        ),
        _ => (
            ep::coreml::ModelFormat::MLProgram,
            "MLProgram format",
            "mlprogram",
        ),
    }
}

/// Per-model directory for CoreML's compiled-model cache. CoreML only
/// invalidates its cache when the graph structure changes, not when weights
/// or compute-unit profiles change, so the directory is keyed by the model
/// file's path, size, modification time, and provider profile tag: a
/// re-installed model or changed compute-unit profile never reuses a stale
/// compilation.
#[cfg(test)]
fn coreml_cache_dir(model: &std::path::Path) -> Option<std::path::PathBuf> {
    coreml_cache_dir_with_profile(model, "mlprogram:cpu_and_gpu")
}

#[cfg(any(feature = "coreml", test))]
fn coreml_cache_dir_with_profile(
    model: &std::path::Path,
    profile: &str,
) -> Option<std::path::PathBuf> {
    use sha2::{Digest, Sha256};
    let meta = std::fs::metadata(model).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let canonical = model.canonicalize().unwrap_or_else(|_| model.to_path_buf());
    let mut h = Sha256::new();
    h.update(canonical.to_string_lossy().as_bytes());
    h.update(meta.len().to_le_bytes());
    h.update(mtime.to_le_bytes());
    h.update(profile.as_bytes());
    let key = hex::encode(&h.finalize()[..12]);
    let root = match std::env::var_os("BLURCUE_COREML_CACHE_DIR") {
        Some(dir) if !dir.is_empty() => std::path::PathBuf::from(dir),
        _ => std::env::var_os("HOME")
            .map(|h| {
                std::path::PathBuf::from(h)
                    .join("Library")
                    .join("Caches")
                    .join("BlurCue")
                    .join("coreml")
            })
            .unwrap_or_else(|| std::env::temp_dir().join("blurcue-coreml-cache")),
    };
    Some(root.join(key))
}

/// Map a CoreML compute-unit cap to the provider's preset profiles.
///
/// Defaults to `CPUAndGPU` on Apple Silicon: measured on M1 Max, `CPUAndGPU`
/// with `MLProgram` matches or beats `All` on RF-DETR Nano/Medium/Large
/// (19/32/44 ms vs 115/260/391 ms CPU) and UETrack-S/B (16/20 ms vs 40/52 ms
/// CPU) while reloading from the compiled-model cache in 56–330 ms instead of
/// 2.3–10.1 s and avoiding ANE compilation failures on dynamic-batch exports.
/// Set `BLURCUE_COREML_COMPUTE_UNITS=all|cpu_and_ne|cpu_only` to override.
#[cfg(feature = "coreml")]
fn coreml_compute_units(max: Option<u32>) -> (ep::coreml::ComputeUnits, String, &'static str) {
    use ep::coreml::ComputeUnits;
    match max {
        None => match std::env::var("BLURCUE_COREML_COMPUTE_UNITS") {
            Ok(v) if v.eq_ignore_ascii_case("all") => (
                ComputeUnits::All,
                "all compatible units (env)".into(),
                "all",
            ),
            Ok(v)
                if v.eq_ignore_ascii_case("cpu_and_ne")
                    || v.eq_ignore_ascii_case("cpu_and_neural_engine") =>
            {
                (
                    ComputeUnits::CPUAndNeuralEngine,
                    "CPU and Neural Engine (env)".into(),
                    "cpu_and_ne",
                )
            }
            Ok(v) if v.eq_ignore_ascii_case("cpu_only") => {
                (ComputeUnits::CPUOnly, "CPU only (env)".into(), "cpu_only")
            }
            _ => (
                ComputeUnits::CPUAndGPU,
                "CPU and GPU (default)".into(),
                "cpu_and_gpu",
            ),
        },
        Some(0) => (
            ComputeUnits::CPUOnly,
            "cap 0 -> CPU only".into(),
            "cpu_only",
        ),
        Some(1) => (
            ComputeUnits::CPUOnly,
            "cap 1 -> CPU only".into(),
            "cpu_only",
        ),
        Some(n) => (
            ComputeUnits::CPUAndGPU,
            format!("cap {n} units requested; provider presets use CPU and GPU"),
            "cpu_and_gpu",
        ),
    }
}

/// Build a configured CoreML execution provider (MLProgram, fast prediction,
/// static input shapes, per-model compiled-model cache).
#[cfg(feature = "coreml")]
fn build_coreml_ep(
    max_compute_units: Option<u32>,
    model: Option<&std::path::Path>,
) -> (ep::ExecutionProviderDispatch, String) {
    let (units, units_detail, units_tag) = coreml_compute_units(max_compute_units);
    build_coreml_ep_with_units(units, &units_detail, units_tag, model)
}

#[cfg(feature = "coreml")]
fn build_coreml_ep_with_units(
    units: ep::coreml::ComputeUnits,
    units_detail: &str,
    units_tag: &str,
    model: Option<&std::path::Path>,
) -> (ep::ExecutionProviderDispatch, String) {
    let (format, format_detail, format_tag) = coreml_model_format();
    let profile = format!("{format_tag}:{units_tag}");
    let mut coreml = ep::CoreML::default()
        .with_compute_units(units)
        .with_static_input_shapes(true)
        .with_model_format(format)
        .with_specialization_strategy(ep::coreml::SpecializationStrategy::FastPrediction);
    let mut cache_detail = String::from("no compiled-model cache");
    if let Some(dir) = model.and_then(|m| coreml_cache_dir_with_profile(m, &profile)) {
        let _ = std::fs::create_dir_all(&dir);
        cache_detail = format!("compiled-model cache {}", dir.display());
        coreml = coreml.with_model_cache_dir(dir.to_string_lossy());
    }
    let detail = format!("{units_detail}, {format_detail}, fast prediction, {cache_detail}");
    (coreml.build(), detail)
}

/// Number of Apple Silicon performance cores (`hw.perflevel0.physicalcpu`),
/// used to size CPU intra-op thread pools without spilling onto slower
/// efficiency cores.
#[cfg(target_os = "macos")]
fn macos_performance_core_count() -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut count: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: `count` is a valid aligned `u32` buffer of length `len`, and the
    // sysctl name is a static NUL-terminated C string.
    let rc = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&mut count as *mut u32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && count > 0).then_some(count as usize)
}

/// Tune CPU session threading on Apple Silicon so CPU fallback sessions and
/// CPU-pinned graphs (such as the SAM decoder) use all performance cores
/// instead of ORT's `total_cores / 2` default.
fn apply_cpu_tuning(builder: SessionBuilder) -> InferenceResult<SessionBuilder> {
    #[cfg(target_os = "macos")]
    {
        if let Some(p_cores) = macos_performance_core_count()
            && p_cores > 1
        {
            return builder
                .with_intra_threads(p_cores)
                .and_then(|b| b.with_inter_threads(1))
                .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()));
        }
    }
    Ok(builder)
}

/// Register the requested execution provider(s) on a session builder.
///
/// Returns the builder carrying the registered provider plus the report of
/// what will actually back the session. Strict choices return
/// [`InferenceError::DeviceUnavailable`] instead of falling back to CPU.
///
/// Diagnostics hooks (documented, opt-in via environment):
/// * `BLURCUE_ORT_PROFILE_DIR` — when set, sessions write ONNX Runtime's
///   JSON execution profile (per-node timings + partition events) into that
///   directory. Used by the Apple-silicon measurement harness and installed
///   diagnostics; unset in production.
pub(crate) fn apply_device(
    builder: SessionBuilder,
    choice: DeviceChoice,
) -> InferenceResult<(SessionBuilder, DeviceReport)> {
    apply_device_for_model(builder, choice, None)
}

/// [`apply_device_for_model`] specialized for EfficientViT-SAM's encoder:
/// on Apple Silicon CoreML, `l0_encoder.onnx` hits a Metal GPU MLProgram bug
/// under `CPUAndGPU` (`output_features has no value` on neck conv), whereas
/// `ComputeUnits::All` with `batch_size=1` runs cleanly at ~116 ms (3× faster
/// than CPU) with ~0.9 s load time.
pub(crate) fn apply_device_for_sam_encoder(
    builder: SessionBuilder,
    choice: DeviceChoice,
    model: Option<&std::path::Path>,
) -> InferenceResult<(SessionBuilder, DeviceReport)> {
    #[cfg(all(feature = "coreml", target_os = "macos"))]
    if matches!(
        choice,
        DeviceChoice::CoreMl {
            max_compute_units: None
        } | DeviceChoice::Auto
    ) && ep::CoreML::is_available().unwrap_or(false)
    {
        let builder = apply_profiling_hook(builder)?;
        let (coreml, detail) = build_coreml_ep_with_units(
            ep::coreml::ComputeUnits::All,
            "all compatible units (SAM encoder)",
            "all",
            model,
        );
        let builder = builder
            .with_dimension_override("batch", 1)
            .and_then(|b| b.with_dimension_override("batch_size", 1))
            .and_then(|b| b.with_execution_providers([coreml]))
            .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?;
        return Ok((
            builder,
            DeviceReport {
                requested: choice,
                actual_provider: "CoreMLExecutionProvider".into(),
                accelerated: true,
                detail: format!("CoreML EP registered ({detail})"),
            },
        ));
    }
    apply_device_for_model(builder, choice, model)
}

fn apply_profiling_hook(builder: SessionBuilder) -> InferenceResult<SessionBuilder> {
    match std::env::var_os("BLURCUE_ORT_PROFILE_DIR") {
        Some(dir) => {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let file = dir.join(format!(
                "ort-profile-{}-{}.json",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            ));
            builder
                .with_profiling(file)
                .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))
        }
        None => Ok(builder),
    }
}

/// [`apply_device`] for a session about to load `model`: accelerators that
/// compile the graph (CoreML) cache the compiled model per model file.
pub(crate) fn apply_device_for_model(
    builder: SessionBuilder,
    choice: DeviceChoice,
    model: Option<&std::path::Path>,
) -> InferenceResult<(SessionBuilder, DeviceReport)> {
    // Profiling hook FIRST so every provider path below inherits it.
    let builder = apply_profiling_hook(builder)?;
    apply_device_provider(builder, choice, model)
}

fn apply_device_provider(
    builder: SessionBuilder,
    choice: DeviceChoice,
    model: Option<&std::path::Path>,
) -> InferenceResult<(SessionBuilder, DeviceReport)> {
    #[cfg(not(feature = "coreml"))]
    let _ = model;
    match choice {
        DeviceChoice::Cpu => {
            let builder = apply_cpu_tuning(builder)?;
            Ok((
                builder,
                DeviceReport {
                    requested: choice,
                    actual_provider: "CPUExecutionProvider".into(),
                    accelerated: false,
                    detail: "CPU session".into(),
                },
            ))
        }
        DeviceChoice::Cuda { device_id } => {
            #[cfg(not(feature = "cuda"))]
            {
                let _ = device_id;
                Err(InferenceError::DeviceUnavailable(
                    "CUDA requested but this build was not compiled with the cuda feature".into(),
                ))
            }
            #[cfg(feature = "cuda")]
            {
                if !ep::CUDA::is_available()
                    .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?
                {
                    return Err(InferenceError::DeviceUnavailable(
                        "CUDA requested but the CUDA runtime libraries failed to load".into(),
                    ));
                }
                // SameAsRequested avoids NextPowerOfTwo's 2x over-reservation on
                // 12 GiB GPUs without artificially capping 16-24+ GiB GPUs.
                // TF32 + conv max workspace + conv-bias fusion + NHWC unlock
                // Ampere/Ada/Blackwell Tensor Cores for FP32 models.
                let mut cuda_builder = ep::CUDA::default()
                    .with_device_id(device_id as i32)
                    .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                    .with_tf32(true)
                    .with_conv_max_workspace(true)
                    .with_fuse_conv_bias(true)
                    .with_prefer_nhwc(true);
                if let Ok(mib) = std::env::var("BLURCUE_CUDA_MEM_LIMIT_MIB")
                    && let Ok(mib) = mib.trim().parse::<usize>()
                    && mib > 0
                {
                    cuda_builder = cuda_builder.with_memory_limit(mib * 1024 * 1024);
                }
                if std::env::var("BLURCUE_CUDA_GRAPH")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false)
                {
                    cuda_builder = cuda_builder.with_cuda_graph(true);
                }
                let cuda = cuda_builder.build();

                // When compiled with the `tensorrt` feature and TensorRT is
                // loadable, register TensorRT EP (FP16 + FP32 LayerNorm +
                // persistent disk engine/timing cache) ahead of CUDA EP so any
                // unsupported subgraph falls back to CUDA, never CPU.
                #[cfg(feature = "tensorrt")]
                let (providers, actual_provider, ep_detail) =
                    if ep::TensorRT::is_available().unwrap_or(false) {
                        let cache_dir = tensorrt_cache_dir();
                        let _ = std::fs::create_dir_all(&cache_dir);
                        let cache_str = cache_dir.to_string_lossy().into_owned();
                        let trt = ep::TensorRT::default()
                            .with_device_id(device_id as i32)
                            .with_fp16(true)
                            .with_layer_norm_fp32_fallback(true)
                            .with_engine_cache(true)
                            .with_engine_cache_path(&cache_str)
                            .with_timing_cache(true)
                            .with_timing_cache_path(&cache_str)
                            .build();
                        (
                            vec![trt, cuda],
                            "TensorrtExecutionProvider".to_string(),
                            format!(
                                "TensorRT EP (FP16 + FP32 LayerNorm, cache: {cache_str}) + \
                                 CUDA EP fallback on device {device_id}"
                            ),
                        )
                    } else {
                        (
                            vec![cuda],
                            "CUDAExecutionProvider".to_string(),
                            format!(
                                "CUDA EP registered on device {device_id} (TF32, NHWC, \
                                 arena: same-as-requested; CPU-EP fallback disabled)"
                            ),
                        )
                    };
                #[cfg(not(feature = "tensorrt"))]
                let (providers, actual_provider, ep_detail) = (
                    vec![cuda],
                    "CUDAExecutionProvider".to_string(),
                    format!(
                        "CUDA EP registered on device {device_id} (TF32, NHWC, \
                         arena: same-as-requested; CPU-EP fallback disabled)"
                    ),
                );

                // A registered-but-unloadable provider (e.g. the CUDA EP
                // dll missing beside the runtime) must FAIL the commit, not
                // silently run on CPU while the report claims acceleration.
                let builder = builder
                    .with_execution_providers(providers)
                    .and_then(|b| b.with_disable_cpu_fallback())
                    .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?;
                Ok((
                    builder,
                    DeviceReport {
                        requested: choice,
                        actual_provider,
                        accelerated: true,
                        detail: format!(
                            "{ep_detail}; provider failure at session commit is a hard error"
                        ),
                    },
                ))
            }
        }
        DeviceChoice::CoreMl { max_compute_units } => {
            #[cfg(not(feature = "coreml"))]
            {
                let _ = max_compute_units;
                Err(InferenceError::DeviceUnavailable(
                    "CoreML requested but this build was not compiled with the coreml feature"
                        .into(),
                ))
            }
            #[cfg(feature = "coreml")]
            {
                if !ep::CoreML::is_available()
                    .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?
                {
                    return Err(InferenceError::DeviceUnavailable(
                        "CoreML requested but CoreML is not usable on this machine".into(),
                    ));
                }
                let (coreml, units_detail) = build_coreml_ep(max_compute_units, model);
                // Freeze dynamic batch axes (`batch` on RF-DETR exports,
                // `batch_size` on EfficientViT-SAM exports) to 1 so CoreML's
                // static-input-shapes MLProgram path compiles the exact same
                // ONNX graphs shared with CUDA/TensorRT.
                let builder = builder
                    .with_dimension_override("batch", 1)
                    .and_then(|b| b.with_dimension_override("batch_size", 1))
                    .and_then(|b| b.with_execution_providers([coreml]))
                    .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?;
                Ok((
                    builder,
                    DeviceReport {
                        requested: choice,
                        actual_provider: "CoreMLExecutionProvider".into(),
                        accelerated: true,
                        detail: format!("CoreML EP registered ({units_detail})"),
                    },
                ))
            }
        }
        DeviceChoice::Auto => {
            // Accelerator preference is a compile-time chain: CUDA first,
            // then CoreML, then CPU. Without accelerator features this branch
            // is pure CPU.
            #[cfg(not(any(feature = "cuda", feature = "coreml")))]
            {
                let builder = apply_cpu_tuning(builder)?;
                Ok((
                    builder,
                    DeviceReport {
                        requested: choice,
                        actual_provider: "CPUExecutionProvider".into(),
                        accelerated: false,
                        detail: "auto: no accelerator feature compiled in, using CPU".into(),
                    },
                ))
            }
            #[cfg(any(feature = "cuda", feature = "coreml"))]
            {
                #[allow(unused_mut)]
                let mut builder = builder;
                let mut registered: Vec<ep::ExecutionProviderDispatch> = Vec::new();
                let mut detail = String::from("auto: ");
                let mut accelerated = false;
                let mut actual_provider = "CPUExecutionProvider".to_string();
                #[cfg(feature = "cuda")]
                if cuda_runtime_probe().0 {
                    let mut cuda_builder = ep::CUDA::default()
                        .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                        .with_tf32(true)
                        .with_conv_max_workspace(true)
                        .with_fuse_conv_bias(true)
                        .with_prefer_nhwc(true);
                    if let Ok(mib) = std::env::var("BLURCUE_CUDA_MEM_LIMIT_MIB")
                        && let Ok(mib) = mib.trim().parse::<usize>()
                        && mib > 0
                    {
                        cuda_builder = cuda_builder.with_memory_limit(mib * 1024 * 1024);
                    }
                    if std::env::var("BLURCUE_CUDA_GRAPH")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false)
                    {
                        cuda_builder = cuda_builder.with_cuda_graph(true);
                    }
                    let cuda = cuda_builder.build();
                    #[cfg(feature = "tensorrt")]
                    if ep::TensorRT::is_available().unwrap_or(false) {
                        let cache_dir = tensorrt_cache_dir();
                        let _ = std::fs::create_dir_all(&cache_dir);
                        let cache_str = cache_dir.to_string_lossy().into_owned();
                        let trt = ep::TensorRT::default()
                            .with_fp16(true)
                            .with_layer_norm_fp32_fallback(true)
                            .with_engine_cache(true)
                            .with_engine_cache_path(&cache_str)
                            .with_timing_cache(true)
                            .with_timing_cache_path(&cache_str)
                            .build();
                        registered.push(trt);
                        registered.push(cuda);
                        actual_provider = "TensorrtExecutionProvider".to_string();
                        detail.push_str("TensorRT + CUDA preferred; ");
                    } else {
                        registered.push(cuda);
                        actual_provider = "CUDAExecutionProvider".to_string();
                        detail.push_str("CUDA preferred (TF32, NHWC); ");
                    }
                    #[cfg(not(feature = "tensorrt"))]
                    {
                        registered.push(cuda);
                        actual_provider = "CUDAExecutionProvider".to_string();
                        detail.push_str("CUDA preferred (TF32, NHWC); ");
                    }
                    accelerated = true;
                }
                // CoreML EP (MLProgram + CPUAndGPU + static batch=1 override +
                // compiled-model cache): measured 6–9× faster than CPU on
                // RF-DETR Nano/Medium/Large and 2.5× faster on UETrack-S/B with
                // exact output parity and 56–330 ms warm cache reloads.
                // (EfficientViT-SAM keeps its small decoder on CPU explicitly
                // inside `segmentation::EfficientSam::open_verified`.)
                #[cfg(feature = "coreml")]
                if !accelerated && ep::CoreML::is_available().unwrap_or(false) {
                    let (coreml, coreml_detail) = build_coreml_ep(None, model);
                    builder = builder
                        .with_dimension_override("batch", 1)
                        .and_then(|b| b.with_dimension_override("batch_size", 1))
                        .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?;
                    registered.push(coreml);
                    actual_provider = "CoreMLExecutionProvider".to_string();
                    detail.push_str(&format!("CoreML preferred ({coreml_detail}); "));
                    accelerated = true;
                }
                if !accelerated {
                    detail.push_str("no accelerator available, using CPU");
                }
                let builder = if registered.is_empty() {
                    apply_cpu_tuning(builder)?
                } else {
                    // NOTE: no `disable_cpu_ep_fallback` here. Real graphs
                    // legitimately keep some nodes on the CPU EP (ops with
                    // no CUDA kernel — e.g. Resize in EfficientViT-SAM), so
                    // the flag would refuse whole graphs that are FINE. The
                    // honesty gate for Auto is post-commit instead:
                    // [`cuda_provider_library_loaded`] proves the provider
                    // actually initialized (finalize_accelerated_report).
                    builder
                        .with_execution_providers(registered)
                        .map_err(|e| InferenceError::DeviceUnavailable(e.to_string()))?
                };
                Ok((
                    builder,
                    DeviceReport {
                        requested: choice,
                        actual_provider,
                        accelerated,
                        detail,
                    },
                ))
            }
        }
    }
}

/// CoreML provider availability for per-graph assignments under Auto.
#[cfg(feature = "coreml")]
pub fn coreml_available() -> bool {
    ep::CoreML::is_available().unwrap_or(false)
}
#[cfg(not(feature = "coreml"))]
pub fn coreml_available() -> bool {
    false
}

/// Honest runtime probe for CUDA availability: `ep::CUDA::is_available()`
/// only checks whether ORT was compiled with CUDA support, NOT whether an
/// NVIDIA driver or the CUDA provider libraries are actually present.
#[cfg(feature = "cuda")]
pub fn cuda_runtime_probe() -> (bool, String) {
    if !ep::CUDA::is_available().unwrap_or(false) {
        return (
            false,
            "CUDA execution provider is not available in this ONNX Runtime build".into(),
        );
    }
    #[cfg(windows)]
    {
        if !windows_nvcuda_loadable() {
            return (
                false,
                "CUDA compiled in, but no NVIDIA driver (nvcuda.dll) is present on this machine"
                    .into(),
            );
        }
        let provider_present = cuda_provider_library_loaded()
            || std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
                .is_some_and(|dir| {
                    dir.join("onnxruntime_providers_cuda.dll").is_file()
                        && dir.join("onnxruntime_providers_shared.dll").is_file()
                });
        if !provider_present {
            return (
                false,
                "NVIDIA driver present, but ONNX Runtime CUDA provider DLLs are not installed beside the executable"
                    .into(),
            );
        }
        (
            true,
            "CUDA runtime loadable (NVIDIA driver + provider DLLs present); graph-level support verified at session load"
                .into(),
        )
    }
    #[cfg(target_os = "linux")]
    {
        if !std::path::Path::new("/dev/nvidiactl").exists() {
            return (
                false,
                "CUDA compiled in, but no NVIDIA driver (/dev/nvidiactl) is present on this machine"
                    .into(),
            );
        }
        let provider_present = cuda_provider_library_loaded()
            || std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
                .is_some_and(|dir| dir.join("libonnxruntime_providers_cuda.so").is_file());
        if !provider_present {
            return (
                false,
                "NVIDIA driver present, but libonnxruntime_providers_cuda.so is not loaded or bundled"
                    .into(),
            );
        }
        (
            true,
            "CUDA runtime loadable (NVIDIA driver + provider library present); graph-level support verified at session load"
                .into(),
        )
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (false, "CUDA is not supported on this platform".into())
    }
}

/// True when the system NVIDIA CUDA driver (`nvcuda.dll`) can be loaded.
#[cfg(all(feature = "cuda", windows))]
fn windows_nvcuda_loadable() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut core::ffi::c_void;
        fn FreeLibrary(module: *mut core::ffi::c_void) -> i32;
    }
    let wide: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
    unsafe {
        let h = LoadLibraryW(wide.as_ptr());
        if h.is_null() {
            false
        } else {
            FreeLibrary(h);
            true
        }
    }
}

/// True when the ONNX Runtime CoreML provider library is actually LOADED in
/// this process (the macOS honesty gate mirroring
/// [`cuda_provider_library_loaded`]: registration alone is not proof).
#[cfg(target_os = "macos")]
pub fn coreml_provider_library_loaded() -> bool {
    unsafe extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(image_index: u32) -> *const std::ffi::c_char;
    }
    let count = unsafe { _dyld_image_count() };
    for i in 0..count {
        let name = unsafe { _dyld_get_image_name(i) };
        if name.is_null() {
            continue;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(name) };
        if let Ok(s) = cstr.to_str() {
            if s.contains("onnxruntime_providers_coreml") || s.contains("Espresso") {
                return true;
            }
        }
    }
    false
}

/// True when the ONNX Runtime CUDA provider library is actually LOADED in
/// this process. `GetAvailableProviders` lists what the runtime COMPILED
/// IN — useless for honesty — but a session can only run nodes on the CUDA
/// EP after ORT has loaded `onnxruntime_providers_cuda.dll` into the
/// process, so module residency IS the post-commit placement proof.
pub fn cuda_provider_library_loaded() -> bool {
    #[cfg(windows)]
    {
        let needle: Vec<u16> = "onnxruntime_providers_cuda".encode_utf16().collect();
        // Toolhelp32 module snapshot of the CURRENT process.
        #[allow(dead_code)]
        #[repr(C)]
        struct ModuleEntry {
            dw_size: u32,
            th32_module_id: u32,
            th32_process_id: u32,
            glblcnt_usage: u32,
            proccnt_usage: u32,
            mod_base_addr: *mut u8,
            mod_base_size: u32,
            h_module: *mut u8,
            sz_module: [u16; 256],
            sz_exe_path: [u16; 260],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut core::ffi::c_void;
            fn Module32FirstW(snapshot: *mut core::ffi::c_void, entry: *mut ModuleEntry) -> i32;
            fn Module32NextW(snapshot: *mut core::ffi::c_void, entry: *mut ModuleEntry) -> i32;
            fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        }
        const TH32CS_SNAPMODULE: u32 = 0x8;
        const INVALID_HANDLE: *mut core::ffi::c_void = -1isize as *mut _;
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
            if snapshot == INVALID_HANDLE || snapshot.is_null() {
                return false;
            }
            let mut entry: ModuleEntry = core::mem::zeroed();
            entry.dw_size = core::mem::size_of::<ModuleEntry>() as u32;
            let mut found = false;
            if Module32FirstW(snapshot, &mut entry) != 0 {
                loop {
                    let name_len = entry
                        .sz_module
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(entry.sz_module.len());
                    if entry.sz_module[..name_len]
                        .iter()
                        .map(|&c| if (65..=90).contains(&c) { c + 32 } else { c })
                        .collect::<Vec<u16>>()
                        .windows(needle.len())
                        .any(|w| w == needle.as_slice())
                    {
                        found = true;
                        break;
                    }
                    if Module32NextW(snapshot, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snapshot);
            found
        }
    }
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        maps.lines()
            .any(|l| l.contains("onnxruntime_providers_cuda"))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        false
    }
}

/// Post-commit honesty gate for ACCELERATED reports: if a CUDA/TensorRT
/// session claimed GPU execution without the CUDA provider library resident,
/// rewrite the report so no receipt ever claims GPU execution that did not
/// happen. Preserves CoreML and CPU reports untouched.
pub fn finalize_accelerated_report(mut report: DeviceReport) -> DeviceReport {
    let is_cuda_provider = report.actual_provider == "CUDAExecutionProvider"
        || report.actual_provider == "TensorrtExecutionProvider";
    if report.accelerated
        && is_cuda_provider
        && matches!(
            report.requested,
            DeviceChoice::Cuda { .. } | DeviceChoice::Auto
        )
        && !cuda_provider_library_loaded()
    {
        report.accelerated = false;
        report.actual_provider = "CPUExecutionProvider".into();
        report.detail.push_str(
            "; honest-report correction: the CUDA provider library never loaded, \
             the session is on CPU",
        );
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_lists_cpu_and_reports_accelerator_state() {
        let reports = probe_devices();
        assert_eq!(reports[0].actual_provider, "CPUExecutionProvider");
        assert!(!reports[0].accelerated);
        for r in &reports[1..] {
            assert!(r.requested.is_strict());
            // An uncompiled feature must never claim acceleration.
            assert!(
                !r.accelerated || r.detail.contains("loadable") || r.detail.contains("registered")
            );
        }
    }

    #[test]
    fn strict_choices_are_flagged() {
        assert!(DeviceChoice::Cuda { device_id: 1 }.is_strict());
        assert!(
            DeviceChoice::CoreMl {
                max_compute_units: None
            }
            .is_strict()
        );
        assert!(!DeviceChoice::Cpu.is_strict());
        assert!(!DeviceChoice::Auto.is_strict());
    }

    #[test]
    fn cpu_request_always_applies() {
        let env = ort_environment();
        let builder = ort::session::Session::builder(env).unwrap();
        let (_builder, report) = apply_device(builder, DeviceChoice::Cpu).unwrap();
        assert_eq!(report.actual_provider, "CPUExecutionProvider");
        assert!(!report.accelerated);
    }

    #[test]
    fn strict_request_without_feature_fails_explicitly() {
        // This binary is built without the cuda/coreml ort features, so a
        // strict request must fail with DeviceUnavailable (never fall back).
        let env = ort_environment();
        let builder = ort::session::Session::builder(env).unwrap();
        let result = apply_device(builder, DeviceChoice::Cuda { device_id: 0 });
        #[cfg(not(feature = "cuda"))]
        {
            let err = match result {
                Err(err) => err,
                Ok(_) => panic!("strict CUDA request must not succeed without the cuda feature"),
            };
            assert!(matches!(err, InferenceError::DeviceUnavailable(_)));
            assert!(err.to_string().contains("cuda"));
        }
        #[cfg(feature = "cuda")]
        {
            // On a CUDA-compiled build the outcome depends on the machine;
            // both a report and a DeviceUnavailable error are acceptable, a
            // silent fallback is not (the report would say CUDA only when the
            // EP registered).
            match result {
                Ok((_b, report)) => assert!(report.accelerated),
                Err(InferenceError::DeviceUnavailable(_)) => {}
                Err(other) => panic!("unexpected error: {other}"),
            }
        }
        // CoreML likewise.
        let env = ort_environment();
        let builder = ort::session::Session::builder(env).unwrap();
        let result = apply_device(
            builder,
            DeviceChoice::CoreMl {
                max_compute_units: None,
            },
        );
        #[cfg(not(feature = "coreml"))]
        match result {
            Err(err) => assert!(matches!(err, InferenceError::DeviceUnavailable(_))),
            Ok(_) => panic!("strict CoreML request must not succeed without the coreml feature"),
        }
        #[cfg(feature = "coreml")]
        match result {
            Ok((_b, report)) => assert!(report.accelerated),
            Err(InferenceError::DeviceUnavailable(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn coreml_cache_dir_changes_when_the_model_changes() {
        let dir = std::env::temp_dir().join(format!("blurcue-cmlc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.onnx");
        std::fs::write(&model, b"one").unwrap();
        let a = coreml_cache_dir(&model).unwrap();
        assert_eq!(a, coreml_cache_dir(&model).unwrap(), "stable for one file");
        let a_all = coreml_cache_dir_with_profile(&model, "mlprogram:all").unwrap();
        assert_ne!(a, a_all, "new compute-unit profile, new cache");
        std::fs::write(&model, b"two!").unwrap();
        let b = coreml_cache_dir(&model).unwrap();
        assert_ne!(a, b, "new weights, new cache");
        assert!(coreml_cache_dir(&dir.join("missing.onnx")).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finalize_accelerated_report_preserves_coreml_under_auto() {
        let report = DeviceReport {
            requested: DeviceChoice::Auto,
            actual_provider: "CoreMLExecutionProvider".into(),
            accelerated: true,
            detail: "auto: CoreML preferred".into(),
        };
        let finalized = finalize_accelerated_report(report.clone());
        assert_eq!(finalized, report);
    }
}
