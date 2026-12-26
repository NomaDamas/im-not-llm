use crate::error::{InlError, Result};
use candle_core::{DType, Device};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;
use tokio::sync::Mutex as AsyncMutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceSpec {
    #[default]
    Auto,
    Cpu,
    Metal,
    Cuda,
}

impl FromStr for DeviceSpec {
    type Err = InlError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda),
            other => Err(InlError::Config(format!(
                "invalid device '{other}': expected auto, cpu, metal, or cuda"
            ))),
        }
    }
}

impl DeviceSpec {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        value.map_or(Ok(Self::Auto), str::parse)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtypeSpec {
    F32,
    F16,
    Bf16,
}

impl FromStr for DtypeSpec {
    type Err = InlError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            other => Err(InlError::Config(format!(
                "invalid dtype '{other}': expected auto, f32, f16, or bf16"
            ))),
        }
    }
}

impl DtypeSpec {
    pub fn parse(value: Option<&str>) -> Result<Option<Self>> {
        match value {
            None | Some("auto") => Ok(None),
            Some(other) => other.parse().map(Some),
        }
    }

    pub fn to_candle(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::Bf16 => DType::BF16,
        }
    }
}

pub fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => other.as_str(),
    }
}

pub fn resolve_device(spec: DeviceSpec) -> Result<Device> {
    let device = match spec {
        DeviceSpec::Cpu => Device::Cpu,
        DeviceSpec::Auto => auto_device(),
        DeviceSpec::Metal => metal_device()?,
        DeviceSpec::Cuda => cuda_device()?,
    };
    prepare_device(&device);
    Ok(device)
}

pub const CUDA_REDUCED_PRECISION_ENV: &str = "INL_CUDA_REDUCED_PRECISION";

pub const CUDA_REDUCED_PRECISION_DEFAULT: &str = "bf16,f16";

pub fn prepare_device(device: &Device) {
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = device.as_cuda_device() {
        // SAFETY: single stream, as above; no tensor is used or freed from a
        // second stream, so no event ordering is lost.
        unsafe { cuda.disable_event_tracking() };
        let selected = std::env::var(CUDA_REDUCED_PRECISION_ENV)
            .unwrap_or_else(|_| CUDA_REDUCED_PRECISION_DEFAULT.to_string());
        let wants = |name: &str| {
            selected
                .split(',')
                .any(|part| part.trim() == name || part.trim() == "all")
        };
        candle_core::cuda_backend::set_gemm_reduced_precision_f32(wants("f32"));
        candle_core::cuda_backend::set_gemm_reduced_precision_f16(wants("f16"));
        candle_core::cuda_backend::set_gemm_reduced_precision_bf16(wants("bf16"));
    }
    #[cfg(not(feature = "cuda"))]
    let _ = device;
}

pub fn device_memory_bytes(device: &Device) -> Option<(usize, usize)> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        if let Ok(info) = candle_core::cuda_backend::cudarc::driver::result::mem_get_info() {
            return Some(info);
        }
    }
    let _ = device;
    None
}

pub fn cuda_compute_capability(device: &Device) -> Option<(i32, i32)> {
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = device.as_cuda_device() {
        return cuda.cuda_stream().context().compute_capability().ok();
    }
    let _ = device;
    None
}

/// Whether a device of this compute capability runs bf16 kernels: Ampere
/// (8.x) and newer. Pascal lacks the kernels (`CUDA_ERROR_NOT_FOUND`) and
/// Turing has no bf16 tensor cores.
pub fn cuda_runs_bf16(capability: (i32, i32)) -> bool {
    capability.0 >= 8
}

pub fn cuda_prefers_bf16(device: &Device) -> bool {
    cuda_compute_capability(device).is_some_and(cuda_runs_bf16)
}

fn auto_device() -> Device {
    #[cfg(target_os = "macos")]
    if let Ok(device) = Device::new_metal(0) {
        return device;
    }
    #[cfg(feature = "cuda")]
    if let Ok(device) = Device::new_cuda(0) {
        return device;
    }
    Device::Cpu
}

fn metal_device() -> Result<Device> {
    #[cfg(target_os = "macos")]
    {
        Device::new_metal(0)
            .map_err(|error| InlError::Config(format!("failed to open metal device: {error}")))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(InlError::Config(
            "device metal is only available on macOS".to_string(),
        ))
    }
}

fn cuda_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        Device::new_cuda(0)
            .map_err(|error| InlError::Config(format!("failed to open cuda device: {error}")))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(InlError::Config(
            "device cuda requires a build with the `cuda` feature".to_string(),
        ))
    }
}

pub fn device_label(device: &Device) -> String {
    match device.location() {
        candle_core::DeviceLocation::Cpu => "cpu".to_string(),
        candle_core::DeviceLocation::Metal { .. } => "metal".to_string(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
    }
}

pub fn device_kind(label: &str) -> &'static str {
    match label.split(':').next() {
        Some("metal") => "metal",
        Some("cuda") => "cuda",
        _ => "cpu",
    }
}

pub const CPU_THREADS_ENV: &str = "INL_CPU_THREADS";

const GIB: u64 = 1024 * 1024 * 1024;

#[cfg(target_os = "macos")]
pub fn host_memory_bytes() -> Option<u64> {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut memsize: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    // SAFETY: `name` is a valid NUL-terminated C string and `memsize`/`size` match the u64 output buffer.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut memsize as *mut u64).cast::<std::ffi::c_void>(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    (status == 0 && memsize > 0).then_some(memsize)
}

#[cfg(target_os = "linux")]
pub fn host_memory_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        let rest = line.strip_prefix("MemTotal:")?.trim();
        let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

#[cfg(windows)]
pub fn host_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status.dw_length` is initialized to the exact size of `MemoryStatusEx` as required by Win32 `GlobalMemoryStatusEx`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.ull_total_phys > 0).then_some(status.ull_total_phys)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
pub fn host_memory_bytes() -> Option<u64> {
    None
}

pub fn default_cpu_intra_threads_for(logical_cores: usize, total_ram_bytes: Option<u64>) -> usize {
    let cores = logical_cores.max(1);
    let low_ram = total_ram_bytes.is_some_and(|bytes| bytes <= 8 * GIB);
    if cores <= 2 || low_ram {
        return (cores / 2).clamp(1, 2);
    }
    if cores <= 4 {
        return 2;
    }
    (cores / 2).clamp(2, 4)
}

pub fn default_cpu_intra_threads() -> usize {
    if let Ok(raw) = std::env::var(CPU_THREADS_ENV) {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            if parsed > 0 {
                return parsed;
            }
        }
    }
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    default_cpu_intra_threads_for(cores, host_memory_bytes())
}

pub fn default_server_worker_threads_for(
    logical_cores: usize,
    total_ram_bytes: Option<u64>,
) -> usize {
    let cores = logical_cores.max(1);
    let low_ram = total_ram_bytes.is_some_and(|bytes| bytes <= 8 * GIB);
    if cores <= 2 || low_ram {
        1
    } else if cores <= 8 {
        2
    } else {
        (cores / 4).clamp(2, 4)
    }
}

pub fn default_server_worker_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    default_server_worker_threads_for(cores, host_memory_bytes())
}

pub const CPU_BATCH_TIMEOUT: Duration = Duration::from_secs(900);

pub fn effective_batch_timeout(configured: Duration, explicit: bool, on_cpu: bool) -> Duration {
    if on_cpu && !explicit {
        configured.max(CPU_BATCH_TIMEOUT)
    } else {
        configured
    }
}

pub const CACHE_DIR_ENV: &str = "INL_CACHE_DIR";

pub fn cache_root() -> PathBuf {
    #[cfg(windows)]
    {
        let root = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(root).join("im-not-llm")
    }
    #[cfg(not(windows))]
    {
        let root = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(root).join(".cache").join("im-not-llm")
    }
}

pub fn model_cache_dir(configured: Option<&Path>) -> PathBuf {
    let dir = configured
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os(CACHE_DIR_ENV).map(PathBuf::from))
        .unwrap_or_else(|| cache_root().join("models"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub struct LoadSlot<T> {
    value: AsyncMutex<Option<T>>,
}

impl<T: Clone> Default for LoadSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> LoadSlot<T> {
    pub fn new() -> Self {
        Self {
            value: AsyncMutex::new(None),
        }
    }

    pub async fn get_or_load<F, Fut>(&self, load: F) -> Result<T>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let mut slot = self.value.lock().await;
        if let Some(value) = slot.as_ref() {
            return Ok(value.clone());
        }
        let value = load().await?;
        *slot = Some(value.clone());
        Ok(value)
    }

    pub async fn unload(&self) -> bool {
        self.value.lock().await.take().is_some()
    }

    pub fn is_loaded(&self) -> bool {
        self.value
            .try_lock()
            .map(|slot| slot.is_some())
            .unwrap_or(false)
    }

    pub fn try_get(&self) -> Option<T> {
        self.value
            .try_lock()
            .ok()
            .and_then(|slot| slot.as_ref().cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn bf16_kernels_run_on_ampere_and_newer_only() {
        assert!(!cuda_runs_bf16((6, 1)));
        assert!(!cuda_runs_bf16((7, 5)));
        assert!(cuda_runs_bf16((8, 0)));
        assert!(cuda_runs_bf16((8, 9)));
        assert!(cuda_runs_bf16((12, 0)));
    }

    #[test]
    fn a_device_without_cuda_has_no_compute_capability() {
        assert_eq!(cuda_compute_capability(&Device::Cpu), None);
        assert!(!cuda_prefers_bf16(&Device::Cpu));
    }

    #[test]
    fn device_parses_each_name_and_defaults_to_auto() {
        assert_eq!(DeviceSpec::parse(None).unwrap(), DeviceSpec::Auto);
        assert_eq!(DeviceSpec::parse(Some("auto")).unwrap(), DeviceSpec::Auto);
        assert_eq!(DeviceSpec::parse(Some("cpu")).unwrap(), DeviceSpec::Cpu);
        assert_eq!(DeviceSpec::parse(Some("metal")).unwrap(), DeviceSpec::Metal);
        assert_eq!(DeviceSpec::parse(Some("cuda")).unwrap(), DeviceSpec::Cuda);
        let error = DeviceSpec::parse(Some("tpu")).unwrap_err();
        assert!(matches!(error, InlError::Config(message) if message.contains("tpu")));
    }

    #[test]
    fn dtype_auto_means_the_engine_picks() {
        assert_eq!(DtypeSpec::parse(None).unwrap(), None);
        assert_eq!(DtypeSpec::parse(Some("auto")).unwrap(), None);
        assert_eq!(
            DtypeSpec::parse(Some("bf16")).unwrap(),
            Some(DtypeSpec::Bf16)
        );
        assert!(DtypeSpec::parse(Some("int8")).is_err());
    }

    #[test]
    fn cpu_always_resolves() {
        let device = resolve_device(DeviceSpec::Cpu).unwrap();
        assert_eq!(device_label(&device), "cpu");
        assert_eq!(device_kind(&device_label(&device)), "cpu");
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_the_feature_is_a_config_error_naming_the_feature() {
        let error = resolve_device(DeviceSpec::Cuda).unwrap_err();
        assert!(matches!(error, InlError::Config(message) if message.contains("`cuda` feature")));
    }

    #[test]
    fn device_kind_strips_the_ordinal() {
        assert_eq!(device_kind("cuda:3"), "cuda");
        assert_eq!(device_kind("metal"), "metal");
        assert_eq!(device_kind("anything-else"), "cpu");
    }

    #[test]
    fn cpu_gets_a_long_deadline_unless_one_is_explicit() {
        let short = Duration::from_secs(60);
        assert_eq!(
            effective_batch_timeout(short, false, true),
            CPU_BATCH_TIMEOUT
        );
        assert_eq!(effective_batch_timeout(short, true, true), short);
        assert_eq!(effective_batch_timeout(short, false, false), short);
        let long = Duration::from_secs(2000);
        assert_eq!(effective_batch_timeout(long, false, true), long);
    }

    #[test]
    fn configured_cache_dir_wins_and_is_created() {
        let base = tempfile::tempdir().unwrap();
        let wanted = base.path().join("nested").join("models");
        assert_eq!(model_cache_dir(Some(&wanted)), wanted);
        assert!(wanted.is_dir());
    }

    #[tokio::test]
    async fn load_slot_shares_one_load_and_reloads_after_unload() {
        let slot: LoadSlot<Arc<usize>> = LoadSlot::new();
        let loads = Arc::new(AtomicUsize::new(0));
        let load = |loads: Arc<AtomicUsize>| async move {
            Ok(Arc::new(loads.fetch_add(1, Ordering::SeqCst)))
        };
        assert!(!slot.is_loaded());
        let first = slot.get_or_load(|| load(loads.clone())).await.unwrap();
        let second = slot.get_or_load(|| load(loads.clone())).await.unwrap();
        assert_eq!(*first, 0);
        assert_eq!(*second, 0, "second call reuses the resident value");
        assert!(slot.is_loaded());
        assert!(slot.unload().await);
        assert!(!slot.unload().await, "nothing left to unload");
        let third = slot.get_or_load(|| load(loads.clone())).await.unwrap();
        assert_eq!(*third, 1, "unload forces a reload");
    }

    #[tokio::test]
    async fn load_slot_does_not_cache_a_failed_load() {
        let slot: LoadSlot<u8> = LoadSlot::new();
        let failed = slot
            .get_or_load(|| async { Err(InlError::Inference("boom".into())) })
            .await;
        assert!(failed.is_err());
        assert!(!slot.is_loaded());
        assert_eq!(slot.get_or_load(|| async { Ok(7) }).await.unwrap(), 7);
    }

    #[test]
    fn cpu_thread_defaults_stay_bounded_on_low_and_high_spec_hosts() {
        assert_eq!(default_cpu_intra_threads_for(1, Some(4 * GIB)), 1);
        assert_eq!(default_cpu_intra_threads_for(2, Some(8 * GIB)), 1);
        assert_eq!(default_cpu_intra_threads_for(4, Some(8 * GIB)), 2);
        assert_eq!(default_cpu_intra_threads_for(8, Some(8 * GIB)), 2);
        assert_eq!(default_cpu_intra_threads_for(4, Some(16 * GIB)), 2);
        assert_eq!(default_cpu_intra_threads_for(8, Some(16 * GIB)), 4);
        assert_eq!(default_cpu_intra_threads_for(16, Some(64 * GIB)), 4);

        assert_eq!(default_server_worker_threads_for(2, Some(8 * GIB)), 1);
        assert_eq!(default_server_worker_threads_for(8, Some(8 * GIB)), 1);
        assert_eq!(default_server_worker_threads_for(4, Some(16 * GIB)), 2);
        assert_eq!(default_server_worker_threads_for(8, Some(16 * GIB)), 2);
        assert_eq!(default_server_worker_threads_for(16, Some(64 * GIB)), 4);
        assert_eq!(default_server_worker_threads_for(64, Some(128 * GIB)), 4);
    }
}
