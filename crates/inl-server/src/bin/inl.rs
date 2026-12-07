#[path = "../engines.rs"]
mod engines;

#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// `mi_option_purge_delay`: how long mimalloc keeps freed pages before
/// returning them to the OS. `libmimalloc-sys` does not export the constant;
/// 15 is its place in both bundled mimalloc versions (checked by running with
/// `MIMALLOC_PURGE_DELAY` set), and the default is 1000 ms.
#[cfg(target_os = "macos")]
const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;

use clap::{Args, Parser, Subcommand};
use engines::EngineArgs;
use inl_core::device::{
    default_cpu_intra_threads, default_server_worker_threads, DeviceSpec, CPU_THREADS_ENV,
};
use inl_core::{InlError, Result};
use inl_server::{
    idle_timeout_from_seconds, parse_loopback_host, Daemon, DaemonClient, EngineKind, ServeOptions,
    StopReason, DEFAULT_IDLE_TIMEOUT_SECONDS, DEFAULT_MAX_INPUTS, DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_MEDIA_IDLE_TIMEOUT_SECONDS, DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS,
};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "inl",
    version,
    about = "On-device inference engines for non-LLM models"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Serve an engine over loopback HTTP
    Serve(ServeArgs),
    /// Print a running server's health JSON (exit 0 only when status is ok)
    Health(DiscoverArgs),
    /// Ask a running server to drain and exit
    Stop(DiscoverArgs),
    /// Release a running server's weights without stopping it
    Unload(UnloadArgs),
    /// List cpu/metal/cuda availability for this build
    Devices,
}

#[derive(Args)]
struct ServeArgs {
    /// Loopback address to bind (127.0.0.1, ::1 or localhost).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port. 0 (the default) reuses the port this instance served on last
    /// time and otherwise picks a free one; the port in use is written to the
    /// `port` file. A port that is given must be free.
    #[arg(long, default_value_t = 0)]
    port: u16,
    /// Seconds without an embedding request before the server exits and frees
    /// the model. The default, 0, serves until `inl stop` or a signal.
    #[arg(long, default_value_t = DEFAULT_IDLE_TIMEOUT_SECONDS)]
    idle_timeout: u64,
    #[arg(
        long,
        default_value_t = DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS,
        help = "Seconds without a request before unloading model weights while keeping the HTTP server alive (0 disables)."
    )]
    model_idle_timeout: u64,
    #[arg(
        long,
        default_value_t = DEFAULT_MEDIA_IDLE_TIMEOUT_SECONDS,
        help = "Seconds without a media request before unloading vision/audio towers (0 disables)."
    )]
    media_idle_timeout: u64,
    #[arg(
        long,
        help = "CPU thread cap for ONNX Runtime and Candle CPU inference (defaults to a hardware-aware cap)."
    )]
    cpu_threads: Option<usize>,
    /// Most inputs accepted in one request (larger requests get 413).
    #[arg(long, default_value_t = DEFAULT_MAX_INPUTS)]
    max_inputs: usize,
    /// Largest request body in bytes (larger requests get 413).
    #[arg(long, default_value_t = DEFAULT_MAX_REQUEST_BYTES)]
    max_request_bytes: usize,
    /// Directory for the `pid`, `host`, `port` and `lock` files. Defaults to
    /// ~/.cache/im-not-llm/serve/<model instance>.
    #[arg(long, value_name = "DIR")]
    state_dir: Option<PathBuf>,
    /// Hub repo id or local directory to serve.
    #[arg(long)]
    model: Option<String>,
    /// `auto`, `cpu`, `metal`, `cuda`, or `ane` (Apple Neural Engine, models with a package: text, and with `--multimodal` text and images; the default on Apple silicon for Qwen3 and KURE-Sparse-nano).
    #[arg(long)]
    device: Option<String>,
    /// `auto`, `f32`, `f16` or `bf16`.
    #[arg(long)]
    dtype: Option<String>,
    /// Serve the learned-sparse (SPLADE) encoder. Optional: without a kind
    /// flag the kind follows `--model` (a ModernBERT checkpoint is sparse, a
    /// Qwen3.5 checkpoint late interaction, anything else dense).
    #[arg(long)]
    sparse: bool,
    /// Serve a multimodal embedder: `POST /embed_multimodal` and media items
    /// on `POST /v1/embeddings`. Never inferred, because the same checkpoint
    /// can also serve dense text.
    #[arg(long)]
    multimodal: bool,
    /// Serve a late-interaction (multi-vector) encoder: `POST /embed` returns
    /// one vector per token. Optional, like `--sparse`.
    #[arg(long)]
    late: bool,
    #[arg(long)]
    transcribe: bool,
    /// With `--multimodal`: the towers to load, comma-separated from `text`,
    /// `image`, `video` and `audio` (default: every tower the checkpoint has,
    /// on `--device ane` too: video frames go through the image tower and the
    /// audio package is fetched when the first clip comes). A modality left
    /// out is not loaded and is refused with 422.
    #[arg(long, value_delimiter = ',', requires = "multimodal")]
    modalities: Option<Vec<String>>,
    /// With `--multimodal --device ane`: the directory of an audio package built
    /// by `scripts/ane/build_embeddinggemma2_audio.py`. The Neural Engine serves
    /// audio from a package of its own; without this flag it uses the one
    /// published for EmbeddingGemma 2.
    #[arg(long, value_name = "DIR", requires = "multimodal")]
    audio_package: Option<String>,
}

impl ServeArgs {
    fn kind(&self) -> Result<EngineKind> {
        match kind_flag(self.sparse, self.multimodal, self.late, self.transcribe)? {
            Some(kind) => Ok(kind),
            None => engines::detect_kind(&self.engine_args()),
        }
    }

    fn engine_args(&self) -> EngineArgs {
        EngineArgs {
            model: self.model.clone(),
            device: self.device.clone(),
            dtype: self.dtype.clone(),
            cache_dir: None,
            modalities: self.modalities.clone(),
            audio_package: self.audio_package.clone(),
        }
    }
}

#[derive(Args)]
struct UnloadArgs {
    #[command(flatten)]
    discover: DiscoverArgs,
    #[arg(
        long,
        help = "Release only non-text media towers (vision/audio) and keep the text tower loaded."
    )]
    media: bool,
}

#[derive(Args)]
struct DiscoverArgs {
    /// Directory holding the `port`/`host` files. Defaults to the instance's
    /// state directory.
    #[arg(long, value_name = "DIR")]
    state_dir: Option<PathBuf>,
    /// Model id the server serves (defaults to the kind's model). Device,
    /// dtype and kind need not be repeated: the server is found by model.
    #[arg(long)]
    model: Option<String>,
    /// `auto`, `cpu`, `metal`, `cuda`, or `ane` (Apple Neural Engine, models with a package: text, and with `--multimodal` text and images; the default on Apple silicon for Qwen3 and KURE-Sparse-nano).
    #[arg(long)]
    device: Option<String>,
    /// `auto`, `f32`, `f16` or `bf16`.
    #[arg(long)]
    dtype: Option<String>,
    /// Only look for a sparse encoder.
    #[arg(long)]
    sparse: bool,
    /// Only look for a multimodal embedder.
    #[arg(long)]
    multimodal: bool,
    /// Only look for a late-interaction encoder.
    #[arg(long)]
    late: bool,
    #[arg(long)]
    transcribe: bool,
}

impl DiscoverArgs {
    async fn client(&self) -> Result<Option<DaemonClient>> {
        let kinds = match kind_flag(self.sparse, self.multimodal, self.late, self.transcribe)? {
            Some(kind) => vec![kind],
            None if self.model.as_deref().is_none_or(str::is_empty) => vec![EngineKind::Dense],
            None => vec![
                EngineKind::Dense,
                EngineKind::Sparse,
                EngineKind::Multimodal,
                EngineKind::Late,
                EngineKind::Transcribe,
            ],
        };
        let engine_args = EngineArgs {
            model: self.model.clone(),
            device: self.device.clone(),
            dtype: self.dtype.clone(),
            cache_dir: None,
            modalities: None,
            audio_package: None,
        };
        if let Some(state_dir) = &self.state_dir {
            return Ok(DaemonClient::from_state_dir(state_dir));
        }
        let serve_root = inl_core::device::cache_root().join("serve");
        let mut found = Vec::new();
        for kind in kinds {
            let model = engine_args.model_or_default(kind);
            found.extend(inl_server::find_instances(&serve_root, &model, kind).await);
        }
        match found.len() {
            0 => Ok(None),
            1 => {
                let one = found.remove(0);
                Ok(DaemonClient::discover(&one.state_dir, &one.instance))
            }
            _ => Err(InlError::Config(format!(
                "{} servers match: {}; pass --state-dir to pick one",
                found.len(),
                found
                    .iter()
                    .map(|f| format!(
                        "{} {} ({}, {})",
                        f.health.model_id, f.health.url, f.health.device, f.health.dtype
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

const NO_SERVER: &str = "inl: no running server found (start one with `inl serve`)";

fn kind_flag(
    sparse: bool,
    multimodal: bool,
    late: bool,
    transcribe: bool,
) -> Result<Option<EngineKind>> {
    match (sparse, multimodal, late, transcribe) {
        (false, false, false, false) => Ok(None),
        (true, false, false, false) => Ok(Some(EngineKind::Sparse)),
        (false, true, false, false) => Ok(Some(EngineKind::Multimodal)),
        (false, false, true, false) => Ok(Some(EngineKind::Late)),
        (false, false, false, true) => Ok(Some(EngineKind::Transcribe)),
        _ => Err(InlError::Config(
            "`--sparse`, `--multimodal`, `--late` and `--transcribe` are mutually exclusive"
                .to_string(),
        )),
    }
}

fn main() -> ExitCode {
    // Before the runtime starts a thread: `mi_option_set` is not thread safe.
    #[cfg(target_os = "macos")]
    // SAFETY: called once, single-threaded, with a documented option.
    unsafe {
        libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DELAY, 0);
    }
    let cli = Cli::parse();
    if let Commands::Serve(ref args) = cli.command {
        if let Some(threads) = args.cpu_threads.filter(|&n| n > 0) {
            std::env::set_var(CPU_THREADS_ENV, threads.to_string());
            if std::env::var_os("RAYON_NUM_THREADS").is_none() {
                std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
            }
        } else if std::env::var_os("RAYON_NUM_THREADS").is_none() {
            std::env::set_var("RAYON_NUM_THREADS", default_cpu_intra_threads().to_string());
        }
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(default_server_worker_threads())
        .enable_all()
        .build()
        .expect("tokio runtime");
    match runtime.block_on(run(cli)) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("inl: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode> {
    match cli.command {
        Commands::Serve(args) => serve(args).await,
        Commands::Health(args) => health(args).await,
        Commands::Stop(args) => stop(args).await,
        Commands::Unload(args) => unload(args).await,
        Commands::Devices => {
            devices();
            Ok(ExitCode::SUCCESS)
        }
    }
}

async fn serve(args: ServeArgs) -> Result<ExitCode> {
    let host = parse_loopback_host(&args.host)?;
    let kind = args.kind()?;
    let engine_args = args.engine_args();
    let instance = engine_args.instance_key(kind)?;
    let model = engine_args.model_or_default(kind);
    let (query_prefix, passage_prefix) = engines::default_prefixes(kind, &model);
    let options = ServeOptions {
        host,
        port: args.port,
        idle_timeout: idle_timeout_from_seconds(args.idle_timeout),
        model_idle_timeout: idle_timeout_from_seconds(args.model_idle_timeout),
        media_idle_timeout: idle_timeout_from_seconds(args.media_idle_timeout),
        max_inputs: args.max_inputs.max(1),
        max_request_bytes: args.max_request_bytes.max(1),
        state_dir: args
            .state_dir
            .clone()
            .unwrap_or_else(|| inl_server::default_state_dir(&instance)),
        instance,
        query_prefix,
        passage_prefix,
    };
    let engine = engines::build(kind, &engine_args)?;
    match Daemon::spawn(engine, options).await? {
        Daemon::Adopted { health, .. } => {
            println!("adopted: {} on {}", health.model_id, health.url);
            Ok(ExitCode::SUCCESS)
        }
        Daemon::Serving(handle) => {
            let health = handle.health();
            println!(
                "serving: {} on {} ({} dims, {}, {}, pid {})",
                health.model_id,
                health.url,
                health.dimension,
                health.device,
                health.dtype,
                health.pid,
            );
            let reason = handle.run_until(shutdown_signal()).await?;
            tracing_stop(reason);
            Ok(ExitCode::from(reason.exit_code() as u8))
        }
    }
}

async fn health(args: DiscoverArgs) -> Result<ExitCode> {
    let Some(client) = args.client().await? else {
        eprintln!("{NO_SERVER}");
        return Ok(ExitCode::FAILURE);
    };
    match client.health().await {
        Some(health) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&health).map_err(InlError::from)?
            );
            if health.is_ready() {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::FAILURE)
            }
        }
        None => {
            eprintln!("inl: {} did not answer /health", client.url());
            Ok(ExitCode::FAILURE)
        }
    }
}

async fn stop(args: DiscoverArgs) -> Result<ExitCode> {
    let Some(client) = args.client().await? else {
        eprintln!("{NO_SERVER}");
        return Ok(ExitCode::FAILURE);
    };
    client.stop().await?;
    println!("stopped: {}", client.url());
    Ok(ExitCode::SUCCESS)
}

async fn unload(args: UnloadArgs) -> Result<ExitCode> {
    let Some(client) = args.discover.client().await? else {
        eprintln!("{NO_SERVER}");
        return Ok(ExitCode::FAILURE);
    };
    if args.media {
        let unloaded = client.unload_media().await?;
        println!(
            "unload-media: {} ({})",
            if unloaded {
                "released media towers"
            } else {
                "no media towers were loaded"
            },
            client.url()
        );
        return Ok(ExitCode::SUCCESS);
    }
    let unloaded = client.unload().await?;
    println!(
        "unload: {} model ({})",
        if unloaded {
            "released a"
        } else {
            "nothing to release, no"
        },
        client.url()
    );
    Ok(ExitCode::SUCCESS)
}

fn devices() {
    println!("cpu: available");
    println!(
        "metal: {}",
        availability(cfg!(target_os = "macos"), DeviceSpec::Metal)
    );
    println!(
        "cuda: {}",
        availability(cfg!(feature = "cuda"), DeviceSpec::Cuda)
    );
    println!(
        "ane: {}",
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            "available"
        } else {
            "unavailable"
        }
    );
}

fn availability(compiled: bool, spec: DeviceSpec) -> &'static str {
    if compiled && inl_core::device::resolve_device(spec).is_ok() {
        "available"
    } else {
        "unavailable"
    }
}

fn tracing_stop(reason: StopReason) {
    tracing::info!(reason = reason.as_str(), "inl serve stopped");
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = term.recv() => {}
                    _ = tokio::signal::ctrl_c() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
