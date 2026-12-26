use axum::body::{Body, Bytes};
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use http_body_util::BodyExt;
use inl_core::device::cache_root;
use inl_core::{
    DenseEngine, EngineInfo, InlError, MediaBytes, Modality, MultimodalEngine, MultimodalInput,
    Result, TranscribeEngine, TranscribeOutput, TranscribeRequest,
};
use inl_late::{LateEngine, MultiVector, Task};
use inl_sparse::{SparseEngine, SparseVector};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::future::{Future, IntoFuture};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

#[cfg(test)]
mod tests;

pub const DEFAULT_MAX_INPUTS: usize = 512;

pub const DEFAULT_MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;

const BODY_BUDGET_FACTOR: usize = 4;

const BODY_BUDGET_UNIT: usize = 1024;

const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

const BODY_BUDGET_EXEMPT_DIVISOR: usize = 128;

pub const DEFAULT_IDLE_TIMEOUT_SECONDS: u64 = 0;

pub const DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS: u64 = 0;

pub const DEFAULT_MEDIA_IDLE_TIMEOUT_SECONDS: u64 = 300;

const STALE_SERVE_DIR_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

pub fn idle_timeout_from_seconds(seconds: u64) -> Option<Duration> {
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

const PREFERRED_PORT_FILE: &str = "preferred_port";

const ADOPT_WAIT: Duration = Duration::from_secs(600);

const DRAIN_WAIT: Duration = Duration::from_secs(30);

const STATUS_LOADING: &str = "loading";
const STATUS_OK: &str = "ok";
const STATUS_STOPPING: &str = "stopping";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum EngineKind {
    #[default]
    Dense,
    Sparse,
    Multimodal,
    Late,
    Transcribe,
}

impl EngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse => "sparse",
            Self::Multimodal => "multimodal",
            Self::Late => "late",
            Self::Transcribe => "transcribe",
        }
    }
}

#[derive(Clone)]
pub enum Engine {
    Dense(Arc<dyn DenseEngine>),
    Sparse(Arc<dyn SparseEngine>),
    Multimodal(Arc<dyn MultimodalEngine>),
    Late(Arc<dyn LateEngine>),
    Transcribe(Arc<dyn TranscribeEngine>),
}

impl Engine {
    pub fn dense(engine: Arc<dyn DenseEngine>) -> Self {
        Self::Dense(engine)
    }

    pub fn sparse(engine: Arc<dyn SparseEngine>) -> Self {
        Self::Sparse(engine)
    }

    pub fn multimodal(engine: Arc<dyn MultimodalEngine>) -> Self {
        Self::Multimodal(engine)
    }

    pub fn late(engine: Arc<dyn LateEngine>) -> Self {
        Self::Late(engine)
    }

    pub fn transcribe(engine: Arc<dyn TranscribeEngine>) -> Self {
        Self::Transcribe(engine)
    }

    pub fn kind(&self) -> EngineKind {
        match self {
            Self::Dense(_) => EngineKind::Dense,
            Self::Sparse(_) => EngineKind::Sparse,
            Self::Multimodal(_) => EngineKind::Multimodal,
            Self::Late(_) => EngineKind::Late,
            Self::Transcribe(_) => EngineKind::Transcribe,
        }
    }

    async fn load(&self) -> Result<EngineInfo> {
        match self {
            Self::Dense(engine) => engine.load().await,
            Self::Sparse(engine) => engine.load().await,
            Self::Multimodal(engine) => engine.load().await,
            Self::Late(engine) => engine.load().await,
            Self::Transcribe(engine) => engine.load().await,
        }
    }

    async fn token_counts(&self, texts: &[String]) -> Result<Vec<usize>> {
        match self {
            Self::Dense(engine) => engine.token_counts(texts).await,
            Self::Sparse(engine) => engine.token_counts(texts).await,
            Self::Multimodal(_) | Self::Late(_) | Self::Transcribe(_) => {
                Err(InlError::Config(format!(
                    "token counts are not available for a {} engine",
                    self.kind().as_str()
                )))
            }
        }
    }

    async fn embed_dense(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Dense(engine) => engine.embed(texts).await,
            _ => Err(InlError::Config(
                "this server has no dense text engine".to_string(),
            )),
        }
    }

    async fn encode_sparse(&self, texts: Vec<String>) -> Result<Vec<SparseVector>> {
        match self {
            Self::Sparse(engine) => engine.encode(texts).await,
            _ => Err(InlError::Config(
                "this server has no sparse engine".to_string(),
            )),
        }
    }

    async fn embed_multimodal(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Multimodal(engine) => engine.embed(inputs).await,
            _ => Err(InlError::Config(
                "this server has no multimodal engine".to_string(),
            )),
        }
    }

    async fn encode_late(&self, texts: Vec<String>, task: Task) -> Result<Vec<MultiVector>> {
        match self {
            Self::Late(engine) => engine.encode(texts, task).await,
            _ => Err(InlError::Config(
                "this server has no late-interaction engine".to_string(),
            )),
        }
    }

    async fn transcribe_audio(&self, request: TranscribeRequest) -> Result<TranscribeOutput> {
        match self {
            Self::Transcribe(engine) => engine.transcribe(request).await,
            _ => Err(InlError::Config(
                "this server has no transcription engine".to_string(),
            )),
        }
    }

    pub async fn unload(&self) -> bool {
        match self {
            Self::Dense(engine) => engine.unload().await,
            Self::Sparse(engine) => engine.unload().await,
            Self::Multimodal(engine) => engine.unload().await,
            Self::Late(engine) => engine.unload().await,
            Self::Transcribe(engine) => engine.unload().await,
        }
    }

    pub async fn unload_media(&self) -> bool {
        match self {
            Self::Multimodal(engine) => engine.unload_media().await,
            Self::Dense(_) | Self::Sparse(_) | Self::Late(_) | Self::Transcribe(_) => false,
        }
    }

    pub fn is_loaded(&self) -> bool {
        match self {
            Self::Dense(engine) => engine.is_loaded(),
            Self::Sparse(engine) => engine.is_loaded(),
            Self::Multimodal(engine) => engine.is_loaded(),
            Self::Late(engine) => engine.is_loaded(),
            Self::Transcribe(engine) => engine.is_loaded(),
        }
    }

    pub fn loaded_modalities(&self) -> Vec<Modality> {
        match self {
            Self::Multimodal(engine) => engine.loaded_modalities(),
            Self::Transcribe(engine) => {
                if engine.is_loaded() {
                    vec![Modality::Audio]
                } else {
                    Vec::new()
                }
            }
            Self::Dense(_) | Self::Sparse(_) | Self::Late(_) => {
                if self.is_loaded() {
                    vec![Modality::Text]
                } else {
                    Vec::new()
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceKey {
    pub model: String,
    pub device: Option<String>,
    pub dtype: Option<String>,
    pub attention: Option<String>,
    pub max_length: Option<usize>,
    pub kind: EngineKind,
}

impl Default for InstanceKey {
    fn default() -> Self {
        Self {
            model: String::new(),
            device: None,
            dtype: None,
            attention: None,
            max_length: None,
            kind: EngineKind::Dense,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub host: IpAddr,
    pub port: u16,
    pub idle_timeout: Option<Duration>,
    pub model_idle_timeout: Option<Duration>,
    pub media_idle_timeout: Option<Duration>,
    pub max_inputs: usize,
    pub max_request_bytes: usize,
    pub state_dir: PathBuf,
    pub instance: String,
    pub query_prefix: Option<String>,
    pub passage_prefix: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildInfo {
    pub version: String,
    pub features: Vec<String>,
}

pub fn build_info() -> BuildInfo {
    let mut features = Vec::new();
    if cfg!(feature = "cuda") {
        features.push("cuda".to_string());
    }
    if cfg!(target_os = "macos") {
        features.push("metal".to_string());
    }
    if cfg!(feature = "accelerate") {
        features.push("accelerate".to_string());
    }
    if cfg!(feature = "mkl") {
        features.push("mkl".to_string());
    }
    BuildInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        features,
    }
}

fn dense_kind() -> String {
    EngineKind::Dense.as_str().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Health {
    pub status: String,
    #[serde(default = "dense_kind")]
    pub kind: String,
    pub model_id: String,
    pub dimension: usize,
    pub dtype: String,
    pub device: String,
    pub attention: String,
    pub max_length: usize,
    #[serde(default)]
    pub modalities: Vec<String>,
    #[serde(default)]
    pub loaded_modalities: Vec<String>,
    pub max_inputs: usize,
    pub instance: String,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub url: String,
    pub version: String,
    pub uptime_seconds: u64,
    pub requests_total: u64,
    pub loaded: bool,
    pub build: BuildInfo,
}

impl Health {
    pub fn is_ready(&self) -> bool {
        self.status == STATUS_OK
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Signal,
    Idle,
    Wedged,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Signal => "signal",
            Self::Idle => "idle",
            Self::Wedged => "wedged",
        }
    }

    pub fn exit_code(self) -> i32 {
        match self {
            Self::Signal | Self::Idle => 0,
            Self::Wedged => 7,
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Started {
    Serving(Server),
    Adopted(Health),
}

pub struct Server {
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    files: StateFiles,
    idle_timeout: Option<Duration>,
    model_idle_timeout: Option<Duration>,
    media_idle_timeout: Option<Duration>,
    max_request_bytes: usize,
}

struct AppState {
    engine: Engine,
    info: EngineInfo,
    kind: EngineKind,
    instance: String,
    host: String,
    port: u16,
    url: String,
    max_inputs: usize,
    max_request_bytes: usize,
    query_prefix: Option<String>,
    passage_prefix: Option<String>,
    started: std::time::Instant,
    status: Mutex<&'static str>,
    requests_total: AtomicU64,
    in_flight: AtomicUsize,
    last_activity: Mutex<Instant>,
    activity: tokio::sync::Notify,
    last_media_activity: Mutex<Option<Instant>>,
    media_activity: tokio::sync::Notify,
    count_lane: tokio::sync::Mutex<()>,
    wedged: tokio::sync::Notify,
    shutdown: tokio::sync::Notify,
}

struct StateFiles {
    dir: PathBuf,
    _lock: LockFile,
}

struct LockFile(std::fs::File);

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.0);
    }
}

impl Drop for StateFiles {
    fn drop(&mut self) {
        self.remove();
    }
}

impl StateFiles {
    fn publish(&self, health: &Health) -> Result<()> {
        write_atomic(&self.dir.join("pid"), &health.pid.to_string())?;
        write_atomic(&self.dir.join("host"), &health.host)?;
        write_atomic(&self.dir.join("port"), &health.port.to_string())
    }

    fn remove(&self) {
        for name in ["port", "host", "pid"] {
            let _ = std::fs::remove_file(self.dir.join(name));
        }
    }
}

fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "state".to_string());
    let tmp = parent.join(format!(".{name}.{}", std::process::id()));
    std::fs::write(&tmp, format!("{content}\n"))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn parse_loopback_host(value: &str) -> Result<IpAddr> {
    let ip = if value.eq_ignore_ascii_case("localhost") {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        value.parse::<IpAddr>().map_err(|_| {
            InlError::Config(format!(
                "serve host '{value}' is not an IP address; use 127.0.0.1 or ::1"
            ))
        })?
    };
    if !ip.is_loopback() {
        return Err(InlError::Config(format!(
            "serve host {ip} is not a loopback address; the server has no authentication, \
             so it only binds 127.0.0.1 or ::1"
        )));
    }
    Ok(ip)
}

pub fn instance_key(key: &InstanceKey) -> Result<String> {
    let model = key.model.trim();
    if model.is_empty() {
        return Err(InlError::Config("model id is empty".to_string()));
    }
    let auto = |value: &Option<String>| match value.as_deref() {
        None | Some("auto") => "auto".to_string(),
        Some(other) => other.to_string(),
    };
    let material = json!({
        "kind": key.kind.as_str(),
        "model": model,
        "device": auto(&key.device),
        "dtype": auto(&key.dtype),
        "attention": auto(&key.attention),
        "max_length": key.max_length,
    });
    let digest = Sha256::digest(material.to_string());
    let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let name: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let infix = match key.kind {
        EngineKind::Dense => "",
        EngineKind::Sparse => "-sparse",
        EngineKind::Multimodal => "-multimodal",
        EngineKind::Late => "-late",
        EngineKind::Transcribe => "-transcribe",
    };
    Ok(format!("{name}{infix}-{}", &digest[..12]))
}

pub fn default_state_dir(instance: &str) -> PathBuf {
    cache_root().join("serve").join(instance)
}

#[derive(Debug, Clone)]
pub struct FoundInstance {
    pub instance: String,
    pub state_dir: PathBuf,
    pub health: Health,
}

pub fn prune_stale_serve_dirs(
    serve_root: &Path,
    skip_instance: Option<&str>,
    max_age: Duration,
) -> usize {
    use fs2::FileExt;
    let Ok(entries) = std::fs::read_dir(serve_root) else {
        return 0;
    };
    let now = std::time::SystemTime::now();
    let mut cleaned = 0usize;
    for entry in entries.flatten() {
        let state_dir = entry.path();
        if !state_dir.is_dir() {
            continue;
        }
        if skip_instance.is_some_and(|skip| entry.file_name().to_str() == Some(skip)) {
            continue;
        }
        let lock_path = state_dir.join("lock");
        let pref_path = state_dir.join(PREFERRED_PORT_FILE);
        let has_marker = lock_path.exists()
            || pref_path.exists()
            || state_dir.join("port").exists()
            || state_dir.join("pid").exists()
            || state_dir.join("host").exists();
        if !has_marker {
            continue;
        }
        let lock_file = if lock_path.exists() {
            let Ok(file) = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&lock_path)
            else {
                continue;
            };
            if file.try_lock_exclusive().is_err() {
                continue;
            }
            Some(file)
        } else {
            None
        };
        let mut removed_stale_file = false;
        for name in ["port", "host", "pid"] {
            let p = state_dir.join(name);
            if p.exists() && std::fs::remove_file(&p).is_ok() {
                removed_stale_file = true;
            }
        }
        let expired = std::fs::metadata(&pref_path)
            .or_else(|_| std::fs::metadata(&lock_path))
            .or_else(|_| std::fs::metadata(&state_dir))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|ts| now.duration_since(ts).ok())
            .is_some_and(|age| age >= max_age);
        let dir_only_dead = !pref_path.exists() || expired;
        #[cfg(windows)]
        drop(lock_file);
        let dir_removed = dir_only_dead && std::fs::remove_dir_all(&state_dir).is_ok();
        #[cfg(not(windows))]
        drop(lock_file);
        if dir_removed || removed_stale_file {
            cleaned += 1;
        }
    }
    cleaned
}

pub async fn find_instances(
    serve_root: &Path,
    model: &str,
    kind: EngineKind,
) -> Vec<FoundInstance> {
    let _ = prune_stale_serve_dirs(serve_root, None, STALE_SERVE_DIR_MAX_AGE);
    let Ok(entries) = std::fs::read_dir(serve_root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let state_dir = entry.path();
        let Some(instance) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(client) = DaemonClient::discover(&state_dir, &instance) else {
            continue;
        };
        let Some(health) = client.health().await else {
            continue;
        };
        if health.kind == kind.as_str() && health.model_id == model {
            found.push(FoundInstance {
                instance,
                state_dir,
                health,
            });
        }
    }
    found.sort_by(|a, b| a.instance.cmp(&b.instance));
    found
}

pub fn loopback_client(timeout: Duration) -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(timeout)
        .no_proxy()
        .tls_built_in_root_certs(false)
        .build()
        .ok()
}

pub async fn probe(state_dir: &Path, instance: &str) -> Option<Health> {
    DaemonClient::discover(state_dir, instance)?.probe().await
}

fn base_url(addr: SocketAddr) -> String {
    format!("http://{addr}")
}

pub async fn start(engine: Arc<dyn DenseEngine>, options: ServeOptions) -> Result<Started> {
    start_engine(Engine::dense(engine), options).await
}

pub async fn start_sparse(engine: Arc<dyn SparseEngine>, options: ServeOptions) -> Result<Started> {
    start_engine(Engine::sparse(engine), options).await
}

pub async fn start_multimodal(
    engine: Arc<dyn MultimodalEngine>,
    options: ServeOptions,
) -> Result<Started> {
    start_engine(Engine::multimodal(engine), options).await
}

pub async fn start_late(engine: Arc<dyn LateEngine>, options: ServeOptions) -> Result<Started> {
    start_engine(Engine::late(engine), options).await
}

pub async fn start_transcribe(
    engine: Arc<dyn TranscribeEngine>,
    options: ServeOptions,
) -> Result<Started> {
    start_engine(Engine::transcribe(engine), options).await
}

async fn start_engine(engine: Engine, options: ServeOptions) -> Result<Started> {
    std::fs::create_dir_all(&options.state_dir)?;
    let default_root = cache_root().join("serve");
    if options.state_dir.parent() == Some(default_root.as_path()) {
        let _ = prune_stale_serve_dirs(
            &default_root,
            Some(&options.instance),
            STALE_SERVE_DIR_MAX_AGE,
        );
    }
    let lock = acquire_or_adopt(&options).await?;
    let lock = match lock {
        Ok(lock) => lock,
        Err(health) => return Ok(Started::Adopted(health)),
    };
    let files = StateFiles {
        dir: options.state_dir.clone(),
        _lock: lock,
    };
    files.remove();

    let kind = engine.kind();
    let info = engine.load().await?;
    let listener = bind_listener(&options).await?;
    let addr = listener.local_addr()?;
    let state = Arc::new(AppState {
        engine,
        kind,
        info,
        instance: options.instance.clone(),
        host: addr.ip().to_string(),
        port: addr.port(),
        url: base_url(addr),
        max_inputs: options.max_inputs.max(1),
        max_request_bytes: options.max_request_bytes.max(1),
        query_prefix: options.query_prefix,
        passage_prefix: options.passage_prefix,
        started: std::time::Instant::now(),
        status: Mutex::new(STATUS_LOADING),
        requests_total: AtomicU64::new(0),
        in_flight: AtomicUsize::new(0),
        last_activity: Mutex::new(Instant::now()),
        activity: tokio::sync::Notify::new(),
        last_media_activity: Mutex::new(None),
        media_activity: tokio::sync::Notify::new(),
        count_lane: tokio::sync::Mutex::new(()),
        wedged: tokio::sync::Notify::new(),
        shutdown: tokio::sync::Notify::new(),
    });
    let _ = write_atomic(
        &options.state_dir.join(PREFERRED_PORT_FILE),
        &addr.port().to_string(),
    );
    files.publish(&state.snapshot())?;
    state.set_status(STATUS_OK);
    Ok(Started::Serving(Server {
        listener,
        state,
        files,
        idle_timeout: options.idle_timeout,
        model_idle_timeout: options.model_idle_timeout,
        media_idle_timeout: options.media_idle_timeout,
        max_request_bytes: options.max_request_bytes.max(1),
    }))
}

async fn bind_listener(options: &ServeOptions) -> Result<tokio::net::TcpListener> {
    let bind = |port: u16| tokio::net::TcpListener::bind(SocketAddr::new(options.host, port));
    if options.port == 0 {
        let remembered = std::fs::read_to_string(options.state_dir.join(PREFERRED_PORT_FILE))
            .ok()
            .and_then(|text| text.trim().parse::<u16>().ok())
            .filter(|port| *port != 0);
        if let Some(port) = remembered {
            if let Ok(listener) = bind(port).await {
                return Ok(listener);
            }
        }
    }
    bind(options.port).await.map_err(|error| {
        InlError::Other(format!(
            "cannot bind {}:{}: {error}",
            options.host, options.port
        ))
    })
}

async fn acquire_or_adopt(options: &ServeOptions) -> Result<std::result::Result<LockFile, Health>> {
    use fs2::FileExt;
    let path = options.state_dir.join("lock");
    let give_up = Instant::now() + ADOPT_WAIT;
    loop {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)?;
        if file.try_lock_exclusive().is_ok() {
            return Ok(Ok(LockFile(file)));
        }
        if let Some(health) = probe(&options.state_dir, &options.instance).await {
            return Ok(Err(health));
        }
        if Instant::now() >= give_up {
            return Err(InlError::Other(format!(
                "another inl serve holds {} but did not answer /health within {}s",
                path.display(),
                ADOPT_WAIT.as_secs()
            )));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

impl AppState {
    fn snapshot(&self) -> Health {
        let status = *self.status.lock().expect("status lock");
        Health {
            status: status.to_string(),
            kind: self.kind.as_str().to_string(),
            model_id: self.info.model_id.clone(),
            dimension: self.info.dimension,
            dtype: self.info.dtype.clone(),
            device: self.info.device.clone(),
            attention: self.info.attention.clone(),
            max_length: self.info.max_length,
            modalities: self
                .info
                .modalities
                .iter()
                .map(|m| m.as_str().to_string())
                .collect(),
            loaded_modalities: self
                .engine
                .loaded_modalities()
                .iter()
                .map(|m| m.as_str().to_string())
                .collect(),
            max_inputs: self.max_inputs,
            instance: self.instance.clone(),
            pid: std::process::id(),
            host: self.host.clone(),
            port: self.port,
            url: self.url.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            uptime_seconds: self.started.elapsed().as_secs(),
            requests_total: self.requests_total.load(Ordering::SeqCst),
            loaded: self.engine.is_loaded(),
            build: build_info(),
        }
    }

    fn set_status(&self, status: &'static str) {
        *self.status.lock().expect("status lock") = status;
    }

    fn busy(&self) -> Busy<'_> {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        self.requests_total.fetch_add(1, Ordering::SeqCst);
        self.touch();
        Busy(self)
    }

    fn touch(&self) {
        *self.last_activity.lock().expect("activity lock") = Instant::now();
        self.activity.notify_one();
    }

    fn touch_media(&self) {
        *self
            .last_media_activity
            .lock()
            .expect("media activity lock") = Some(Instant::now());
        self.media_activity.notify_one();
    }

    fn clear_media_activity(&self) {
        *self
            .last_media_activity
            .lock()
            .expect("media activity lock") = None;
    }

    fn prefix(&self, input_type: Option<InputType>) -> Option<&str> {
        match input_type? {
            InputType::Query => self.query_prefix.as_deref(),
            InputType::Passage => self.passage_prefix.as_deref(),
        }
    }

    fn serves_model(&self, requested: &str) -> bool {
        requested.eq_ignore_ascii_case(&self.info.model_id)
    }

    fn has_modality(&self, modality: Modality) -> bool {
        self.info.modalities.contains(&modality)
    }
}

impl Server {
    pub fn health(&self) -> Health {
        self.state.snapshot()
    }

    pub fn url(&self) -> String {
        self.state.url.clone()
    }

    pub fn state_dir(&self) -> &Path {
        &self.files.dir
    }

    pub async fn run_until<F>(self, stop: F) -> Result<StopReason>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let Server {
            listener,
            state,
            files,
            idle_timeout,
            model_idle_timeout,
            media_idle_timeout,
            max_request_bytes,
        } = self;
        let router = router(Arc::clone(&state), max_request_bytes);
        let model_reaper = model_idle_timeout.map(|timeout| {
            let watched = Arc::clone(&state);
            tokio::spawn(async move {
                reap_idle_model(&watched, timeout).await;
            })
        });
        let media_reaper = media_idle_timeout
            .filter(|_| state.kind == EngineKind::Multimodal)
            .map(|timeout| {
                let watched = Arc::clone(&state);
                tokio::spawn(async move {
                    reap_idle_media(&watched, timeout).await;
                })
            });
        let (reason_tx, reason_rx) = tokio::sync::oneshot::channel();
        let watched = Arc::clone(&state);
        let signal = async move {
            let idle = async {
                match idle_timeout {
                    Some(timeout) => wait_idle(&watched, timeout).await,
                    None => std::future::pending().await,
                }
            };
            let reason = tokio::select! {
                () = stop => StopReason::Signal,
                () = idle => StopReason::Idle,
                () = watched.wedged.notified() => StopReason::Wedged,
                () = watched.shutdown.notified() => StopReason::Signal,
            };
            watched.set_status(STATUS_STOPPING);
            let _ = reason_tx.send(reason);
        };
        let mut serve = Box::pin(
            axum::serve(listener, router)
                .with_graceful_shutdown(signal)
                .into_future(),
        );
        let reason = tokio::select! {
            biased;
            reason = reason_rx => {
                let reason = reason.unwrap_or(StopReason::Signal);
                let _ = tokio::time::timeout(DRAIN_WAIT, serve).await;
                reason
            }
            served = &mut serve => {
                served?;
                StopReason::Signal
            }
        };
        if let Some(reaper) = model_reaper {
            reaper.abort();
        }
        if let Some(reaper) = media_reaper {
            reaper.abort();
        }
        drop(files);
        Ok(reason)
    }
}

async fn reap_idle_model(state: &AppState, timeout: Duration) {
    loop {
        if !state.engine.is_loaded() {
            state.activity.notified().await;
            continue;
        }
        let last = *state.last_activity.lock().expect("activity lock");
        let deadline = last + timeout;
        tokio::select! {
            () = tokio::time::sleep_until(deadline) => {}
            () = state.activity.notified() => continue,
        }
        if state.in_flight.load(Ordering::SeqCst) > 0 {
            tokio::time::sleep(timeout.min(Duration::from_millis(50))).await;
            continue;
        }
        let current = *state.last_activity.lock().expect("activity lock");
        if current.elapsed() >= timeout && state.engine.is_loaded() {
            state.engine.unload().await;
        }
    }
}

async fn reap_idle_media(state: &AppState, timeout: Duration) {
    loop {
        let last = *state
            .last_media_activity
            .lock()
            .expect("media activity lock");
        let Some(last) = last else {
            state.media_activity.notified().await;
            continue;
        };
        let deadline = last + timeout;
        tokio::select! {
            () = tokio::time::sleep_until(deadline) => {}
            () = state.media_activity.notified() => continue,
        }
        if state.in_flight.load(Ordering::SeqCst) > 0 {
            tokio::time::sleep(timeout.min(Duration::from_millis(50))).await;
            continue;
        }
        let current = *state
            .last_media_activity
            .lock()
            .expect("media activity lock");
        if current.is_some_and(|ts| ts.elapsed() >= timeout) {
            state.engine.unload_media().await;
            state.clear_media_activity();
        }
    }
}

async fn wait_idle(state: &AppState, timeout: Duration) {
    loop {
        let last = *state.last_activity.lock().expect("activity lock");
        tokio::time::sleep_until(last + timeout).await;
        if state.in_flight.load(Ordering::SeqCst) > 0 {
            tokio::time::sleep(timeout).await;
            continue;
        }
        let last = *state.last_activity.lock().expect("activity lock");
        if last.elapsed() >= timeout {
            return;
        }
    }
}

struct Busy<'a>(&'a AppState);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.touch();
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

fn router(state: Arc<AppState>, max_request_bytes: usize) -> Router {
    let admin = Router::new()
        .route("/health", get(health))
        .route("/admin/unload", post(admin_unload))
        .route("/admin/unload-media", post(admin_unload_media))
        .route("/admin/shutdown", post(admin_shutdown));
    let embeddings = match state.engine.kind() {
        EngineKind::Dense => Router::new()
            .route("/embed", post(tei_embed))
            .route("/v1/embeddings", post(openai_embeddings)),
        EngineKind::Sparse => Router::new()
            .route("/embed_sparse", post(tei_embed_sparse))
            .route("/v1/embeddings", post(openai_embeddings)),
        EngineKind::Multimodal => Router::new()
            .route("/embed", post(tei_embed))
            .route("/embed_multimodal", post(embed_multimodal))
            .route("/v1/embeddings", post(openai_embeddings)),
        EngineKind::Late => Router::new().route("/embed", post(late_embed)),
        EngineKind::Transcribe => Router::new()
            .route("/transcribe", post(transcribe_json))
            .route(
                "/v1/audio/transcriptions",
                post(openai_audio_transcriptions),
            ),
    };
    let budget = Arc::new(BodyBudget::new(max_request_bytes));
    let embeddings = embeddings.route_layer(middleware::from_fn_with_state(budget, admit_body));
    admin
        .merge(embeddings)
        .layer(DefaultBodyLimit::max(max_request_bytes))
        .with_state(BodyLimited {
            state,
            max_request_bytes,
        })
}

struct BodyBudget {
    units: tokio::sync::Semaphore,
    max_request_bytes: usize,
}

impl BodyBudget {
    fn new(max_request_bytes: usize) -> Self {
        let total = max_request_bytes
            .div_ceil(BODY_BUDGET_UNIT)
            .max(1)
            .saturating_mul(BODY_BUDGET_FACTOR)
            .min(tokio::sync::Semaphore::MAX_PERMITS);
        Self {
            units: tokio::sync::Semaphore::new(total),
            max_request_bytes,
        }
    }
}

async fn admit_body(
    State(budget): State<Arc<BodyBudget>>,
    request: Request,
    next: Next,
) -> Response {
    let declared = request
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok());
    if declared.is_some_and(|bytes| bytes > budget.max_request_bytes) {
        return next.run(request).await;
    }
    let claim = declared.unwrap_or(budget.max_request_bytes);
    let _held = if claim > budget.max_request_bytes / BODY_BUDGET_EXEMPT_DIVISOR {
        let units = claim.div_ceil(BODY_BUDGET_UNIT).max(1);
        budget.units.acquire_many(units as u32).await.ok()
    } else {
        None
    };
    let protocol = if matches!(
        request.uri().path(),
        "/v1/embeddings" | "/v1/audio/transcriptions"
    ) {
        Protocol::OpenAi
    } else {
        Protocol::Tei
    };
    let (parts, body) = request.into_parts();
    let mut body = http_body_util::Limited::new(body, budget.max_request_bytes);
    let mut bytes = Vec::with_capacity(declared.unwrap_or(0).min(budget.max_request_bytes));
    loop {
        match tokio::time::timeout(BODY_IDLE_TIMEOUT, body.frame()).await {
            Err(_) => {
                return ApiError::new(StatusCode::REQUEST_TIMEOUT, "request body stalled")
                    .render(protocol)
            }
            Ok(None) => break,
            Ok(Some(Ok(frame))) => {
                if let Ok(data) = frame.into_data() {
                    bytes.extend_from_slice(&data);
                }
            }
            Ok(Some(Err(error))) => {
                let oversized = error.is::<http_body_util::LengthLimitError>();
                let (status, message) = if oversized {
                    (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        format!(
                            "request body exceeds the {}-byte limit (--max-request-bytes)",
                            budget.max_request_bytes
                        ),
                    )
                } else {
                    (StatusCode::BAD_REQUEST, format!("request body: {error}"))
                };
                return ApiError::new(status, message).render(protocol);
            }
        }
    }
    next.run(Request::from_parts(parts, Body::from(bytes)))
        .await
}

#[derive(Clone)]
struct BodyLimited {
    state: Arc<AppState>,
    max_request_bytes: usize,
}

async fn health(State(app): State<BodyLimited>) -> Json<Health> {
    Json(app.state.snapshot())
}

async fn admin_unload(State(app): State<BodyLimited>) -> Json<serde_json::Value> {
    let unloaded = app.state.engine.unload().await;
    app.state.clear_media_activity();
    Json(json!({ "unloaded": unloaded, "loaded": app.state.engine.is_loaded() }))
}

async fn admin_unload_media(State(app): State<BodyLimited>) -> Json<serde_json::Value> {
    let unloaded = app.state.engine.unload_media().await;
    app.state.clear_media_activity();
    let loaded_modalities: Vec<&'static str> = app
        .state
        .engine
        .loaded_modalities()
        .into_iter()
        .map(Modality::as_str)
        .collect();
    Json(json!({
        "unloaded": unloaded,
        "loaded": app.state.engine.is_loaded(),
        "loaded_modalities": loaded_modalities,
    }))
}

async fn admin_shutdown(State(app): State<BodyLimited>) -> Json<serde_json::Value> {
    app.state.set_status(STATUS_STOPPING);
    app.state.shutdown.notify_one();
    Json(json!({ "status": STATUS_STOPPING }))
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum InputType {
    Query,
    Passage,
}

#[derive(Deserialize)]
struct TeiRequest {
    inputs: serde_json::Value,
    #[serde(default)]
    truncate: Option<bool>,
    #[serde(default)]
    normalize: Option<bool>,
    #[serde(default)]
    truncation_direction: Option<String>,
    #[serde(default)]
    prompt_name: Option<String>,
    #[serde(default)]
    input_type: Option<InputType>,
}

#[derive(Deserialize)]
struct OpenAiRequest {
    #[serde(default)]
    model: Option<String>,
    input: serde_json::Value,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    input_type: Option<InputType>,
}

#[derive(Debug, Deserialize)]
struct MultimodalItem {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    videos: Vec<String>,
    #[serde(default)]
    audios: Vec<String>,
}

#[derive(Deserialize)]
struct MultimodalRequest {
    inputs: Vec<MultimodalItem>,
    #[serde(default)]
    normalize: Option<bool>,
    #[serde(default)]
    input_type: Option<InputType>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiItem {
    Text(String),
    Spec(OpenAiSpec),
}

#[derive(Debug, Deserialize)]
struct OpenAiSpec {
    #[serde(rename = "type")]
    kind: String,
    data: String,
}

#[derive(Clone, Copy)]
enum Protocol {
    Tei,
    OpenAi,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    code: Option<&'static str>,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
        }
    }

    fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    fn render(self, protocol: Protocol) -> Response {
        match protocol {
            Protocol::Tei => {
                let error_type = match self.status {
                    StatusCode::SERVICE_UNAVAILABLE => "Unhealthy",
                    status if status.is_server_error() => "Backend",
                    _ => "Validation",
                };
                (
                    self.status,
                    Json(json!({ "error": self.message, "error_type": error_type })),
                )
                    .into_response()
            }
            Protocol::OpenAi => {
                let status = if self.status == StatusCode::UNPROCESSABLE_ENTITY {
                    StatusCode::BAD_REQUEST
                } else {
                    self.status
                };
                let kind = if status.is_server_error() {
                    "server_error"
                } else {
                    "invalid_request_error"
                };
                (
                    status,
                    Json(json!({
                        "error": {
                            "message": self.message,
                            "type": kind,
                            "param": null,
                            "code": self.code,
                        }
                    })),
                )
                    .into_response()
            }
        }
    }
}

fn parse_body<T: serde::de::DeserializeOwned>(
    body: std::result::Result<Bytes, BytesRejection>,
    max_request_bytes: usize,
) -> std::result::Result<T, ApiError> {
    let bytes = body.map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "request body exceeds the {max_request_bytes}-byte limit (--max-request-bytes)"
                ),
            )
        } else {
            ApiError::new(rejection.status(), rejection.body_text())
        }
    })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        let status = match error.classify() {
            serde_json::error::Category::Data => StatusCode::UNPROCESSABLE_ENTITY,
            _ => StatusCode::BAD_REQUEST,
        };
        ApiError::new(status, format!("invalid request body: {error}"))
    })
}

fn input_texts(
    value: serde_json::Value,
    field: &str,
) -> std::result::Result<Vec<String>, ApiError> {
    let invalid = || {
        ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "`{field}` must be a string or an array of strings (token arrays are not supported)"
            ),
        )
    };
    match value {
        serde_json::Value::String(text) => Ok(vec![text]),
        serde_json::Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                serde_json::Value::String(text) => Ok(text),
                _ => Err(invalid()),
            })
            .collect(),
        _ => Err(invalid()),
    }
}

const TOKEN_SLACK: usize = 8;

struct Embedded {
    vectors: Vec<Vec<f32>>,
    tokens: usize,
}

struct Checked {
    texts: Vec<String>,
    tokens: usize,
}

async fn checked_inputs_counting(
    state: &AppState,
    texts: Vec<String>,
    input_type: Option<InputType>,
    truncate: bool,
    count_all: bool,
    protocol: Protocol,
) -> std::result::Result<Checked, ApiError> {
    if texts.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "`inputs` cannot be empty",
        ));
    }
    if texts.len() > state.max_inputs {
        return Err(batch_too_large(texts.len(), state.max_inputs));
    }
    let texts: Vec<String> = match state.prefix(input_type) {
        Some(prefix) => texts.into_iter().map(|t| format!("{prefix}{t}")).collect(),
        None => texts,
    };
    let max_length = state.info.max_length;
    let needs_counts = count_all || !truncate;
    let (indices, candidates): (Vec<usize>, Vec<String>) = texts
        .iter()
        .enumerate()
        .filter(|(_, text)| needs_counts && (count_all || text.len() + TOKEN_SLACK > max_length))
        .map(|(index, text)| (index, text.clone()))
        .unzip();
    let counts = if candidates.is_empty() {
        Vec::new()
    } else {
        let _lane = state.count_lane.lock().await;
        state
            .engine
            .token_counts(&candidates)
            .await
            .map_err(|error| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
    };
    if !truncate {
        if let Some((index, tokens)) = indices
            .iter()
            .zip(&counts)
            .find(|(_, &tokens)| tokens > max_length)
        {
            let message = match protocol {
                Protocol::Tei => format!(
                    "input {index}: `inputs` must have less than {max_length} tokens. Given: {tokens}"
                ),
                Protocol::OpenAi => format!(
                    "input {index}: this model's maximum context length is {max_length} tokens, \
                     however you requested {tokens} tokens"
                ),
            };
            return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, message)
                .with_code("context_length_exceeded"));
        }
    }
    let tokens = counts.iter().map(|&t| t.min(max_length)).sum();
    Ok(Checked { texts, tokens })
}

fn batch_too_large(given: usize, max: usize) -> ApiError {
    ApiError::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        format!("batch size {given} > maximum allowed batch size {max}"),
    )
}

async fn checked_inputs(
    state: &AppState,
    texts: Vec<String>,
    input_type: Option<InputType>,
    truncate: bool,
    protocol: Protocol,
) -> std::result::Result<Vec<String>, ApiError> {
    Ok(
        checked_inputs_counting(state, texts, input_type, truncate, false, protocol)
            .await?
            .texts,
    )
}

async fn embed_inputs(
    state: &AppState,
    texts: Vec<String>,
    input_type: Option<InputType>,
    truncate: bool,
    count_all: bool,
    protocol: Protocol,
) -> std::result::Result<Embedded, ApiError> {
    let Checked { texts, tokens } =
        checked_inputs_counting(state, texts, input_type, truncate, count_all, protocol).await?;
    let vectors = state
        .engine
        .embed_dense(texts)
        .await
        .map_err(|error| engine_error(state, error))?;
    Ok(Embedded { vectors, tokens })
}

async fn tei_embed(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: TeiRequest = parse_body(body, app.max_request_bytes)?;
        let unsupported =
            |message: &str| Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, message));
        if request.normalize == Some(false) {
            return unsupported(
                "`normalize: false` is not supported: native embeddings are always unit length",
            );
        }
        if request.prompt_name.is_some() {
            return unsupported(
                "`prompt_name` is not supported: send prefixed text or `input_type`",
            );
        }
        if request
            .truncation_direction
            .as_deref()
            .is_some_and(|d| !d.eq_ignore_ascii_case("right"))
        {
            return unsupported("only `truncation_direction: \"right\"` is supported");
        }
        let texts = input_texts(request.inputs, "inputs")?;
        let truncate = request.truncate.unwrap_or(false);
        match state.engine {
            Engine::Dense(_) => {
                let embedded = embed_inputs(
                    state,
                    texts,
                    request.input_type,
                    truncate,
                    false,
                    Protocol::Tei,
                )
                .await?;
                Ok(embedded.vectors)
            }
            Engine::Multimodal(_) => {
                if texts.is_empty() {
                    return Err(ApiError::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "`inputs` cannot be empty",
                    ));
                }
                if texts.len() > state.max_inputs {
                    return Err(batch_too_large(texts.len(), state.max_inputs));
                }
                let inputs = multimodal_inputs_from_texts(state, texts, request.input_type);
                let vectors = state
                    .engine
                    .embed_multimodal(inputs)
                    .await
                    .map_err(|error| engine_error(state, error))?;
                Ok(vectors)
            }
            Engine::Sparse(_) => Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "this server serves sparse vectors; use /embed_sparse",
            )),
            Engine::Late(_) => Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "this server serves token vectors; send `{kind, role, value}` inputs",
            )),
            Engine::Transcribe(_) => Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "this server serves audio transcriptions; use /v1/audio/transcriptions or /transcribe",
            )),
        }
    }
    .await;
    match result {
        Ok(vectors) => Json(vectors).into_response(),
        Err(error) => error.render(Protocol::Tei),
    }
}

fn multimodal_inputs_from_texts(
    state: &AppState,
    texts: Vec<String>,
    input_type: Option<InputType>,
) -> Vec<MultimodalInput> {
    texts
        .into_iter()
        .map(|text| {
            let text = match state.prefix(input_type) {
                Some(prefix) => format!("{prefix}{text}"),
                None => text,
            };
            MultimodalInput {
                text: Some(text),
                ..MultimodalInput::default()
            }
        })
        .collect()
}

enum OpenAiEmbedded {
    Dense {
        vectors: Vec<Vec<f32>>,
        tokens: usize,
        base64: bool,
    },
    Sparse {
        vectors: Vec<SparseVector>,
        tokens: usize,
    },
}

async fn openai_embeddings(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: OpenAiRequest = parse_body(body, app.max_request_bytes)?;
        if let Some(model) = &request.model {
            if !state.serves_model(model) {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    format!(
                        "the model `{model}` is not served here; this server serves `{}`",
                        state.info.model_id
                    ),
                )
                .with_code("model_not_found"));
            }
        }
        if let Some(dimensions) = request.dimensions {
            if dimensions != state.info.dimension {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "`dimensions` {dimensions} is not supported; this model returns {}",
                        state.info.dimension
                    ),
                ));
            }
        }
        let base64 = match request.encoding_format.as_deref() {
            None | Some("float") => false,
            Some("base64") => true,
            Some(other) => {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    format!("`encoding_format` must be \"float\" or \"base64\", got \"{other}\""),
                ))
            }
        };
        let embedded = match state.engine {
            Engine::Dense(_) => {
                let texts = input_texts(request.input, "input")?;
                let Embedded { vectors, tokens } = embed_inputs(
                    state,
                    texts,
                    request.input_type,
                    false,
                    true,
                    Protocol::OpenAi,
                )
                .await?;
                OpenAiEmbedded::Dense {
                    vectors,
                    tokens,
                    base64,
                }
            }
            Engine::Multimodal(_) => {
                let inputs = openai_multimodal_inputs(state, request.input, request.input_type)?;
                let has_media = inputs_have_media(&inputs);
                let vectors = state
                    .engine
                    .embed_multimodal(inputs)
                    .await
                    .map_err(|error| engine_error(state, error))?;
                if has_media {
                    state.touch_media();
                }
                OpenAiEmbedded::Dense {
                    vectors,
                    tokens: 0,
                    base64,
                }
            }
            Engine::Late(_) => {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    "this server serves token vectors (late interaction); use /embed",
                ))
            }
            Engine::Transcribe(_) => {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    "this server serves audio transcriptions; use /v1/audio/transcriptions",
                ))
            }
            Engine::Sparse(_) => {
                if base64 {
                    return Err(ApiError::new(
                        StatusCode::BAD_REQUEST,
                        "`encoding_format: \"base64\"` is not supported for sparse embeddings; \
                         they are returned as `{index, value}` pairs",
                    ));
                }
                let texts = input_texts(request.input, "input")?;
                let Checked { texts, tokens } = checked_inputs_counting(
                    state,
                    texts,
                    request.input_type,
                    false,
                    true,
                    Protocol::OpenAi,
                )
                .await?;
                let vectors = state
                    .engine
                    .encode_sparse(texts)
                    .await
                    .map_err(|error| engine_error(state, error))?;
                OpenAiEmbedded::Sparse { vectors, tokens }
            }
        };
        Ok(embedded)
    }
    .await;
    match result {
        Ok(embedded) => {
            let (data, tokens) = match embedded {
                OpenAiEmbedded::Dense {
                    vectors,
                    tokens,
                    base64,
                } => {
                    let data: Vec<serde_json::Value> = vectors
                        .into_iter()
                        .enumerate()
                        .map(|(index, vector)| {
                            let embedding = if base64 {
                                let bytes: Vec<u8> =
                                    vector.iter().flat_map(|v| v.to_le_bytes()).collect();
                                json!(base64::engine::general_purpose::STANDARD.encode(bytes))
                            } else {
                                json!(vector)
                            };
                            json!({ "object": "embedding", "index": index, "embedding": embedding })
                        })
                        .collect();
                    (data, tokens)
                }
                OpenAiEmbedded::Sparse { vectors, tokens } => {
                    let data: Vec<serde_json::Value> = vectors
                        .into_iter()
                        .enumerate()
                        .map(|(index, vector)| {
                            let embedding: Vec<SparseValue> = vector
                                .indices()
                                .iter()
                                .zip(vector.values())
                                .map(|(&index, &value)| SparseValue { index, value })
                                .collect();
                            json!({ "object": "embedding", "index": index, "embedding": embedding })
                        })
                        .collect();
                    (data, tokens)
                }
            };
            Json(json!({
                "object": "list",
                "data": data,
                "model": state.info.model_id,
                "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
            }))
            .into_response()
        }
        Err(error) => error.render(Protocol::OpenAi),
    }
}

fn openai_multimodal_inputs(
    state: &AppState,
    value: serde_json::Value,
    input_type: Option<InputType>,
) -> std::result::Result<Vec<MultimodalInput>, ApiError> {
    let items: Vec<OpenAiItem> = match value {
        serde_json::Value::String(text) => vec![OpenAiItem::Text(text)],
        other => serde_json::from_value(other).map_err(|error| {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("`input` must be a string or an array of text/media items: {error}"),
            )
        })?,
    };
    if items.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "`input` cannot be empty",
        ));
    }
    if items.len() > state.max_inputs {
        return Err(batch_too_large(items.len(), state.max_inputs));
    }
    let mut inputs = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        let mut input = MultimodalInput::default();
        match item {
            OpenAiItem::Text(text) => {
                input.text = Some(match state.prefix(input_type) {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text,
                });
            }
            OpenAiItem::Spec(spec) => {
                let data = decode_media(&spec.data).map_err(|message| {
                    ApiError::new(StatusCode::BAD_REQUEST, format!("input {index}: {message}"))
                })?;
                match spec.kind.as_str() {
                    "image" => push_media(state, &mut input.images, Modality::Image, data, index)?,
                    "video" => push_media(state, &mut input.videos, Modality::Video, data, index)?,
                    "audio" => push_media(state, &mut input.audios, Modality::Audio, data, index)?,
                    "text" => {
                        let text = String::from_utf8(data.bytes).map_err(|_| {
                            ApiError::new(
                                StatusCode::BAD_REQUEST,
                                format!("input {index}: text data is not valid UTF-8"),
                            )
                        })?;
                        input.text = Some(match state.prefix(input_type) {
                            Some(prefix) => format!("{prefix}{text}"),
                            None => text,
                        });
                    }
                    other => {
                        return Err(ApiError::new(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            format!(
                                "input {index}: item type `{other}` is not one of text/image/video/audio"
                            ),
                        ))
                    }
                }
            }
        }
        inputs.push(input);
    }
    Ok(inputs)
}

fn push_media(
    state: &AppState,
    slot: &mut Vec<MediaBytes>,
    modality: Modality,
    media: MediaBytes,
    index: usize,
) -> std::result::Result<(), ApiError> {
    if !state.has_modality(modality) {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "input {index}: this engine does not accept {} inputs",
                modality.as_str()
            ),
        ));
    }
    slot.push(media);
    Ok(())
}

fn decode_media(data: &str) -> std::result::Result<MediaBytes, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(data.trim()))
        .map_err(|error| format!("media data is not valid base64: {error}"))?;
    if bytes.is_empty() {
        return Err("media data is empty".to_string());
    }
    Ok(MediaBytes { bytes, mime: None })
}

#[derive(Serialize)]
struct SparseValue {
    index: u32,
    value: f32,
}

async fn tei_embed_sparse(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: TeiRequest = parse_body(body, app.max_request_bytes)?;
        if request.prompt_name.is_some() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "`prompt_name` is not supported: send prefixed text or `input_type`",
            ));
        }
        if request
            .truncation_direction
            .as_deref()
            .is_some_and(|d| !d.eq_ignore_ascii_case("right"))
        {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "only `truncation_direction: \"right\"` is supported",
            ));
        }
        let texts = input_texts(request.inputs, "inputs")?;
        let truncate = request.truncate.unwrap_or(false);
        if !matches!(state.engine, Engine::Sparse(_)) {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "this server serves dense vectors; use /embed",
            ));
        }
        let texts =
            checked_inputs(state, texts, request.input_type, truncate, Protocol::Tei).await?;
        state
            .engine
            .encode_sparse(texts)
            .await
            .map_err(|error| engine_error(state, error))
    }
    .await;
    match result {
        Ok(vectors) => Json(
            vectors
                .iter()
                .map(|vector| {
                    vector
                        .indices()
                        .iter()
                        .zip(vector.values())
                        .map(|(&index, &value)| SparseValue { index, value })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        )
        .into_response(),
        Err(error) => error.render(Protocol::Tei),
    }
}

async fn embed_multimodal(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: MultimodalRequest = parse_body(body, app.max_request_bytes)?;
        if request.normalize == Some(false) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "`normalize: false` is not supported: embeddings are always unit length",
            ));
        }
        if request.inputs.is_empty() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "`inputs` cannot be empty",
            ));
        }
        if request.inputs.len() > state.max_inputs {
            return Err(batch_too_large(request.inputs.len(), state.max_inputs));
        }
        let prefix = state.prefix(request.input_type).map(str::to_string);
        let mut total_bytes = 0usize;
        let mut inputs = Vec::with_capacity(request.inputs.len());
        for (index, item) in request.inputs.into_iter().enumerate() {
            let mut input = MultimodalInput::default();
            if let Some(text) = item.text {
                input.text = Some(match &prefix {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text,
                });
            }
            for (kind, slot, list) in [
                ("image", &mut input.images, item.images),
                ("video", &mut input.videos, item.videos),
                ("audio", &mut input.audios, item.audios),
            ] {
                if list.is_empty() {
                    continue;
                }
                let mut decoded = Vec::with_capacity(list.len());
                for data in list {
                    let media = decode_media(&data).map_err(|message| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            format!("input {index}: {message}"),
                        )
                    })?;
                    total_bytes += media.bytes.len();
                    decoded.push(media);
                }
                let modality = match kind {
                    "image" => Modality::Image,
                    "video" => Modality::Video,
                    _ => Modality::Audio,
                };
                if !state.has_modality(modality) {
                    return Err(ApiError::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!(
                            "input {index}: this engine does not accept {kind} inputs"
                        ),
                    ));
                }
                slot.extend(decoded);
            }
            if input.text.is_none()
                && input.images.is_empty()
                && input.videos.is_empty()
                && input.audios.is_empty()
            {
                return Err(ApiError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("input {index} has no text and no media"),
                ));
            }
            inputs.push(input);
        }
        if total_bytes > state.max_request_bytes {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "decoded media is {total_bytes} bytes, over the {}-byte limit (--max-request-bytes)",
                    state.max_request_bytes
                ),
            ));
        }
        let has_media = inputs_have_media(&inputs);
        let vectors = state
            .engine
            .embed_multimodal(inputs)
            .await
            .map_err(|error| engine_error(state, error))?;
        if has_media {
            state.touch_media();
        }
        Ok(json!({
            "embeddings": vectors,
            "model": state.info.model_id,
            "dimensions": state.info.dimension,
        }))
    }
    .await;
    match result {
        Ok(body) => Json(body).into_response(),
        Err(error) => error.render(Protocol::Tei),
    }
}

#[derive(Deserialize)]
struct LateItem {
    kind: String,
    role: String,
    value: String,
}

#[derive(Deserialize)]
struct LateRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    inputs: Vec<LateItem>,
}

async fn late_embed(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: LateRequest = parse_body(body, app.max_request_bytes)?;
        if let Some(model) = &request.model {
            if !state.serves_model(model) {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "the model `{model}` is not served here; this server serves `{}`",
                        state.info.model_id
                    ),
                ));
            }
        }
        if let Some(dimensions) = request.dimensions {
            if dimensions != state.info.dimension {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "`dimensions` {dimensions} is not supported; this model returns {}",
                        state.info.dimension
                    ),
                ));
            }
        }
        if request.inputs.is_empty() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "`inputs` cannot be empty",
            ));
        }
        if request.inputs.len() > state.max_inputs {
            return Err(batch_too_large(request.inputs.len(), state.max_inputs));
        }
        let invalid = |message: String| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, message);
        let count = request.inputs.len();
        let mut groups: [(Task, Vec<usize>, Vec<String>); 2] = [
            (Task::Query, Vec::new(), Vec::new()),
            (Task::Document, Vec::new(), Vec::new()),
        ];
        for (index, item) in request.inputs.into_iter().enumerate() {
            if !matches!(item.kind.as_str(), "text" | "caption") {
                return Err(invalid(format!(
                    "input {index}: kind `{}` is not supported; this text encoder accepts \
                     `text` and `caption`",
                    item.kind
                )));
            }
            let group = match item.role.as_str() {
                "query" => &mut groups[0],
                "document" => &mut groups[1],
                other => {
                    return Err(invalid(format!(
                        "input {index}: role `{other}` must be `query` or `document`"
                    )))
                }
            };
            group.1.push(index);
            group.2.push(item.value);
        }
        let mut embeddings: Vec<MultiVector> = vec![Vec::new(); count];
        for (task, indices, texts) in groups {
            if texts.is_empty() {
                continue;
            }
            let vectors = state
                .engine
                .encode_late(texts, task)
                .await
                .map_err(|error| engine_error(state, error))?;
            for (index, vector) in indices.into_iter().zip(vectors) {
                embeddings[index] = vector;
            }
        }
        Ok(json!({
            "model": state.info.model_id,
            "dimensions": state.info.dimension,
            "embeddings": embeddings,
        }))
    }
    .await;
    match result {
        Ok(body) => Json(body).into_response(),
        Err(error) => error.render(Protocol::Tei),
    }
}

#[derive(Deserialize)]
struct TranscribeJsonRequest {
    audio: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
}

async fn transcribe_json(
    State(app): State<BodyLimited>,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let request: TranscribeJsonRequest = parse_body(body, app.max_request_bytes)?;
        if let Some(model) = &request.model {
            if !state.serves_model(model) {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    format!(
                        "the model `{model}` is not served here; this server serves `{}`",
                        state.info.model_id
                    ),
                )
                .with_code("model_not_found"));
            }
        }
        let media = decode_media(&request.audio)
            .map_err(|message| ApiError::new(StatusCode::BAD_REQUEST, message))?;
        let out = state
            .engine
            .transcribe_audio(TranscribeRequest {
                audio: media.bytes,
                language: request.language,
                prompt: request.prompt,
                temperature: request.temperature,
            })
            .await
            .map_err(|error| engine_error(state, error))?;
        let segments: Vec<serde_json::Value> = out
            .segments
            .iter()
            .enumerate()
            .map(|(id, seg)| {
                json!({
                    "id": id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                })
            })
            .collect();
        Ok(json!({
            "model": state.info.model_id,
            "text": out.text,
            "language": out.language,
            "duration": out.duration,
            "segments": segments,
        }))
    }
    .await;
    match result {
        Ok(body) => Json(body).into_response(),
        Err(error) => error.render(Protocol::Tei),
    }
}

async fn openai_audio_transcriptions(
    State(app): State<BodyLimited>,
    mut multipart: Multipart,
) -> Response {
    let state = &app.state;
    let _busy = state.busy();
    let result = async {
        let mut audio: Option<Vec<u8>> = None;
        let mut model: Option<String> = None;
        let mut language: Option<String> = None;
        let mut prompt: Option<String> = None;
        let mut response_format = "json".to_string();
        let mut temperature: Option<f32> = None;

        while let Some(field) = multipart.next_field().await.map_err(|error| {
            ApiError::new(StatusCode::BAD_REQUEST, format!("multipart: {error}"))
        })? {
            let name = field.name().unwrap_or("").to_string();
            match name.as_str() {
                "file" => {
                    let bytes = field.bytes().await.map_err(|error| {
                        ApiError::new(StatusCode::BAD_REQUEST, format!("audio file read: {error}"))
                    })?;
                    audio = Some(bytes.to_vec());
                }
                "model" => {
                    let text = field.text().await.map_err(|error| {
                        ApiError::new(StatusCode::BAD_REQUEST, format!("model field: {error}"))
                    })?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        model = Some(trimmed.to_string());
                    }
                }
                "language" => {
                    let text = field.text().await.map_err(|error| {
                        ApiError::new(StatusCode::BAD_REQUEST, format!("language field: {error}"))
                    })?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        language = Some(trimmed.to_string());
                    }
                }
                "prompt" => {
                    let text = field.text().await.map_err(|error| {
                        ApiError::new(StatusCode::BAD_REQUEST, format!("prompt field: {error}"))
                    })?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        prompt = Some(trimmed.to_string());
                    }
                }
                "response_format" => {
                    let text = field.text().await.map_err(|error| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            format!("response_format field: {error}"),
                        )
                    })?;
                    let trimmed = text.trim().to_ascii_lowercase();
                    if !trimmed.is_empty() {
                        response_format = trimmed;
                    }
                }
                "temperature" => {
                    let text = field.text().await.map_err(|error| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            format!("temperature field: {error}"),
                        )
                    })?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        let parsed = trimmed.parse::<f32>().map_err(|_| {
                            ApiError::new(
                                StatusCode::BAD_REQUEST,
                                format!("invalid temperature {trimmed:?}"),
                            )
                        })?;
                        temperature = Some(parsed);
                    }
                }
                _ => {
                    let _ = field.bytes().await;
                }
            }
        }

        if let Some(requested_model) = &model {
            if !state.serves_model(requested_model) {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    format!(
                        "the model `{requested_model}` is not served here; this server serves `{}`",
                        state.info.model_id
                    ),
                )
                .with_code("model_not_found"));
            }
        }

        let audio = audio.filter(|bytes| !bytes.is_empty()).ok_or_else(|| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "missing required multipart field `file`",
            )
        })?;

        let out = state
            .engine
            .transcribe_audio(TranscribeRequest {
                audio,
                language,
                prompt,
                temperature,
            })
            .await
            .map_err(|error| engine_error(state, error))?;

        match response_format.as_str() {
            "text" => Ok((
                [(
                    axum::http::header::CONTENT_TYPE,
                    "text/plain; charset=utf-8",
                )],
                out.text,
            )
                .into_response()),
            "verbose_json" => {
                let segments: Vec<serde_json::Value> = out
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(id, seg)| {
                        json!({
                            "id": id,
                            "start": seg.start,
                            "end": seg.end,
                            "text": seg.text,
                        })
                    })
                    .collect();
                Ok(Json(json!({
                    "task": "transcribe",
                    "language": out.language,
                    "duration": out.duration,
                    "text": out.text,
                    "segments": segments,
                }))
                .into_response())
            }
            "json" => Ok(Json(json!({
                "text": out.text,
                "language": out.language,
                "duration": out.duration,
                "usage": {
                    "type": "duration",
                    "seconds": out.duration,
                },
            }))
            .into_response()),
            other => Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                format!(
                    "unsupported response_format {other:?}: expected json, verbose_json, or text"
                ),
            )),
        }
    }
    .await;
    match result {
        Ok(response) => response,
        Err(error) => error.render(Protocol::OpenAi),
    }
}

fn inputs_have_media(inputs: &[MultimodalInput]) -> bool {
    inputs
        .iter()
        .any(|i| !i.images.is_empty() || !i.videos.is_empty() || !i.audios.is_empty())
}

fn engine_error(state: &AppState, error: InlError) -> ApiError {
    match error {
        InlError::InvalidInput(_) => {
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, error.to_string())
        }
        InlError::Timeout(_) => {
            state.set_status(STATUS_STOPPING);
            state.wedged.notify_one();
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("{error}; the server is shutting down"),
            )
        }
        other => ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
    }
}

pub struct ServerHandle {
    url: String,
    state: Arc<AppState>,
    state_dir: PathBuf,
    stop: Arc<tokio::sync::Notify>,
    join: tokio::task::JoinHandle<Result<StopReason>>,
}

impl ServerHandle {
    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn health(&self) -> Health {
        self.state.snapshot()
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    pub async fn stop(self) -> Result<StopReason> {
        self.stop.notify_one();
        self.join.await.map_err(join_error)?
    }

    pub async fn run_until<F>(self, stop: F) -> Result<StopReason>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let ServerHandle {
            stop: notify, join, ..
        } = self;
        let mut join = join;
        tokio::select! {
            result = &mut join => result.map_err(join_error)?,
            () = stop => {
                notify.notify_one();
                join.await.map_err(join_error)?
            }
        }
    }

    pub async fn wait(self) -> Result<StopReason> {
        self.join.await.map_err(join_error)?
    }
}

fn join_error(error: tokio::task::JoinError) -> InlError {
    InlError::Other(format!("serve task failed: {error}"))
}

fn http_error(error: reqwest::Error) -> InlError {
    InlError::Other(format!("http request failed: {error}"))
}

#[allow(clippy::large_enum_variant)]
pub enum Daemon {
    Serving(ServerHandle),
    Adopted { health: Health, state_dir: PathBuf },
}

impl Daemon {
    pub async fn spawn(engine: Engine, options: ServeOptions) -> Result<Daemon> {
        let state_dir = options.state_dir.clone();
        match start_engine(engine, options).await? {
            Started::Adopted(health) => Ok(Daemon::Adopted { health, state_dir }),
            Started::Serving(server) => {
                let url = server.url();
                let state = Arc::clone(&server.state);
                let stop = Arc::new(tokio::sync::Notify::new());
                let trigger = Arc::clone(&stop);
                let join = tokio::spawn(async move {
                    server
                        .run_until(async move { trigger.notified().await })
                        .await
                });
                Ok(Daemon::Serving(ServerHandle {
                    url,
                    state,
                    state_dir,
                    stop,
                    join,
                }))
            }
        }
    }

    pub fn url(&self) -> String {
        match self {
            Self::Serving(handle) => handle.url().to_string(),
            Self::Adopted { health, .. } => health.url.clone(),
        }
    }

    pub fn health(&self) -> Health {
        match self {
            Self::Serving(handle) => handle.health(),
            Self::Adopted { health, .. } => health.clone(),
        }
    }

    pub fn state_dir(&self) -> &Path {
        match self {
            Self::Serving(handle) => handle.state_dir(),
            Self::Adopted { state_dir, .. } => state_dir,
        }
    }

    pub async fn stop(self) -> Result<StopReason> {
        match self {
            Self::Serving(handle) => handle.stop().await,
            Self::Adopted { health, state_dir } => {
                if let Some(client) = DaemonClient::discover(&state_dir, &health.instance) {
                    client.stop().await?;
                }
                Ok(StopReason::Signal)
            }
        }
    }

    pub async fn wait(self) -> Result<StopReason> {
        match self {
            Self::Serving(handle) => handle.wait().await,
            Self::Adopted { health, state_dir } => loop {
                let client =
                    DaemonClient::discover(&state_dir, &health.instance).ok_or_else(|| {
                        InlError::Other("the served instance disappeared".to_string())
                    })?;
                if client.probe().await.is_none() {
                    return Ok(StopReason::Signal);
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            },
        }
    }
}

pub struct DaemonClient {
    url: String,
    instance: Option<String>,
    client: reqwest::Client,
}

impl DaemonClient {
    pub fn discover(state_dir: &Path, instance: &str) -> Option<Self> {
        let mut client = Self::from_state_dir(state_dir)?;
        client.instance = Some(instance.to_string());
        Some(client)
    }

    pub fn from_state_dir(state_dir: &Path) -> Option<Self> {
        let port: u16 = std::fs::read_to_string(state_dir.join("port"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let host = std::fs::read_to_string(state_dir.join("host"))
            .map(|h| h.trim().to_string())
            .unwrap_or_else(|_| "127.0.0.1".to_string());
        let ip = parse_loopback_host(&host).ok()?;
        let url = base_url(SocketAddr::new(ip, port));
        Some(Self {
            url,
            instance: None,
            client: loopback_client(Duration::from_secs(2))?,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub async fn health(&self) -> Option<Health> {
        let health: Health = self
            .client
            .get(format!("{}/health", self.url))
            .send()
            .await
            .ok()?
            .json()
            .await
            .ok()?;
        match &self.instance {
            Some(wanted) => (&health.instance == wanted).then_some(health),
            None => Some(health),
        }
    }

    pub async fn probe(&self) -> Option<Health> {
        self.health().await.filter(Health::is_ready)
    }

    pub async fn wait_ready(&self, timeout: Duration) -> Result<Health> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(health) = self.probe().await {
                return Ok(health);
            }
            if Instant::now() >= deadline {
                return Err(InlError::Timeout(format!(
                    "{} did not become ready within {}s",
                    self.url,
                    timeout.as_secs()
                )));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    pub async fn stop(&self) -> Result<()> {
        let response = self
            .client
            .post(format!("{}/admin/shutdown", self.url))
            .json(&json!({}))
            .send()
            .await
            .map_err(http_error)?;
        if !response.status().is_success() {
            return Err(InlError::Other(format!(
                "{} refused shutdown: {}",
                self.url,
                response.status()
            )));
        }
        Ok(())
    }

    pub async fn unload(&self) -> Result<bool> {
        let response = self
            .client
            .post(format!("{}/admin/unload", self.url))
            .json(&json!({}))
            .send()
            .await
            .map_err(http_error)?;
        if !response.status().is_success() {
            return Err(InlError::Other(format!(
                "{} refused unload: {}",
                self.url,
                response.status()
            )));
        }
        let body: serde_json::Value = response.json().await.map_err(http_error)?;
        Ok(body["unloaded"].as_bool().unwrap_or(false))
    }

    pub async fn unload_media(&self) -> Result<bool> {
        let response = self
            .client
            .post(format!("{}/admin/unload-media", self.url))
            .json(&json!({}))
            .send()
            .await
            .map_err(http_error)?;
        if !response.status().is_success() {
            return Err(InlError::Other(format!(
                "{} refused unload-media: {}",
                self.url,
                response.status()
            )));
        }
        let body: serde_json::Value = response.json().await.map_err(http_error)?;
        Ok(body["unloaded"].as_bool().unwrap_or(false))
    }
}
