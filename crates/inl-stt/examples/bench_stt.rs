use inl_core::attention::AttentionRequest;
use inl_core::device::{DeviceSpec, DtypeSpec};
use inl_stt::{
    SttOptions, TranscribeEngine, TranscribeRequest, WhisperTranscriber, DEFAULT_STT_MODEL,
};
use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "ort")]
use inl_stt::{OrtSttDevice, OrtSttOptions, OrtSttPrecision, OrtWhisperTranscriber};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let audio_path = PathBuf::from(parse_arg(&args, "--audio").ok_or("pass --audio <path.wav>")?);
    let audio = std::fs::read(&audio_path)?;
    let model = parse_arg(&args, "--model").unwrap_or_else(|| DEFAULT_STT_MODEL.to_string());
    let device = parse_arg(&args, "--device").unwrap_or_else(|| "auto".to_string());
    let dtype = parse_arg(&args, "--dtype");
    let language = parse_arg(&args, "--language");
    let attention = parse_arg(&args, "--attention");
    let runs: usize = parse_arg(&args, "--runs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let use_ort = has_flag(&args, "--ort");

    let engine: Box<dyn TranscribeEngine> = if use_ort {
        #[cfg(feature = "ort")]
        {
            let opts = OrtSttOptions {
                id: model.clone(),
                device: OrtSttDevice::parse(Some(&device))?,
                precision: OrtSttPrecision::parse(dtype.as_deref())?,
                ..OrtSttOptions::default()
            };
            Box::new(OrtWhisperTranscriber::new(opts)?)
        }
        #[cfg(not(feature = "ort"))]
        {
            return Err("rebuild with --features ort to benchmark ORT backend".into());
        }
    } else {
        let opts = SttOptions {
            id: model.clone(),
            device: DeviceSpec::parse(Some(&device))?,
            dtype: DtypeSpec::parse(dtype.as_deref())?,
            attention: AttentionRequest::parse(attention.as_deref())?,
            ..SttOptions::default()
        };
        Box::new(WhisperTranscriber::new(opts)?)
    };

    let t_load = Instant::now();
    let info = engine.load().await?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let req = TranscribeRequest {
        audio,
        language,
        prompt: None,
        temperature: None,
    };

    let t_warm = Instant::now();
    let warm = engine.transcribe(req.clone()).await?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    let mut times_ms = Vec::with_capacity(runs);
    let mut last = warm;
    for _ in 0..runs {
        let t = Instant::now();
        last = engine.transcribe(req.clone()).await?;
        times_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = times_ms[times_ms.len() / 2];
    let rtf = if last.duration > 0.0 {
        (p50 / 1000.0) / last.duration
    } else {
        0.0
    };
    let speed_x = if rtf > 0.0 { 1.0 / rtf } else { 0.0 };

    println!(
        "backend={} device={} dtype={} attn={} load_ms={:.1} first_ms={:.1} p50_ms={:.1} dur_s={:.2} rtf={:.4} speed={:.1}x lang={:?} text={:?}",
        if use_ort { "ort" } else { "candle" },
        info.device,
        info.dtype,
        info.attention,
        load_ms,
        warm_ms,
        p50,
        last.duration,
        rtf,
        speed_x,
        last.language,
        last.text
    );
    Ok(())
}
