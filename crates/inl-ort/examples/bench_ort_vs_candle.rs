//! Candle vs ONNX Runtime sparse encoding: throughput, peak RSS, parity.
//!
//! Run one engine per process so peak RSS is its own:
//!
//! ```text
//! cargo run --release -p inl-ort --example bench_ort_vs_candle -- \
//!     --engine candle|ort-fp32|ort-int8|ort-fp16 [--model-dir DIR] \
//!     [--set short|long] [--n N] [--threads N] [--max-batch-tokens N] [--write-ref F | --ref F]
//! ```
//!
//! `--write-ref` stores the vectors, `--ref` scores this run against them
//! (mean cosine, mean top-64 overlap). Prints one JSON object.

use inl_ort::{OrtDevice, OrtPrecision, OrtSparseEncoder, OrtSparseOptions};
use inl_sparse::{SparseEncoder, SparseOptions, SparseVector};
use std::time::Instant;

const SEEDS_SHORT: [&str; 6] = [
    "삼성전자는 2025년 반도체 부문에서 영업이익 개선을 발표했다.",
    "계약 해지의 효력은 의사표시가 도달한 때 발생한다.",
    "The committee reviews the quarterly budget next week.",
    "Net revenue increased 12% year over year to $4.2 billion.",
    "임차인은 계약 만료 6개월 전부터 갱신을 요구할 수 있다.",
    "Our results could be affected by supply chain disruptions.",
];

const SEEDS_LONG: [&str; 3] = [
    "Item 1A. Risk Factors. Our business, financial condition and results of operations could be materially and adversely affected by supply chain disruptions, inflationary pressures, and changes in interest rates. We depend on a limited number of suppliers for certain key components, and any interruption could delay product shipments and harm our revenue. ",
    "제1조(목적) 이 계약은 갑과 을 사이의 소프트웨어 공급 및 유지보수에 관한 권리와 의무를 정함을 목적으로 한다. 갑은 을에게 계약기간 동안 제품을 제공하고 을은 그 대가로 약정한 금액을 지급한다. 계약의 해지는 서면으로 통지하여야 하며 통지가 도달한 때 효력이 발생한다. ",
    "Management's Discussion and Analysis. Revenue for fiscal 2025 grew on strong data center demand, partially offset by weaker consumer sales. Gross margin expanded as product mix shifted toward higher-value accelerators, while operating expenses rose with continued investment in research and development. ",
];

fn corpus(set: &str, n: usize) -> Vec<String> {
    (0..n)
        .map(|i| match set {
            "short" => format!("{} (#{i})", SEEDS_SHORT[i % SEEDS_SHORT.len()]),
            _ => format!(
                "{}(#{i})",
                SEEDS_LONG[i % SEEDS_LONG.len()].repeat(4 + i % 3)
            ),
        })
        .collect()
}

fn peak_rss_mb() -> f64 {
    #[cfg(unix)]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let raw = usage.ru_maxrss as f64;
        if cfg!(target_os = "macos") {
            raw / 1048576.0
        } else {
            raw / 1024.0
        }
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}

fn cosine(a: &SparseVector, b: &SparseVector) -> f64 {
    f64::from(a.dot(b)) / (f64::from(a.dot(a)).sqrt() * f64::from(b.dot(b)).sqrt())
}

fn top64(v: &SparseVector) -> std::collections::HashSet<u32> {
    let mut pairs: Vec<(u32, f32)> = v
        .indices()
        .iter()
        .copied()
        .zip(v.values().iter().copied())
        .collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1));
    pairs.into_iter().take(64).map(|p| p.0).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut engine, mut dir, mut set, mut n, mut threads) = (
        "candle".to_string(),
        String::new(),
        "short".to_string(),
        64usize,
        None::<usize>,
    );
    let mut max_batch_tokens = None::<usize>;
    let (mut write_ref, mut read_ref) = (None::<String>, None::<String>);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .unwrap_or_else(|| panic!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--engine" => engine = value(),
            "--model-dir" => dir = value(),
            "--set" => set = value(),
            "--n" => n = value().parse().unwrap(),
            "--max-batch-tokens" => max_batch_tokens = Some(value().parse().unwrap()),
            "--threads" => threads = Some(value().parse().unwrap()),
            "--write-ref" => write_ref = Some(value()),
            "--ref" => read_ref = Some(value()),
            other => panic!("unknown flag {other}"),
        }
    }
    let texts = corpus(&set, n);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (vectors, warm_ms, run_ms) = runtime.block_on(async {
        if engine == "candle" {
            let encoder = SparseEncoder::new(SparseOptions {
                device: Some("cpu".into()),
                dtype: Some("f32".into()),
                ..SparseOptions::default()
            })
            .unwrap();
            let t = Instant::now();
            encoder.encode(&texts[..2.min(texts.len())]).await.unwrap();
            let warm = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let out = encoder.encode(&texts).await.unwrap();
            (out, warm, t.elapsed().as_secs_f64() * 1e3)
        } else {
            let precision = OrtPrecision::parse(Some(engine.trim_start_matches("ort-"))).unwrap();
            let mut options = OrtSparseOptions::default()
                .with_id(dir.clone())
                .with_device(OrtDevice::Cpu)
                .with_precision(precision);
            options.intra_threads = threads;
            if let Some(tokens) = max_batch_tokens {
                options.max_batch_tokens = tokens;
            }
            let encoder = OrtSparseEncoder::new(options).unwrap();
            let t = Instant::now();
            encoder
                .encode_passages(&texts[..2.min(texts.len())])
                .await
                .unwrap();
            let warm = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let out = encoder.encode_passages(&texts).await.unwrap();
            (out, warm, t.elapsed().as_secs_f64() * 1e3)
        }
    });
    if let Some(path) = write_ref {
        std::fs::write(
            path,
            serde_json::to_vec(
                &vectors
                    .iter()
                    .map(|v| (v.indices().to_vec(), v.values().to_vec()))
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let parity = read_ref.map(|path| {
        let raw: Vec<(Vec<u32>, Vec<f32>)> =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let refs: Vec<SparseVector> = raw
            .into_iter()
            .map(|(i, v)| SparseVector::new(i, v).unwrap())
            .collect();
        let cos = vectors
            .iter()
            .zip(&refs)
            .map(|(a, b)| cosine(a, b))
            .sum::<f64>()
            / refs.len() as f64;
        let overlap = vectors
            .iter()
            .zip(&refs)
            .map(|(a, b)| {
                top64(a).intersection(&top64(b)).count() as f64 / top64(b).len().max(1) as f64
            })
            .sum::<f64>()
            / refs.len() as f64;
        (cos, overlap)
    });
    println!(
        "{}",
        serde_json::json!({
            "engine": engine, "set": set, "n": n,
            "warmup_ms": warm_ms, "total_ms": run_ms,
            "chunks_per_s": n as f64 / (run_ms / 1e3),
            "ms_per_chunk": run_ms / n as f64,
            "peak_rss_mb": peak_rss_mb(),
            "mean_cosine_vs_ref": parity.map(|p| p.0),
            "mean_top64_overlap_vs_ref": parity.map(|p| p.1),
        })
    );
}
