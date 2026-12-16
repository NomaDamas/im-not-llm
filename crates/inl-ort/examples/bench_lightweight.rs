use inl_core::{DenseEngine, MediaBytes, MultimodalEngine, MultimodalInput};
use inl_ort::{
    OrtDenseEmbedder, OrtDevice, OrtGemma2Options, OrtMultimodalEmbedder, OrtPrecision,
    OrtSparseEncoder, OrtSparseOptions,
};
use inl_sparse::{SparseEncoder, SparseEngine, SparseOptions, SparseVector};
use inl_text::{DeviceSpec, DtypeSpec, TextEmbedder, TextOptions};
use inl_vision::{MultimodalEmbedder, MultimodalOptions};
use std::collections::HashSet;
use std::time::Instant;

const QUERIES: [&str; 8] = [
    "반도체 HBM 영업이익 전망",
    "민법 계약 해지 소급효 요건",
    "클라우드 인프라 AI 가속기 매출 성장",
    "임대차 계약 갱신 요구 기간",
    "supply chain risk factors and revenue impact",
    "quarterly budget review and operating expenses",
    "data center accelerator gross margin expansion",
    "software maintenance agreement termination notice",
];

const PASSAGES: [&str; 24] = [
    "삼성전자는 2025년 반도체 부문에서 영업이익 개선을 발표했으며 HBM3E 수요 증가가 실적 반등의 핵심 요인이라고 밝혔다.",
    "SK하이닉스는 고대역폭메모리 생산 능력을 확대하고 차세대 AI 서버용 메모리 출하량을 전년 대비 두 배 이상 늘렸다.",
    "계약 해지의 효력은 상대방에 대한 의사표시가 도달한 때 발생하며, 민법 제543조 및 제548조에 따라 원상회복 의무와 소급효가 인정된다.",
    "채무불이행으로 인한 법정해제는 상당한 기간을 정하여 이행을 최고한 후 그 기간 내에 이행하지 아니한 때에 행사할 수 있다.",
    "2026년 1분기 클라우드 인프라 매출이 전년 대비 28% 성장했으며 AI 가속기 투자 확대가 감가상각비 증가와 수익성에 영향을 주었다.",
    "임차인은 임대차기간이 끝나기 6개월 전부터 2개월 전까지의 기간에 계약갱신을 요구할 수 있으며 임대인은 정당한 사유 없이 거절하지 못한다.",
    "전월세 전환율 산정 기준과 보증금 증액 상한 5% 규정은 주택임대차보호법상 임차인의 주거 안정을 보장하기 위해 마련되었다.",
    "제1조(목적) 이 계약은 갑과 을 사이의 소프트웨어 공급 및 유지보수에 관한 권리와 의무를 정함을 목적으로 하며 해지는 서면 통지 도달 시 효력이 발생한다.",
    "Item 1A. Risk Factors. Our business, financial condition and results of operations could be materially and adversely affected by supply chain disruptions, inflationary pressures, and changes in interest rates.",
    "We depend on a limited number of foundry and packaging suppliers for key semiconductor components, and any interruption could delay product shipments and materially harm quarterly revenue.",
    "Management's Discussion and Analysis. Revenue for fiscal 2025 grew 19% year over year on strong data center accelerator demand, while gross margin expanded 240 basis points.",
    "The finance committee reviews the quarterly operating budget next week, focusing on cloud compute spend, R&D headcount, and capital expenditure allocation.",
    "Software maintenance agreements require thirty days written termination notice delivered to the counterparty's registered legal address before renewal.",
    "Operating expenses rose 11% sequentially due to expanded research and development investment in next-generation neural inference compilers.",
    "국내 전력망 확충 지연으로 신규 데이터센터 인허가 일정이 조정되면서 수도권 외곽 지역으로의 분산 투자가 가속화되고 있다.",
    "개인정보보호법상 수집 목적을 달성한 개인정보는 지체 없이 파기해야 하며 법령상 보존 의무가 있는 경우 별도 분리 보관한다.",
    "분산 데이터베이스의 합의 알고리즘은 네트워크 파티션 상황에서도 일관성과 가용성 사이의 트레이드오프를 제어하도록 설계된다.",
    "On-device quantized embedding models reduce memory footprint by 4x to 6x, enabling local semantic search on 8 GB laptops without cloud round-trips.",
    "Hybrid retrieval combining dense multilingual embeddings with learned sparse SPLADE lexical expansion improves recall on exact legal and financial identifiers.",
    "Quarterly earnings guidance incorporates foreign exchange hedging impacts, seasonal enterprise renewal cycles, and hardware depreciation schedules.",
    "특허권 침해 금지 가처분 신청에서는 피보전권리의 소명과 회복하기 어려운 손해를 방지할 보전의 필요성이 함께 심리된다.",
    "모바일 및 데스크톱 로컬 검색 엔진에서는 텍스트 인덱싱 중 비전 및 오디오 인코더 가중치를 메모리에 상주시킬 필요가 없다.",
    "Vector quantization with weight-only 8-bit or 4-bit storage preserves activation precision while cutting memory bandwidth pressure on CPU.",
    "Long-context sliding window attention bounds KV cache growth while periodic global attention layers preserve document-level semantic coherence.",
];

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

fn current_rss_mb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok();
        out.and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
            .unwrap_or(0.0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        peak_rss_mb()
    }
}

fn dense_cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum();
    let na: f64 = a
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = b
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    dot / (na * nb + 1e-12)
}

fn sparse_cosine(a: &SparseVector, b: &SparseVector) -> f64 {
    f64::from(a.dot(b)) / (f64::from(a.dot(a)).sqrt() * f64::from(b.dot(b)).sqrt() + 1e-12)
}

fn sparse_top_k(v: &SparseVector, k: usize) -> HashSet<u32> {
    let mut pairs: Vec<(u32, f32)> = v
        .indices()
        .iter()
        .copied()
        .zip(v.values().iter().copied())
        .collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1));
    pairs.into_iter().take(k).map(|p| p.0).collect()
}

fn sparse_jaccard(a: &SparseVector, b: &SparseVector) -> f64 {
    let sa: HashSet<u32> = a.indices().iter().copied().collect();
    let sb: HashSet<u32> = b.indices().iter().copied().collect();
    let inter = sa.intersection(&sb).count() as f64;
    let union = sa.union(&sb).count().max(1) as f64;
    inter / union
}

fn ndcg_at_5_agreement(ref_scores: &[Vec<f64>], got_scores: &[Vec<f64>]) -> (f64, f64) {
    let mut ndcgs = Vec::new();
    let mut top1_matches = 0usize;
    for (r, g) in ref_scores.iter().zip(got_scores) {
        let mut ref_order: Vec<usize> = (0..r.len()).collect();
        ref_order.sort_by(|&i, &j| r[j].total_cmp(&r[i]));
        let mut got_order: Vec<usize> = (0..g.len()).collect();
        got_order.sort_by(|&i, &j| g[j].total_cmp(&g[i]));
        if ref_order[0] == got_order[0] {
            top1_matches += 1;
        }
        let mut rel = vec![0.0f64; r.len()];
        for (rank, &doc) in ref_order.iter().take(5).enumerate() {
            rel[doc] = (5 - rank) as f64;
        }
        let dcg = |order: &[usize]| -> f64 {
            order
                .iter()
                .take(5)
                .enumerate()
                .map(|(rank, &doc)| (2.0f64.powf(rel[doc]) - 1.0) / ((rank + 2) as f64).log2())
                .sum()
        };
        let idcg = dcg(&ref_order).max(1e-12);
        ndcgs.push(dcg(&got_order) / idcg);
    }
    let mean_ndcg = ndcgs.iter().sum::<f64>() / ndcgs.len().max(1) as f64;
    let top1 = top1_matches as f64 / ref_scores.len().max(1) as f64;
    (mean_ndcg, top1)
}

fn eg2_queries() -> Vec<String> {
    QUERIES
        .iter()
        .map(|q| format!("task: search result | query: {q}"))
        .collect()
}

fn eg2_passages() -> Vec<String> {
    PASSAGES
        .iter()
        .map(|p| format!("title: none | text: {p}"))
        .collect()
}

async fn run_dense(
    engine: &dyn DenseEngine,
    queries: &[String],
    passages: &[String],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, f64, f64, f64) {
    let t_load = Instant::now();
    engine.load().await.unwrap();
    let _ = engine.embed(vec![queries[0].clone()]).await.unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let t_q = Instant::now();
    let mut q_vecs = Vec::with_capacity(queries.len());
    for q in queries {
        q_vecs.push(engine.embed(vec![q.clone()]).await.unwrap().remove(0));
    }
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3 / queries.len() as f64;

    let t_p = Instant::now();
    let p_vecs = engine.embed(passages.to_vec()).await.unwrap();
    let p_sec = t_p.elapsed().as_secs_f64();
    let chunks_per_s = passages.len() as f64 / p_sec;
    (q_vecs, p_vecs, load_ms, q_ms, chunks_per_s)
}

struct SparseRun {
    q_vecs: Vec<SparseVector>,
    p_vecs: Vec<SparseVector>,
    load_ms: f64,
    q_ms: f64,
    chunks_per_s: f64,
    load_peak_rss_mb: f64,
    load_rss_mb: f64,
    query_peak_rss_mb: f64,
}

async fn run_sparse(
    engine: &dyn SparseEngine,
    queries: &[String],
    passages: &[String],
) -> SparseRun {
    let q_in: Vec<String> = queries.iter().map(|q| format!("[Q] {q}")).collect();
    let p_in: Vec<String> = passages.iter().map(|p| format!("[D] {p}")).collect();
    let t_load = Instant::now();
    engine.load().await.unwrap();
    let load_peak_rss_mb = peak_rss_mb();
    let load_rss_mb = current_rss_mb();
    let _ = engine.encode(vec![q_in[0].clone()]).await.unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let t_q = Instant::now();
    let mut q_vecs = Vec::with_capacity(q_in.len());
    for q in &q_in {
        q_vecs.push(engine.encode(vec![q.clone()]).await.unwrap().remove(0));
    }
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3 / q_in.len() as f64;
    let query_peak_rss_mb = peak_rss_mb();

    let t_p = Instant::now();
    let p_vecs = engine.encode(p_in).await.unwrap();
    let p_sec = t_p.elapsed().as_secs_f64();
    let chunks_per_s = passages.len() as f64 / p_sec;
    SparseRun {
        q_vecs,
        p_vecs,
        load_ms,
        q_ms,
        chunks_per_s,
        load_peak_rss_mb,
        load_rss_mb,
        query_peak_rss_mb,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut engine_name = String::new();
    let mut model_dir = String::new();
    let mut threads: Option<usize> = Some(4);
    let mut max_batch_tokens: Option<usize> = None;
    let mut write_ref: Option<String> = None;
    let mut read_ref: Option<String> = None;
    while let Some(flag) = args.next() {
        let mut val = || {
            args.next()
                .unwrap_or_else(|| panic!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--engine" => engine_name = val(),
            "--model-dir" => model_dir = val(),
            "--threads" => threads = Some(val().parse().unwrap()),
            "--max-batch-tokens" => max_batch_tokens = Some(val().parse().unwrap()),
            "--write-ref" => write_ref = Some(val()),
            "--ref" => read_ref = Some(val()),
            other => panic!("unknown flag {other}"),
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    if engine_name == "eg2-ondemand-rss-metal" || engine_name == "eg2-ondemand-rss-ort-q4" {
        rt.block_on(async {
            let img_path = format!(
                "{}/../inl-vision/tests/fixtures/embeddinggemma2/img_a.png",
                env!("CARGO_MANIFEST_DIR")
            );
            let img_bytes = std::fs::read(&img_path).unwrap();
            let engine: Box<dyn MultimodalEngine> = if engine_name == "eg2-ondemand-rss-metal" {
                Box::new(MultimodalEmbedder::new(
                    MultimodalOptions::default()
                        .with_id("google/embeddinggemma-2")
                        .with_device(DeviceSpec::Metal)
                        .with_dtype(Some(DtypeSpec::F32))
                        .with_attention(inl_core::attention::AttentionRequest::Eager),
                ))
            } else {
                let mut opts = OrtGemma2Options::default()
                    .with_device(OrtDevice::Cpu)
                    .with_precision(OrtPrecision::Q4);
                opts.intra_threads = threads;
                Box::new(OrtMultimodalEmbedder::new(opts).unwrap())
            };
            engine.load().await.unwrap();
            let _ = engine
                .embed(vec![MultimodalInput {
                    text: Some("task: search result | query: 반도체 전망".into()),
                    ..Default::default()
                }])
                .await
                .unwrap();
            let rss_text_only = current_rss_mb();
            let mods_text: Vec<&str> = engine
                .loaded_modalities()
                .iter()
                .map(|m| m.as_str())
                .collect();
            let _ = engine
                .embed(vec![MultimodalInput {
                    images: vec![MediaBytes {
                        bytes: img_bytes,
                        mime: None,
                    }],
                    ..Default::default()
                }])
                .await
                .unwrap();
            let rss_with_vision = current_rss_mb();
            let mods_vision: Vec<&str> = engine
                .loaded_modalities()
                .iter()
                .map(|m| m.as_str())
                .collect();
            let unloaded = engine.unload_media().await;
            let rss_after_unload = current_rss_mb();
            let mods_after: Vec<&str> = engine
                .loaded_modalities()
                .iter()
                .map(|m| m.as_str())
                .collect();
            println!(
                "{}",
                serde_json::json!({
                    "engine": engine_name,
                    "rss_text_only_mb": rss_text_only,
                    "mods_text_only": mods_text,
                    "rss_with_vision_mb": rss_with_vision,
                    "mods_with_vision": mods_vision,
                    "unload_media_ok": unloaded,
                    "rss_after_unload_media_mb": rss_after_unload,
                    "mods_after_unload_media": mods_after,
                    "peak_rss_mb": peak_rss_mb(),
                })
            );
        });
        return;
    }

    if engine_name.starts_with("eg2-") {
        let queries = eg2_queries();
        let passages = eg2_passages();
        let (q_vecs, p_vecs, load_ms, q_ms, chunks_per_s) = rt.block_on(async {
            match engine_name.as_str() {
                "eg2-candle-metal-f32" => {
                    let e = TextEmbedder::new(TextOptions {
                        id: "google/embeddinggemma-2".into(),
                        device: DeviceSpec::Metal,
                        dtype: Some(DtypeSpec::F32),
                        attention: inl_core::attention::AttentionRequest::Eager,
                        ..TextOptions::default()
                    })
                    .unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                "eg2-candle-metal-bf16" => {
                    let e = TextEmbedder::new(TextOptions {
                        id: "google/embeddinggemma-2".into(),
                        device: DeviceSpec::Metal,
                        dtype: Some(DtypeSpec::Bf16),
                        attention: inl_core::attention::AttentionRequest::Eager,
                        ..TextOptions::default()
                    })
                    .unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                "eg2-candle-cpu-f32" => {
                    let e = TextEmbedder::new(TextOptions {
                        id: "google/embeddinggemma-2".into(),
                        device: DeviceSpec::Cpu,
                        dtype: Some(DtypeSpec::F32),
                        ..TextOptions::default()
                    })
                    .unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                #[cfg(target_os = "macos")]
                "eg2-ane-f16" => {
                    let e = inl_ane::AneEmbedder::new(inl_ane::AneOptions {
                        id: "google/embeddinggemma-2".into(),
                        ..inl_ane::AneOptions::default()
                    })
                    .unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                "eg2-ort-cpu-int8" => {
                    let mut opts = OrtGemma2Options::default()
                        .with_device(OrtDevice::Cpu)
                        .with_precision(OrtPrecision::Int8);
                    opts.intra_threads = threads;
                    let e = OrtDenseEmbedder::new(opts).unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                "eg2-ort-cpu-q4" => {
                    let mut opts = OrtGemma2Options::default()
                        .with_device(OrtDevice::Cpu)
                        .with_precision(OrtPrecision::Q4);
                    opts.intra_threads = threads;
                    let e = OrtDenseEmbedder::new(opts).unwrap();
                    run_dense(&e, &queries, &passages).await
                }
                other => panic!("unknown eg2 engine {other}"),
            }
        });
        if let Some(path) = write_ref {
            std::fs::write(path, serde_json::to_vec(&(&q_vecs, &p_vecs)).unwrap()).unwrap();
        }
        let metrics = read_ref.map(|path| {
            let (rq, rp): (Vec<Vec<f32>>, Vec<Vec<f32>>) =
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let all_coss: Vec<f64> = q_vecs
                .iter()
                .chain(&p_vecs)
                .zip(rq.iter().chain(&rp))
                .map(|(a, b)| dense_cosine(a, b))
                .collect();
            let mean_cos = all_coss.iter().sum::<f64>() / all_coss.len() as f64;
            let min_cos = all_coss.iter().copied().fold(f64::INFINITY, f64::min);
            let ref_scores: Vec<Vec<f64>> = rq
                .iter()
                .map(|q| rp.iter().map(|p| dense_cosine(q, p)).collect())
                .collect();
            let got_scores: Vec<Vec<f64>> = q_vecs
                .iter()
                .map(|q| p_vecs.iter().map(|p| dense_cosine(q, p)).collect())
                .collect();
            let (ndcg5, top1) = ndcg_at_5_agreement(&ref_scores, &got_scores);
            (mean_cos, min_cos, ndcg5, top1)
        });
        println!(
            "{}",
            serde_json::json!({
                "engine": engine_name,
                "load_ms": load_ms,
                "query_ms": q_ms,
                "passage_chunks_per_s": chunks_per_s,
                "peak_rss_mb": peak_rss_mb(),
                "current_rss_mb": current_rss_mb(),
                "mean_cosine_vs_ref": metrics.map(|m| m.0),
                "min_cosine_vs_ref": metrics.map(|m| m.1),
                "ndcg5_vs_ref": metrics.map(|m| m.2),
                "top1_vs_ref": metrics.map(|m| m.3),
            })
        );
        return;
    }

    if engine_name.starts_with("splade-") {
        let queries: Vec<String> = QUERIES.iter().map(|s| s.to_string()).collect();
        let passages: Vec<String> = PASSAGES.iter().map(|s| s.to_string()).collect();
        let run = rt.block_on(async {
            match engine_name.as_str() {
                "splade-candle-metal-f32" => {
                    let e = SparseEncoder::new(SparseOptions {
                        device: Some("metal".into()),
                        dtype: Some("f32".into()),
                        ..SparseOptions::default()
                    })
                    .unwrap();
                    run_sparse(&e, &queries, &passages).await
                }
                "splade-candle-cpu-f32" => {
                    let e = SparseEncoder::new(SparseOptions {
                        device: Some("cpu".into()),
                        dtype: Some("f32".into()),
                        ..SparseOptions::default()
                    })
                    .unwrap();
                    run_sparse(&e, &queries, &passages).await
                }
                #[cfg(target_os = "macos")]
                "splade-ane-f16" => {
                    let e = inl_ane::AneSparseEncoder::new(inl_ane::AneOptions {
                        id: "nlpai-lab/KURE-Sparse-nano".into(),
                        ..inl_ane::AneOptions::default()
                    })
                    .unwrap();
                    run_sparse(&e, &queries, &passages).await
                }
                other if other.starts_with("splade-ort-cpu-") => {
                    let prec =
                        OrtPrecision::parse(Some(other.trim_start_matches("splade-ort-cpu-")))
                            .unwrap();
                    let mut opts = OrtSparseOptions::default()
                        .with_id(model_dir.clone())
                        .with_device(OrtDevice::Cpu)
                        .with_precision(prec);
                    opts.intra_threads = threads;
                    if let Some(tokens) = max_batch_tokens {
                        opts = opts.with_max_batch_tokens(tokens);
                    }
                    let e = OrtSparseEncoder::new(opts).unwrap();
                    run_sparse(&e, &queries, &passages).await
                }
                other => panic!("unknown splade engine {other}"),
            }
        });
        let (q_vecs, p_vecs) = (run.q_vecs, run.p_vecs);
        let ser = |vecs: &[SparseVector]| -> Vec<(Vec<u32>, Vec<f32>)> {
            vecs.iter()
                .map(|v| (v.indices().to_vec(), v.values().to_vec()))
                .collect()
        };
        if let Some(path) = write_ref {
            std::fs::write(
                path,
                serde_json::to_vec(&(ser(&q_vecs), ser(&p_vecs))).unwrap(),
            )
            .unwrap();
        }
        let metrics = read_ref.map(|path| {
            type SparseRows = Vec<(Vec<u32>, Vec<f32>)>;
            let (rq_raw, rp_raw): (SparseRows, SparseRows) =
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let rq: Vec<SparseVector> = rq_raw
                .into_iter()
                .map(|(i, v)| SparseVector::new(i, v).unwrap())
                .collect();
            let rp: Vec<SparseVector> = rp_raw
                .into_iter()
                .map(|(i, v)| SparseVector::new(i, v).unwrap())
                .collect();
            let all_pairs: Vec<(&SparseVector, &SparseVector)> = q_vecs
                .iter()
                .chain(&p_vecs)
                .zip(rq.iter().chain(&rp))
                .collect();
            let coss: Vec<f64> = all_pairs.iter().map(|(a, b)| sparse_cosine(a, b)).collect();
            let mean_cos = coss.iter().sum::<f64>() / coss.len() as f64;
            let min_cos = coss.iter().copied().fold(f64::INFINITY, f64::min);
            let mean_top64 = all_pairs
                .iter()
                .map(|(a, b)| {
                    let ta = sparse_top_k(a, 64);
                    let tb = sparse_top_k(b, 64);
                    ta.intersection(&tb).count() as f64 / tb.len().max(1) as f64
                })
                .sum::<f64>()
                / all_pairs.len() as f64;
            let mean_jacc = all_pairs
                .iter()
                .map(|(a, b)| sparse_jaccard(a, b))
                .sum::<f64>()
                / all_pairs.len() as f64;
            let ref_scores: Vec<Vec<f64>> = rq
                .iter()
                .map(|q| rp.iter().map(|p| f64::from(q.dot(p))).collect())
                .collect();
            let got_scores: Vec<Vec<f64>> = q_vecs
                .iter()
                .map(|q| p_vecs.iter().map(|p| f64::from(q.dot(p))).collect())
                .collect();
            let (ndcg5, top1) = ndcg_at_5_agreement(&ref_scores, &got_scores);
            (mean_cos, min_cos, mean_top64, mean_jacc, ndcg5, top1)
        });
        println!(
            "{}",
            serde_json::json!({
                "engine": engine_name,
                "load_ms": run.load_ms,
                "query_ms": run.q_ms,
                "passage_chunks_per_s": run.chunks_per_s,
                "load_peak_rss_mb": run.load_peak_rss_mb,
                "load_rss_mb": run.load_rss_mb,
                "query_peak_rss_mb": run.query_peak_rss_mb,
                "peak_rss_mb": peak_rss_mb(),
                "current_rss_mb": current_rss_mb(),
                "mean_cosine_vs_ref": metrics.map(|m| m.0),
                "min_cosine_vs_ref": metrics.map(|m| m.1),
                "mean_top64_overlap": metrics.map(|m| m.2),
                "mean_jaccard": metrics.map(|m| m.3),
                "ndcg5_vs_ref": metrics.map(|m| m.4),
                "top1_vs_ref": metrics.map(|m| m.5),
            })
        );
    }
}
