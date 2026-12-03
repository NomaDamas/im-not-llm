//! `inl serve --multimodal --device ane`, end to end: the real `inl` binary
//! serving EmbeddingGemma 2 text and images from the Apple Neural Engine,
//! checked over HTTP against the fp32 Hugging Face references of `inl-vision`
//! (`inl-vision/tests/fixtures/embeddinggemma2/golden_vision.json`).
//!
//! The first start downloads the package and compiles it for the Neural
//! Engine (minutes); run with
//! `cargo test --release -p inl-server --test ane_multimodal_serve_live -- --ignored --nocapture --test-threads=1`.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const MIN_COSINE: f32 = 0.999;

#[derive(Deserialize)]
struct ImageGolden {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct TextImageGolden {
    text: String,
    image: String,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct QueryGolden {
    text: String,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct VideoCase {
    name: String,
    video: String,
    text: Option<String>,
    fps: f64,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct VideoGolden {
    cases: Vec<VideoCase>,
}

fn video_golden() -> VideoGolden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_video.json")).unwrap()).unwrap()
}

fn video_b64(name: &str) -> String {
    base64::engine::general_purpose::STANDARD.encode(std::fs::read(fixtures().join(name)).unwrap())
}

#[derive(Deserialize)]
struct AudioGolden {
    audio: String,
    embedding: Vec<f32>,
    interleaved_text: String,
    interleaved_embedding: Vec<f32>,
}

fn audio_golden() -> AudioGolden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_audio.json")).unwrap()).unwrap()
}

/// The audio package under test: the directory `INL_TEST_AUDIO_PACKAGE` names (built with
/// `scripts/ane/build_embeddinggemma2_audio.py`), else the pinned Hub one.
fn audio_package() -> Option<String> {
    std::env::var("INL_TEST_AUDIO_PACKAGE").ok()
}

/// The flags that point the server at `INL_TEST_AUDIO_PACKAGE`, none when the package pinned for
/// the model (fetched from the Hub) is the one under test.
fn audio_args() -> Vec<String> {
    audio_package()
        .map(|package| vec!["--audio-package".to_string(), package])
        .unwrap_or_default()
}

#[derive(Deserialize)]
struct Golden {
    images: Vec<ImageGolden>,
    text_image: TextImageGolden,
    query: QueryGolden,
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../inl-vision/tests/fixtures/embeddinggemma2")
}

fn golden() -> Golden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_vision.json")).unwrap()).unwrap()
}

fn image_b64(name: &str) -> String {
    base64::engine::general_purpose::STANDARD
        .encode(std::fs::read(fixtures().join(format!("{name}.png"))).unwrap())
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b))
}

struct Server {
    child: Child,
    base: String,
    client: reqwest::Client,
    _state: tempfile::TempDir,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start `inl serve --multimodal --device ane` and wait until it answers
/// `/health` with status ok (the first start compiles the package).
async fn start(extra: &[&str]) -> Server {
    let state = tempfile::tempdir().unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_inl"))
        .args([
            "serve",
            "--multimodal",
            "--device",
            "ane",
            "--idle-timeout",
            "0",
        ])
        .args(extra)
        .arg("--state-dir")
        .arg(state.path())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .unwrap();
    let mut server = Server {
        child,
        base: String::new(),
        client,
        _state: state,
    };
    let started = Instant::now();
    loop {
        assert!(
            started.elapsed() < Duration::from_secs(1800),
            "the server did not become ready in 30 minutes"
        );
        if let Some(status) = server.child.try_wait().unwrap() {
            panic!("inl serve exited early: {status}");
        }
        if let Ok(port) = std::fs::read_to_string(server._state.path().join("port")) {
            let base = format!("http://127.0.0.1:{}", port.trim());
            if let Ok(response) = server.client.get(format!("{base}/health")).send().await {
                if let Ok(health) = response.json::<Value>().await {
                    if health["status"] == "ok" && health["loaded"] == true {
                        eprintln!("ready in {:.1}s", started.elapsed().as_secs_f32());
                        server.base = base;
                        return server;
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

impl Server {
    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let response = self
            .client
            .post(format!("{}{path}", self.base))
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (status, response.json().await.unwrap_or(Value::Null))
    }

    async fn health(&self) -> Value {
        self.client
            .get(format!("{}/health", self.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }
}

fn vectors(body: &Value) -> Vec<Vec<f32>> {
    body["data"]
        .as_array()
        .or_else(|| body["embeddings"].as_array())
        .unwrap_or_else(|| panic!("no embeddings in {body}"))
        .iter()
        .map(|row| {
            let values = row.get("embedding").unwrap_or(row);
            values
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect()
}

#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package"]
async fn health_reports_the_neural_engine_text_and_image_towers() {
    let server = start(&[]).await;
    let health = server.health().await;
    eprintln!("{health}");
    assert_eq!(health["kind"], "multimodal");
    assert_eq!(health["device"], "ane");
    assert_eq!(health["dtype"], "f16");
    assert_eq!(health["dimension"], 768);
    assert_eq!(health["model_id"], "google/embeddinggemma-2");
    assert_eq!(
        health["modalities"],
        json!(["text", "image", "video", "audio"])
    );
}

#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package"]
async fn images_text_and_both_over_http_match_the_fp32_reference() {
    let golden = golden();
    let server = start(&[]).await;

    // OpenAI protocol: one input per item, an image item is an image input.
    let (status, body) = server
        .post(
            "/v1/embeddings",
            json!({"input": [
                {"type": "image", "data": image_b64("img_a")},
                {"type": "image", "data": image_b64("img_b")},
                golden.query.text,
            ]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let rows = vectors(&body);
    assert_eq!(rows.len(), 3);
    for (row, reference) in rows.iter().zip([
        &golden.images[0].embedding,
        &golden.images[1].embedding,
        &golden.query.embedding,
    ]) {
        let cos = cosine(row, reference);
        eprintln!("/v1/embeddings: cosine {cos:.6}");
        assert!(cos >= MIN_COSINE, "cosine {cos}");
    }

    // The multimodal route: text with an image placeholder and its image.
    let (status, body) = server
        .post(
            "/embed_multimodal",
            json!({"inputs": [{
                "text": golden.text_image.text,
                "images": [image_b64(&golden.text_image.image)],
            }]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let cos = cosine(&vectors(&body)[0], &golden.text_image.embedding);
    eprintln!("/embed_multimodal text + image: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
}

#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package"]
async fn audio_bad_video_and_bad_images_are_refused_with_a_message_and_the_server_stays_up() {
    let server = start(&[]).await;
    // Undecodable audio and video are the client's error and say so.
    for (kind, needle) in [("audio", "ffmpeg"), ("video", "ffprobe")] {
        let (status, body) = server
            .post(
                "/v1/embeddings",
                json!({"input": [{"type": kind, "data": base64::engine::general_purpose::STANDARD.encode([0u8, 1, 2])}]}),
            )
            .await;
        assert!((400..500).contains(&status), "{kind}: {status} {body}");
        assert!(
            body.to_string().to_lowercase().contains(needle),
            "{kind}: {body}"
        );
    }
    let (status, body) = server
        .post(
            "/v1/embeddings",
            json!({"input": [{"type": "image", "data": base64::engine::general_purpose::STANDARD.encode(b"not an image")}]}),
        )
        .await;
    assert!((400..500).contains(&status), "{status} {body}");
    // Still serving.
    let (status, body) = server
        .post("/v1/embeddings", json!({"input": "still up?"}))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(vectors(&body)[0].len(), 768);
}

#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package"]
async fn unloading_the_weights_keeps_the_process_and_the_next_request_reloads() {
    let golden = golden();
    let server = start(&[]).await;
    let request = json!({"input": [{"type": "image", "data": image_b64("img_a")}]});
    let (_, before) = server.post("/v1/embeddings", request.clone()).await;
    let (status, _) = server.post("/admin/unload", json!({})).await;
    assert!(status < 300, "unload: {status}");
    assert_eq!(server.health().await["loaded"], false);
    let (status, after) = server.post("/v1/embeddings", request).await;
    assert_eq!(status, 200, "{after}");
    let (a, b) = (&vectors(&before)[0], &vectors(&after)[0]);
    assert!(cosine(a, b) >= 0.99999);
    assert!(cosine(b, &golden.images[0].embedding) >= MIN_COSINE);
}

#[tokio::test]
#[ignore = "runs the real binary: refuses before loading anything"]
async fn audio_is_refused_by_name_when_its_tower_is_left_out() {
    let server = start(&["--modalities", "text,image,video"]).await;
    let health = server.health().await;
    assert_eq!(health["modalities"], json!(["text", "image", "video"]));
    let (status, body) = server
        .post(
            "/v1/embeddings",
            json!({"input": [{"type": "audio", "data": base64::engine::general_purpose::STANDARD.encode(b"x")}]}),
        )
        .await;
    // OpenAI /v1/embeddings maps invalid inputs to 400; /embed_multimodal returns 422.
    assert_eq!(status, 400, "{body}");
    assert!(body.to_string().contains("audio"), "{body}");
    let (status, body) = server
        .post(
            "/embed_multimodal",
            json!({"inputs": [{"audios": [base64::engine::general_purpose::STANDARD.encode(b"x")]}]}),
        )
        .await;
    assert_eq!(status, 422, "{body}");
    assert!(body.to_string().contains("audio"), "{body}");
}

/// Same two bars as the library suite: the Metal engine on the same decoded
/// frames always, and the fp32 golden whenever Metal reproduces it (this
/// machine's ffmpeg decodes the clip differently from the reference, so
/// Metal itself gets 0.9958 on it).
#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package; needs ffmpeg and Metal"]
async fn a_video_over_http_matches_the_metal_engine_and_the_fp32_reference() {
    // The default frame rate and budget: the golden cases that use them.
    let cases: Vec<VideoCase> = video_golden()
        .cases
        .into_iter()
        .filter(|case| case.fps == 1.0 && case.video == "video_clip.mp4")
        .collect();
    assert_eq!(cases.len(), 2, "the plain and the interleaved case");
    let metal = inl_vision::MultimodalEmbedder::new(
        inl_vision::MultimodalOptions::default()
            .with_id("google/embeddinggemma-2")
            .with_device(inl_vision::DeviceSpec::parse(Some("metal")).unwrap()),
    );
    let server = start(&[]).await;
    for case in cases {
        let bytes = std::fs::read(fixtures().join(&case.video)).unwrap();
        let (status, body) = match &case.text {
            // Video only: an OpenAI item.
            None => {
                server
                    .post(
                        "/v1/embeddings",
                        json!({"input": [{"type": "video", "data": video_b64(&case.video)}]}),
                    )
                    .await
            }
            // Text with a video in it: the multimodal route.
            Some(text) => {
                server
                    .post(
                        "/embed_multimodal",
                        json!({"inputs": [{"text": text, "videos": [video_b64(&case.video)]}]}),
                    )
                    .await
            }
        };
        assert_eq!(status, 200, "{}: {body}", case.name);
        let ane = vectors(&body).remove(0);
        let reference = inl_core::MultimodalEngine::embed(
            &metal,
            vec![inl_core::MultimodalInput {
                text: case.text.clone(),
                videos: vec![inl_core::MediaBytes { bytes, mime: None }],
                ..Default::default()
            }],
        )
        .await
        .unwrap()
        .remove(0);
        let against_metal = cosine(&ane, &reference);
        let metal_golden = cosine(&reference, &case.embedding);
        eprintln!(
            "video case {}: ane~metal {against_metal:.6}, metal~golden {metal_golden:.6}",
            case.name
        );
        assert!(against_metal >= 0.9999, "{}: {against_metal}", case.name);
        if metal_golden >= 0.9999 {
            let cos = cosine(&ane, &case.embedding);
            assert!(cos >= MIN_COSINE, "{}: cosine {cos}", case.name);
        } else {
            eprintln!(
                "  NOTE: Metal does not reproduce the golden here (decoder); golden not asserted"
            );
        }
    }
}

#[tokio::test]
#[ignore = "runs the real server on the Neural Engine: downloads and compiles the package; needs an audio package"]
async fn audio_over_http_matches_the_fp32_reference_and_health_lists_the_tower() {
    let golden = audio_golden();
    let args = audio_args();
    let server = start(&args.iter().map(String::as_str).collect::<Vec<_>>()).await;
    let health = server.health().await;
    assert_eq!(
        health["modalities"],
        json!(["text", "image", "video", "audio"])
    );
    let wav = base64::engine::general_purpose::STANDARD
        .encode(std::fs::read(fixtures().join(&golden.audio)).unwrap());
    let (status, body) = server
        .post(
            "/v1/embeddings",
            json!({"input": [{"type": "audio", "data": wav}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let cos = cosine(&vectors(&body)[0], &golden.embedding);
    eprintln!("/v1/embeddings audio: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
    let (status, body) = server
        .post(
            "/embed_multimodal",
            json!({"inputs": [{"text": golden.interleaved_text, "audios": [wav]}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let cos = cosine(&vectors(&body)[0], &golden.interleaved_embedding);
    eprintln!("/embed_multimodal text + audio: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
    // A clip that is not audio is the client's error, and the server stays up.
    let (status, body) = server
        .post(
            "/v1/embeddings",
            json!({"input": [{"type": "audio", "data": base64::engine::general_purpose::STANDARD.encode(b"not audio")}]}),
        )
        .await;
    assert!((400..500).contains(&status), "{status} {body}");
    let (status, _) = server
        .post("/v1/embeddings", json!({"input": "still up?"}))
        .await;
    assert_eq!(status, 200);
}
