use inl_core::{DenseEngine, MediaBytes, Modality, MultimodalEngine, MultimodalInput};
use inl_ort::{OrtDenseEmbedder, OrtDevice, OrtGemma2Options, OrtMultimodalEmbedder, OrtPrecision};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct ImageCase {
    name: String,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct TextImageCase {
    text: String,
    image: String,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct QueryCase {
    text: String,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct VisionGolden {
    images: Vec<ImageCase>,
    text_image: TextImageCase,
    query: QueryCase,
}

#[derive(Deserialize)]
struct AudioGolden {
    embedding: Vec<f32>,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../inl-vision/tests/fixtures/embeddinggemma2")
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b))
}

#[tokio::test]
#[ignore = "loads onnx-community/embeddinggemma-2-ONNX q4 and runs text/vision/audio"]
async fn gemma2_ort_q4_ondemand_multimodal_matches_fp32_goldens() {
    let dir = fixture_dir();
    let vision_golden: VisionGolden =
        serde_json::from_slice(&std::fs::read(dir.join("golden_vision.json")).unwrap()).unwrap();
    let audio_golden: AudioGolden =
        serde_json::from_slice(&std::fs::read(dir.join("golden_audio.json")).unwrap()).unwrap();

    let embedder = OrtMultimodalEmbedder::new(
        OrtGemma2Options::default()
            .with_device(OrtDevice::Cpu)
            .with_precision(OrtPrecision::Q4),
    )
    .unwrap();

    assert!(embedder.loaded_modalities().is_empty());
    let info = embedder.load().await.unwrap();
    assert_eq!(info.dimension, 768);
    assert_eq!(info.dtype, "q4");
    assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);
    assert!(!embedder.is_vision_loaded());
    assert!(!embedder.is_audio_loaded());

    let text_vec = embedder
        .embed(vec![MultimodalInput {
            text: Some(vision_golden.query.text.clone()),
            ..Default::default()
        }])
        .await
        .unwrap()
        .remove(0);
    let text_cos = cosine(&text_vec, &vision_golden.query.embedding);
    eprintln!("ORT q4 text-only cosine = {text_cos:.6}");
    assert!(text_cos > 0.985, "text cosine {text_cos}");
    assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);
    assert!(!embedder.is_vision_loaded());
    assert!(!embedder.is_audio_loaded());

    let img_bytes =
        std::fs::read(dir.join(format!("{}.png", vision_golden.images[0].name))).unwrap();
    let img_vec = embedder
        .embed(vec![MultimodalInput {
            images: vec![MediaBytes {
                bytes: img_bytes.clone(),
                mime: None,
            }],
            ..Default::default()
        }])
        .await
        .unwrap()
        .remove(0);
    let img_cos = cosine(&img_vec, &vision_golden.images[0].embedding);
    eprintln!("ORT q4 image-only cosine = {img_cos:.6}");
    assert!(img_cos > 0.975, "image cosine {img_cos}");
    assert!(embedder.is_vision_loaded());
    assert!(!embedder.is_audio_loaded());
    assert_eq!(
        embedder.loaded_modalities(),
        vec![Modality::Text, Modality::Image, Modality::Video]
    );

    let ti_bytes =
        std::fs::read(dir.join(format!("{}.png", vision_golden.text_image.image))).unwrap();
    let ti_vec = embedder
        .embed(vec![MultimodalInput {
            text: Some(vision_golden.text_image.text.clone()),
            images: vec![MediaBytes {
                bytes: ti_bytes,
                mime: None,
            }],
            ..Default::default()
        }])
        .await
        .unwrap()
        .remove(0);
    let ti_cos = cosine(&ti_vec, &vision_golden.text_image.embedding);
    eprintln!("ORT q4 text+image cosine = {ti_cos:.6}");
    assert!(ti_cos > 0.975, "text+image cosine {ti_cos}");

    assert!(embedder.unload_media().await);
    assert!(!embedder.is_vision_loaded());
    assert!(!embedder.is_audio_loaded());
    assert!(embedder.is_loaded());
    assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);

    let audio_bytes = std::fs::read(dir.join("audio_clip.wav")).unwrap();
    let audio_vec = embedder
        .embed(vec![MultimodalInput {
            audios: vec![MediaBytes {
                bytes: audio_bytes,
                mime: None,
            }],
            ..Default::default()
        }])
        .await
        .unwrap()
        .remove(0);
    let audio_cos = cosine(&audio_vec, &audio_golden.embedding);
    eprintln!("ORT q4 audio-only cosine = {audio_cos:.6}");
    assert!(audio_cos > 0.95, "audio cosine {audio_cos}");
    assert!(!embedder.is_vision_loaded());
    assert!(embedder.is_audio_loaded());
    assert_eq!(
        embedder.loaded_modalities(),
        vec![Modality::Text, Modality::Audio]
    );

    assert!(embedder.unload_media().await);
    assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);
}

#[tokio::test]
#[ignore = "loads onnx-community/embeddinggemma-2-ONNX int8 and checks dense text parity"]
async fn gemma2_ort_int8_dense_matches_fp32_golden() {
    let dir = fixture_dir();
    let vision_golden: VisionGolden =
        serde_json::from_slice(&std::fs::read(dir.join("golden_vision.json")).unwrap()).unwrap();

    let embedder = OrtDenseEmbedder::new(
        OrtGemma2Options::default()
            .with_device(OrtDevice::Cpu)
            .with_precision(OrtPrecision::Int8),
    )
    .unwrap();

    let info = embedder.load().await.unwrap();
    assert_eq!(info.dimension, 768);
    assert_eq!(info.dtype, "int8");

    let vecs = embedder
        .embed(vec![vision_golden.query.text.clone()])
        .await
        .unwrap();
    let cos = cosine(&vecs[0], &vision_golden.query.embedding);
    eprintln!("ORT int8 text-only cosine = {cos:.6}");
    assert!(cos > 0.995, "int8 text cosine {cos}");
}
