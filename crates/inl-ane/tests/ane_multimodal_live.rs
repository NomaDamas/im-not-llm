//! Live checks of the Apple Neural Engine multimodal embedder (EmbeddingGemma 2,
//! text + image) against the fp32 Hugging Face references of `inl-vision`
//! (`inl-vision/tests/fixtures/embeddinggemma2/golden_vision.json`).
//!
//! Each test downloads the pinned package (text and vision halves), compiles it
//! for the Neural Engine on first use (minutes) and runs the package self-test
//! of every function it loads; run with
//! `cargo test --release -p inl-ane --test ane_multimodal_live -- --ignored --nocapture`.
#![cfg(target_os = "macos")]

use inl_ane::{AneMultimodalEmbedder, AneMultimodalOptions};
use inl_core::{MediaBytes, Modality, MultimodalEngine, MultimodalInput};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct ImageGolden {
    name: String,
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
struct Golden {
    images: Vec<ImageGolden>,
    text_image: TextImageGolden,
    query: QueryGolden,
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../inl-vision/tests/fixtures/embeddinggemma2")
}

fn golden() -> Golden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_vision.json")).unwrap())
        .expect("golden_vision.json parses")
}

fn image(name: &str) -> MediaBytes {
    MediaBytes {
        bytes: std::fs::read(fixtures().join(format!("{name}.png"))).unwrap(),
        mime: None,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b))
}

fn image_only(name: &str) -> MultimodalInput {
    MultimodalInput {
        images: vec![image(name)],
        ..Default::default()
    }
}

fn text_only(text: &str) -> MultimodalInput {
    MultimodalInput {
        text: Some(text.to_string()),
        ..Default::default()
    }
}

fn embedder() -> AneMultimodalEmbedder {
    AneMultimodalEmbedder::new(AneMultimodalOptions::default()).unwrap()
}

/// The lowest cosine to the fp32 reference this suite accepts. The package
/// reports >= 0.99992 for images alone; the margin covers the host
/// preprocessing (shared with the Metal engine) and a different macOS build.
const MIN_COSINE: f32 = 0.999;

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn load_reports_a_text_and_image_engine_on_the_neural_engine() {
    let model = embedder();
    let started = std::time::Instant::now();
    let info = model.load().await.unwrap();
    eprintln!("load: {:.1}s", started.elapsed().as_secs_f32());
    assert_eq!(info.model_id, "google/embeddinggemma-2");
    assert_eq!(info.device, "ane");
    assert_eq!(info.dtype, "f16");
    assert_eq!(info.dimension, 768);
    assert_eq!(info.modalities, [Modality::Text, Modality::Image]);
    assert!(model.is_loaded());
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn an_image_alone_matches_the_fp32_reference() {
    let golden = golden();
    let model = embedder();
    for reference in &golden.images {
        let started = std::time::Instant::now();
        let vectors = model
            .embed(vec![image_only(&reference.name)])
            .await
            .unwrap();
        let cos = cosine(&vectors[0], &reference.embedding);
        eprintln!(
            "{}: cosine {cos:.6} in {:?}",
            reference.name,
            started.elapsed()
        );
        let norm: f32 = vectors[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "{}: norm {norm}", reference.name);
        assert!(cos >= MIN_COSINE, "{}: cosine {cos}", reference.name);
    }
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn a_text_with_an_image_in_it_matches_the_fp32_reference() {
    let golden = golden();
    let model = embedder();
    let input = MultimodalInput {
        text: Some(golden.text_image.text.clone()),
        images: vec![image(&golden.text_image.image)],
        ..Default::default()
    };
    let vectors = model.embed(vec![input]).await.unwrap();
    let cos = cosine(&vectors[0], &golden.text_image.embedding);
    eprintln!("text + image: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn a_text_query_matches_the_fp32_reference_and_finds_its_image() {
    let golden = golden();
    let model = embedder();
    let vectors = model
        .embed(vec![
            text_only(&golden.query.text),
            image_only(&golden.images[0].name),
            image_only(&golden.images[1].name),
        ])
        .await
        .unwrap();
    let cos = cosine(&vectors[0], &golden.query.embedding);
    eprintln!("query: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
    // Same space: the query "a blue box on a gradient" is nearer the image the
    // reference says it is nearer (compare the two ranks to the reference's).
    let ours = cosine(&vectors[0], &vectors[1]) - cosine(&vectors[0], &vectors[2]);
    let reference = cosine(&golden.query.embedding, &golden.images[0].embedding)
        - cosine(&golden.query.embedding, &golden.images[1].embedding);
    eprintln!("query margin img_a - img_b: ours {ours:.4}, reference {reference:.4}");
    assert_eq!(ours.signum(), reference.signum());
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn images_and_texts_packed_into_one_request_equal_their_separate_embeddings() {
    let golden = golden();
    let model = embedder();
    let together = model
        .embed(vec![
            image_only("img_a"),
            text_only(&golden.query.text),
            image_only("img_b"),
        ])
        .await
        .unwrap();
    let alone = [
        model
            .embed(vec![image_only("img_a")])
            .await
            .unwrap()
            .remove(0),
        model
            .embed(vec![text_only(&golden.query.text)])
            .await
            .unwrap()
            .remove(0),
        model
            .embed(vec![image_only("img_b")])
            .await
            .unwrap()
            .remove(0),
    ];
    for (row, (packed, single)) in together.iter().zip(&alone).enumerate() {
        let cos = cosine(packed, single);
        eprintln!("row {row}: packed vs alone cosine {cos:.6}");
        assert!(cos >= 0.9999, "row {row}: cosine {cos}");
    }
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn matryoshka_truncation_keeps_a_unit_vector_of_the_first_values() {
    let golden = golden();
    let model = AneMultimodalEmbedder::new(AneMultimodalOptions {
        output_dim: 256,
        ..AneMultimodalOptions::default()
    })
    .unwrap();
    let vector = model
        .embed(vec![image_only("img_a")])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(vector.len(), 256);
    let norm: f32 = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
    let mut reference = golden.images[0].embedding[..256].to_vec();
    let length: f32 = reference.iter().map(|x| x * x).sum::<f32>().sqrt();
    reference.iter_mut().for_each(|x| *x /= length);
    let cos = cosine(&vector, &reference);
    eprintln!("256-d image: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn video_audio_and_malformed_inputs_are_refused_not_guessed() {
    let model = embedder();
    // Load first: a refusal must come from the input, not from a package that
    // failed to load (every call would then be an error and prove nothing).
    model.load().await.unwrap();
    let refused = |input: MultimodalInput, needle: &'static str| {
        let model = &model;
        async move {
            let error = model.embed(vec![input]).await.unwrap_err().to_string();
            assert!(
                error.to_lowercase().contains(needle),
                "expected {needle:?} in {error:?}"
            );
        }
    };
    let bytes = || MediaBytes {
        bytes: vec![0, 1, 2],
        mime: None,
    };
    refused(
        MultimodalInput {
            videos: vec![bytes()],
            ..Default::default()
        },
        "video",
    )
    .await;
    refused(
        MultimodalInput {
            audios: vec![bytes()],
            ..Default::default()
        },
        "audio",
    )
    .await;
    // A placeholder with no image, an image with no placeholder, undecodable
    // bytes and an empty input each fail with their own message.
    refused(text_only("a <|image|> b"), "placeholder").await;
    refused(
        MultimodalInput {
            text: Some("no placeholder here".into()),
            images: vec![image("img_a")],
            ..Default::default()
        },
        "placeholder",
    )
    .await;
    refused(
        MultimodalInput {
            images: vec![MediaBytes {
                bytes: b"not an image".to_vec(),
                mime: None,
            }],
            ..Default::default()
        },
        "decode",
    )
    .await;
    refused(MultimodalInput::default(), "neither text nor").await;
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn a_text_only_engine_never_loads_the_image_half() {
    let model = AneMultimodalEmbedder::new(AneMultimodalOptions {
        modalities: Some(vec![Modality::Text]),
        ..AneMultimodalOptions::default()
    })
    .unwrap();
    let info = model.load().await.unwrap();
    assert_eq!(info.modalities, [Modality::Text]);
    let error = model
        .embed(vec![image_only("img_a")])
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("image"), "{error}");
    let golden = golden();
    let vector = model
        .embed(vec![text_only(&golden.query.text)])
        .await
        .unwrap()
        .remove(0);
    assert!(cosine(&vector, &golden.query.embedding) >= MIN_COSINE);
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine"]
async fn unloading_and_reloading_gives_the_same_vector() {
    let model = embedder();
    let first = model
        .embed(vec![image_only("img_a")])
        .await
        .unwrap()
        .remove(0);
    assert!(model.unload().await);
    assert!(!model.is_loaded());
    let second = model
        .embed(vec![image_only("img_a")])
        .await
        .unwrap()
        .remove(0);
    assert!(cosine(&first, &second) >= 0.99999);
}
