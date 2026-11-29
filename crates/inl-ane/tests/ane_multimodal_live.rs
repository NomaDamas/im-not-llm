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

#[derive(Deserialize)]
struct VideoCase {
    name: String,
    video: String,
    text: Option<String>,
    fps: f64,
    max_soft_tokens: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct VideoGolden {
    cases: Vec<VideoCase>,
}

fn video_golden() -> VideoGolden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_video.json")).unwrap())
        .expect("golden_video.json parses")
}

fn video_file(name: &str) -> MediaBytes {
    MediaBytes {
        bytes: std::fs::read(fixtures().join(name)).unwrap(),
        mime: Some("video/mp4".into()),
    }
}

fn ffmpeg_available() -> bool {
    let ffmpeg = std::env::var("INL_FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
    std::process::Command::new(ffmpeg)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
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
    assert_eq!(
        info.modalities,
        [Modality::Text, Modality::Image, Modality::Video]
    );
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
async fn audio_and_malformed_inputs_are_refused_not_guessed() {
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
    // Undecodable video bytes are the input's fault and say so.
    if ffmpeg_available() {
        refused(
            MultimodalInput {
                videos: vec![bytes()],
                ..Default::default()
            },
            "ffprobe",
        )
        .await;
    }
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

/// The Metal f32 engine, with the case's frame rate and per-frame budget: the
/// reference the Neural Engine is compared with on the very same decoded frames.
fn metal_video_engine(case: &VideoCase) -> inl_vision::MultimodalEmbedder {
    inl_vision::MultimodalEmbedder::new(
        inl_vision::MultimodalOptions::default()
            .with_id("google/embeddinggemma-2")
            .with_device(inl_vision::DeviceSpec::parse(Some("metal")).unwrap())
            .with_video_fps(case.fps)
            .with_video_max_soft_tokens(case.max_soft_tokens),
    )
}

/// A video is decoded by `ffmpeg`, and a build's colour conversion can differ
/// from the one that made the golden (this machine's ffmpeg 9.1 gets 0.9958
/// from the Metal engine too, on a repo test that passes elsewhere). So the
/// Neural Engine is held to two bars: always, the Metal engine on the same
/// decoded frames (no decoder in the difference); and the fp32 golden, whenever
/// the Metal engine itself reproduces it, which proves the decoder is not the
/// cause. Neither bar is lowered.
#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs ffmpeg and Metal"]
async fn a_video_matches_the_metal_engine_and_the_fp32_reference_for_every_golden_case() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not on PATH (set INL_FFMPEG to point at one)");
        return;
    }
    let mut checked_against_golden = 0;
    for case in video_golden().cases {
        // Each case names its own frame rate and per-frame token budget.
        let model = AneMultimodalEmbedder::new(AneMultimodalOptions {
            video_fps: case.fps,
            max_video_soft_tokens: case.max_soft_tokens,
            ..AneMultimodalOptions::default()
        })
        .unwrap();
        let input = || MultimodalInput {
            text: case.text.clone(),
            videos: vec![video_file(&case.video)],
            ..Default::default()
        };
        let started = std::time::Instant::now();
        let ane = model.embed(vec![input()]).await.unwrap().remove(0);
        let elapsed = started.elapsed();
        let metal = metal_video_engine(&case)
            .embed(vec![input()])
            .await
            .unwrap()
            .remove(0);
        let against_metal = cosine(&ane, &metal);
        let metal_golden = cosine(&metal, &case.embedding);
        eprintln!(
            "video case {}: ane~metal {against_metal:.6} in {elapsed:?}; metal~golden {metal_golden:.6}",
            case.name
        );
        assert!(
            against_metal >= 0.9999,
            "{}: the Neural Engine differs from Metal on the same frames: {against_metal}",
            case.name
        );
        if metal_golden >= 0.9999 {
            let cos = cosine(&ane, &case.embedding);
            eprintln!("  golden reproduced by Metal: ane~golden {cos:.6}");
            assert!(cos >= MIN_COSINE, "{}: cosine {cos}", case.name);
            checked_against_golden += 1;
        } else {
            eprintln!(
                "  NOTE: Metal gets {metal_golden:.6} on the golden here, so this machine's ffmpeg decodes the frames differently from the reference; the golden is not asserted for this case"
            );
        }
    }
    eprintln!("cases also checked against the fp32 golden: {checked_against_golden}");
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs ffmpeg"]
async fn a_video_an_image_and_a_text_share_one_request_without_changing_each_other() {
    if !ffmpeg_available() {
        eprintln!("skipping: ffmpeg is not on PATH (set INL_FFMPEG to point at one)");
        return;
    }
    let golden = golden();
    let model = embedder();
    let video = || MultimodalInput {
        videos: vec![video_file("video_clip.mp4")],
        ..Default::default()
    };
    let together = model
        .embed(vec![
            image_only("img_a"),
            video(),
            text_only(&golden.query.text),
        ])
        .await
        .unwrap();
    let alone = [
        model
            .embed(vec![image_only("img_a")])
            .await
            .unwrap()
            .remove(0),
        model.embed(vec![video()]).await.unwrap().remove(0),
        model
            .embed(vec![text_only(&golden.query.text)])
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
async fn a_video_is_refused_by_name_when_its_tower_was_left_out() {
    let model = AneMultimodalEmbedder::new(AneMultimodalOptions {
        modalities: Some(vec![Modality::Text, Modality::Image]),
        ..AneMultimodalOptions::default()
    })
    .unwrap();
    let error = model
        .embed(vec![MultimodalInput {
            videos: vec![MediaBytes {
                bytes: vec![0, 1, 2],
                mime: None,
            }],
            ..Default::default()
        }])
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("video"), "{error}");
}

#[derive(Deserialize)]
struct AudioGolden {
    audio: String,
    embedding: Vec<f32>,
    interleaved_text: String,
    interleaved_embedding: Vec<f32>,
}

fn audio_golden() -> AudioGolden {
    serde_json::from_slice(&std::fs::read(fixtures().join("golden_audio.json")).unwrap())
        .expect("golden_audio.json parses")
}

/// The audio package under test: the directory `INL_TEST_AUDIO_PACKAGE` names (built with
/// `scripts/ane/build_embeddinggemma2_audio.py`; none is published yet).
fn audio_package() -> Option<String> {
    let package = std::env::var("INL_TEST_AUDIO_PACKAGE").ok();
    if package.is_none() {
        eprintln!("skipping: set INL_TEST_AUDIO_PACKAGE to a built audio package directory");
    }
    package
}

fn audio_embedder(package: String) -> AneMultimodalEmbedder {
    AneMultimodalEmbedder::new(AneMultimodalOptions {
        audio_package: Some(package),
        ..AneMultimodalOptions::default()
    })
    .unwrap()
}

fn audio_file(name: &str) -> MediaBytes {
    MediaBytes {
        bytes: std::fs::read(fixtures().join(name)).unwrap(),
        mime: None,
    }
}

fn audio_only(media: MediaBytes) -> MultimodalInput {
    MultimodalInput {
        audios: vec![media],
        ..Default::default()
    }
}

/// `ffmpeg` with arguments; the bytes of its output file, or `None` when it cannot encode.
fn ffmpeg_make(args: &[&str], extension: &str) -> Option<MediaBytes> {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join(format!("out.{extension}"));
    let ffmpeg = std::env::var("INL_FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
    let status = std::process::Command::new(ffmpeg)
        .args(["-y", "-loglevel", "error"])
        .args(args)
        .arg(&out)
        .status()
        .ok()?;
    status.success().then(|| MediaBytes {
        bytes: std::fs::read(&out).unwrap(),
        mime: None,
    })
}

fn metal_engine() -> inl_vision::MultimodalEmbedder {
    inl_vision::MultimodalEmbedder::new(
        inl_vision::MultimodalOptions::default()
            .with_id("google/embeddinggemma-2")
            .with_device(inl_vision::DeviceSpec::parse(Some("metal")).unwrap()),
    )
}

fn fixture_wav() -> String {
    fixtures()
        .join("audio_clip.wav")
        .to_string_lossy()
        .into_owned()
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs an audio package"]
async fn an_audio_clip_matches_the_fp32_reference() {
    let Some(package) = audio_package() else {
        return;
    };
    let golden = audio_golden();
    let model = audio_embedder(package);
    let info = model.load().await.unwrap();
    assert!(info.modalities.contains(&Modality::Audio));
    let started = std::time::Instant::now();
    let vectors = model
        .embed(vec![audio_only(audio_file(&golden.audio))])
        .await
        .unwrap();
    let cos = cosine(&vectors[0], &golden.embedding);
    eprintln!("audio: cosine {cos:.6} in {:?}", started.elapsed());
    let norm: f32 = vectors[0].iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs an audio package"]
async fn audio_inside_a_text_matches_the_fp32_reference() {
    let Some(package) = audio_package() else {
        return;
    };
    let golden = audio_golden();
    let model = audio_embedder(package);
    let vectors = model
        .embed(vec![MultimodalInput {
            text: Some(golden.interleaved_text.clone()),
            audios: vec![audio_file(&golden.audio)],
            ..Default::default()
        }])
        .await
        .unwrap();
    let cos = cosine(&vectors[0], &golden.interleaved_embedding);
    eprintln!("text + audio: cosine {cos:.6}");
    assert!(cos >= MIN_COSINE, "cosine {cos}");
}

/// Compressed formats and a clip past the 30 s cap, against the Metal engine on the very same decoded samples (the
/// golden is a WAV, so it says nothing of a codec).
///
/// Two bars, both set from measurements rather than to pass. The fp16 audio graph is within 0.9998 of the fp32
/// model on broadband signals (30 s of pink noise over ten seeds: 0.99992 at worst, 0.99997 median; a 128 kbit/s mp3
/// of the fixture 0.99999) and within 0.999 on a pure tone, its worst case: a 440 Hz sine scores 0.99975 and a
/// 200 to 4000 Hz chirp 0.99943, because the frames of a tone are alike and the mean pooling has no variety to
/// average the rounding over. 0.999 is also the bar of the golden checks and of the package's own self-test. (An
/// earlier 0.9999 bar for noise sat on the edge of that spread: an unseeded clip scored 0.99989 against Metal.)
#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs an audio package, ffmpeg and Metal"]
async fn an_mp3_and_a_clip_past_the_cap_match_the_metal_engine_on_the_same_samples() {
    let Some(package) = audio_package() else {
        return;
    };
    let wav = fixture_wav();
    let clips = [
        (
            "mp3 128k",
            0.9998,
            ffmpeg_make(&["-i", &wav, "-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
        ),
        (
            "stereo 44.1 kHz mp3",
            0.9998,
            ffmpeg_make(
                &[
                    "-i",
                    &wav,
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                ],
                "mp3",
            ),
        ),
        (
            "45 s pure-tone mp3 (cut at 30 s)",
            0.999,
            ffmpeg_make(
                &[
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=45",
                    "-c:a",
                    "libmp3lame",
                ],
                "mp3",
            ),
        ),
        (
            "45 s noise mp3 (cut at 30 s)",
            0.9998,
            ffmpeg_make(
                &[
                    "-f",
                    "lavfi",
                    "-i",
                    "anoisesrc=d=45:c=pink:a=0.2:r=16000:s=7",
                    "-c:a",
                    "libmp3lame",
                ],
                "mp3",
            ),
        ),
    ];
    let model = audio_embedder(package);
    let metal = metal_engine();
    let mut checked = 0;
    for (name, bar, clip) in clips {
        let Some(clip) = clip else {
            eprintln!("skipping {name}: this ffmpeg cannot encode it");
            continue;
        };
        let ane = model
            .embed(vec![audio_only(clip.clone())])
            .await
            .unwrap()
            .remove(0);
        let reference = metal.embed(vec![audio_only(clip)]).await.unwrap().remove(0);
        let cos = cosine(&ane, &reference);
        eprintln!("{name}: ane~metal {cos:.6} (bar {bar})");
        assert!(
            cos >= bar,
            "{name}: the Neural Engine differs from Metal: {cos}"
        );
        checked += 1;
    }
    assert!(checked > 0, "no clip could be encoded");
}

#[tokio::test]
#[ignore = "downloads the package and compiles it for the Neural Engine; needs an audio package"]
async fn audio_an_image_a_video_and_a_text_share_one_request_without_changing_each_other() {
    let Some(package) = audio_package() else {
        return;
    };
    let golden = golden();
    let model = audio_embedder(package);
    let wav = || audio_only(audio_file(&audio_golden().audio));
    let together = model
        .embed(vec![
            wav(),
            image_only("img_a"),
            text_only(&golden.query.text),
            MultimodalInput {
                text: Some("a clip: <|audio|> and a picture: <|image|>".into()),
                audios: vec![audio_file(&audio_golden().audio)],
                images: vec![image("img_b")],
                ..Default::default()
            },
        ])
        .await
        .unwrap();
    let alone = [
        model.embed(vec![wav()]).await.unwrap().remove(0),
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
            .embed(vec![MultimodalInput {
                text: Some("a clip: <|audio|> and a picture: <|image|>".into()),
                audios: vec![audio_file(&audio_golden().audio)],
                images: vec![image("img_b")],
                ..Default::default()
            }])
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
async fn an_engine_without_an_audio_package_refuses_audio_by_name() {
    let model = embedder();
    model.load().await.unwrap();
    let error = model
        .embed(vec![audio_only(audio_file("audio_clip.wav"))])
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("audio"), "{error}");
    assert!(error.contains("audio package"), "{error}");
}
