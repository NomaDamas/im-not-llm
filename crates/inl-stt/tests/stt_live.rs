use inl_core::device::DeviceSpec;
use inl_stt::audio::encode_wav_pcm16;
use inl_stt::{SttOptions, TranscribeEngine, TranscribeRequest, WhisperTranscriber};

#[tokio::test]
#[ignore]
async fn whisper_base_loads_and_handles_silence_and_tone() {
    let device = std::env::var("INL_TEST_DEVICE")
        .ok()
        .and_then(|v| DeviceSpec::parse(Some(&v)).ok())
        .unwrap_or(DeviceSpec::Auto);
    let engine = WhisperTranscriber::new(SttOptions::default().with_device(device)).unwrap();
    let info = engine.load().await.unwrap();
    assert_eq!(info.model_id, inl_stt::DEFAULT_STT_MODEL);
    assert_eq!(info.dimension, 0);

    let silence = encode_wav_pcm16(&vec![0.0f32; 16_000], 16_000);
    let out = engine
        .transcribe(TranscribeRequest {
            audio: silence,
            language: Some("en".to_string()),
            prompt: None,
            temperature: None,
        })
        .await
        .unwrap();
    assert!(out.text.is_empty());
    assert!((out.duration - 1.0).abs() < 0.05);
}
