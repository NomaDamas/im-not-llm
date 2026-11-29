//! The audio half of EmbeddingGemma 2 on the Neural Engine ships as a package of its own
//! (`scripts/ane/build_embeddinggemma2_audio.py`): the audio `.mlpackage`, a self-test and a manifest that names
//! every file with its size and sha256. This is where such a package is found and checked; compiling and running it
//! is `multimodal`'s business.

use crate::audio::AudioManifest;
use crate::package::{sha256_file, FileSpec, PackageSpec};
use inl_core::hub::hf_repo_at;
use inl_core::{InlError, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The self-test of the package and the blob it reads.
pub(crate) const SELFTEST_FILE: &str = "selftest.json";
pub(crate) const SELFTEST_BLOB: &str = "selftest.bin";

/// The manifest of an audio package (`manifest.json`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AudioPackageManifest {
    pub name: String,
    pub packages: BTreeMap<String, PackageSpec>,
    pub audio: AudioManifest,
    pub files: Vec<FileSpec>,
}

/// A resolved audio package: its files are present under `root`.
pub(crate) struct AudioPackage {
    pub root: PathBuf,
    pub manifest: AudioPackageManifest,
    pub manifest_sha256: String,
}

/// An audio package this crate pins by Hub commit and by the sha256 of that commit's manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KnownAudioPackage {
    /// The checkpoint whose audio tower it is (`--model`).
    pub model: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub manifest_sha256: &'static str,
}

/// Audio packages by model; the package repo id resolves too.
pub(crate) const KNOWN_AUDIO_PACKAGES: &[KnownAudioPackage] = &[KnownAudioPackage {
    model: "google/embeddinggemma-2",
    // Built by `scripts/ane/build_embeddinggemma2_audio.py`.
    repo: "NomaDamas/embeddinggemma-2-audio-ane",
    revision: "0f9c97286f697632e0aaf5c04eb5664cf68be410",
    manifest_sha256: "074ec0f1a7711d382151073572c6053f3ef5730ccb324f2cd9f067f1f40f8667",
}];

/// The pinned audio package `id` names (a model or its package repo), if there is one.
pub(crate) fn known(id: &str) -> Option<&'static KnownAudioPackage> {
    KNOWN_AUDIO_PACKAGES
        .iter()
        .find(|package| package.model == id || package.repo == id)
}

impl AudioPackage {
    /// The `.mlpackage` of the audio functions.
    pub(crate) fn mlpackage(&self) -> Result<&PackageSpec> {
        self.manifest
            .packages
            .get(&self.manifest.audio.package)
            .ok_or_else(|| {
                InlError::Inference(format!(
                    "audio package {}: the audio section names {}, which `packages` lacks",
                    self.manifest.name, self.manifest.audio.package
                ))
            })
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// The files the engine reads: the `.mlpackage`, the self-test and its blob.
    fn needed_files(&self) -> Vec<&FileSpec> {
        let prefix = self
            .mlpackage()
            .map(|spec| format!("{}/", spec.mlpackage))
            .unwrap_or_default();
        self.manifest
            .files
            .iter()
            .filter(|file| {
                (!prefix.is_empty() && file.path.starts_with(&prefix))
                    || file.path == SELFTEST_FILE
                    || file.path == SELFTEST_BLOB
            })
            .collect()
    }

    /// Check every needed file against the manifest: the size always, the sha256 unless `sizes_only`.
    pub(crate) fn verify(&self, sizes_only: bool) -> Result<()> {
        for file in self.needed_files() {
            let path = self.path(&file.path);
            let size = std::fs::metadata(&path)?.len();
            if size != file.size {
                return Err(InlError::Inference(format!(
                    "audio package file {} is {size} bytes, the manifest says {}",
                    file.path, file.size
                )));
            }
            if !sizes_only {
                let sha = sha256_file(&path)?;
                if sha != file.sha256 {
                    return Err(InlError::Inference(format!(
                        "audio package file {} has sha256 {sha}, the manifest says {}",
                        file.path, file.sha256
                    )));
                }
            }
        }
        Ok(())
    }
}

fn parse_manifest(path: &Path) -> Result<(AudioPackageManifest, String)> {
    let bytes = std::fs::read(path)?;
    let manifest_sha256 = hex::encode(Sha256::digest(&bytes));
    let manifest: AudioPackageManifest = serde_json::from_slice(&bytes).map_err(|error| {
        InlError::Config(format!(
            "{}: not an audio package manifest (it needs `audio`, `packages` and `files`): {error}",
            path.display()
        ))
    })?;
    Ok((manifest, manifest_sha256))
}

/// Find the audio package `id` names (a package directory, or a model with a pinned package, fetched into
/// `cache_dir` when it is not there yet) and check it is whole.
pub(crate) fn resolve(id: &str, cache_dir: PathBuf) -> Result<AudioPackage> {
    let local = Path::new(id);
    if local.is_dir() {
        let (manifest, manifest_sha256) = parse_manifest(&local.join("manifest.json"))?;
        let package = AudioPackage {
            root: local.to_path_buf(),
            manifest,
            manifest_sha256,
        };
        package.mlpackage()?;
        for file in package.needed_files() {
            if !package.path(&file.path).is_file() {
                return Err(InlError::Inference(format!(
                    "audio package file {} is missing from {}",
                    file.path,
                    local.display()
                )));
            }
        }
        return Ok(package);
    }
    let Some(pin) = known(id) else {
        let models: Vec<&str> = KNOWN_AUDIO_PACKAGES
            .iter()
            .map(|package| package.model)
            .collect();
        return Err(InlError::Config(format!(
            "no Apple Neural Engine audio package for {id}: name the directory of one built with \
             scripts/ane/build_embeddinggemma2_audio.py, or a model that has one ({})",
            models.join(", ")
        )));
    };
    let repo = hf_repo_at(pin.repo, pin.revision, cache_dir)?;
    let fetch = |name: &str| {
        repo.get(name)
            .map_err(|error| InlError::Inference(format!("ANE audio package {error}")))
    };
    let manifest_path = fetch("manifest.json")?;
    let (manifest, manifest_sha256) = parse_manifest(&manifest_path)?;
    if manifest_sha256 != pin.manifest_sha256 {
        return Err(InlError::Inference(format!(
            "{}@{}: manifest.json sha256 {manifest_sha256} is not the pinned {}",
            pin.repo, pin.revision, pin.manifest_sha256
        )));
    }
    let root = manifest_path
        .parent()
        .expect("a cached file has a snapshot directory")
        .to_path_buf();
    let package = AudioPackage {
        root,
        manifest,
        manifest_sha256,
    };
    package.mlpackage()?;
    let names: Vec<String> = package
        .needed_files()
        .iter()
        .map(|file| file.path.clone())
        .collect();
    for name in names {
        tracing::debug!(repo = pin.repo, file = %name, "fetching ANE audio package file");
        fetch(&name)?;
    }
    Ok(package)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// A package of one tiny function, the way the builder lays it out.
    fn write_package(dir: &Path, weights: &[u8], claimed: &[u8]) {
        let mlpackage = dir.join("EmbeddingGemma2Audio.mlpackage");
        std::fs::create_dir_all(&mlpackage).unwrap();
        std::fs::write(mlpackage.join("weight.bin"), weights).unwrap();
        std::fs::write(dir.join("selftest.json"), b"{}").unwrap();
        std::fs::write(dir.join("selftest.bin"), b"blob").unwrap();
        let entry = |path: &str, bytes: &[u8]| {
            serde_json::json!({"path": path, "size": bytes.len(),
                "sha256": hex::encode(Sha256::digest(bytes))})
        };
        let manifest = serde_json::json!({
            "name": "test-audio-ane",
            "packages": {"EmbeddingGemma2Audio": {"mlpackage": "EmbeddingGemma2Audio.mlpackage", "functions": {}}},
            "audio": {"package": "EmbeddingGemma2Audio",
                "functions": {"audio_125": {"tokens": 125, "frames": 500}}},
            "files": [
                entry("EmbeddingGemma2Audio.mlpackage/weight.bin", claimed),
                entry("selftest.json", b"{}"),
                entry("selftest.bin", b"blob"),
                entry("NOTICE", b"not needed to run"),
            ],
        });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    }

    #[test]
    fn a_package_directory_resolves_and_verifies() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"weights", b"weights");
        let package = resolve(dir.path().to_str().unwrap(), PathBuf::from("/unused")).unwrap();
        assert_eq!(package.manifest.name, "test-audio-ane");
        assert_eq!(package.manifest.audio.functions.len(), 1);
        assert_eq!(
            package.mlpackage().unwrap().mlpackage,
            "EmbeddingGemma2Audio.mlpackage"
        );
        package.verify(false).unwrap();
        assert_eq!(package.manifest_sha256.len(), 64);
    }

    #[test]
    fn only_the_files_the_engine_reads_are_required() {
        // The NOTICE is in the manifest but not on disk: a license file is not needed to run.
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"weights", b"weights");
        assert!(resolve(dir.path().to_str().unwrap(), PathBuf::from("/unused")).is_ok());
        // A file it does read, missing, is named.
        std::fs::remove_file(dir.path().join("selftest.bin")).unwrap();
        let error = resolve(dir.path().to_str().unwrap(), PathBuf::from("/unused"))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("selftest.bin"), "{error}");
    }

    #[test]
    fn a_file_that_differs_from_the_manifest_is_rejected_by_name() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"WEIGHTS", b"weights");
        let package = resolve(dir.path().to_str().unwrap(), PathBuf::from("/unused")).unwrap();
        // Same size: only the hash catches it.
        package.verify(true).unwrap();
        let error = package.verify(false).unwrap_err().to_string();
        assert!(error.contains("weight.bin"), "{error}");
        // A different size is caught without hashing.
        std::fs::write(
            dir.path().join("EmbeddingGemma2Audio.mlpackage/weight.bin"),
            b"longer than claimed",
        )
        .unwrap();
        assert!(package.verify(true).is_err());
    }

    #[test]
    fn embeddinggemma_2_has_a_pinned_audio_package() {
        let pin = known("google/embeddinggemma-2").expect("pinned");
        assert!(pin.repo.contains('/'));
        // A pin is a full commit and a full sha256, so what runs is what was reviewed.
        assert_eq!(pin.revision.len(), 40, "{}", pin.revision);
        assert_eq!(pin.manifest_sha256.len(), 64, "{}", pin.manifest_sha256);
        assert!(pin
            .revision
            .chars()
            .chain(pin.manifest_sha256.chars())
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        // The package repo names it too; anything else does not.
        assert!(known(pin.repo).is_some());
        assert!(known("org/not-a-model").is_none());
    }

    #[test]
    fn an_id_that_is_not_a_package_says_how_to_name_one() {
        let error = resolve("org/not-a-package", PathBuf::from("/unused"))
            .err()
            .unwrap();
        assert!(matches!(&error, InlError::Config(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("audio package"), "{message}");
        assert!(message.contains("directory"), "{message}");
        // It also says which model has a package of its own.
        assert!(message.contains("google/embeddinggemma-2"), "{message}");
    }

    #[test]
    fn a_directory_that_is_not_an_audio_package_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("manifest.json"),
            serde_json::json!({"name": "text-only", "packages": {}, "files": []}).to_string(),
        )
        .unwrap();
        let error = resolve(dir.path().to_str().unwrap(), PathBuf::from("/unused"))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("audio"), "{error}");
    }
}
