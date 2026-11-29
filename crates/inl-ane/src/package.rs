//! Model packages: where they come from, what they hold, and turning one into
//! a compiled Core ML model on this Mac.
//!
//! A package is a directory with `manifest.json` (function signatures and
//! every file's size and sha256), the text `.mlpackage`, the token table, the
//! tokenizer and a self-test. Known models resolve to a Hub repo pinned at a
//! commit and to the sha256 of that commit's manifest, so every byte that runs
//! is checked against a hash compiled into this crate.

use crate::layout::Family;
use crate::vision::{VisionManifest, POSITION_TABLE_FILE};
use inl_core::hub::hf_repo_at;
use inl_core::{InlError, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// A model this crate has a pinned package for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownPackage {
    /// The original checkpoint id callers name (`--model`).
    pub model: &'static str,
    /// Hub repo of the Core ML package.
    pub repo: &'static str,
    pub revision: &'static str,
    pub manifest_sha256: &'static str,
    pub family: Family,
    /// Served on the Neural Engine when the caller names no device on Apple
    /// silicon. EmbeddingGemma 2 is opt-in: this project keeps it out of
    /// fp16 unless asked for.
    pub default_on_apple: bool,
}

/// Packages by model; the package repo id resolves too.
pub const KNOWN_PACKAGES: &[KnownPackage] = &[
    KnownPackage {
        model: "google/embeddinggemma-2",
        // ANERun's package, text and image halves
        // (https://github.com/junmo-kim/ANERun). The Hub repo keeps one commit:
        // the previous pin (e97c928) no longer resolves there, so a machine
        // without it cached could not fetch the package at all.
        repo: "junmo-k/embeddinggemma-2-ane",
        revision: "97558c0a567bd56e04f1a9945d69a16e1628587b",
        manifest_sha256: "91ff64fc39cec9a55ea51eeab8440425093728df57b20770f04fe55989231d6e",
        family: Family::Gemma2,
        default_on_apple: false,
    },
    KnownPackage {
        model: "Qwen/Qwen3-Embedding-0.6B",
        // Built by `scripts/ane/build_qwen3.py`.
        repo: "NomaDamas/qwen3-embedding-0.6b-ane",
        revision: "7011f9648c165a57e0c305346e469461e985d8c1",
        manifest_sha256: "8e68df2b9d34a13f984a32ed74dbfdbe5788e0c6ee867e790f6a6f2051fd50d9",
        family: Family::Qwen3,
        default_on_apple: true,
    },
    KnownPackage {
        model: "nlpai-lab/KURE-Sparse-nano",
        // Built by `scripts/ane/build_modernbert_splade.py`.
        repo: "NomaDamas/kure-sparse-nano-ane",
        revision: "909661c27dcc84835068185d9aca3e5e7d13d52b",
        manifest_sha256: "f4182ca49fa5d2e1cac10ec29d7c3ac46663c9f60413f9b1a9449fcbcb2c6069",
        family: Family::ModernBertSplade,
        default_on_apple: true,
    },
];

pub(crate) fn known(id: &str) -> Option<&'static KnownPackage> {
    KNOWN_PACKAGES
        .iter()
        .find(|package| package.model == id || package.repo == id)
}

/// The family of the package `id` names (a known model, its package repo, or
/// a local package directory), without downloading anything; `None` when it
/// names no package.
pub(crate) fn family_of(id: &str) -> Result<Option<Family>> {
    if let Some(known) = known(id) {
        return Ok(Some(known.family));
    }
    let manifest = Path::new(id).join("manifest.json");
    if manifest.is_file() {
        return parse_manifest(&manifest).map(|(_, _, family)| Some(family));
    }
    Ok(None)
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Manifest {
    pub name: String,
    pub embedding: EmbeddingSpec,
    pub token_table: TokenTableSpec,
    pub packages: BTreeMap<String, PackageSpec>,
    pub files: Vec<FileSpec>,
    /// The image half of a multimodal package (absent in a text-only one).
    #[serde(default)]
    pub vision: Option<VisionManifest>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct EmbeddingSpec {
    pub dim: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TokenTableSpec {
    pub file: String,
    pub shape: [usize; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PackageSpec {
    pub mlpackage: String,
    pub functions: BTreeMap<String, FunctionSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct FunctionSpec {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl TensorSpec {
    pub(crate) fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct FileSpec {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// One half of a package, hashed and compiled on its own: a text-only user
/// never fetches, hashes or compiles the vision half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    /// The text `.mlpackage`, token table, tokenizer and self-test.
    Text,
    /// The vision `.mlpackage` and the position table.
    Vision,
}

/// A resolved package: its files are present under `root`.
pub(crate) struct Package {
    pub root: PathBuf,
    pub manifest: Manifest,
    pub manifest_sha256: String,
    pub family: Family,
    /// The caller serves images: the vision half is part of the package.
    pub with_vision: bool,
}

impl Package {
    /// The text package of the manifest.
    pub(crate) fn text(&self) -> &PackageSpec {
        &self.manifest.packages[self.family.package_name()]
    }

    /// The vision section of the manifest.
    pub(crate) fn vision(&self) -> Result<&VisionManifest> {
        self.manifest.vision.as_ref().ok_or_else(|| {
            InlError::Config(format!(
                "package {} has no vision functions: it serves text only",
                self.manifest.name
            ))
        })
    }

    /// The vision `.mlpackage` of the manifest.
    pub(crate) fn vision_package(&self) -> Result<&PackageSpec> {
        let name = &self.vision()?.package;
        self.manifest.packages.get(name).ok_or_else(|| {
            InlError::Inference(format!(
                "package {}: the vision section names {name}, which `packages` lacks",
                self.manifest.name
            ))
        })
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// The files of one half of the package. The text half is the text
    /// `.mlpackage`, token table, tokenizer, self-test and a SPLADE package's
    /// pooling; the vision half is the vision `.mlpackage` and the position
    /// table. A prebuilt `.mlmodelc` is never read: it is compiled for
    /// another OS build.
    pub(crate) fn part_files(&self, part: Part) -> Vec<&FileSpec> {
        match part {
            Part::Text => {
                let mlpackage = format!("{}/", self.text().mlpackage);
                let mut singles = vec![
                    self.manifest.token_table.file.as_str(),
                    "tokenizer.json",
                    "selftest.json",
                    "selftest.bin",
                ];
                if self.family.is_sparse() {
                    singles.push(SPLADE_POOLING_FILE);
                }
                self.manifest
                    .files
                    .iter()
                    .filter(|file| {
                        file.path.starts_with(&mlpackage) || singles.contains(&file.path.as_str())
                    })
                    .collect()
            }
            Part::Vision => {
                let Ok(spec) = self.vision_package() else {
                    return Vec::new();
                };
                let mlpackage = format!("{}/", spec.mlpackage);
                self.manifest
                    .files
                    .iter()
                    .filter(|file| {
                        file.path.starts_with(&mlpackage) || file.path == POSITION_TABLE_FILE
                    })
                    .collect()
            }
        }
    }

    /// Every file this caller reads: the text half, plus the vision half
    /// when it serves images.
    pub(crate) fn needed_files(&self) -> Vec<&FileSpec> {
        let mut files = self.part_files(Part::Text);
        if self.with_vision {
            files.extend(self.part_files(Part::Vision));
        }
        files
    }
}

/// A SPLADE package's pooling: the checkpoint's `ShiftedTopKSpladePooling`
/// `config.json` (prefix tokens, masked vocabulary, canonical fold).
pub(crate) const SPLADE_POOLING_FILE: &str = "splade_pooling.json";

fn parse_manifest(path: &Path) -> Result<(Manifest, String, Family)> {
    let bytes = std::fs::read(path)?;
    let sha = hex::encode(Sha256::digest(&bytes));
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|error| {
        InlError::Inference(format!(
            "{}: invalid package manifest: {error}",
            path.display()
        ))
    })?;
    let family = manifest
        .packages
        .keys()
        .find_map(|name| Family::from_package_name(name))
        .ok_or_else(|| {
            InlError::Config(format!(
                "{}: no text package this engine runs (packages: {})",
                path.display(),
                manifest
                    .packages
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    Ok((manifest, sha, family))
}

/// Find the package for `id` (a known model, its package repo, or a local
/// package directory) and make its files present. When `with_vision` is true
/// the package must carry a vision section and its vision files are fetched
/// too. Blocking: may download.
pub(crate) fn resolve(id: &str, cache_dir: PathBuf, with_vision: bool) -> Result<Package> {
    let local = Path::new(id);
    if local.is_dir() {
        let (manifest, manifest_sha256, family) = parse_manifest(&local.join("manifest.json"))?;
        let package = Package {
            root: local.to_path_buf(),
            manifest,
            manifest_sha256,
            family,
            with_vision,
        };
        if with_vision {
            package.vision_package()?;
        }
        for file in package.needed_files() {
            if !package.path(&file.path).is_file() {
                return Err(InlError::Inference(format!(
                    "package file {} is missing from {}",
                    file.path,
                    local.display()
                )));
            }
        }
        return Ok(package);
    }
    let Some(known) = known(id) else {
        return Err(InlError::Config(format!(
            "no Apple Neural Engine package for {id}: use one of {} or a local package directory",
            KNOWN_PACKAGES
                .iter()
                .map(|package| package.model)
                .collect::<Vec<_>>()
                .join(", ")
        )));
    };
    let repo = hf_repo_at(known.repo, known.revision, cache_dir)?;
    let fetch = |name: &str| {
        repo.get(name)
            .map_err(|error| InlError::Inference(format!("ANE package {error}")))
    };
    let manifest_path = fetch("manifest.json")?;
    let (manifest, manifest_sha256, family) = parse_manifest(&manifest_path)?;
    if manifest_sha256 != known.manifest_sha256 {
        return Err(InlError::Inference(format!(
            "{}@{}: manifest.json sha256 {manifest_sha256} is not the pinned {}",
            known.repo, known.revision, known.manifest_sha256
        )));
    }
    let root = manifest_path
        .parent()
        .expect("a cached file has a snapshot directory")
        .to_path_buf();
    let package = Package {
        root,
        manifest,
        manifest_sha256,
        family,
        with_vision,
    };
    if with_vision {
        package.vision_package()?;
    }
    let names: Vec<String> = package
        .needed_files()
        .iter()
        .map(|file| file.path.clone())
        .collect();
    for name in names {
        tracing::debug!(repo = known.repo, file = %name, "fetching ANE package file");
        fetch(&name)?;
    }
    Ok(package)
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Check every file of `part` against the manifest: the size always, the
/// sha256 unless `sizes_only` (a stamp says this manifest's part was hashed
/// before).
pub(crate) fn verify(package: &Package, part: Part, sizes_only: bool) -> Result<()> {
    for file in package.part_files(part) {
        let path = package.path(&file.path);
        let size = std::fs::metadata(&path)?.len();
        if size != file.size {
            return Err(InlError::Inference(format!(
                "package file {} is {size} bytes, the manifest says {}",
                file.path, file.size
            )));
        }
        if !sizes_only {
            let sha = sha256_file(&path)?;
            if sha != file.sha256 {
                return Err(InlError::Inference(format!(
                    "package file {} has sha256 {sha}, the manifest says {}",
                    file.path, file.sha256
                )));
            }
        }
    }
    Ok(())
}

/// Where this package's compiled model lives: one directory per manifest, so
/// a new package revision never reuses an old compile.
pub(crate) fn compiled_dir(package: &Package, cache_dir: &Path) -> PathBuf {
    cache_dir.join("ane").join(format!(
        "{}-{}",
        package.manifest.name,
        &package.manifest_sha256[..16]
    ))
}

/// Copy `from` (a directory whose files may be Hub-cache symlinks) to `to`
/// with real files: Core ML's compiler rejects symlinked weights. Hard links
/// where the volume allows, else copies.
pub(crate) fn materialize(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let source = entry.path();
        let target = to.join(entry.file_name());
        let resolved = std::fs::canonicalize(&source)?;
        if resolved.is_dir() {
            materialize(&resolved, &target)?;
        } else if std::fs::hard_link(&resolved, &target).is_err() {
            std::fs::copy(&resolved, &target)?;
        }
    }
    Ok(())
}

/// Recursive copy of a plain directory tree.
pub(crate) fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_package(dir: &Path, weights: &[u8], claimed: &[u8]) {
        let mlpackage = dir.join("EmbeddingGemma2Text.mlpackage");
        std::fs::create_dir_all(&mlpackage).unwrap();
        std::fs::write(mlpackage.join("weight.bin"), weights).unwrap();
        for name in [
            "embeddings.bf16",
            "tokenizer.json",
            "selftest.json",
            "selftest.bin",
        ] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        let entry = |path: &str, bytes: &[u8]| serde_json::json!({"path": path, "size": bytes.len(), "sha256": hex::encode(Sha256::digest(bytes))});
        let mut files = vec![entry("EmbeddingGemma2Text.mlpackage/weight.bin", claimed)];
        for name in [
            "embeddings.bf16",
            "tokenizer.json",
            "selftest.json",
            "selftest.bin",
        ] {
            files.push(entry(name, b"x"));
        }
        let manifest = serde_json::json!({
            "name": "test-ane",
            "embedding": {"dim": 768},
            "token_table": {"file": "embeddings.bf16", "shape": [1, 512]},
            "packages": {"EmbeddingGemma2Text": {"mlpackage": "EmbeddingGemma2Text.mlpackage", "functions": {}}},
            "files": files,
        });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    }

    #[test]
    fn a_local_package_is_verified_against_its_manifest() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"weights", b"weights");
        let package = resolve(
            dir.path().to_str().unwrap(),
            dir.path().join("cache"),
            false,
        )
        .unwrap();
        assert_eq!(package.family, Family::Gemma2);
        verify(&package, Part::Text, false).unwrap();
    }

    #[test]
    fn a_file_that_differs_from_the_manifest_is_rejected_by_name() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"weights", b"WEIGHTS");
        let package = resolve(
            dir.path().to_str().unwrap(),
            dir.path().join("cache"),
            false,
        )
        .unwrap();
        // Same size: only the hash catches it.
        verify(&package, Part::Text, true).unwrap();
        let error = verify(&package, Part::Text, false).unwrap_err().to_string();
        assert!(error.contains("weight.bin"), "{error}");
    }

    /// `write_package` plus the vision half: its `.mlpackage`, the position
    /// table and a `vision` manifest section.
    fn write_vision_package(dir: &Path, vision_weights: &[u8], claimed: &[u8]) {
        write_package(dir, b"weights", b"weights");
        let mlpackage = dir.join("EmbeddingGemma2Vision.mlpackage");
        std::fs::create_dir_all(&mlpackage).unwrap();
        std::fs::write(mlpackage.join("weight.bin"), vision_weights).unwrap();
        std::fs::write(dir.join("position_embeddings.f16"), b"p").unwrap();
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        let entry = |path: &str, bytes: &[u8]| serde_json::json!({"path": path, "size": bytes.len(), "sha256": hex::encode(Sha256::digest(bytes))});
        let files = manifest["files"].as_array_mut().unwrap();
        files.push(entry("EmbeddingGemma2Vision.mlpackage/weight.bin", claimed));
        files.push(entry("position_embeddings.f16", b"p"));
        manifest["vision"] = serde_json::json!({
            "package": "EmbeddingGemma2Vision",
            "functions": {"vision_70": {"max_tokens": 70, "patches": 630}},
        });
        manifest["packages"]["EmbeddingGemma2Vision"] = serde_json::json!({
            "mlpackage": "EmbeddingGemma2Vision.mlpackage", "functions": {}});
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    }

    #[test]
    fn the_vision_files_are_needed_only_when_vision_is_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        write_vision_package(dir.path(), b"pixels", b"pixels");
        let id = dir.path().to_str().unwrap();
        let text_only = resolve(id, dir.path().join("cache"), false).unwrap();
        let names = |package: &Package| -> Vec<String> {
            package
                .needed_files()
                .iter()
                .map(|f| f.path.clone())
                .collect()
        };
        assert!(!names(&text_only)
            .iter()
            .any(|n| n.contains("Vision") || n.contains("position_embeddings")));
        let with_vision = resolve(id, dir.path().join("cache"), true).unwrap();
        let wanted = names(&with_vision);
        assert!(wanted.contains(&"EmbeddingGemma2Vision.mlpackage/weight.bin".to_string()));
        assert!(wanted.contains(&"position_embeddings.f16".to_string()));
        // The text half is the same in both.
        assert!(wanted.contains(&"EmbeddingGemma2Text.mlpackage/weight.bin".to_string()));
        assert_eq!(with_vision.vision().unwrap().budgets(), [70]);
        assert_eq!(
            with_vision.vision_package().unwrap().mlpackage,
            "EmbeddingGemma2Vision.mlpackage"
        );
    }

    #[test]
    fn a_text_only_user_is_not_held_to_vision_files_that_are_missing() {
        let dir = tempfile::tempdir().unwrap();
        write_vision_package(dir.path(), b"pixels", b"pixels");
        std::fs::remove_file(dir.path().join("position_embeddings.f16")).unwrap();
        let id = dir.path().to_str().unwrap();
        assert!(resolve(id, dir.path().join("cache"), false).is_ok());
        let error = resolve(id, dir.path().join("cache"), true)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("position_embeddings.f16"), "{error}");
    }

    #[test]
    fn a_vision_file_that_differs_from_the_manifest_is_rejected_by_name() {
        let dir = tempfile::tempdir().unwrap();
        write_vision_package(dir.path(), b"PIXELS", b"pixels");
        let package =
            resolve(dir.path().to_str().unwrap(), dir.path().join("cache"), true).unwrap();
        // The text half is intact; only the vision part fails, and only on the hash.
        verify(&package, Part::Text, false).unwrap();
        verify(&package, Part::Vision, true).unwrap();
        let error = verify(&package, Part::Vision, false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("EmbeddingGemma2Vision.mlpackage/weight.bin"),
            "{error}"
        );
    }

    #[test]
    fn a_package_without_a_vision_section_cannot_serve_images() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path(), b"weights", b"weights");
        let error = resolve(dir.path().to_str().unwrap(), dir.path().join("cache"), true)
            .err()
            .unwrap();
        assert!(matches!(&error, InlError::Config(_)), "{error}");
        assert!(error.to_string().contains("vision"), "{error}");
    }

    #[test]
    fn an_unknown_model_names_the_supported_ones() {
        let dir = tempfile::tempdir().unwrap();
        let error = resolve("org/not-a-package", dir.path().to_path_buf(), false)
            .err()
            .unwrap();
        assert!(matches!(&error, InlError::Config(_)), "{error}");
        assert!(
            error.to_string().contains("google/embeddinggemma-2"),
            "{error}"
        );
    }

    #[test]
    fn every_known_package_is_pinned_by_a_full_commit_and_a_manifest_hash() {
        let hex = |s: &str, len: usize| s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit());
        for package in KNOWN_PACKAGES {
            assert!(
                hex(package.revision, 40),
                "{}: {}",
                package.model,
                package.revision
            );
            assert!(
                hex(package.manifest_sha256, 64),
                "{}: {}",
                package.model,
                package.manifest_sha256
            );
        }
    }

    #[test]
    fn a_model_resolves_by_checkpoint_and_by_package_repo() {
        assert_eq!(
            known("google/embeddinggemma-2"),
            known("junmo-k/embeddinggemma-2-ane")
        );
        assert!(known("google/embeddinggemma-2").is_some());
    }

    #[test]
    fn materialize_replaces_symlinks_with_real_files() {
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("blob");
        std::fs::write(&blob, b"data").unwrap();
        let source = dir.path().join("pkg/Data");
        std::fs::create_dir_all(&source).unwrap();
        std::os::unix::fs::symlink(&blob, source.join("weight.bin")).unwrap();
        let target = dir.path().join("out");
        materialize(&dir.path().join("pkg"), &target).unwrap();
        let copied = target.join("Data/weight.bin");
        assert!(!std::fs::symlink_metadata(&copied)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(std::fs::read(copied).unwrap(), b"data");
    }
}
