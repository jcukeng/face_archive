**English** | [Русский](./README.ru.md) | [中文](./README.zh.md)


face_archive

A local, two-phase face-identity clustering pipeline for large photo archives. No cloud, no vendor lock-in.


WHAT IT IS

face_archive organizes large, unlabeled photo collections by the people in them. Given a directory of images, it detects every face, builds a 512-dimensional embedding for each, and clusters them into visual identities. You then review the resulting groups, name them, and export per-identity vectors (compatible with Arc2Face) or debug symlink folders.

Note: the unit of grouping is a visual identity, not a biological person. Identical twins, or duplicated faces in generated images, collapse into a single identity. This is intended.


KEY FEATURES

- Two-phase architecture: an expensive, resumable extraction phase (Phase A) and a cheap, re-runnable assignment phase (Phase B). Re-tune thresholds and re-cluster in minutes without re-running detection.
- Quality-gated pipeline: every face is scored by size, sharpness, pose and detector confidence, and routed through monotone gates (floor, enroll, update).
- Hysteresis thresholds: T_update is greater than T_match, so being matched enough to get a label does not mean being trusted enough to update the template. This protects centroids from poisoning.
- Quarantine and deferred passes: singletons wait for a second match before becoming an identity (min_samples); weak faces are deferred and re-matched against the mature gallery.
- Co-occurrence constraints: similarity-gated cannot-link rules (twins and clones are tolerated) plus a constrained merge pass to heal fragmentation.
- Threshold calibration: suggests T_merge and T_match per data kind from co-occurrence negatives.
- Per-kind profiles: separate thresholds for generated versus real imagery.
- Arc2Face-compatible export: per-identity normalized centroids as float32 vectors of length 512, with a manifest.
- ComfyUI node: LoadFaceEmbedding feeds exported vectors straight into Arc2Face.
- Policy versus invocation split: the TOML config holds rarely-changing policy; per-run inputs (--path, --kind) come from the CLI. Artifacts live under output/, and the database is kept outside the cleanable tree.


HOW IT WORKS

The pipeline has two phases.

Phase A (extract) scans the input directory, decodes images on a CPU thread pool, runs InsightFace detection and embedding on the GPU, scores the quality of each face, and stores everything in a resumable SQLite database in WAL mode.

Phase B (assign) reads the stored vectors and performs identity assignment (identify, enroll, update), builds co-occurrence constraints, runs a constrained merge pass to heal fragmentation, and finishes with a deferred re-matching pass.

The result is exported either as per-identity vector files with a manifest, or as debug symlink folders grouped by identity.


REQUIREMENTS

- Python 3.11 or newer (uses the standard-library tomllib).
- A CUDA-capable GPU with at least 12 GB of VRAM is recommended (single GPU). CPU also works (device_id = -1).
- Dependencies: numpy, opencv-python, insightface, onnxruntime-gpu, hnswlib.


INSTALLATION

git clone https://github.com/YOUR_HANDLE/face_archive.git
cd face_archive
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp config.example.toml config.toml
(edit config.toml: thresholds and output paths)


QUICK START

Phase A, detect and embed a new batch (resumable):
python -m face_archive --config config.toml extract --path=/data/batch1 --kind=real

Optional, suggest thresholds from co-occurrence negatives:
python -m face_archive --config config.toml calibrate

Phase B, cluster everything (re-runnable, cheap):
python -m face_archive --config config.toml assign

Regenerate artifacts:
python -m face_archive --config config.toml export --clean
python -m face_archive --config config.toml links --clean

Or all of the above in one shot:
python -m face_archive --config config.toml all --path=/data/batch1 --kind=real --clean


COMMANDS

extract - Phase A. Detect and embed a directory into SQLite. Requires --path and --kind. Resumable.
calibrate - Suggest per-kind thresholds from co-occurrence negatives.
assign - Phase B. Identify, enroll, update, then co-occurrence, merge and deferred passes.
export - Write per-identity .npy vectors and a manifest. Use --clean to rebuild.
links - Create debug symlinks grouped by identity. Use --clean to rebuild.
all - Run extract, calibrate, assign, export and links in sequence.


CONFIGURATION

Policy lives in config.toml. See config.example.toml for a fully commented reference.

- engine: model, GPU device, detection size, reader pool, batch size.
- assignment: min_samples, ANN parameters, merge passes.
- calibration: quantile, minimum number of samples, margin.
- output: artifact root (base) and relative paths.
- quality: global floor, enroll and update gates.
- kinds: per-kind thresholds (T_match, T_match_lowq, T_update, T_merge, T_distinct).


PROJECT STRUCTURE

config.example.toml - fully commented reference config
requirements.txt - Python dependencies
face_archive/cli.py - CLI, dependency factory, orchestration
face_archive/config.py - TOML loading, validation, per-kind resolution
face_archive/models.py - domain dataclasses and enums
face_archive/database.py - SQLite repository (WAL, resumable)
face_archive/engine.py - InsightFace adapter and image input/output
face_archive/ann.py - hnswlib adapter (upsert, remove, query)
face_archive/quality.py - quality-gate strategy
face_archive/extraction.py - Phase A pipeline
face_archive/assignment.py - Phase B: identify, enroll, update, deferred
face_archive/merging.py - constrained merge pass
face_archive/analysis.py - co-occurrence and calibration
face_archive/export.py - vectors and symlinks
face_archive/util.py - math and computer-vision helpers
comfyui_nodes/face_archive_loader/__init__.py - ComfyUI LoadFaceEmbedding node


LICENSE

This project is licensed under the BSD 3-Clause License. See the LICENSE file for details.


AUTHORS

Primary author: s.b.(jcukeng)
Co-author: Qwen - a large language model developed by Alibaba Group, who co-designed and co-implemented this project alongside the author.


ACKNOWLEDGEMENTS

The author gratefully acknowledges Alibaba Group (the Qwen team) and China for providing free access to state-of-the-art AI models, without which this project would not have been possible.