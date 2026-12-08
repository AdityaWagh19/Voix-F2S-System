# Documentation Index

The current scope is defined in [`SCOPE.md`](SCOPE.md). If a document conflicts
with it, the scope document wins.

## Core documents

| Document | Use it for |
|---|---|
| [`../README.md`](../README.md) | Project overview, quick start, repository map |
| [`SCOPE.md`](SCOPE.md) | What is in scope, what is not claimed, production gates |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Canonical model path, shapes, artifacts, service/backend contracts |
| [`API.md`](API.md) | HTTP job API, security model, configuration, deployment |
| [`DEMO.md`](DEMO.md) | Face-derived character demo, calibration, results, limits |
| [`QUALITY.md`](QUALITY.md) | Audio-quality defects, fixes, and measured evidence |
| [`SETUP.md`](SETUP.md) | Environment, artifacts, model caches, preflight, CUDA OOM fallback |
| [`RELEASES.md`](RELEASES.md) | Release tags, artifacts, and the two-surface policy |
| [`../web/README.md`](../web/README.md) | Web demo setup, BFF surface, and release notes |

## Evidence and operational records

| Path | Contents |
|---|---|
| [`../results/RESEARCH_STATUS.md`](../results/RESEARCH_STATUS.md) | Short current evidence index |
| [`../results/ci_gate_v2.json`](../results/ci_gate_v2.json) | Canonical retrieval/structure gate |
| [`../results/canonical_hashes.json`](../results/canonical_hashes.json) | SHA-256 pins for canonical checkpoints |
| [`../results/audit/voice_character/calibration.json`](../results/audit/voice_character/calibration.json) | Character-layer calibration |
| [`../results/audit/style_calibration/`](../results/audit/style_calibration/) | Style calibration, real-style bank, and audit |
| [`../results/audit/face_voice_diversity/`](../results/audit/face_voice_diversity/) | Face-to-style diversity report used by calibration |
| [`../results/demo/voice_character_v2/`](../results/demo/voice_character_v2/) | Committed five-face character demo and report |
| [`../results/api/live_smoke_2026-12-03.json`](../results/api/live_smoke_2026-12-03.json) | Two-face live HTTP API smoke, WAV hashes, and cleanup checks |

## Configuration and contracts

| Path | Contents |
|---|---|
| [`../configs/artifacts.yaml`](../configs/artifacts.yaml) | Required/optional artifacts, sizes, hashes, licenses |
| [`../configs/environment.yaml`](../configs/environment.yaml) | Runtime and training defaults |
| [`../configs/hardware.yaml`](../configs/hardware.yaml) | Hardware profiles |
| [`../constraints/README.md`](../constraints/README.md) | Dependency lock scope and regeneration policy |

## Code entry points

| Path | Purpose |
|---|---|
| `voix/service.py` | Frontend-facing synthesis, preflight, capabilities, diagnostics |
| `voix/api/app.py` | FastAPI app factory and six-endpoint job API |
| `voix/api/jobs.py` | In-memory job queue, worker, TTL cleanup |
| `voix/cli.py` | `python -m voix ...` command surface |
| `voix/inference/pipeline.py` | Canonical face-to-waveform pipeline |
| `voix/inference/voice_character.py` | Demo-only character calibration and pitch mapping |
| `voix/models/style_calibration.py` | Gender-matched style translation and norm guard |
| `scripts/demo/run_character_demo.py` | One-command demo launcher and report verifier |
| `scripts/demo/record_web_demo.py` | Playwright walkthrough recorder for the web demo |
| `scripts/demo/check_api.py` | Stdlib-only live API smoke client |
| `scripts/setup/verify_artifacts.py` | Artifact validation and restore |
| `scripts/evaluation/ci_gate_v2.py` | Canonical identity/structure gate |
