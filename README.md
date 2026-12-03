# VOIX — Face-to-Voice Synthesis

VOIX is a research/demo system that maps a face image to a distribution of
plausible synthetic voices and renders speech with a neural TTS backend. It is
built for controlled experiments and demos, not identity verification,
impersonation, production deployment, or commercial use.

**Current status:** the canonical face-to-voice path is working end-to-end. The
identity link remains weak, candidate diversity is measurable but not
guaranteed, and the character layer is a heuristic demo sketch. There is no
human perceptual validation (MOS/CMOS or identification study). See
[`docs/SCOPE.md`](docs/SCOPE.md) for the scope of record.

## Current scope

| Area | Role | Status |
|---|---|---|
| Face→voice identity and candidate generation | Core | Working end-to-end; identity fidelity still needs improvement |
| One-to-many candidate sampling | Core | CVAE prior/decoder path is canonical; diversity is measurable, not guaranteed |
| Demo-only face-derived character sketch | Demo layer | Deterministic, bounded pitch offset from frozen CFVN `e_f_voice`; heuristic, not human-validated |
| Evaluation-only proxies and gates | Measurement | WER, ECAPA, and external recognizers are evaluation-only; they never control synthesis |

Only the capabilities in the table above are part of the current surface. No
face-derived demographic attribute is inferred or exposed as a control.

## Canonical path

```
face image
  -> FaceFeatureV2 (ArcFace + FaceMesh + demographic estimates)
  -> frozen CFVN -> 192-D e_f_voice
  -> frozen CVAE -> candidate speaker embedding e_s
  -> frozen StyleAdapter -> 256-D StyleTTS2 style
  -> frozen StyleTTS2 -> 24 kHz waveform
```

The demo-only character layer reads the deterministic `e_f_voice` embedding,
projects it onto a fixed calibration direction, and applies a bounded pitch
offset. It does not change the canonical checkpoints or the serving path. See
[`docs/DEMO.md`](docs/DEMO.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository map

```
README.md                     entry point
docs/
  INDEX.md                    documentation index
  SCOPE.md                    scope of record
  ARCHITECTURE.md             canonical model path, contracts, artifacts
  DEMO.md                     face-derived character demo
  SETUP.md                    environment, artifacts, preflight, OOM handling
configs/
  artifacts.yaml              artifact manifest and SHA-256 pins
  environment.yaml            runtime and training defaults
  hardware.yaml               hardware profiles
constraints/                  validated dependency pins
data/processed/               local corpus outputs (ignored by git)
checkpoints/                  local model weights (ignored by git)
results/
  ci_gate_v2.json             canonical identity/structure gate
  canonical_hashes.json       hashes of the canonical checkpoints
  RESEARCH_STATUS.md          short evidence index
  audit/                      current calibration and diversity evidence
  demo/voice_character_v2/    committed five-face character demo
scripts/
  setup/                      bootstrap, artifact verification, cache prefetch
  data/                       corpus download and feature extraction
  training/                   CFVN, CVAE, adapter, and calibration training
  evaluation/                 corpus, identity, and serving-parity evaluation
  audit/                      objective audio, diversity, and calibration audits
  demo/                       character-demo launcher and generator
voix/
  data/                       face features, demographics, presets, video I/O
  models/                     CFVN, CVAE, adapter, TTS backend, watermarking
  training/                   training loops and losses
  evaluation/                 retrieval, gates, audio metrics/proxies
  inference/                  pipeline, candidate selection, character layer
  service.py                  high-level request/response service for frontends
  cli.py                      command-line interface
tests/                        unit and contract tests
```

## Quick start

### 1. Environment

Python 3.10–3.12 is supported; 3.12 is the validated version.

```powershell
python scripts/setup/bootstrap_env.py --recreate
.venv\Scripts\Activate.ps1
```

For CPU-only machines:

```powershell
python scripts/setup/bootstrap_env.py --recreate --device cpu --no-lock
```

The bootstrap script creates an isolated virtual environment, installs the
serving dependencies, runs `pip check`, and performs a non-fatal preflight.
See [`docs/SETUP.md`](docs/SETUP.md) for manual installation and offline use.

### 2. Artifacts and caches

Model weights and processed data are intentionally excluded from git.
`configs/artifacts.yaml` is the source of truth for required files, sizes,
SHA-256 digests, and licenses.

```powershell
python scripts/setup/verify_artifacts.py --verbose
python scripts/setup/prefetch_models.py
python scripts/setup/prefetch_models.py --check
```

The five required families are the CFVN, CVAE, StyleAdapter, FaceFeatureV2
scaler, and the face-analysis models (MediaPipe FaceLandmarker plus the five
`buffalo_l` ONNX files). ECAPA is optional and evaluation-only.

### 3. Preflight

```powershell
python -m voix preflight --json
python -m voix preflight -f face.jpg -o output.wav -v 1 --json
```

Preflight checks artifacts, model caches, device selection, and output-path
shape before any model is loaded.

### 4. Synthesize

```powershell
# One voice, default accelerator
python -m voix synth -f face.jpg -t "Hello from VOIX." -o output.wav --seed 42

# Several candidates; a directory is required for multiple voices
python -m voix synth -f face.jpg -t "Hello from VOIX." -o candidates\ -v 3 --seed 42

# CPU smoke test
python -m voix synth -f face.jpg -t "Hello from VOIX." -o output.wav --device cpu
```

Watermarking is opt-in and off by default. The CLI bounds voice count to 1–10
and temperature to 0.1–3.0. Progress is written to stderr so `--json` keeps
stdout machine-readable.

### 5. Character demo

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg path\to\face-b.jpg `
  --output-dir results\demo\my_character_run
```

The launcher verifies the artifact manifest, runs the demo, and re-checks the
report, calibration, and audio hashes. Add `--evaluate` to compute
evaluation-only Whisper WER and ECAPA after all audio has been written. The
committed five-face prototype is `results/demo/voice_character_v2/`.

## Evidence

The canonical gate is [`results/ci_gate_v2.json`](results/ci_gate_v2.json):

| Check | Value |
|---|---:|
| CFVN test R@1 | 0.0932 |
| Chance R@1 | 0.0085 |
| CFVN R@5 / R@10 | 0.2627 / 0.4068 |
| Adapter output/target cosine | 0.8736 |
| CVAE decoder within-face cosine | 0.2678 |
| CVAE decoder across-face cosine | 0.0449 |
| Gate status | pass |

The gate shows that the path is structurally non-collapsed. It is not an
accuracy or perceptual-quality guarantee. The five-face character demo reports
WER `0.000`, minimum noise floor `-63.7 dBFS`, minimum SNR proxy `41.1 dB`, and
evaluation-only ECAPA mean `0.300` / max `0.645`. The maximum is a male pair; it
is a reminder that cross-face distinctness is not guaranteed.

WER and ECAPA are computed after synthesis and are never used to select, rank,
or filter candidates. There is no human MOS, CMOS, or identification result.

## Backend interfaces

- `voix.service.VoixService` exposes synthesis, batch synthesis, preflight,
  capabilities, and system information without depending on the CLI.
- `voix.service.SynthesisRequest` is the request DTO for a frontend: face
  reference, text, output path, candidate count, temperature, selection mode,
  seed, optional gender/age override, and watermark flag.
- `voix.service.SynthesisResponse` returns waveforms, sample rate, timing,
  backend, watermark status, and per-candidate acoustic metadata.
- `python -m voix capabilities --json` reports the supported surface for a
  dashboard or integration test.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full contract.

## Tests

```powershell
# Fast contracts
python -m pytest tests/test_cli.py tests/test_service.py tests/test_artifacts.py -q

# Full suite; artifact-dependent tests skip when local weights are absent
python -m pytest -q

# Artifact and cache gates
python scripts/setup/verify_artifacts.py --strict --json
python scripts/setup/prefetch_models.py --check --json
```

## Limits and licensing

- The face→voice identity link is weak: CFVN R@1 is 0.0932 against 0.0085
  chance on the held-out V2 test split.
- Candidate diversity is a distributional property, not a guarantee that every
  pair of candidates sounds distinct.
- The character layer is a bounded heuristic, not a learned identity mapping,
  not impersonation, and not evidence that a voice belongs to the person in the
  image. It has no human validation.
- Cross-face identity distinctness is unresolved; the five-face demo has one
  male pair at evaluation-only ECAPA `0.645`.
- The canonical models are research-only and VoxCeleb2/InsightFace-derived.
  StyleTTS2 and AudioSeal carry their own terms. The repository's MIT code
  license does not relicense third-party weights or dataset-derived features.
- Public or commercial use is blocked pending license review and consent for
  every face used in a demo.
- The audited 4.29 GB GPU can run out of memory during cold start or multi-voice
  synthesis. The service retries on CPU and reports the fallback reason.

## Documentation

- [`docs/INDEX.md`](docs/INDEX.md) — documentation index
- [`docs/SCOPE.md`](docs/SCOPE.md) — scope of record
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — model path and backend contracts
- [`docs/DEMO.md`](docs/DEMO.md) — character-demo guide
- [`docs/SETUP.md`](docs/SETUP.md) — setup, artifacts, caches, and diagnostics
- [`results/RESEARCH_STATUS.md`](results/RESEARCH_STATUS.md) — current evidence index
