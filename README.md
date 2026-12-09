<p align="center">
  <img src="docs/voix_banner.jpg" alt="VOIX: probabilistic face-conditioned voice generation" width="640">
</p>

# VOIX: Probabilistic Face-Conditioned Voice Generation

VOIX is a research/demo system that turns a face image into synthetic speech. It
learns a face-derived voice representation, samples a distribution of candidate
voices, and renders them with a neural text-to-speech backend. It is not an
identity verification or impersonation product.

**Status:** the canonical path is operational end-to-end and passes its
structural gate. Identity fidelity and cross-face distinctness remain the main
open research questions. See [`docs/SCOPE.md`](docs/SCOPE.md).

**Use:** research and demo only. Licensing and consent constraints are in
[Limits and licensing](#limits-and-licensing).

## Demo

60-second walkthrough of the web demo: the overview and license pages, then
three takes generated from one face image.

https://github.com/user-attachments/assets/684fad4f-e21f-49fa-a0c6-8bce921ed6e7

The video shows the real UI and the actual generated takes; the synthesis wait
is labeled as a time-lapse and the narration is synthetic (ElevenLabs). It is a
research demo of synthetic voices, not impersonation. The demo subject
consented to the use of their image. Build details are in
[`docs/DEMO.md`](docs/DEMO.md).

## Two interfaces

VOIX ships two surfaces from one codebase. They share the same model stack,
artifacts, and research restrictions.

| Interface | Best for | Start here |
|---|---|---|
| CLI and Python API | Batch runs, preflight, research scripts | `voix synth`, `voix batch`, [`docs/SETUP.md`](docs/SETUP.md) |
| Web demo | Interactive candidate comparison | [`web/README.md`](web/README.md) |

Release tags: [`cli-v0.1.1`](https://github.com/AdityaWagh19/Voix-F2S-System/releases/tag/cli-v0.1.1) and [`web-v0.1.1`](https://github.com/AdityaWagh19/Voix-F2S-System/releases/tag/web-v0.1.1).
See [`docs/RELEASES.md`](docs/RELEASES.md) for the tag policy.

## Vision

VOIX tests a cross-modal representation-learning hypothesis: facial appearance
carries cues that constrain voice identity, but a face does not determine a
unique voice. The system learns a face-derived voice embedding and samples a
distribution of plausible speaker embeddings for each face. The goal is a
measurable face-conditioned voice generator for research and character demos,
not recovery of a specific person's voice.

## Current scope

| Area | Role | Status |
|---|---|---|
| Face→voice identity and candidate generation | Core | Operational end-to-end |
| One-to-many candidate sampling | Core | Canonical CVAE prior/decoder |
| Demo-only face-derived character sketch | Demo layer | Deterministic, bounded |
| Evaluation-only proxies and gates | Measurement | Post-hoc; never controls synthesis |

No ethnicity or cultural attribute is inferred from the face.

## Architecture

```mermaid
flowchart LR
    A["Face image"] --> B["FaceFeatureV2<br/>560-D (512 + 32 + 16)"]
    B --> C["CFVN<br/>560 → 192"]
    C --> D["e_f_voice<br/>192-D"]
    D --> E["CVAE<br/>192 → 128 → 192"]
    E -->|1–10 candidates| F["Candidate e_s<br/>192-D"]
    F --> G["StyleAdapter<br/>192 → 256"]
    G --> H["StyleTTS2<br/>24 kHz"]
    D -.->|demo only| I["Character layer<br/>bounded pitch offset"]
    I -.-> H
    H --> J["WAV / service response"]
```

### Model stack

`FaceFeatureV2` is the 560-D concatenation of three face-derived streams. The
table lists the serving and evaluation stack and why each component is used.

| Component | Description | Why used |
|---|---|---|
| ArcFace (`buffalo_l`) | Pretrained 512-D face-recognition embedding from the aligned face crop. | Primary appearance-based identity signal. |
| MediaPipe FaceMesh | 468 3-D landmarks reduced to 32 normalized craniofacial distance and angle ratios. | Adds facial-shape cues complementary to ArcFace identity. |
| Demographic prior | 16-D soft distributions over age bin, sex, vocal-age group, and build proxy. | Supplies coarse age/sex context correlated with voice; kept soft, not a hard control. |
| CFVN | 560 → 192 cross-modal network mapping a face vector to `e_f_voice`. | Learns the face-conditioned voice identity representation consumed by the CVAE. |
| CVAE | Conditional VAE with 192-D speaker input/output and a 128-D latent bottleneck. | Models the one-to-many face→voice mapping and samples candidate `e_s`. |
| StyleAdapter | 192 → 256 dual-head MLP: shared trunk, separate timbre and prosody heads. | Projects each candidate into StyleTTS2 style space without retraining the TTS. |
| StyleTTS2 | 24 kHz neural TTS conditioned on text and a 256-D style vector. | Renders the final waveform from text and the sampled voice style. |
| AudioSeal | Optional neural watermark embedded in generated audio. | Provides provenance marking when enabled; off by default. |
| ECAPA / Whisper | Frozen speaker-embedding and ASR models. | ECAPA defines the 192-D training target and measures identity; Whisper supplies WER. Neither runs during rendering. |

`FaceFeatureV2` is formed by per-stream L2 normalization, a fixed seed-42 fusion
projection, and speaker-disjoint z-scoring. The CVAE is the only per-request
sampling stage; all serving components are frozen. Serving applies a
gender-matched style calibration and norm guard, while the demo adds a
deterministic pitch offset from `e_f_voice`; AudioSeal is opt-in. Full shapes
and artifact paths are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quick start

### 1. Setup

**Requirements:** Python 3.10–3.12 (validated on 3.12.1), about 420 MB of
artifacts plus several hundred MB of model caches, and optionally an NVIDIA GPU
with CUDA 12.1. CPU works without a GPU.

```powershell
git clone https://github.com/AdityaWagh19/Voix-F2S-System.git
cd Voix-F2S-System
python scripts/setup/bootstrap_env.py --recreate
.venv\Scripts\Activate.ps1
python scripts/setup/verify_artifacts.py --verbose
python scripts/setup/prefetch_models.py
```

CPU-only machines can add `--device cpu --no-lock` to the bootstrap command.
See [`docs/SETUP.md`](docs/SETUP.md) for manual installation, offline use, and
cache handling.

### 2. Preflight and synthesize

```powershell
python -m voix preflight --json
python -m voix synth -f face.jpg -t "Hello from VOIX." -o output.wav --seed 42
python -m voix synth -f face.jpg -t "Hello from VOIX." -o candidates\ -v 3 --seed 42
python -m voix synth -f face.jpg -t "Hello from VOIX." -o output.wav --device cpu
```

Use a JPEG or PNG with one clearly visible frontal face; if several faces are
detected, the largest is used. Multiple candidates require a directory
destination. The CLI accepts 1–10 voices and temperature `0.1–3.0`; the service
DTO also accepts `0` for one deterministic candidate. `--json` keeps stdout
machine-readable, and watermarking is opt-in.

### 3. Character demo

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg path\to\face-b.jpg `
  --output-dir results\demo\my_character_run
```

The launcher verifies the artifact manifest, runs the demo, and re-checks the
report, calibration, and audio hashes. Add `--evaluate` for post-hoc Whisper WER
and ECAPA. The committed five-face run is
[`results/demo/voice_character_v2/`](results/demo/voice_character_v2/).

### 4. HTTP API

The API is optional and serves the Playground with a small job queue:

```powershell
pip install -e ".[api]"
$env:VOIX_API_KEY = "replace-with-a-long-random-key"
python -m voix serve --host 127.0.0.1 --port 8000
```

It exposes health, capabilities, create-job, job-status, audio, and
delete-job endpoints under `/api/v1`. Uploads are validated and re-encoded,
face files are deleted after synthesis, jobs expire after one hour, and the
API key stays server-side. See [`docs/API.md`](docs/API.md) for the contract,
environment variables, smoke-test script, and local/AWS deployment notes.

### 5. Web interface

With the API running on port 8000, start the Next.js app:

```powershell
cd web
Copy-Item .env.example .env.local
# set VOIX_API_KEY to the same value used by the API
npm ci
npm run build
npm start -- --port 3001
```

Open <http://localhost:3001>. See [`web/README.md`](web/README.md) for the BFF
surface and development commands.

## Evidence

Canonical gate: [`results/ci_gate_v2.json`](results/ci_gate_v2.json).

Protocol: 604 clips from 118 held-out speakers. R@k is face→voice retrieval
recall; chance R@1 is 1/118 = 0.0085. Face-only retrieval with the same fused
features is 0.915 R@1, so the gap is cross-modal rather than a collapsed face
representation.

| Canonical gate (118 speakers, 604 clips) | Value |
|---|---:|
| CFVN test R@1 | 0.0932 |
| Chance R@1 | 0.0085 |
| CFVN R@5 / R@10 | 0.2627 / 0.4068 |
| Adapter output/target cosine | 0.8736 |
| CVAE within-face cosine | 0.2678 |
| CVAE across-face cosine | 0.0449 |
| Gate status | pass |

Five-face demo (one deterministic candidate per face):
[`results/demo/voice_character_v2/report.json`](results/demo/voice_character_v2/report.json).

| Five-face demo (5 faces / 5 clips) | Value |
|---|---:|
| Whisper WER | 0.000 |
| Worst noise floor | -63.7 dBFS |
| Worst SNR proxy | 41.1 dB |
| Pairwise ECAPA mean / max | 0.300 / 0.645 |

The committed run uses one deterministic candidate per face; `--temperature 1.0
--candidates 2` shows within-face variation.

The gate establishes structural non-collapse, not identification accuracy or
perceptual quality. R@1 is 0.0932 against 0.0085 chance — about 11× chance, but
still low in absolute terms. Adapter cosine 0.8736 is slightly below the 0.8980
target-mean baseline; CVAE within-face 0.2678 vs across-face 0.0449 shows the
prior is not collapsed across identities. The demo ECAPA maximum is a male
pair; cross-face distinctness is not guaranteed. These are distributional
results, and WER/ECAPA are computed after synthesis and never select, rank, or
filter candidates.

## Backend interfaces

| Interface | Purpose |
|---|---|
| `VoixService.synthesize(request)` | One synthesis request with CUDA OOM fallback |
| `SynthesisRequest` | Face, text, output, candidates, temperature, selection, seed, overrides, watermark |
| `SynthesisResponse` | Waveforms, timing, backend, watermark, per-candidate acoustic metadata |
| `python -m voix capabilities --json` | Machine-readable supported surface |
| `voix serve` / `/api/v1/*` | HTTP job API for the Playground |

`VoixService` also exposes preflight, batch synthesis, capabilities, and
diagnostics. Full contract: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
API contract: [`docs/API.md`](docs/API.md).

## Releases

| Tag | Surface | Assets |
|---|---|---|
| [`cli-v0.1.1`](https://github.com/AdityaWagh19/Voix-F2S-System/releases/tag/cli-v0.1.1) | CLI | wheel, sdist, `SHA256SUMS` |
| [`web-v0.1.1`](https://github.com/AdityaWagh19/Voix-F2S-System/releases/tag/web-v0.1.1) | Web | source bundle, `SHA256SUMS` |

Each tag labels one surface of the same codebase. They are not separate
branches. See [`docs/RELEASES.md`](docs/RELEASES.md) for versioning and the
release checklist.

## Tests

```powershell
python -m pytest tests/test_cli.py tests/test_service.py tests/test_api.py -q
python -m pytest -q
python scripts/setup/verify_artifacts.py --strict --json
python scripts/setup/prefetch_models.py --check --json
```

## Limits and licensing

- **Licensing and consent.** The canonical weights are research-only and
  VoxCeleb2/InsightFace-derived. StyleTTS2 and AudioSeal have their own terms.
  The MIT code license does not relicense third-party weights or
  dataset-derived features. Public or commercial use is blocked pending license
  review and consent for every face used.
- **No human perceptual validation.** There is no MOS, CMOS, or identification
  study. WER and ECAPA are automatic evaluation-only proxies.
- **No identity or impersonation claim.** The character layer is a bounded demo
  heuristic, not a learned identity mapping; a generated voice is not evidence
  that it belongs to the person in the image.
- **Hardware.** The audited 4.29 GB GPU can run out of memory during cold start
  or multi-voice synthesis. The service retries on CPU and reports the fallback
  reason.

## Layout

`voix/` library · `scripts/` pipeline · `configs/` artifacts · `results/`
evidence · `docs/` guides · `tests/` contracts.

## Documentation

- [`docs/INDEX.md`](docs/INDEX.md) — documentation index
- [`docs/SCOPE.md`](docs/SCOPE.md) — scope of record
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — model path and backend contracts
- [`docs/API.md`](docs/API.md) — HTTP job API and security/deployment notes
- [`docs/DEMO.md`](docs/DEMO.md) — character-demo guide
- [`docs/SETUP.md`](docs/SETUP.md) — setup, artifacts, caches, and diagnostics
- [`docs/RELEASES.md`](docs/RELEASES.md): release tags, artifacts, and checklist
- [`results/RESEARCH_STATUS.md`](results/RESEARCH_STATUS.md) — current evidence index
