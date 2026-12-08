# VOIX Architecture

This document describes the current serving path, the demo-only character
layer, the artifact contract, and the backend interfaces. The scope of record
is [`SCOPE.md`](SCOPE.md).

## 1. Canonical face-to-voice path

```
face image
  -> FaceFeatureV2 (560-D)
       ArcFace identity embedding (512-D)
       FaceMesh geometry
       demographic estimates (gender, age)
  -> face scaler (train-split z-score)
  -> frozen CFVN (560 -> 192)
       e_f_voice
  -> frozen CVAE (192 -> 128 latent -> 192)
       candidate e_s
  -> frozen StyleAdapter (192 -> 256)
       StyleTTS2 style vector
  -> frozen StyleTTS2 (24 kHz waveform)
  -> optional AudioSeal watermark
```

The five learned components are frozen for serving:

| Component | Shape / role | Artifact |
|---|---|---|
| FaceFeatureV2 | 560-D face representation | `data/processed/voxceleb2_v2/face_scaler_v2.pt` |
| CFVN | 560 → 192 face-derived voice identity | `results/checkpoints/cfvn_v2_best.pt` |
| CVAE | 192 → 128 latent → 192 candidate embedding | `checkpoints/cvae_cfvn_face192_latent128_diversity.pt` |
| StyleAdapter | 192 → 256 StyleTTS2 style | `checkpoints/style_adapter_cfvn_best.pt` |
| StyleTTS2 | 24 kHz neural vocoder | downloaded by the upstream package |

The face-analysis side uses MediaPipe FaceLandmarker and the five
`buffalo_l` ONNX files. These are required artifacts but do not add a learned
face-to-voice stage.

## 2. Face feature contract

`voix.data.feature_contract` defines `FaceFeatureV2`:

- schema version: `FaceFeatureV2`;
- dimension: `560 = 512` identity `+` geometry `+` demographics;
- normalization: z-score using the speaker-disjoint V2 train split;
- raw and normalized tensors are validated for shape and finiteness.

`FaceFeatureBuilder` is the single entry point used by the corpus extractor and
the serving path. `measure_serving_parity.py` checks that a fresh image
extraction matches the HDF5 corpus representation.

## 3. Candidate generation

The CVAE is conditioned on the CFVN identity embedding. The canonical sampling
modes are:

- **deterministic:** `temperature <= 0.001` in the pipeline uses the prior mean
  and exactly one candidate. The character demo uses this mode.
- **stochastic:** temperature in `(0, 3.0]` samples the prior; the CLI bounds
  user input to `0.1–3.0`.
- **diverse selection:** when `selection="diverse"`, the pipeline draws a
  larger pool and selects a diverse subset using
  `voix.inference.candidate_selection.select_diverse_embeddings`.

Diversity is measured in speaker-embedding space. It is not a guarantee that
two candidates sound distinct to a listener.

## 4. Style calibration

`voix.models.style_calibration` implements a gender-matched mean translation
between face-derived styles and a real-style bank. Serving applies it after the
StyleAdapter; without it, face-derived styles sit off the real-speech manifold
and produce audible high-band hiss.

- calibration schema: `voix.style_calibration.v1`;
- style dimension: 256;
- serving alpha: 1.00 by default, overridable with
  `inference.style_calibration_alpha`;
- packaged serving artifact: `voix/data/calibration/style_calibration_v1.json`;
- research source: `results/audit/style_calibration/calibration.json`;
- real-style bank: `results/audit/style_calibration/real_style_bank.json`.

Serving also applies a deterministic style-norm guard: if the calibrated style
exceeds the 95th percentile of the real-style bank for that gender, it is
rescaled to the cap. The guard changes magnitude only, not direction, and is a
robustness heuristic rather than a perceptual guarantee. The packaged caps are
generated and verified by `scripts/audit/build_serving_calibration.py`.

## 5. Demo-only character layer

`voix.inference.voice_character` reads the frozen CFVN `e_f_voice` vector and
produces one bounded pitch offset per face:

```
e_f_voice
  -> remove gender/age component (train-fit linear residual)
  -> project onto a fixed PC1 direction
  -> scale by the validation p90 residual
  -> tanh
  -> pitch offset bounded at +/-1.75 semitones
```

At synthesis time the offset is applied as
`f0_scale = 2 ** (semitones / 12)`. The offset is deterministic for a given
image and calibration, and does not depend on the sampled CVAE candidate.

The calibration artifact is
`results/audit/voice_character/calibration.json` (schema
`voix.voice_character.v1`). The layer is a heuristic sketch: not a learned
identity match, not impersonation, and not human-validated.

## 6. Artifact manifest

`configs/artifacts.yaml` is the source of truth for model and data files. Each
entry records:

- project-relative path;
- role and required/optional status;
- byte size and SHA-256;
- license and source.

`voix.utils.artifacts` loads the manifest, verifies required files, checks
hashes, and supports restoring from a mirrored directory. The service and
preflight use the same manifest, so a CLI demo and a frontend cannot disagree
about which checkpoint is present.

Do not load a checkpoint that is absent from the manifest or whose hash does not
match. Silent fallback to random weights invalidates every downstream metric.

## 7. Service layer

`voix.service.VoixService` is the frontend integration point.

### Request

`SynthesisRequest` fields:

| Field | Meaning |
|---|---|
| `face_image` | Path to a face image or a known demographic preset ID |
| `text` | Non-empty synthesis text |
| `output_path` | Optional output file or directory |
| `num_voices` | 1–10 candidates |
| `temperature` | Sampling temperature, `0.0–3.0`; `0` is deterministic and requires one candidate |
| `selection` | `independent` (default) or `diverse` |
| `seed` | Optional deterministic seed |
| `gender` | Optional `0`/`1` override |
| `age` | Optional `0–120` override |
| `watermark` | AudioSeal opt-in |

`SynthesisRequest.validate()` checks the face reference, text, candidate count,
temperature bounds, deterministic-mode candidate count, optional overrides, and
output-path shape before any model loads.

### Response

`SynthesisResponse` contains:

- the source face reference and text;
- execution device and backend (`neural` or explicit fallback);
- per-candidate `VoiceCandidate` objects with waveform, sample rate, duration,
  watermark status, F0 estimate, RMS, and peak;
- timing and optional fallback reason.

`save_all()` creates the destination and writes `candidate_N.wav` files for
multi-voice requests, or the requested single file for one candidate.

### Service methods

| Method | Purpose |
|---|---|
| `preflight(request=None)` | Check artifacts, caches, device, and output shape |
| `synthesize(request)` | Run one request, with CUDA OOM fallback |
| `synthesize_batch(requests, ...)` | Run multiple requests |
| `get_capabilities()` | Return the supported surface as JSON-safe data |
| `get_diagnostics()` | Return hardware, cache, and checkpoint diagnostics |

The service retries a CUDA out-of-memory failure on CPU, resets the process-wide
StyleTTS2 model between attempts, and reports `execution_device` plus
`fallback_reason`. This is a demo safety path, not a performance guarantee.

## 8. CLI surface

The `voix` command exposes:

```
synth (generate)   one face -> one or more waveforms
batch              a directory of faces -> a directory of waveforms
interactive        step-by-step wizard
info (doctor)      hardware, cache, and checkpoint diagnostics
capabilities       supported surface as text or JSON
preflight (check)  artifacts, caches, device, and output validation
```

`--json` output is designed for machine consumption; progress is written to
stderr. `--watermark` is opt-in. `--selection diverse` enables the embedding-space
diversity selector. The CLI bounds temperature to `0.1–3.0`; the service DTO
also accepts `0` for one deterministic candidate.

## 9. Evaluation boundary

Evaluation code lives under `voix/evaluation/` and `scripts/evaluation/`:

- `retrieval.py`: speaker retrieval, chance/constant/shuffled controls, gender
  controls, embedding-health checks;
- `gate.py`: pre-registered structural thresholds;
- `audio_metrics.py`: objective signal metrics;
- `audio_proxies.py`: clip-level objective proxies (no MOS/CMOS fabrication);
- `ci_gate_v2.py`: end-to-end canonical gate.

Recognizers are evaluation-only. They never select, rank, filter, or condition
synthesis. The demo computes WER and ECAPA only after all audio has been
written.

## 10. Reproducibility contract

- Seeds are explicit in training and demo commands.
- The demo records input hashes, calibration hashes, style-bank hashes, audio
  hashes, and the report hash.
- `results/canonical_hashes.json` pins the canonical checkpoints.
- `results/ci_gate_v2.json` records the canonical gate result.
- `results/demo/voice_character_v2/report.json` records the committed demo run.
- Tests that depend on local artifacts skip cleanly when those artifacts are
  absent; they do not silently use random weights.
