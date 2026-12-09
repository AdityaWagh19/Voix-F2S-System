# VOIX Face-Derived Voice-Character Demo

**Status:** exploratory research/demo. Not production, not a commercial
offering, and not a human-validated identity system.

This document describes the face-derived voice-character surface at
`scripts/demo/generate_character_demo.py`. The canonical face-to-voice path is
unchanged. The character layer is a small, bounded, demo-only sketch applied on
top of it.

## 1. What the demo does

Input:

- one or more face images (JPEG/PNG);
- a text prompt (English by default);
- optional run settings such as seed, candidate count, and output directory.

Canonical path:

```
face image
  -> ArcFace + FaceMesh + demographics -> 560-D FaceFeatureV2
  -> frozen CFVN -> 192-D e_f_voice
  -> frozen CVAE -> candidate speaker embedding e_s
  -> frozen StyleAdapter -> 256-D StyleTTS2 style
  -> gender-matched style calibration + p95 norm guard
  -> frozen StyleTTS2 -> 24 kHz waveform
```

The style calibration is part of the serving pipeline, not a demo-only step.
It moves the face-derived style onto the real-speech style manifold. Without
it, serving produced audible 8-12 kHz hiss and, for some faces, unstable
multi-second output. See `docs/QUALITY.md`.

Demo-only character layer:

```
e_f_voice (deterministic, not sampled e_s)
  -> remove gender/age component (VoxCeleb2 train fit)
  -> project onto a fixed PC1 direction
  -> scale by validation p90 residual
  -> tanh -> pitch offset bounded at +/-1.75 semitones
```

The offset is applied as `f0_scale = 2 ** (semitones / 12)` during synthesis.
It is deterministic for a given image and calibration. It does not depend on
the sampled CVAE candidate, so the character stays fixed across candidates and
seeds.

Default generation settings:

| Setting | Default |
|---|---|
| Candidates per face | 1 |
| CVAE temperature | 0.0 (deterministic prior mean) |
| Seed | 42 |
| Diffusion steps | 10 |
| StyleTTS2 alpha / beta | 0.18 / 0.22 |
| Loudness | -23 LUFS, -1 dBTP limiter |
| Prosody bias | 0.0 |
| Style calibration | gender-matched translation, alpha 1.00 |
| Style norm guard | real-style p95 per gender |

For within-face variation, run `--temperature 1.0 --candidates 2`. Temperature
2.0 is more diverse but produced an unintelligible candidate in the prototype;
it is not the default.

## 2. What this is not

- **Not a learned face-to-voice identity match.** The character layer is a
  post-hoc statistical sketch. It is not trained to predict how a person
  sounds, and it is not an impersonation claim.
- **Not a claim that the voice belongs to the person in the image.** The output
  is synthetic.
- **Not human-validated.** There is no MOS, CMOS, identification, or perceptual
  study for this layer. WER and ECAPA are automated proxies.
- **Not a demographic control.** The layer uses only the frozen CFVN identity
  embedding and a pitch offset. It does not infer or expose a demographic
  attribute.
- **Not a production system.** The canonical models are research-only and
  VoxCeleb2/InsightFace-derived. See §9.
- **Not a replacement for the canonical serving path.** The bounded pitch
  character layer is demo-only. Serving applies the same style calibration and
  norm guard but not the face-derived pitch offset.

## 3. Quick start

From the repository root, the one-command launcher verifies the canonical
artifacts, runs the demo, and then re-verifies the report, calibration, and
audio hashes:

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg path\to\face-b.jpg `
  --output-dir results\demo\my_character_run
```

If `--output-dir` is omitted, the launcher writes to
`results/demo/voice_character_run/`. It will not overwrite a non-empty directory
unless you pass `--overwrite`; the committed five-face prototype at
`results/demo/voice_character_v2/` is left alone by default.

It forwards every other flag to the demo. Add `--evaluate` to compute
evaluation-only Whisper WER and ECAPA after all audio has been written:

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg path\to\face-b.jpg `
  --output-dir results\demo\my_character_run `
  --evaluate
```

Add variation:

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg `
  --temperature 1.0 --candidates 2 `
  --output-dir results\demo\my_character_run_varied
```

The launcher's post-check fails if `report.sha256` does not match
`report.json`, if a recorded calibration hash does not match its file, or if an
audio file's hash does not match the report. It does not listen to or grade the
audio.

To run the demo directly (for example, when iterating on the script), invoke
`generate_character_demo.py` with the same arguments. Preflight the canonical
artifacts manually in that case:

```powershell
python scripts/setup/verify_artifacts.py
```

The demo refuses to write a fallback-backend demo unless `--allow-fallback` is
passed explicitly. The neural StyleTTS2 backend is the intended path.

On the local GTX 1650, the first synthesis includes model loading and took about
`94 s` in the measured run; later clips took about `1 s` each. Timings vary by
hardware and are not a quality claim.

The repository's local test fixtures live under `data/test_subjects/` and are
ignored by git. They are not cleared for public use. Supply your own face images
with consent for any public demo.

### Web walkthrough video

`scripts/demo/record_web_demo.py` records the browser flow with Playwright:
upload, line, the blue direction cards, generation, and playback. It removes
the multi-minute synthesis wait, muxes the first generated WAV, and writes an
MP4. Both servers must be running:

```powershell
python -m pip install -e ".[demo]"
python -m playwright install chromium

# terminal 1
python -m voix serve --host 127.0.0.1 --port 8000

# terminal 2
cd web
npm ci
npm run build
npm run start -- --port 3001

# terminal 3, repository root
python scripts/demo/record_web_demo.py --image inde_demo.jpg
```

The default output is `results/demo/frontend_walkthrough.mp4`. Use
`--direction stable` for one take or `--direction wide` for five. The generated
video is a UI walkthrough, not a perceptual validation of the voices.

### Product demo video (60 s)

The 60-second product reel is built from a real browser capture, an ElevenLabs
narration, and the three WAVs generated during that capture.

| Piece | Script / asset |
|---|---|
| Capture | `scripts/demo/record_product_demo.py` |
| Narration | `scripts/demo/generate_voiceover.py` + `scripts/demo/voiceover_manifest.json` |
| Cut selection | `scripts/demo/make_contact_sheets.py` + `results/demo/raw/cut.json` |
| Closing card | `scripts/demo/make_end_card.py` |
| Master | `scripts/demo/build_product_demo.py` |

Capture a new run (both servers up, as above):

```powershell
python scripts/demo/record_product_demo.py --image inde_demo.jpg `
  --out-dir results\demo\raw --json
python scripts/demo/make_contact_sheets.py --start 0 --end 40 --fps 2
```

Generate the narration and closing card, write `results/demo/raw/cut.json`
from the timestamped sheets, then build:

```powershell
python scripts/demo/generate_voiceover.py
python scripts/demo/make_end_card.py
python scripts/demo/build_product_demo.py --preview
python scripts/demo/build_product_demo.py
```

`generate_voiceover.py` caches each clip, so reruns do not spend credits.

The final file is `results/demo/voix_demo_60s.mp4`: 60.00 s, 1920x1080,
30 fps, H.264/AAC 48 kHz stereo. Audio is normalized with `loudnorm` to
-16 LUFS / -2 dBTP (measured -16.4 LUFS integrated, -2.0 dBTP true peak).
A Whisper `small` transcript of the mix matches all 12 narration lines and
places the three take introductions just before their real audio.

Structure: overview 0-10 s, licenses 10-15.2 s, playground 15.2-55 s,
closing card 55-60 s. The three generated takes are placed at 36.4, 41.2,
and 46.0 s. Narration cue points are in `VOICE_CUES` in the build script.

The synthesis wait is real footage retimed about 50x and is labeled
`Synthesis time-lapse - real run takes minutes`. The video only shows the
actual UI, the actual generated takes, and the product's own disclosures. It
makes no identity, demographic, or impersonation claim.

Voice: ElevenLabs `George` (`JBFqnCBsd6RMkjVDRZzb`), `eleven_multilingual_v2`,
speed 0.97. `generate_voiceover.py` reads `ELEVENLABS_API_KEY` from `.env`
(gitignored). The 12 clips total about 41 s and used 579 characters of the
free tier. Do not commit `.env`; rotate the key after sharing a machine or the
repository.

**Face-image consent is a release gate.** `inde_demo.jpg` is an untracked
local file. Written consent for the person in the image has been confirmed for
the published 60-second demo; the image itself is not committed. Any new face
image, re-recording, or extended cut needs its own consent. The same rule
applies to any face image under `data/test_subjects/`.

The published video is embedded in the top-level `README.md` as a GitHub
`user-attachments` asset, the only URL form GitHub renders as an inline player.

## 4. Inputs and outputs

### 4.1 Inputs

- Face images readable by OpenCV. A detectable face is required; a missing face
  raises `ValueError: No face detected in image`.
- Multi-face images are not explicitly handled. Use a single-face crop for
  predictable results.
- The text prompt. The default prompt is:
  `"The human voice carries identity, emotion, and the rhythm of lived experience."`
- The character calibration at
  `results/audit/voice_character/calibration.json`.
- The demo style calibration at
  `results/audit/style_calibration/calibration.json` and the real-style bank at
  `results/audit/style_calibration/real_style_bank.json`.
- The canonical CFVN, CVAE, StyleAdapter, scaler, and StyleTTS2 artifacts.

### 4.2 Outputs

For output directory `OUT`:

| Path | Contents |
|---|---|
| `OUT/audio/<face_id>__candidateN.wav` | 24 kHz PCM-16 synthesized audio |
| `OUT/report.json` | provenance, input hashes, character values, metrics, optional evaluation |
| `OUT/report.sha256` | SHA-256 of `report.json` |
| `OUT/README.md` | per-run summary and non-claims |

The report records the character calibration hash, projection hash, residual
scale, pitch bound, style calibration hash, style-bank hash, per-gender norm
caps, face hashes, audio hashes, style hashes, and the style-guard decision for
each candidate.

## 5. Character calibration

Artifact: `results/audit/voice_character/calibration.json`  
Schema: `voix.voice_character.v1`  
Method: `residualized_cfvn_identity_projection`

Fit procedure (`scripts/audit/fit_voice_character.py`):

1. Read the frozen CFVN `e_f_voice` for VoxCeleb2 V2.
2. Fit and remove the gender/age component on the train split:
   `raw = e_f_voice · v`; `residual = raw - (b0 + b1*gender + b2*age)`.
3. Take PC1 of the residualized train embeddings. Fix the sign by making the
   largest absolute loading positive.
4. Set the scale to the 90th percentile of absolute validation residuals.
5. Map through `tanh` to a pitch offset bounded at `+/-1.75` semitones.

Measured fit values:

| Quantity | Value |
|---|---:|
| PC1 explained variance | 0.0742 |
| Frame split-half PC1 cosine | 0.986 |
| Speaker split-half PC1 cosine | 0.956 |
| Validation p90 absolute residual | 0.268738 |
| Pitch bound | 1.75 semitones |
| Train rows / speakers | 31,749 / 5,392 |
| Validation rows / speakers | 3,539 / 601 |

The projection is a weak direction by design. It is a bounded sketch, not a
high-confidence identity decoder. The split-half cosines show that the
direction is stable across data halves; they do not show that the offset is
perceptually correct.

Deterministic offsets for the five committed demo faces:

| Face | Pitch offset |
|---|---:|
| `C2_12` | +0.11 st |
| `C1_02` | +1.12 st |
| `C2_09` | -1.30 st |
| `C1_04` | -0.29 st |
| `C2_08` | +0.50 st |

The gender and age estimates used by the residual fit are internal covariates
of the face representation. They are not exposed as character controls, and
the demo does not infer or expose ethnicity or culture from a face.

## 6. Style norm guard

The demo applies the canonical gender-matched style translation at alpha 1.00.
A constant translation can push an unusual face style outside the real-style
distribution, where StyleTTS2 can become unstable. The demo therefore caps the
calibrated style norm at the 95th percentile of the real-style bank for that
gender:

| Gender | p95 style norm |
|---|---:|
| female | 3.718 |
| male | 3.808 |

If the calibrated style is above the cap, the demo rescales it to the cap. This
changes magnitude only, not direction. The guard is deterministic, uses no
recognizer, and is a no-op for four of the five committed faces. In the five-face
run it triggered only for `C2_08` (`3.893 -> 3.718`).

The guard is a robustness heuristic, not a perceptual guarantee. A style inside
the norm range can still sound poor; listen to the output.

## 7. Measured prototype results

Five faces, deterministic prior mean, seed 42, 10 diffusion steps, -23 LUFS,
style calibration alpha 1.00, style norm guard enabled. WER and ECAPA were
computed **after** all audio was written.

| Face | Pitch | WER | Noise floor | SNR | Style guard |
|---|---:|---:|---:|---:|---|
| `C2_12` | +0.11 st | 0.000 | -59.7 dBFS | 41.4 dB | no |
| `C1_02` | +1.12 st | 0.000 | -61.6 dBFS | 42.2 dB | no |
| `C2_09` | -1.30 st | 0.000 | -61.7 dBFS | 43.9 dB | no |
| `C1_04` | -0.29 st | 0.000 | -63.7 dBFS | 45.4 dB | no |
| `C2_08` | +0.50 st | 0.000 | -59.2 dBFS | 41.1 dB | yes |

Evaluation-only ECAPA over the ten cross-face pairs: mean `0.300`, min `0.145`,
max `0.645`. The maximum is the male pair `C2_09` / `C1_04`. This is a small,
single-seed prototype, not an identity-distinctness guarantee.

Earlier prototype configurations:

| Configuration | WER | Notes |
|---|---:|---|
| Temperature 2.0, 2 candidates | 2.8% overall; one clip 16.7% | Rejected as default: one `C1_02` candidate was unintelligible |
| Temperature 1.0, 2 candidates | 0.0 | Clean, but within-face ECAPA max 0.867; optional variation only |
| Deterministic prior mean, 1 candidate | 0.0 | Default |

The temperature-2.0 failure is why the default is deterministic. It is not
hidden or averaged away.

## 8. Evaluation-only boundary

Whisper WER and ECAPA are computed only after every audio file has been
written. They are never used to synthesize, select, rank, or filter a
candidate. The demo does not use a recognizer as a controller.

WER is an intelligibility proxy, not MOS. ECAPA cosine is a speaker-embedding
proxy, not human identity accuracy. Neither is a perceptual result.

There is no human MOS, CMOS, identification, or perceptual study for this
layer. Do not describe the proxy numbers as perceptual validation.

## 9. Privacy, licensing, and consent

- The canonical models are research-only and VoxCeleb2/InsightFace-derived.
  The repository's MIT code license does not relicense third-party weights or
  dataset-derived features.
- StyleTTS2 and its checkpoints have their own terms. Review them before any
  public or commercial use.
- The local face images in `data/test_subjects/` are test fixtures. They must
  not be used to imply endorsement, and they are not cleared for a public or
  commercial demo.
- For any public demo, use non-celebrity faces or faces with explicit consent,
  and complete a license review. Do not upload or process faces without
  permission.
- Label outputs as synthetic. Do not present a generated voice as the real
  person's voice.
- The demo is face-only; it does not clone a voice from an audio sample.

## 10. Failure modes and limits

- **No detectable face.** Face extraction raises an error. Use a clear,
  front-facing, single-face image.
- **Multiple faces.** The pipeline extracts one face; multi-face images are not
  explicitly handled. Crop to one face.
- **Pose, rotation, lighting, blur, JPEG compression.** The face embedding is
  not perfectly invariant. Earlier augmentation checks shifted the character by
  up to about `0.5–0.7` semitones in the worst rotation/age-estimate cases.
- **Out-of-distribution styles.** The norm guard reduces, but does not
  eliminate, the risk of unstable synthesis. Listen to every output before
  presenting it.
- **Long or unusual text.** The default prompt is the validated one. Longer
  text and unusual punctuation have not been systematically checked.
- **GPU memory.** The local GTX 1650 has 4.29 GB. Cold start and multi-voice
  runs can OOM; CPU fallback exists but is slower.
- **Fallback backend.** The demo refuses to silently write a fallback demo.
  `--allow-fallback` is an explicit diagnostic escape hatch, not demo quality.
- **Deterministic mode.** Temperature 0 supports exactly one candidate per
  face. Use `--temperature > 0` for multiple candidates.
- **No identity guarantee.** Two different faces can still produce similar
  voices; the five-face prototype has one male pair at ECAPA `0.645`.

## 11. Calibrated vs raw path

- **Calibrated demo path (default):** canonical face path + gender-matched
  style calibration + style norm guard + bounded character pitch offset.
- **Raw adapter path (`--no-style-calibration`):** skips the style translation
  and the norm guard. This is a diagnostic path, not the recommended demo. In
  the five-face check, several uncalibrated styles were unstable (one face had
  WER 1.0 and a collapsed F0 track), which is why calibration is the default.
- **Canonical serving path:** applies the same gender-matched style calibration
  and norm guard. It does not apply the bounded character pitch offset, which
  remains demo-only until it passes the project's gates and human validation.

## 12. Reproduce the evidence

Fit the character calibration:

```powershell
python scripts/audit/fit_voice_character.py
```

Generate a demo for your own faces:

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\face-a.jpg path\to\face-b.jpg `
  --evaluate `
  --output-dir results\demo\my_character_run
```

Regenerate the committed five-face prototype with the same five local fixture
images and settings. The fixture files are not committed; supply the images you
are cleared to use:

```powershell
python scripts/demo/run_character_demo.py `
  --faces path\to\fixture-01.jpg path\to\fixture-02.jpg `
          path\to\fixture-03.jpg path\to\fixture-04.jpg `
          path\to\fixture-05.jpg `
  --evaluate --overwrite `
  --output-dir results\demo\voice_character_v2
```

Face IDs in the report are short labels (`C2_12`, `C1_02`, ...); they do not
carry a name or a demographic claim.

The five-face report is at `results/demo/voice_character_v2/report.json`. The
launcher's default live output is `results/demo/voice_character_run/`, so a bare
launcher run does not overwrite the committed report.

Run the focused tests:

```powershell
python -m pytest tests/test_voice_character.py tests/test_character_demo_launcher.py -q
```

## 13. Claim summary

| Claim | Status |
|---|---|
| Face-conditioned, deterministic character offset | Supported for the demo path |
| Bounded pitch offset (+/-1.75 st) | Supported by construction |
| Generalizes to arbitrary single-face images | Demonstrated on five faces; not a guarantee |
| Style norm guard prevents OOD over-excitation | Demonstrated on one outlier; heuristic |
| Human-validated naturalness | **No** |
| Learned identity match | **No** |
| Impersonation or real-person voice | **No** |
| Production or commercial readiness | **No** |
| Face-inferred demographic control | **No** |
