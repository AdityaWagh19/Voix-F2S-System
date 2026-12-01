# VOIX Face-Derived Voice-Character Demo

**Status:** exploratory research/demo. Not production, not a commercial
offering, and not a human-validated identity system.

This document describes the face-derived voice-character surface at
`scripts/demo/generate_character_demo.py`. The canonical face-to-voice path is
unchanged. The character layer is a small, bounded, demo-only sketch applied on
top of it.

---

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
  -> frozen StyleTTS2 -> 24 kHz waveform
```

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

---

## 2. What this is not

- **Not a learned face-to-voice identity match.** The character layer is a
  post-hoc statistical sketch. It is not trained to predict how a person
  sounds, and it is not an impersonation claim.
- **Not a claim that the voice belongs to the person in the image.** The output
  is synthetic.
- **Not human-validated.** There is no MOS, CMOS, identification, or
  naturalness study for this layer. WER and ECAPA are automated proxies.
- **Not emotion or accent.** The former four-emotion and four-accent controls
  were retired from the current scope after the negative accent diagnostic and
  the at-chance emotion panel. Their code and results are archived under
  `legacy/`. No emotion or accent is inferred from the face.
- **Not a production system.** The canonical models are research-only and
  VoxCeleb2/InsightFace-derived. See §8.
- **Not a replacement for the canonical serving path.** The character layer is
  demo-only; serving remains `CFVN -> CVAE -> StyleAdapter -> StyleTTS2`.

---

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
unless you pass `--overwrite`; the committed prototype at
`results/demo/voice_character/` is left alone by default.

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

---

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

---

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

The projection is a weak direction by design. It is a bounded sketch, not a
high-confidence identity decoder. The split-half cosines show that the
direction is stable across data halves; they do not show that the offset is
perceptually correct.

Deterministic offsets for the demo faces:

| Face | Gender | Age | Pitch offset |
|---|---|---:|---:|
| `C2_12` Lupita Nyong'o | female | 26.4 | +0.11 st |
| `C1_02` Timothee Chalamet | male | 24.7 | +1.12 st |
| `C2_09` Jackie Chan | male | 39.0 | -1.30 st |
| `C1_04` George Clooney | male | 41.5 | -0.29 st |
| `C2_08` Priyanka Chopra | female | 26.8 | +0.50 st |

---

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
recognizer, and is a no-op for all three v3 demo faces. In the five-face run it
triggered only for `C2_08` (`3.893 -> 3.718`).

The guard is a robustness heuristic, not a perceptual guarantee. A style inside
the norm range can still sound poor; listen to the output.

---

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

Evaluation-only ECAPA over the five clips: mean `0.300`, min `0.145`, max
`0.645`. The maximum is the male pair `C2_09` / `C1_04`; the three v3 demo faces
have a maximum of `0.3945`. This is a small, single-seed prototype, not an
identity-distinctness guarantee.

The three v3 demo-face audio hashes are identical with and without the style
guard, because the guard does not trigger for them. This is a useful no-op
check.

Earlier prototype configurations:

| Configuration | WER | Notes |
|---|---:|---|
| Temperature 2.0, 2 candidates | 2.8% overall; one clip 16.7% | Rejected as default: one `C1_02` candidate was unintelligible |
| Temperature 1.0, 2 candidates | 0.0 | Clean, but within-face ECAPA max 0.867; optional variation only |
| Deterministic prior mean, 1 candidate | 0.0 | Default |

The temperature-2.0 failure is why the default is deterministic. It is not
hidden or averaged away.

---

## 8. Evaluation-only boundary

Whisper WER and ECAPA are computed only after every audio file has been
written. They are never used to synthesize, select, rank, or filter a
candidate. The demo does not use a recognizer as a controller.

WER is an intelligibility proxy, not MOS. ECAPA cosine is a speaker-embedding
proxy, not human identity accuracy. Neither is a perceptual result.

There is no human MOS, CMOS, identification, or naturalness study for this
layer. Do not describe the proxy numbers as perceptual validation.

---

## 9. Failure modes and limits

- **No detectable face.** Face extraction raises an error. Use a clear,
  front-facing, single-face image.
- **Multiple faces.** The pipeline extracts one face; multi-face images are not
  explicitly handled. Crop to one face.
- **Pose, rotation, lighting, blur, JPEG compression.** The face embedding is
  not perfectly invariant. Earlier augmentation checks shifted the character by
  up to about `0.5-0.7` semitones in the worst rotation/age-estimate cases.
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
- **Celebrity test fixtures.** The repository faces are test fixtures, not
  endorsements or consented demo subjects. See §10.

---

## 10. Privacy, licensing, and consent

- The canonical models are research-only and VoxCeleb2/InsightFace-derived.
  The repository's MIT code license does not relicense third-party weights or
  dataset-derived residuals.
- StyleTTS2 and its checkpoints have their own terms. Review them before any
  public or commercial use.
- The face images in `data/test_subjects/` are celebrity test fixtures. They
  must not be used to imply endorsement, and they are not cleared for a public
  or commercial demo.
- For any public demo, use non-celebrity faces or faces with explicit consent,
  and complete a license review. Do not upload or process faces without
  permission.
- Label outputs as synthetic. Do not present a generated voice as the real
  person's voice.
- The demo is face-only; it does not clone a voice from an audio sample.

---

## 11. Calibrated vs raw path

- **Calibrated demo path (default):** canonical face path + gender-matched
  style calibration + style norm guard + bounded character pitch offset.
- **Raw adapter path (`--no-style-calibration`):** skips the style translation
  and the norm guard. This is a diagnostic path, not the recommended demo. In
  the five-face check, several uncalibrated styles were unstable (one face had
  WER 1.0 and a collapsed F0 track), which is why calibration is the default.
- **Canonical serving path:** unchanged. It does not apply the character layer
  or the demo style calibration.

Do not wire the character layer into serving until it passes the project's
gates and has human validation.

---

## 12. Reproduce the evidence

Fit the character calibration:

```powershell
python scripts/audit/fit_voice_character.py
```

Generate the three-face deterministic demo:

```powershell
python scripts/demo/run_character_demo.py --evaluate
```

Generate the five-face prototype:

```powershell
python scripts/demo/run_character_demo.py `
  --faces data\test_subjects\C2_12_black_female_Lupita_Nyongo.jpg `
          data\test_subjects\C1_02_young_male_Timothee_Chalamet.jpg `
          data\test_subjects\C2_09_east_asian_male_Jackie_Chan.jpg `
          data\test_subjects\C1_04_adult_male_George_Clooney.jpg `
          data\test_subjects\C2_08_south_asian_female_Priyanka_Chopra.jpg `
  --evaluate `
  --output-dir results\demo\voice_character_v2
```

Run the focused tests:

```powershell
python -m pytest tests/test_voice_character.py tests/test_character_demo_launcher.py -q
```

The five-face report is at `results/demo/voice_character_v2/report.json`. The
committed three-face prototype is at `results/demo/voice_character/`; the
launcher's default live output is `results/demo/voice_character_run/`, so a bare
launcher run does not overwrite the committed report.

An end-to-end launcher smoke run on the three default faces verified `10/10`
required artifacts, wrote the report and three clips, and passed the post-run
hash check. Its audio hashes are identical to the committed three-face run, and
its evaluation-only WER is `0.000` with ECAPA mean `0.292`. This is a
reproducibility check on one machine, not a new quality result.

---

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
| Emotion/accent inference from face | **No** |
| Emotion/accent controls as current features | **No** — retired to `legacy/` |
