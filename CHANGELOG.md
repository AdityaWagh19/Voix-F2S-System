# Changelog

VOIX ships two release surfaces from one codebase: `cli-v*` and `web-v*`. The
Python package version and the web package version track the shared core
version.

## 0.1.1 - 2026-12-08

### Core quality

- Apply the gender-matched style-manifold calibration and per-gender p95 norm
  guard in the serving pipeline, not only in the research demo. Uncalibrated
  face-derived styles produced audible 8-12 kHz hiss and occasional unstable
  multi-second output. Across 16 labeled faces, median serving SNR rose from
  29.2 dB to 42.4 dB and median 10-12 kHz energy fell from -46.9 dB to
  -67.4 dB.
- Package the calibration artifact at
  `voix/data/calibration/style_calibration_v1.json` so wheel installs do not
  depend on the repository's `results/audit` tree.
- Disable the heuristic gender/age prosody residual by default
  (`prosody_bias_strength: 0.0`); calibrated styles carry the gender signal.
- Apply preset `pitch_target_hz` during synthesis instead of only recording it
  in metadata.
- Stop peak-normalizing candidate WAVs to 0.90 on export. The synthesis backend
  already targets -23 LUFS; peak normalization raised the noise floor of quiet
  output by about 6 dB. Export now applies only a true-peak safety limiter.
- Expose calibration state, style norm, and norm-guard decisions in each
  candidate's metadata and pipeline provenance.

### Research

- Add `scripts/audit/build_serving_calibration.py`, which verifies the
  calibration against the real-style bank hash, computes the per-gender p95
  norm caps, and writes the packaged serving artifact.

## 0.1.0 - 2026-12-08

First tagged release of the CLI and web surfaces.

### CLI

- `voix` entry point with `synth`, `batch`, `interactive`, `info`,
  `capabilities`, `preflight`, and `serve`.
- One to ten candidates, temperature and seed controls, and independent or
  diverse selection.
- Opt-in AudioSeal watermarking.
- Automatic CUDA out-of-memory fallback with a reported reason.
- Hardware profiles for budget GPUs, mid-range GPUs, datacenter GPUs, Apple
  Silicon, and CPU.

### Web

- Next.js App Router site with overview, playground, and licenses pages.
- Same-origin BFF that allowlists six API routes and keeps `VOIX_API_KEY` on
  the server.
- Four-step playground session with consent, upload validation, job polling,
  candidate selection, and WAV playback.
- Electric Blue card surfaces and yellow lip and strand branding.
- Motion pass with blur and scale reveals, page transitions, parallax, and
  count-up evidence stats.
- Reduced-motion fix: reveal, line, stagger, page, and workbench transitions
  now keep content visible instead of leaving it at the hidden initial state.

### Packaging and documentation

- Release policy, tag checklist, and per-surface release notes.
- Python wheel and sdist build with SPDX license metadata.
- Web source bundle and screenshots for the web release.
- GitHub Actions workflows that build, checksum, and publish both surfaces.

### Research constraints

- Research and demo only. Not identity verification and not impersonation.
- Model weights and dataset-derived features are not included in either
  release.
- VoxCeleb2, InsightFace, and StyleTTS2 terms and face-consent requirements
  still block public or commercial use.
