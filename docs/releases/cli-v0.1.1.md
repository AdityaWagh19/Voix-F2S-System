# VOIX CLI 0.1.1

The command-line and Python API surface for VOIX: face-conditioned candidate
voice generation with preflight checks, batch runs, and an optional HTTP job
API. This patch release fixes serving audio quality and export loudness.

## Highlights

- **Calibrated serving styles.** The pipeline now applies the gender-matched
  style-manifold translation and p95 norm guard in serving, not only in the
  research demo. Across 16 labeled faces, median SNR rose from 29.2 dB to
  42.4 dB and median 10-12 kHz energy fell from -46.9 dB to -67.4 dB.
- **Stable output.** The same check reduced one unstable 33.2-second male
  output to a 6.7-second clip at 117 Hz.
- **Loudness-preserving export.** Candidate WAVs no longer peak-normalize to
  0.90, which had overridden the -23 LUFS target and raised the noise floor of
  quiet output by about 6 dB. Export now applies only the true-peak limiter.
- **Preset pitch targets.** `pitch_target_hz` is now realized during synthesis;
  all six checked presets landed within 2 Hz of their declared target.
- **Packaged calibration.** The serving calibration artifact is included in the
  wheel and sdist, so installs do not depend on `results/audit`.

## Install

Download `voix_f2s-0.1.1-py3-none-any.whl` from the assets below.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "voix_f2s-0.1.1-py3-none-any.whl[serving]"
```

For the HTTP API and the web playground:

```powershell
python -m pip install "voix_f2s-0.1.1-py3-none-any.whl[api,serving]"
```

The wheel does not include model weights, model caches, dataset features, or
the `web/` directory. Clone the repository at `cli-v0.1.1` for the artifact
manifest and setup scripts:

```powershell
git clone --branch cli-v0.1.1 --depth 1 https://github.com/AdityaWagh19/Voix-F2S-System.git
cd Voix-F2S-System
python scripts/setup/verify_artifacts.py --strict
python scripts/setup/prefetch_models.py
```

## Quick start

```powershell
voix preflight --json
voix synth -f face.jpg -t "Hello from VOIX." -o output.wav --seed 42
voix synth -f face.jpg -t "Hello from VOIX." -o candidates\ -v 3 --seed 42
voix batch -d faces\ -t "Hello from VOIX." -o batch_output
voix serve --host 127.0.0.1 --port 8000
```

`voix serve` requires `VOIX_API_KEY`. The web app consumes the API through the
same-origin BFF in the `web-v0.1.1` release.

## Compatibility

- Python 3.10 to 3.12, validated on 3.12.
- CUDA is optional; CPU and budget-GPU profiles still work.
- The HTTP API contract is unchanged. `/api/v1/health` now reports version
  `0.1.1`.
- Model artifacts are not bundled and still come from
  `configs/artifacts.yaml`.

## Artifacts

- `voix_f2s-0.1.1-py3-none-any.whl`
- `voix_f2s-0.1.1.tar.gz`
- `SHA256SUMS`

Verify the downloads with the checksum file:

```powershell
Get-FileHash .\voix_f2s-0.1.1-py3-none-any.whl -Algorithm SHA256
```

## Licensing

Research and demo only. VOIX is not identity verification and not
impersonation. The canonical weights are VoxCeleb2/InsightFace-derived and
research-only. StyleTTS2 and AudioSeal have separate terms. The MIT code license
does not relicense third-party weights or dataset-derived features. Public or
commercial use is blocked pending license review and consent for every face
used.
