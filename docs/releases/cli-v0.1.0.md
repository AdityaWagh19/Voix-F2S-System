# VOIX CLI 0.1.0

The command-line and Python API surface for VOIX: face-conditioned candidate
voice generation with preflight checks, batch runs, and an optional HTTP job
API.

## Install

Download `voix_f2s-0.1.0-py3-none-any.whl` from the assets below.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "voix_f2s-0.1.0-py3-none-any.whl[serving]"
```

For the HTTP API and the web playground:

```powershell
python -m pip install "voix_f2s-0.1.0-py3-none-any.whl[api,serving]"
```

The wheel does not include model weights, model caches, dataset features, or
the `web/` directory. Clone the repository at `cli-v0.1.0` for the artifact
manifest and setup scripts:

```powershell
git clone --branch cli-v0.1.0 --depth 1 https://github.com/AdityaWagh19/Voix-F2S-System.git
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
same-origin BFF in the `web-v0.1.0` release.

## What is included

- `voix synth`, `voix batch`, `voix interactive`, `voix info`,
  `voix capabilities`, `voix preflight`, and `voix serve`.
- One to ten candidates, temperature and seed controls, and independent or
  diverse selection.
- Opt-in AudioSeal watermarking.
- Automatic CUDA out-of-memory fallback with a reported reason.
- Hardware profiles for budget GPUs, mid-range GPUs, datacenter GPUs, Apple
  Silicon, and CPU.

## Checksums

Verify the downloads with `SHA256SUMS`:

```powershell
Get-FileHash .\voix_f2s-0.1.0-py3-none-any.whl -Algorithm SHA256
```

## Licensing

Research and demo only. VOIX is not identity verification and not
impersonation. The canonical weights are VoxCeleb2/InsightFace-derived and
research-only. StyleTTS2 and AudioSeal have separate terms. The MIT code license
does not relicense third-party weights or dataset-derived features. Public or
commercial use is blocked pending license review and consent for every face
used.
