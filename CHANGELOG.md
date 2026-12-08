# Changelog

VOIX ships two release surfaces from one codebase: `cli-v*` and `web-v*`. The
Python package version and the web package version track the shared core
version.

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
