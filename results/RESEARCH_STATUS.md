# VOIX research status

**As of 2026-12-01.** This page is a short index, not the authoritative record.
The scope of record is [`docs/SCOPE.md`](../docs/SCOPE.md). The consolidated
methods, evidence tables, gates, rejected options, and limitations are in
[`docs/MASTER.md`](../docs/MASTER.md). Per-track `FINDINGS.md` files remain
authoritative for their own experiments.

## Current scope

- **Identity:** the canonical frozen path passes its V2 gate. CFVN R@1 is
  `0.0932` against `0.0085` chance; shuffled and constant controls are at
  chance. The adapter output/target cosine is `0.8736`, slightly below the
  `0.8980` target-mean baseline. The demo's face-specific neutral identity is
  still unresolved: with disjoint calibration, max held-out ECAPA is `0.9486`
  canonical, `0.7914` Candidate A, and `0.6415` Candidate B (pairwise structure
  objective), all above the `0.4379` gate; Candidate B also misses three audio
  floors. The Phase 1 encoder screen is **NO-GO**: no input cleared the
  pre-registered linear gate. The next step is paired face/voice data, not
  another objective on the same `e_s`. Report:
  `results/audit/face_encoder_ceiling/report.json`.
- **Character sketch (demo-only):** `results/demo/voice_character_v2/` adds a
  bounded, deterministic pitch offset from frozen CFVN `e_f_voice`. Five faces,
  WER `0.000`, noise floor min `-63.7 dBFS`, SNR min `41.1 dB`; evaluation-only
  ECAPA mean `0.300`, max `0.645`. It is a heuristic sketch, not learned
  identity, not impersonation, and not human-validated. See `docs/DEMO.md`.
- **Current demo:** the character demo is the current face-derived surface. The
  older v1/v2/v3 expression demos were retired to `legacy/`.

## Retired expression research

- **Emotion:** E1 (speaker-balanced class-mean, prosody-only, serving scale
  `0.28`) passed `6/6` pre-registered direction checks on held-out CREMA-D
  actors. E2 (learned residual) is negative at `4/6` (sad fails) and was
  rejected. The v3 external panel scored generated emotion at chance (`0.250`).
  C1 reference-prosody was not promoted: timbre was preserved, but the minimum
  ECAPA-to-neutral was `0.773` (guard `0.90`), the sad direction was absent, and
  the two evaluators disagreed (`0.500` vs `0.250`). No human identification
  study exists.
- **Accent:** A0 real-speech classifier was confirmatory-eligible on its own
  data (test macro-F1 `0.5630`), but the TTS accent track is not supported. A2
  and A2c G2P were rejected; A2c produced zero classifier gain (`0/6`). A3
  selected scale `0.30` by a pre-declared rule, but the gain was one clip
  (`7/30` vs `6/30`) with zero Indian/Canadian recall. The v3 external panel
  scored generated accent at chance (`0.250`) and never predicted Indian or
  Australian. An evaluation-only CommonAccent diagnostic then found full
  collapse to voice identity: nearest-centroid accuracy `0.250`, target-vs-best
  margin `-0.129`, and one classifier label per voice. See
  `legacy/results/evaluation/accent_collapse_v1/FINDINGS.md`.
- **Expression artifacts:** archived under `legacy/`. The explicit
  accent/emotion model modules and pipeline parameters remain in the main tree
  only as a dormant, no-default surface; they are not current capabilities.

## Not claimed

- No human MOS, CMOS, emotion-identification, accent-identification, or
  voice-triad study exists.
- No emotion or accent condition is a validated perceptual control, a
  confirmatory result, or a deployment result.
- Recognition models are evaluation-only and never control synthesis.
- The accent residual is a class contrast confounded with speaker identity;
  GLOBE has no within-speaker cross-accent pairs.
- The three-voice expression demo did not establish speaker generalization; its
  identity distinctness check failed.
- VoxCeleb2 remains research/non-commercial; no rights to faces, voices, or
  derived biometric features are granted.

## Blocked

- Confirmatory emotion work would need MSP-Podcast or another licensed corpus
  with at least 2 h and 30 speakers per class; the institutional agreement is
  not executed. This track is retired from current scope.
- A human accent study would be needed to distinguish a weak control from an
  insensitive evaluator; the pre-registered protocol is archived and not
  executed.
- Cross-face identity distinctness is unresolved; the five-face character
  prototype has one male pair at ECAPA `0.645`.
- The 4 GB GPU serializes TTS, SSL, and evaluator runs.
- The recorded environment does not match `requirements.txt` exactly
  (`styletts2 0.1.6` declares `huggingface-hub<0.20`; hub `0.36.2` is
  installed), and the local TensorFlow install is broken. See
  `docs/MASTER.md` §9 for the torch/einops workaround.

## Artifacts

- Character demo: `results/demo/voice_character/`,
  `results/demo/voice_character_v2/`
- Character calibration: `results/audit/voice_character/calibration.json`
- Canonical identity report: `results/ci_gate_v2.json`
- Identity ceiling: `results/audit/face_encoder_ceiling/report.json`
- Archived expression demos and panels: `legacy/results/demo/research*`,
  `legacy/results/evaluation/panel_v2/`,
  `legacy/results/evaluation/panel_v3/`
- Archived expression findings: `legacy/results/emotion/`,
  `legacy/results/accent/`
- Deferred accent study protocol: `legacy/docs/ACCENT_STUDY.md`
