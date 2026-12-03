# VOIX Research Status

**As of 2026-12-03.** This page is a short index of current evidence, not the
authoritative scope. The scope of record is [`docs/SCOPE.md`](../docs/SCOPE.md);
the canonical model path and contracts are in
[`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## Current scope

- **Face→voice identity.** The canonical frozen path passes its V2 structural
  gate. CFVN test R@1 is `0.0932` against `0.0085` chance, with R@5 `0.2627`
  and R@10 `0.4068`. The adapter output/target cosine is `0.8736`, slightly
  below the `0.8980` target-mean baseline. The link is measurable but weak.
- **Candidate generation.** The CVAE decoder produces a within-face cosine of
  `0.2678` against an across-face cosine of `0.0449` (face margin `0.2229`).
  Diversity is a distributional property in speaker-embedding space, not a
  guarantee that every pair sounds distinct.
- **Character sketch (demo-only).** The five-face demo at
  `results/demo/voice_character_v2/` adds a bounded, deterministic pitch offset
  from frozen CFVN `e_f_voice`. All five clips have WER `0.000`; the minimum
  noise floor is `-63.7 dBFS` and the minimum SNR proxy is `41.1 dB`.
  Evaluation-only ECAPA over the ten cross-face pairs is mean `0.300`, max
  `0.645`. It is a heuristic sketch, not learned identity, not impersonation,
  and not human-validated. See [`docs/DEMO.md`](../docs/DEMO.md).
- **Style calibration.** The demo applies a gender-matched mean translation
  from face-derived styles to the real-style bank at alpha `1.00`, followed by
  a p95 norm cap. The cap triggered for one of the five committed faces. It is
  a robustness heuristic, not a perceptual guarantee.

## Canonical evidence

| File | Contents |
|---|---|
| `results/ci_gate_v2.json` | Identity/gate result for the canonical stack |
| `results/canonical_hashes.json` | SHA-256 pins for canonical checkpoints |
| `results/audit/voice_character/calibration.json` | Character-layer calibration |
| `results/audit/style_calibration/calibration.json` | Gender-matched style translation |
| `results/audit/style_calibration/real_style_bank.json` | Real-style bank and norm caps |
| `results/audit/style_calibration/style_calibration_audit.json` | Style-calibration audit |
| `results/audit/face_voice_diversity/face_voice_diversity.json` | Face→style diversity report |
| `results/demo/voice_character_v2/report.json` | Committed five-face demo report |
| `results/api/live_smoke_2026-12-03.json` | Two-face live API smoke, WAV hashes, and cleanup checks |

## Not claimed

- No human MOS, CMOS, identification, or perceptual study exists for the
  current character layer.
- The character layer is not a learned face-to-voice identity match, not
  impersonation, and not evidence that a generated voice belongs to the person
  in the image.
- Candidate diversity is measured in embedding space, not guaranteed in
  perceptual space.
- Recognition models are evaluation-only and never control synthesis.
- The adapter output/target cosine is below the target-mean baseline; it is not
  an identity-accuracy result.
- VoxCeleb2 remains research/non-commercial; no rights to faces, voices, or
  derived biometric features are granted.

## Blocked

- Cross-face identity distinctness is unresolved; the five-face character
  prototype has one male pair at evaluation-only ECAPA `0.645`.
- The 4.29 GB GPU serializes TTS and evaluator runs and can OOM on cold start or
  multi-voice requests; CPU fallback exists but is slower.
- Public or commercial use is blocked pending license review and consent for
  every face used.
- A stronger face→voice link needs new paired face/voice data and a new
  pre-registration; another objective on the same `e_s` is not sufficient.

## Artifacts

- Character demo: `results/demo/voice_character_v2/`
- Character calibration: `results/audit/voice_character/calibration.json`
- Style calibration: `results/audit/style_calibration/`
- Canonical identity gate: `results/ci_gate_v2.json`
- Canonical checkpoint hashes: `results/canonical_hashes.json`
