# VOIX Scope of Record

**Status:** active — research/demo only  
**Date:** 2026-12-01  
**Owner:** project maintainers

This document is the scope of record for the current phase of VOIX. If another
document makes a broader claim, this file wins.

VOIX is a **research/demo system**, not a production or commercial deployment.
Nothing here is a production-readiness claim.

## 1. In scope

| Area | Role | Current status |
|---|---|---|
| Face→voice identity and candidate generation | Core | Working end-to-end; identity fidelity still needs improvement |
| One-to-many candidate sampling | Core | CVAE prior/decoder path is canonical; diversity is measurable but not a guarantee |
| Demo-only face-derived character sketch | Demo layer | Deterministic, bounded pitch offset from frozen CFVN `e_f_voice`; heuristic, not human-validated |
| Evaluation-only proxies and gates | Measurement | WER, ECAPA, and external recognizers are evaluation-only; they never control synthesis |

The canonical path is:

```
face image
  -> FaceFeatureV2
  -> frozen CFVN -> 192-D e_f_voice
  -> frozen CVAE -> candidate e_s
  -> frozen StyleAdapter
  -> style calibration + norm guard
  -> frozen StyleTTS2 -> 24 kHz waveform
```

The character demo adds a bounded pitch offset on top of this path. The style
calibration is part of serving; neither layer changes the canonical checkpoints.
The demo is documented in [`DEMO.md`](DEMO.md); the contracts are in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## 2. Supported surface

The supported surface is exactly:

- face image or precomputed FaceFeatureV2 input;
- text-to-speech with the frozen StyleTTS2 backend;
- 1–10 candidate voices with an optional diversity selector;
- optional AudioSeal watermarking;
- the demo-only face-derived pitch sketch;
- the key-protected HTTP job API, which wraps this same path and adds no new
  face-conditioned control;
- objective evaluation and artifact/gate checks.

No other face-conditioned control is part of the current surface. A capability
that is not listed here is not supported, even if an old experiment or artifact
still exists on disk.

## 3. What is not claimed

- No human MOS, CMOS, identification, or perceptual study exists for the
  current character layer.
- The character layer is not a learned face-to-voice identity match, not
  impersonation, and not evidence that a generated voice belongs to the person
  in the image.
- The canonical face→voice link is weak. V2 CFVN test R@1 is `0.0932` against
  `0.0085` chance.
- Cross-face identity distinctness is not guaranteed. The five-face character
  prototype has an evaluation-only ECAPA maximum of `0.645` between two
  different faces.
- Candidate diversity is measured in embedding space, not guaranteed in
  perceptual space.
- VoxCeleb2 remains research/non-commercial only. No rights to faces, voices,
  or derived biometric features are granted.
- The 4.29 GB GPU can run out of memory during cold start or multi-voice
  synthesis; CPU fallback exists but is slower.

## 4. Evaluation-only boundary

Whisper WER, ECAPA, and any external recognizer are computed **after** audio has
been written. They never select, rank, filter, or condition synthesis. They are
proxies:

- WER is an intelligibility proxy, not MOS.
- ECAPA cosine is a speaker-embedding proxy, not human identity accuracy.
- No proxy result is a perceptual validation.

## 5. Gates before a production claim

A capability is production-grade only when all of the following hold:

1. **Measurable:** the intended effect is present and larger than neutral
   variation.
2. **Monotonic:** increasing intensity moves the intended dimension without
   collapsing other dimensions.
3. **Intelligible:** WER stays within a pre-registered budget.
4. **Identity-preserving:** speaker similarity stays above a pre-registered
   threshold.
5. **Perceptually validated:** real listeners identify the intended condition
   above chance and MOS/CMOS is measured from real ratings.
6. **Legally trainable:** training and evaluation data are licensed for the
   intended use.

None of the current features clears all six gates. Do not describe any output
as “authentic,” “full,” “production-ready,” or a real person's voice.

## 6. Change policy

- Only work that serves the four in-scope areas above is active engineering.
- Research that does not serve the current serving path or demo stays out of
  the active package, tests, and documentation.
- The canonical checkpoints and calibrations are frozen for the demo. A new
  experiment must not silently overwrite them.
- Do not add a face-derived demographic control or a new identity adapter
  trained on the same `e_s` without new paired face/voice data and a new
  pre-registration.
- Public or commercial demos require a license review and consent for every
  face used.
