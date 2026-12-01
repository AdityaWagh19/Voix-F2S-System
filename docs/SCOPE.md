# VOIX Scope Decision

**Status:** Active — research/demo only

**Date:** 2026-12-01

**Decision owner:** Project maintainers

This document is the scope of record for the current phase of VOIX. It
supersedes the earlier scope and the top-level README where they conflict. The
top-level README is intentionally not updated while the accent result is
negative; this file is authoritative.

VOIX is a **research/demo system**, not a production or commercial deployment.
No statement here is a production-readiness claim.

## 1. Current scope

| Area | Role | Current status |
|---|---|---|
| Face→voice identity and candidate generation | Core | Working end-to-end; identity fidelity still needs improvement |
| One-to-many candidate sampling | Core | CVAE prior/decoder path is canonical; diversity is measurable but not a guarantee |
| Demo-only face-derived character sketch | Demo layer | Deterministic, bounded pitch offset from frozen CFVN `e_f_voice`; heuristic, not human-validated |
| Evaluation-only proxies and gates | Measurement | WER, ECAPA, and external recognizers are evaluation-only; they never control synthesis |

The canonical serving path remains:

```
face image
  -> FaceFeatureV2
  -> frozen CFVN -> 192-D e_f_voice
  -> frozen CVAE -> candidate e_s
  -> frozen StyleAdapter
  -> frozen StyleTTS2 -> 24 kHz waveform
```

The character demo adds a bounded pitch offset on top of that path and is
documented in [`DEMO.md`](DEMO.md). It does not change the canonical checkpoints
or the serving path.

## 2. Retired expression controls

Emotion and accent are **out of the current scope**. They were retired after
the expression evidence failed to support them:

- The four-accent control failed an evaluation-only CommonAccent diagnostic.
  The generated accent conditions collapsed to voice identity: nearest-centroid
  accuracy was `0.250` (chance), the intended accent centroid was not the
  nearest one (mean margin `-0.129`), and every accent condition of a voice
  received the same classifier label. See
  [`legacy/results/evaluation/accent_collapse_v1/FINDINGS.md`](../legacy/results/evaluation/accent_collapse_v1/FINDINGS.md).
- The external emotion panel was at chance on the generated v3 clips.
- No human emotion-identification, accent-identification, MOS, or CMOS study
  exists for these controls.

The diagnostic is a proxy result, not proof that listeners hear no difference.
A deferred human study protocol is archived at
[`legacy/docs/ACCENT_STUDY.md`](../legacy/docs/ACCENT_STUDY.md). Until such a
study is executed and passes, the accent controls are not a demo capability and
must not be advertised.

The explicit accent/emotion model modules and the pipeline parameters remain in
the main tree as a **dormant, explicit-only surface with no default selection**.
They exist for reproducibility and historical tests; they are not current
features and do not imply that the controls work.

Archived expression code, tests, docs, panels, and demo outputs are under
[`legacy/`](../legacy/). They are not collected by the default test run and are
not part of the current demo report.

## 3. Out of scope permanently

The following remain removed from the product surface, public claims, demo
showcase, roadmap, and new engineering work:

- Cross-lingual synthesis (Spanish, French, German, Italian).
- Speech-difference / clinical speech simulation.
- Craniofacial morphology sliders as a user-facing control.
- Face-inferred emotion, accent, ethnicity, culture, or any other demographic
  attribute. Accent is a behavioural label, never a face-derived prediction.

Existing code, checkpoints, tests, and generated assets may remain in the
repository for reproducibility and historical reference. They must not be
advertised as supported product capabilities or used as evidence for current
claims.

## 4. What is not claimed

- No human MOS, CMOS, identification, naturalness, or perceptual study exists
  for the current character layer.
- The character layer is not a learned face-to-voice identity match, not
  impersonation, and not evidence that a generated voice belongs to the person
  in the image.
- The canonical face→voice link remains weak. V2 CFVN test R@1 is `0.0932`
  against `0.0085` chance; identity-adapter and Phase 3 experiments are
  research artifacts, not serving changes.
- Cross-face identity distinctness is not guaranteed. The five-face character
  prototype has an evaluation-only ECAPA maximum of `0.645` between two
  different male faces.
- VoxCeleb2 remains research/non-commercial only. No rights to faces, voices,
  or derived biometric features are granted.

The consolidated evidence ledger is [`MASTER.md`](MASTER.md). Where it records
historical expression results, those sections are archival and do not describe
current capabilities.

## 5. Gates before a production claim

A control or demo feature is production-grade only when all of the following
hold:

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

## 6. Legacy policy

- Out-of-scope code and experiments move to `legacy/`; they are preserved, not
  deleted.
- Out-of-scope CLI flags and showcase categories must not be defaults or part
  of the current demo. Dormant explicit flags may remain for reproducibility,
  but they must not be presented as supported features.
- Out-of-scope generated assets may be archived; they must not appear in the
  default demo report or README capability table.
- No new work, bug fixes, or claims for out-of-scope features unless they are
  needed to keep the current path stable.
- The legacy archive keeps the original relative layout, so its scripts and
  tests resolve `ROOT` to `legacy/`. See [`legacy/README.md`](../legacy/README.md).
