# Accent perception study protocol (deferred)

**Status:** prepared 2026-12-01. **Not executed. Not current scope.**
This document exists so the negative external-classifier result can be
distinguished from a listener result later, without pretending a study has
already happened.

The evaluation-only diagnostic at
`results/evaluation/accent_collapse_v1/FINDINGS.md` found that the four
generated accent conditions collapse to voice identity in the CommonAccent
embedding: nearest-centroid accuracy is `0.250` (chance), every accent
condition of a voice receives the same classifier label, and the mean
target-vs-best-other margin is negative (`-0.129`). That is a proxy result, not
proof that listeners hear nothing. A human study is the only way to separate a
weak control from an insensitive evaluator.

This protocol is **not** an ethnicity or culture study. Accent is a behavioral
label. No face, photograph, ethnicity, or demographic attribute is shown to
participants or used to assign stimuli.

---

## 1. Question

Can listeners identify the intended English accent in the generated clips at
above-chance accuracy, and can they discriminate accent pairs within the same
voice?

## 2. Design

### 2.1 Stimuli

- Generated set: 3 voices x 4 accents = 12 clips from
  `results/demo/research_v3/audio/` (US, England, Indian English, Australian).
- Real anchors: 2 clips per accent from the speaker-disjoint GLOBE test split,
  used as catch trials and analyzed separately. The anchors are research-only;
  do not redistribute them.
- All stimuli use the same prompt and are loudness-normalized to the same
  integrated target with a peak limiter. Do not apply additional compression.
- Truncate or pad to a fixed duration only if necessary; record the operation.

### 2.2 Blinding and order

- Filenames are random opaque IDs. The mapping is stored only in the analyst
  manifest, not in the participant sheet.
- No faces, names, voice labels, or condition labels are shown.
- Two blocks:
  1. **Identification:** 12 generated clips + 8 real anchors, randomized with
     a fixed seed and balanced so no accent appears more than twice in a row.
  2. **ABX:** for each voice, all 6 unordered accent pairs; A and B are the two
     accents, X is a repeat of one of them. 18 trials, randomized.
- A short practice block uses non-study clips and is not analyzed.

### 2.3 Task

- Identification: "Which English accent do you hear?" with four buttons
  (US, England, Indian, Australian) and a 1-5 confidence rating.
- ABX: "Is X the same accent as A or B?" with two buttons. No feedback.
- Optional free-text comment per block; not analyzed as a primary endpoint.

### 2.4 Participants

- Target 20 participants; minimum 12 after exclusions.
- Adults; no hearing impairment; headphones required.
- Record self-reported English variety and familiarity with the four accents.
- Do not record ethnicity, nationality, or other sensitive attributes.
- Consent: audio-only, voluntary, withdraw anytime, no redistribution.

### 2.5 Exclusions

- Incomplete session.
- Less than 80% accuracy on the real-anchor catch trials.
- Technical failure (inaudible audio, broken playback).
- Repeat participation.

Exclusions are applied before analysis and reported.

---

## 3. Analysis

### 3.1 Primary endpoints

1. Generated identification accuracy with a 95% Wilson interval.
2. ABX sensitivity (`d'`) with a participant-bootstrapped 95% interval.

### 3.2 Secondary endpoints

- Confusion matrix for the four accents.
- Per-voice identification accuracy.
- Confidence calibration (optional, descriptive only).
- Real-anchor accuracy as a manipulation check.

### 3.3 Pre-declared decision rule

The accent control is **perceptible enough to justify a rebuild** only if both
hold:

- the lower bound of the 95% Wilson interval for generated identification
  accuracy is above chance (`0.25`), and
- the lower bound of the bootstrapped 95% interval for ABX `d'` is above `0.5`.

Otherwise the accent controls are retired from the demo and archived. A result
between the two thresholds is reported as inconclusive; it is not promoted.

The rule is fixed before data collection. Do not change it after seeing the
results. Do not select or rank clips using classifier outputs; the study uses
the pre-existing demo set as-is.

### 3.4 What this study cannot show

- It is not MOS, CMOS, naturalness, identity, or cultural-appropriateness
  validation.
- It does not show that a voice "sounds" like an ethnicity or culture.
- It does not validate the accent control for commercial use.
- It does not generalize beyond these three voices, one prompt, and one seed.

---

## 4. Artifacts

If the study is run, write to `results/evaluation/accent_study/`:

| Path | Contents |
|---|---|
| `manifest.csv` | opaque ID, source path, true accent, voice, block, order |
| `stimuli/` | blinded audio copies (do not commit if licensing is unclear) |
| `ratings_template.csv` | participant ID, trial ID, response, confidence, timestamp |
| `analysis.py` | deterministic analysis of a real ratings CSV |
| `report.json` | metrics, exclusions, intervals, decision |
| `FINDINGS.md` | human-readable result and limitations |

The analysis script must refuse to run on incomplete ratings and must not
invent participants. If no real ratings CSV exists, no result exists.

---

## 5. Current decision

Until this protocol is executed and passes, the accent controls remain outside
the demo. The top-level README is not updated with an accent claim. The
evaluation-only diagnostic is retained as the negative result that motivated
this deferred protocol.
