# Accent-control collapse diagnostic

**Status:** evaluation-only diagnostic. No audio was synthesized, selected,
ranked, or filtered. This is not a human perceptual result.

## Question

Do the four generated accent conditions move the accent embedding toward
their intended accent more than a within-voice label permutation would
predict?

## Data

- Real train clips: 320
- Real test clips: 449
- Generated clips: 12 (3 voices x 4 accents)
- Evaluator: `Jzuluaga/accent-id-commonaccent_ecapa`

## Results

| Check | Real speech | Generated | Chance |
|---|---:|---:|---:|
| Nearest-centroid accuracy | 0.757 | 0.250 | 0.250 |
| External classifier accuracy | - | 0.250 | 0.250 |
| Target-probability rank 1 | - | 0.250 | 0.250 |
| Mean target-vs-best-other cosine margin | - | -0.129 | - |

- Within-voice different-accent mean cosine: `0.979`
- Between-voice same-accent mean cosine: `0.638`
- Voice-dominance ratio: `1.534`
- Exact within-voice permutation test: accuracy p = `1.0000`, margin p = `0.0098` (13824 permutations)

A negative target margin means the intended accent centroid is not the
nearest real-accent centroid. The margin permutation p-value is
one-sided; it is not evidence of control when the observed margin is
negative.

### Per-voice predictions

| Voice | Target accents | Predicted accents |
|---|---|---|
| C1_02 | us, england, indian_english, australian | us, us, us, us |
| C2_09 | us, england, indian_english, australian | us, us, us, us |
| C2_12 | us, england, indian_english, australian | england, england, england, england |

## Decision

**Status: `not_supported`.**

- nearest-centroid accuracy is at chance (0.250 vs 0.250)
- the mean target-vs-best-other cosine margin is negative (-0.129); the intended accent is not the nearest real-accent centroid
- the external classifier puts the target accent first for only 0.250 of clips
- the external classifier assigns the same accent to every condition of at least one voice
- accent-condition embeddings are much closer within a voice than across voices

The generated accent conditions do not separate in the external
accent embedding. All four conditions of a voice are far more similar
to each other than to the same accent in another voice. The external
classifier is valid on real speech but at chance on the generated set.

## What this does not show

- It does not prove that human listeners hear no accent difference.
- It does not measure naturalness, identity, or cultural appropriateness.
- It does not support an ethnicity or culture claim; accent is a
  behavioral label and no face attribute is used here.
- The generated set is small: three voices and one seed.

## Next

A blinded human accent-identification/ABX study is the only way to
distinguish a weak control from an insensitive evaluator. The protocol
is in `docs/ACCENT_STUDY.md`. Until that study passes, the accent
controls remain outside the demo and the README is unchanged.

The machine-readable report hash is recorded in `report.sha256`.
