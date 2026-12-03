# Face-derived voice-character sketch

The neural model proposes a voice; a bounded face-derived character offset sets its pitch. This is a **sketch**, not an identity clone.

## Design

- Faces: 3
- Candidates per face: 2
- CVAE temperature: 1.0
- Seed: 42
- Text: The human voice carries identity, emotion, and the rhythm of lived experience.
- Character calibration: `c63d34b34a18ac2ed5df1bc5c10581367bbd5b6c4ed3ea9fe9ea2c6ffc651599` (pitch bound 1.75 st)
- Style calibration: `2676efbe1792c4e5a1b885b1b55eb5364a3871e4b097617305d9102d6a803aca`

## Faces

| Face | Gender | Age | Pitch offset | Candidate | WER | Noise floor | SNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2_12 | 0 | 26.4 | +0.11 st | [C2_12__candidate1.wav](audio/C2_12__candidate1.wav) | 0.000 | -58.5 dBFS | 40.3 dB |
| C2_12 | 0 | 26.4 | +0.11 st | [C2_12__candidate2.wav](audio/C2_12__candidate2.wav) | 0.000 | -60.4 dBFS | 41.9 dB |
| C1_02 | 1 | 24.7 | +1.12 st | [C1_02__candidate1.wav](audio/C1_02__candidate1.wav) | 0.000 | -63.5 dBFS | 45.1 dB |
| C1_02 | 1 | 24.7 | +1.12 st | [C1_02__candidate2.wav](audio/C1_02__candidate2.wav) | 0.000 | -61.7 dBFS | 42.8 dB |
| C2_09 | 1 | 39.0 | -1.30 st | [C2_09__candidate1.wav](audio/C2_09__candidate1.wav) | 0.000 | -64.5 dBFS | 46.7 dB |
| C2_09 | 1 | 39.0 | -1.30 st | [C2_09__candidate2.wav](audio/C2_09__candidate2.wav) | 0.000 | -61.2 dBFS | 43.3 dB |

## What this is

- A deterministic, face-conditioned pitch sketch.
- A bounded demo layer: the offset is limited to the calibrated bound.
- Reproducible for the same image, seed, and calibration.

## What this is not

- Not a learned face-to-voice identity match.
- Not a claim that the voice belongs to the person in the image.
- Not a human-validated naturalness or similarity result.
- Not a substitute for a licensed, consented face/voice demo.

## Evaluation-only note

WER and ECAPA are computed after all audio is written. They are not used to synthesize, select, rank, or filter candidates.

## Reproduce

```bash
python scripts/demo/generate_character_demo.py \
  --faces <face-a.jpg> <face-b.jpg> \
  --output-dir results\demo\voice_character_v1_temp1
```

## Licensing and privacy

The canonical models are research-only and VoxCeleb2/InsightFace-derived. For any public or commercial demo, use non-celebrity or explicitly consented faces and complete a license review.
