#!/usr/bin/env python3
"""Screen a StyleAdapter on audited face embeddings without synthesis.

The face-voice diversity audit stores the frozen CFVN -> CVAE prior-mean
embedding (``e_s_vector``) for every audited face.  Those embeddings are the
adapter's serving input, so a candidate adapter can be screened in style space
before regenerating any audio.

The screen reports raw and center-subtracted pairwise style cosine.  The
centered value is the useful one: StyleTTS2 styles share a large common
component, so raw cosine mostly measures that shared component.  For context,
the same statistics are computed on real per-speaker style targets from the
train split, restricted to same-gender pairs.

This is a pre-synthesis screen, not the ECAPA identity gate.  Passing it does
not establish perceptual or speaker-embedding distinctness.

Example:
    python scripts/evaluation/evaluate_adapter_face_styles.py \
        --adapter checkpoints/experiments/style_adapter_residual_v1.pt
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.models.adapter import StyleAdapter
from voix.training.v2_utils import load_style_targets


def _load_adapter(path: Path, device: str) -> Tuple[StyleAdapter, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    hparams = checkpoint.get("hparams", {})
    model = StyleAdapter(
        in_dim=int(hparams.get("in_dim", 192)),
        hidden_dim=int(hparams.get("hidden_dim", 256)),
        out_dim=int(hparams.get("out_dim", 256)),
        dropout=float(hparams.get("dropout", 0.0)),
        whiten_input=bool(hparams.get("whiten_input", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def _pairwise_cosines(x: torch.Tensor) -> List[float]:
    x = F.normalize(x.float(), dim=-1)
    similarity = x @ x.T
    n = len(x)
    return [
        float(similarity[i, j])
        for i, j in itertools.combinations(range(n), 2)
    ]


def _summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    tensor = torch.tensor(values, dtype=torch.float32)
    return {
        "n": len(values),
        "mean": float(tensor.mean()),
        "median": float(tensor.median()),
        "p90": float(torch.quantile(tensor, 0.90)),
        "p95": float(torch.quantile(tensor, 0.95)),
        "max": float(tensor.max()),
        "min": float(tensor.min()),
    }


def _find_entries(entries: List[dict], prefixes: List[str]) -> Dict[str, dict]:
    found: Dict[str, dict] = {}
    for prefix in prefixes:
        matches = [entry for entry in entries if entry["label"].startswith(prefix + "_")]
        if len(matches) != 1:
            raise KeyError(f"expected exactly one face for {prefix}, got {len(matches)}")
        found[prefix] = matches[0]
    return found


def _real_reference(
    style_targets: Path,
    center: torch.Tensor,
    gender: str,
) -> Dict[str, Dict[str, float]]:
    payload = load_style_targets(style_targets)
    style = payload["style"].float()
    genders = [str(value).lower() for value in payload["gender"]]
    split = [str(value) for value in payload["split"]]
    artifact_gender = "f" if gender == "female" else "m"
    indices = [
        index
        for index, (row_gender, row_split) in enumerate(zip(genders, split))
        if row_split == "train" and row_gender == artifact_gender
    ]
    if not indices:
        return {"raw": {"n": 0}, "centered": {"n": 0}}
    subset = style[indices]
    return {
        "raw": _summarize(_pairwise_cosines(subset)),
        "centered": _summarize(_pairwise_cosines(subset - center)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--face-report",
        type=Path,
        default=ROOT / "results" / "audit" / "face_voice_diversity" / "face_voice_diversity.json",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=ROOT / "checkpoints" / "style_adapter_cfvn_best.pt",
    )
    parser.add_argument(
        "--style-targets",
        type=Path,
        default=ROOT / "data" / "processed" / "style_targets_voxceleb2_5clip.pt",
    )
    parser.add_argument(
        "--faces",
        nargs="+",
        default=["C2_12", "C1_02", "C2_09"],
        help="Face prefixes used for the focused pair report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "adapter_face_styles.json",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"

    report = json.loads(args.face_report.read_text(encoding="utf-8"))
    entries = report["entries"]
    adapter, checkpoint = _load_adapter(args.adapter, device)
    with torch.no_grad():
        inputs = torch.tensor(
            [entry["e_s_vector"] for entry in entries], dtype=torch.float32
        ).to(device)
        styles = adapter(inputs).cpu()

    style_payload = load_style_targets(args.style_targets)
    center = style_payload["style"][
        [index for index, split in enumerate(style_payload["split"]) if split == "train"]
    ].mean(dim=0)
    centered = styles - center

    style_pairs = _pairwise_cosines(styles)
    centered_pairs = _pairwise_cosines(centered)
    upstream_pairs = _pairwise_cosines(
        torch.tensor([entry["e_s_vector"] for entry in entries], dtype=torch.float32)
    )

    focused = _find_entries(entries, args.faces)
    focused_rows = []
    for a, b in itertools.combinations(args.faces, 2):
        entry_a = focused[a]
        entry_b = focused[b]
        index_a = entries.index(entry_a)
        index_b = entries.index(entry_b)
        focused_rows.append(
            {
                "a": a,
                "b": b,
                "style_raw_cosine": float(
                    F.cosine_similarity(styles[index_a], styles[index_b], dim=0)
                ),
                "style_centered_cosine": float(
                    F.cosine_similarity(centered[index_a], centered[index_b], dim=0)
                ),
                "upstream_e_s_cosine": float(
                    F.cosine_similarity(
                        torch.tensor(entry_a["e_s_vector"]),
                        torch.tensor(entry_b["e_s_vector"]),
                        dim=0,
                    )
                ),
            }
        )

    genders = sorted(
        {
            "female" if int(entry["gender"]) == 0 else "male"
            for entry in entries
        }
    )
    real_reference = {
        gender: _real_reference(args.style_targets, center, gender)
        for gender in genders
    }

    output = {
        "schema_version": "voix.adapter_face_style_screen.v1",
        "adapter": str(args.adapter),
        "adapter_epoch": int(checkpoint.get("epoch", -1)),
        "adapter_training": {
            key: checkpoint.get(key)
            for key in (
                "adapter_input",
                "val_input",
                "residual_objective",
                "selection",
                "center_output_bias",
                "freeze_output_bias",
                "lambda_div",
                "lambda_norm",
                "lambda_mean",
                "val_residual_cosine",
            )
        },
        "faces": len(entries),
        "target_center_norm": float(center.norm()),
        "style_cosine": {
            "raw": _summarize(style_pairs),
            "centered": _summarize(centered_pairs),
            "upstream_e_s": _summarize(upstream_pairs),
        },
        "real_same_gender_reference": real_reference,
        "focused_pairs": focused_rows,
        "limitations": [
            "Style-space screen only; it does not measure synthesized voice identity.",
            "Real references use per-speaker style targets, not the three demo faces.",
            "Passing this screen does not replace the ECAPA neutral-pair gate.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
