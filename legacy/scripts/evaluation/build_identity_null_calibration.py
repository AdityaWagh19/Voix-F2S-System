#!/usr/bin/env python3
"""Build an identity-null demo style-calibration artifact.

The existing gender-matched mean translation ``s' = s + delta`` moves every
face style by the same vector.  A linear identity decoder fitted on the
adapter's train-split outputs shows that the uncalibrated style residual
reconstructs the serving identity embedding (val cosine ~0.92), while the
translation adds a large common offset in that decoder's output and collapses
the decoded identities onto one another.

This script therefore replaces the **timbre** half of ``delta`` with its
component orthogonal to the identity decoder's column space, while keeping the
full **prosody** translation.  The prosody-only transform preserved the neutral
ECAPA gate on the demo faces; the timbre translation is the half that collapsed
identity but was also needed to keep some faces out of the TTS failure region.

The result is an exploratory demo artifact, not a serving path.  It does not
load, modify, or replace any canonical checkpoint.

Example:
    python scripts/evaluation/build_identity_null_calibration.py
    python scripts/evaluation/build_identity_null_calibration.py \
        --output results/audit/style_calibration/calibration_identity_null.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.data.feature_contract import load_scaler_payload
from voix.models.adapter import StyleAdapter
from voix.models.contrastive_net import ContrastiveFaceVoiceNet
from voix.models.style_calibration import (
    CALIBRATION_SCHEMA,
    vector_sha256,
)
from voix.training.data import load_v2_dataset
from voix.training.trainer_adapter_cfvn import (
    cvae_sample_inputs,
    load_cvae,
)
from voix.training.v2_utils import (
    align_style_targets,
    embed_faces,
    load_style_targets,
    normalize_face,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "data" / "processed" / "voxceleb2_v2" / "features_v2.h5",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=ROOT / "data" / "processed" / "voxceleb2_v2" / "index.csv",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=ROOT / "data" / "processed" / "voxceleb2_v2" / "face_scaler_v2.pt",
    )
    parser.add_argument(
        "--cfvn",
        type=Path,
        default=ROOT / "results" / "checkpoints" / "cfvn_v2_best.pt",
    )
    parser.add_argument(
        "--cvae",
        type=Path,
        default=ROOT / "checkpoints" / "cvae_cfvn_face192_latent128_diversity.pt",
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
        "--calibration",
        type=Path,
        default=ROOT / "results" / "audit" / "style_calibration" / "calibration.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results"
        / "audit"
        / "style_calibration"
        / "calibration_identity_null.json",
    )
    parser.add_argument("--samples-per-face", type=int, default=4)
    parser.add_argument("--ridge-lambda", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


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


def _identity_decoder(
    adapter: StyleAdapter,
    samples: torch.Tensor,
    center: torch.Tensor,
    device: str,
    ridge_lambda: float,
) -> torch.Tensor:
    """Fit a ridge map from centered style residual to normalized identity."""
    flat = samples.reshape(-1, samples.shape[-1]).to(device)
    with torch.no_grad():
        residual = (
            adapter(F.normalize(flat, dim=-1)) - center.to(device)
        ).float().cpu()
    target = F.normalize(flat.float().cpu(), dim=-1)
    gram = residual.T @ residual
    gram = gram + ridge_lambda * torch.eye(gram.shape[0])
    return torch.linalg.solve(gram, residual.T @ target)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    if args.samples_per_face <= 0:
        raise ValueError("--samples-per-face must be positive")
    if args.ridge_lambda <= 0.0:
        raise ValueError("--ridge-lambda must be positive")

    dataset = load_v2_dataset(args.features, args.index, face_key="face_features")
    style_payload = load_style_targets(args.style_targets)
    targets, _ = align_style_targets(dataset.speaker_ids, style_payload)
    scaler = load_scaler_payload(
        args.scaler,
        expected_dim=dataset.face_raw.shape[1],
        face_key="face_features",
    )
    face = normalize_face(dataset.face_raw, scaler)
    cfvn = ContrastiveFaceVoiceNet.from_checkpoint(
        str(args.cfvn), device=device
    ).to(device)
    cfvn.eval()
    cfvn_face = embed_faces(cfvn, face, device)
    cvae, _ = load_cvae(args.cvae, cfvn.out_dim, device)
    cvae.eval()
    adapter, _ = _load_adapter(args.adapter, device)

    train_mask = dataset.split == "train"
    if not train_mask.any():
        raise RuntimeError("dataset has no train split")
    center = targets[train_mask].mean(dim=0).cpu()
    train_faces = cfvn_face[train_mask]
    print(
        f"Sampling {args.samples_per_face} CVAE voices per train face...",
        flush=True,
    )
    samples = cvae_sample_inputs(
        cvae,
        train_faces,
        num_samples=args.samples_per_face,
        temperature=1.0,
        device=device,
    )
    weights = _identity_decoder(
        adapter, samples, center, device, args.ridge_lambda
    )  # (256, 192)
    projection = weights.double() @ torch.linalg.pinv(weights.double())

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("schema_version") != CALIBRATION_SCHEMA:
        raise ValueError(
            f"unexpected calibration schema {calibration.get('schema_version')!r}"
        )

    by_gender: Dict[str, Any] = {}
    decomposition: Dict[str, Any] = {}
    for gender in ("female", "male"):
        entry = calibration["by_gender"][gender]
        delta = torch.tensor(entry["delta"], dtype=torch.float64)
        if delta.shape != (256,):
            raise ValueError(f"delta for {gender!r} has shape {tuple(delta.shape)}")
        timbre = delta.clone()
        timbre[128:] = 0.0
        prosody = delta.clone()
        prosody[:128] = 0.0
        timbre_null = timbre - projection @ timbre
        delta_new = prosody + timbre_null

        face_mean = torch.tensor(
            entry["real_mean"], dtype=torch.float64
        ) - delta
        real_mean_new = face_mean + delta_new

        new_entry = dict(entry)
        new_entry["delta"] = [float(value) for value in delta_new]
        new_entry["real_mean"] = [float(value) for value in real_mean_new]
        new_entry["real_mean_norm"] = float(real_mean_new.norm())
        new_entry["real_mean_sha256"] = vector_sha256(real_mean_new.numpy())
        new_entry["cos_face_mean_real_mean"] = float(
            F.cosine_similarity(
                face_mean.unsqueeze(0), real_mean_new.unsqueeze(0), dim=-1
            )
        )
        new_entry["delta_norm"] = float(delta_new.norm())
        new_entry["delta_timbre_norm"] = float(delta_new[:128].norm())
        new_entry["delta_prosody_norm"] = float(delta_new[128:].norm())
        new_entry["delta_sha256"] = vector_sha256(delta_new.numpy())
        by_gender[gender] = new_entry

        decomposition[gender] = {
            "original_delta_norm": float(delta.norm()),
            "timbre_norm": float(timbre.norm()),
            "timbre_null_norm": float(timbre_null.norm()),
            "prosody_norm": float(prosody.norm()),
            "new_delta_norm": float(delta_new.norm()),
            "timbre_retained_fraction": float(
                timbre_null.norm() / timbre.norm()
            ),
            "decoded_original_norm": float((delta @ weights.double()).norm()),
            "decoded_new_norm": float((delta_new @ weights.double()).norm()),
        }

    new_calibration = dict(calibration)
    new_calibration["created_at"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    new_calibration["method"] = (
        "identity_null_timbre_translation_with_prosody"
    )
    new_calibration["by_gender"] = by_gender
    new_calibration["notes"] = list(calibration.get("notes", [])) + [
        "Derived artifact: the timbre half of each delta was projected onto "
        "the null space of a train-fitted ridge identity decoder; the prosody "
        "half is unchanged.",
        "The stored real_mean is an anchor reconstructed as face_mean + "
        "delta_new; it is not the original AMI real-style mean.",
        "This is an exploratory demo calibration, not a serving path and not "
        "a checkpoint change.",
    ]
    new_calibration["diagnostics"] = {
        "identity_decoder": {
            "ridge_lambda": float(args.ridge_lambda),
            "samples_per_face": int(args.samples_per_face),
            "style_dim": int(weights.shape[0]),
            "identity_dim": int(weights.shape[1]),
            "train_clips": int(train_mask.sum()),
            "projection_trace": float(projection.trace()),
        },
        "by_gender": decomposition,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(new_calibration, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(new_calibration["diagnostics"], indent=2), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
