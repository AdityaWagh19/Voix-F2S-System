#!/usr/bin/env python3
"""Diagnose the StyleAdapter residual path against a linear ceiling.

The serving style vector is ``center + residual``.  StyleTTS2 style vectors
share a large common component (train-split center norm ~2.72, centered norm
~1.31), so overall target cosine mostly measures the center.  This script
therefore reports the centered residual cosine explicitly, alongside:

* the deterministic CVAE prior-mean adapter path used by serving,
* CVAE samples, matching the training distribution,
* a ridge-regression map from the same serving input to the target residual,
  fitted on train and evaluated on val/test,
* an adapter-residual scale sweep, to distinguish a direction problem from a
  magnitude problem.

The ridge result is a linear predictability ceiling, not a proposed model.  It
answers whether the adapter is losing signal that exists in its input.

Example:
    python scripts/evaluation/diagnose_adapter_residual.py --json
    python scripts/evaluation/diagnose_adapter_residual.py --output results/adapter_residual_diagnosis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.data.feature_contract import load_scaler_payload
from voix.models.adapter import StyleAdapter
from voix.models.contrastive_net import ContrastiveFaceVoiceNet
from voix.training.data import load_v2_dataset
from voix.training.trainer_adapter_cfvn import (
    cvae_prior_mean_inputs,
    cvae_sample_inputs,
    load_cvae,
)
from voix.training.v2_utils import (
    align_style_targets,
    embed_faces,
    load_style_targets,
    normalize_face,
    pairwise_identity_stats,
    speaker_codes,
)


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


def _residual_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    center: torch.Tensor,
) -> Dict[str, float]:
    prediction = prediction.float()
    target = target.float()
    pred_res = prediction - center
    target_res = target - center
    cosine = F.cosine_similarity(pred_res, target_res, dim=-1)
    target_cosine = F.cosine_similarity(prediction, target, dim=-1)
    return {
        "n": int(len(prediction)),
        "target_cosine": float(target_cosine.mean()),
        "target_cosine_timbre": float(
            F.cosine_similarity(prediction[:, :128], target[:, :128], dim=-1).mean()
        ),
        "target_cosine_prosody": float(
            F.cosine_similarity(prediction[:, 128:], target[:, 128:], dim=-1).mean()
        ),
        "residual_cosine": float(cosine.mean()),
        "residual_cosine_timbre": float(
            F.cosine_similarity(pred_res[:, :128], target_res[:, :128], dim=-1).mean()
        ),
        "residual_cosine_prosody": float(
            F.cosine_similarity(pred_res[:, 128:], target_res[:, 128:], dim=-1).mean()
        ),
        "residual_mse": float(F.mse_loss(pred_res, target_res)),
        "pred_residual_norm": float(pred_res.norm(dim=-1).mean()),
        "target_residual_norm": float(target_res.norm(dim=-1).mean()),
        "residual_norm_ratio": float(
            pred_res.norm(dim=-1).mean() / target_res.norm(dim=-1).mean().clamp_min(1e-8)
        ),
    }


def _scaled_residual(
    prediction: torch.Tensor,
    center: torch.Tensor,
    scale: float,
    target_residual_norm: float | None = None,
) -> torch.Tensor:
    residual = prediction - center
    if target_residual_norm is not None:
        norm = residual.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        residual = residual / norm * float(target_residual_norm)
    return center + float(scale) * residual


def _ridge_fit(
    x: torch.Tensor,
    y: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Closed-form ridge without intercept; inputs and targets are centered."""
    x = x.float()
    y = y.float()
    xtx = x.T @ x
    xty = x.T @ y
    reg = torch.eye(xtx.shape[0], dtype=xtx.dtype, device=xtx.device) * float(lam)
    return torch.linalg.solve(xtx + reg, xty)


def _identity_metrics(
    prediction: torch.Tensor,
    codes: torch.Tensor,
    center: torch.Tensor,
) -> Dict[str, float]:
    raw = pairwise_identity_stats(prediction, codes)
    centered = pairwise_identity_stats(prediction - center, codes)
    return {
        "raw_within_cosine": raw["within_cosine"],
        "raw_across_cosine": raw["across_cosine"],
        "raw_identity_margin": raw["identity_margin"],
        "centered_within_cosine": centered["within_cosine"],
        "centered_across_cosine": centered["across_cosine"],
        "centered_identity_margin": centered["identity_margin"],
        "per_dim_std": raw["per_dim_std"],
    }


def _split_inputs(
    split: str,
    dataset,
    targets: torch.Tensor,
    prior: torch.Tensor,
    samples: torch.Tensor | None,
    adapter: StyleAdapter,
    center: torch.Tensor,
    device: str,
    sample_count: int,
) -> Dict[str, Any]:
    mask = dataset.split == split
    codes_np, _ = speaker_codes(dataset.speaker_ids[mask])
    codes = torch.from_numpy(codes_np)
    target = targets[mask].cpu()
    output: Dict[str, Any] = {"clips": int(mask.sum()), "speakers": int(len(codes_np))}

    with torch.no_grad():
        adapter_prior = adapter(prior[mask].to(device)).cpu()
        adapter_samples = (
            adapter(samples[mask].reshape(-1, samples.shape[-1]).to(device)).cpu()
            if samples is not None
            else None
        )

    output["adapter_prior_mean"] = {
        **_residual_metrics(adapter_prior, target, center),
    }
    if len(codes) <= 5000:
        output["adapter_prior_mean"].update(
            _identity_metrics(adapter_prior, codes, center)
        )
    else:
        output["adapter_prior_mean"]["identity_metrics_skipped"] = (
            "split too large for a full pairwise matrix"
        )
    if adapter_samples is not None:
        sample_codes = codes.repeat_interleave(sample_count)
        sample_target = target.repeat_interleave(sample_count, dim=0)
        output["adapter_cvae_samples"] = {
            **_residual_metrics(adapter_samples, sample_target, center),
        }
        if len(sample_codes) <= 5000:
            output["adapter_cvae_samples"].update(
                _identity_metrics(adapter_samples, sample_codes, center)
            )
        else:
            output["adapter_cvae_samples"]["identity_metrics_skipped"] = (
                "split too large for a full pairwise matrix"
            )

    return output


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
        "--output",
        type=Path,
        default=ROOT / "results" / "adapter_residual_diagnosis.json",
    )
    parser.add_argument("--samples-per-face", type=int, default=4)
    parser.add_argument(
        "--ridge-lambdas",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0, 10.0],
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"

    dataset = load_v2_dataset(args.features, args.index, face_key="face_features")
    style_payload = load_style_targets(args.style_targets)
    targets, style_stats = align_style_targets(dataset.speaker_ids, style_payload)
    scaler = load_scaler_payload(
        args.scaler,
        expected_dim=dataset.face_raw.shape[1],
        face_key="face_features",
    )
    face = normalize_face(dataset.face_raw, scaler)
    cfvn = ContrastiveFaceVoiceNet.from_checkpoint(str(args.cfvn), device=device).to(device)
    cfvn.eval()
    cfvn_face = embed_faces(cfvn, face, device)
    cvae, cvae_checkpoint = load_cvae(args.cvae, cfvn.out_dim, device)
    adapter, adapter_checkpoint = _load_adapter(args.adapter, device)

    train_mask = dataset.split == "train"
    val_mask = dataset.split == "val"
    test_mask = dataset.split == "test"
    center = targets[train_mask].mean(dim=0).cpu()
    target_centered_norm = float(
        (targets[train_mask] - center).norm(dim=-1).mean()
    )

    print("Computing deterministic CVAE prior-mean inputs...", flush=True)
    prior = cvae_prior_mean_inputs(cvae, cfvn_face, device=device)
    print(f"Sampling {args.samples_per_face} CVAE voices per face...", flush=True)
    samples = cvae_sample_inputs(
        cvae,
        cfvn_face,
        num_samples=args.samples_per_face,
        temperature=1.0,
        device=device,
    )

    report: Dict[str, Any] = {
        "schema_version": "voix.adapter_residual_diagnosis.v1",
        "artifacts": {
            "features": str(args.features),
            "index": str(args.index),
            "scaler": str(args.scaler),
            "cfvn": str(args.cfvn),
            "cvae": str(args.cvae),
            "adapter": str(args.adapter),
            "style_targets": str(args.style_targets),
        },
        "adapter_epoch": int(adapter_checkpoint.get("epoch", -1)),
        "cvae_epoch": int(cvae_checkpoint.get("epoch", -1)),
        "style_targets": style_stats,
        "target_center_norm": float(center.norm()),
        "target_centered_norm": target_centered_norm,
        "samples_per_face": args.samples_per_face,
        "ridge_lambdas": args.ridge_lambdas,
        "splits": {},
    }

    for split in ("train", "val", "test"):
        mask = dataset.split == split
        if not mask.any():
            continue
        report["splits"][split] = _split_inputs(
            split,
            dataset,
            targets,
            prior,
            samples,
            adapter,
            center,
            device,
            args.samples_per_face,
        )

    # Ridge ceiling from the serving input to the centered target residual.
    x_train = prior[train_mask].float()
    y_train = (targets[train_mask] - center).float()
    x_val = prior[val_mask].float()
    y_val = (targets[val_mask] - center).float()
    x_test = prior[test_mask].float()
    y_test = (targets[test_mask] - center).float()

    ridge_rows = []
    best_row = None
    for lam in args.ridge_lambdas:
        weights = _ridge_fit(x_train, y_train, lam)
        row: Dict[str, Any] = {"lambda": float(lam), "splits": {}}
        for split, x, y in (
            ("val", x_val, y_val),
            ("test", x_test, y_test),
        ):
            prediction = center + x @ weights
            row["splits"][split] = _residual_metrics(prediction, y + center, center)
        row["val_residual_cosine"] = row["splits"]["val"]["residual_cosine"]
        ridge_rows.append(row)
        if best_row is None or row["val_residual_cosine"] > best_row["val_residual_cosine"]:
            best_row = row
    report["ridge_from_cvae_prior_mean"] = {
        "selected_by": "val_residual_cosine",
        "best": best_row,
        "rows": ridge_rows,
    }

    # Same ridge ceiling from the raw CFVN face embedding, before the CVAE.
    x_train_cfvn = cfvn_face[train_mask].float()
    x_val_cfvn = cfvn_face[val_mask].float()
    x_test_cfvn = cfvn_face[test_mask].float()
    cfvn_rows = []
    cfvn_best = None
    for lam in args.ridge_lambdas:
        weights = _ridge_fit(x_train_cfvn, y_train, lam)
        row = {"lambda": float(lam), "splits": {}}
        for split, x, y in (
            ("val", x_val_cfvn, y_val),
            ("test", x_test_cfvn, y_test),
        ):
            prediction = center + x @ weights
            row["splits"][split] = _residual_metrics(prediction, y + center, center)
        row["val_residual_cosine"] = row["splits"]["val"]["residual_cosine"]
        cfvn_rows.append(row)
        if cfvn_best is None or row["val_residual_cosine"] > cfvn_best["val_residual_cosine"]:
            cfvn_best = row
    report["ridge_from_cfvn"] = {
        "selected_by": "val_residual_cosine",
        "best": cfvn_best,
        "rows": cfvn_rows,
    }

    # Scale sweep: if the adapter direction is right but the magnitude is wrong,
    # scaling the residual toward the target norm should improve residual MSE.
    scale_rows = []
    for scale in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        row = {"scale": scale, "splits": {}}
        for split in ("val", "test"):
            split_mask = dataset.split == split
            with torch.no_grad():
                prediction = adapter(prior[split_mask].to(device)).cpu()
            scaled = _scaled_residual(
                prediction,
                center,
                scale,
                target_residual_norm=target_centered_norm,
            )
            row["splits"][split] = _residual_metrics(
                scaled, targets[split_mask].cpu(), center
            )
        scale_rows.append(row)
    report["adapter_residual_scale_sweep"] = scale_rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
