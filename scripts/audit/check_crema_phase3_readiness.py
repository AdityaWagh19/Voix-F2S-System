"""Run the CREMA-D Phase 3 data-quality and encoder-sanity gates.

This is step 5 of ``docs/IDENTITY_PHASE3_PREREGISTRATION.md``.  It checks:

* the frozen split and extraction index agree;
* every required actor has enough stable face clips, usable style clips, a
  reliable style target, finite features, and no demo-face ArcFace match;
* the frozen ``CFVN -> CVAE prior mean -> decoder`` serving embedding carries
  usable paired signal under the pre-registered train-only ridge probe.

A failed data-quality gate or any failed S1-S5 check stops the run before
training.  The script does not synthesize audio, use ECAPA for selection, or
change any threshold.

Usage:
    python scripts/audit/check_crema_phase3_readiness.py \
        --features data/processed/crema_d_phase3/features_v2.h5 \
        --index data/processed/crema_d_phase3/index.csv \
        --split-manifest data/processed/crema_d_phase3/split_manifest.json \
        --style-targets data/processed/crema_d_phase3/style_targets_neutral.pt \
        --scaler data/processed/voxceleb2_v2/face_scaler_v2.pt \
        --cfvn results/checkpoints/cfvn_v2_best.pt \
        --cvae checkpoints/cvae_cfvn_face192_latent128_diversity.pt \
        --demo-face-report results/audit/face_voice_diversity/face_voice_diversity.json \
        --output results/audit/crema_phase3/readiness.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.data.feature_contract import load_scaler_payload  # noqa: E402
from voix.models.adapter import StyleAdapter  # noqa: E402
from voix.models.contrastive_net import ContrastiveFaceVoiceNet  # noqa: E402
from voix.models.cvae import CVAE  # noqa: E402
from voix.training.data import (  # noqa: E402
    load_v2_dataset,
    train_selection_split_hash,
    validate_scaler_for_dataset,
)
from voix.training.v2_utils import normalize_face  # noqa: E402

DEFAULT_FEATURES = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "features_v2.h5"
)
DEFAULT_INDEX = ROOT / "data" / "processed" / "crema_d_phase3" / "index.csv"
DEFAULT_SPLIT = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "split_manifest.json"
)
DEFAULT_STYLE = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "style_targets_neutral.pt"
)
DEFAULT_SCALER = ROOT / "data" / "processed" / "voxceleb2_v2" / "face_scaler_v2.pt"
DEFAULT_CFVN = ROOT / "results" / "checkpoints" / "cfvn_v2_best.pt"
DEFAULT_CVAE = ROOT / "checkpoints" / "cvae_cfvn_face192_latent128_diversity.pt"
DEFAULT_ADAPTER = ROOT / "checkpoints" / "style_adapter_cfvn_best.pt"
DEFAULT_FACE_REPORT = (
    ROOT / "results" / "audit" / "face_voice_diversity" / "face_voice_diversity.json"
)
DEFAULT_DEMO_CACHE = (
    ROOT / "results" / "audit" / "face_encoder_ceiling" / "demo_face_features.json"
)
DEFAULT_OUTPUT = ROOT / "results" / "audit" / "crema_phase3" / "readiness.json"

FRAMES_USED_COLUMN = 11
MIN_FACE_CLIPS = 8
MIN_STABLE_CLIPS = 6
MIN_FRAMES_USED = 4
MIN_STYLE_CLIPS = 8
MIN_STYLE_RELIABILITY = 0.70
MAX_DEMO_ARCFACE_COSINE = 0.60
RIDGE_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
SANITY_THRESHOLDS = {
    "target_pair_p90_max": 0.60,
    "residual_cosine_min": 0.35,
    "residual_gain_min": 0.05,
    "pair_p90_gain_min": 0.05,
    "pair_p90_max": 0.65,
    "parity_max_abs_diff": 1e-6,
}
FALLBACK_TRAIN_FRACTION = 0.78
MIN_TRAIN_ACTORS = 44
MIN_SELECTION_ACTORS = 12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_split_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    roles = payload.get("roles")
    if not isinstance(roles, dict):
        raise ValueError(f"{path} has no roles mapping")
    for role in ("train", "selection", "test"):
        if role not in roles or not payload["roles"][role]:
            raise ValueError(f"{path} has an empty or missing {role!r} role")
    if not payload.get("split_hash"):
        raise ValueError(f"{path} has no split_hash")
    computed = train_selection_split_hash(
        payload["roles"]["train"], payload["roles"]["selection"]
    )
    if computed != str(payload["split_hash"]):
        raise ValueError(
            f"{path} split_hash is {payload['split_hash']}, recomputed {computed}"
        )
    return payload


def split_role_mapping(split_payload: Mapping[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for role, adapter_role in (
        ("train", "train"),
        ("selection", "val"),
        ("test", "test"),
    ):
        for actor_id in split_payload["roles"][role]:
            mapping[str(actor_id)] = adapter_role
    return mapping


def verify_index_against_split(
    index: pd.DataFrame,
    split_payload: Mapping[str, Any],
) -> None:
    required = {"clip_id", "speaker_id", "split", "gender", "path"}
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"index is missing columns: {sorted(missing)}")
    if index["clip_id"].duplicated().any():
        raise ValueError("index contains duplicate clip_id rows")
    expected = split_role_mapping(split_payload)
    unknown = set(index["speaker_id"].astype(str)).difference(expected)
    if unknown:
        raise ValueError(f"index contains actors outside the split: {sorted(unknown)[:5]}")
    mismatched = [
        str(row.clip_id)
        for row in index.itertuples()
        if str(row.split) != expected[str(row.speaker_id)]
    ]
    if mismatched:
        raise ValueError(
            f"index adapter split disagrees with the split manifest for "
            f"{len(mismatched)} clips, e.g. {mismatched[:3]}"
        )


def load_style_targets(path: Path, split_payload: Mapping[str, Any]) -> Dict[str, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if str(payload.get("schema_version", "")) != "StyleTargetV2":
        raise ValueError(f"{path} is not a StyleTargetV2 artifact")
    if str(payload.get("split_hash", "")) != str(split_payload["split_hash"]):
        raise ValueError(
            f"{path} split_hash {payload.get('split_hash')} does not match "
            f"{split_payload['split_hash']}"
        )
    style = torch.as_tensor(payload["style"], dtype=torch.float32)
    if style.ndim != 2 or style.shape[1] != 256:
        raise ValueError(f"{path} style target shape is {tuple(style.shape)}")
    speakers = [str(value) for value in payload["speaker_ids"]]
    if len(set(speakers)) != len(speakers) or len(speakers) != len(style):
        raise ValueError(f"{path} has duplicate or misaligned speaker ids")
    n_clips = [int(value) for value in payload.get("n_clips", [1] * len(style))]
    reliability = [
        float(value)
        for value in payload.get(
            "split_half_cosine", [float("nan")] * len(style)
        )
    ]
    genders = [str(value) for value in payload.get("gender", [""] * len(style))]
    splits = [str(value) for value in payload.get("split", [""] * len(style))]
    return {
        speaker: {
            "style": style[index],
            "n_clips": n_clips[index],
            "reliability": reliability[index],
            "gender": genders[index],
            "split": splits[index],
        }
        for index, speaker in enumerate(speakers)
    }


def load_demo_arcface(
    report_path: Path,
    cache_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    entries = {str(row["label"]): row for row in report["entries"]}
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if str(cache.get("face_report_sha256", "")) != sha256_file(report_path):
        raise ValueError(
            f"{cache_path} was built from a different face report; rerun the "
            "Phase 1 encoder-ceiling audit"
        )
    rows = {str(row["label"]): row for row in cache.get("rows", [])}
    missing = set(entries).difference(rows)
    if missing:
        raise ValueError(f"demo cache is missing labels: {sorted(missing)}")
    vectors = {}
    for label, entry in entries.items():
        row = rows[label]
        if str(row.get("face_sha256", "")) != str(entry.get("face_sha256", "")):
            raise ValueError(f"demo face hash mismatch in cache for {label}")
        vector = np.asarray(row["arcface"], dtype=np.float32).reshape(-1)
        if vector.size != 512 or not np.isfinite(vector).all():
            raise ValueError(f"demo ArcFace vector is invalid for {label}")
        vectors[label] = vector
    return vectors, cache


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.float().reshape(1, -1), b.float().reshape(1, -1), dim=1, eps=1e-8
        )[0]
    )


def centered_pair_tail(
    vectors: torch.Tensor,
    center: torch.Tensor,
) -> Dict[str, float]:
    x = F.normalize(vectors.float() - center.float(), dim=-1, eps=1e-8)
    similarity = x @ x.T
    mask = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    values = similarity[mask]
    if values.numel() == 0:
        return {
            "n_pairs": 0,
            "mean": float("nan"),
            "p90": float("nan"),
            "frac_gt_0.5": float("nan"),
            "frac_gt_0.8": float("nan"),
            "max": float("nan"),
        }
    return {
        "n_pairs": int(values.numel()),
        "mean": float(values.mean()),
        "p90": float(values.quantile(0.90)),
        "frac_gt_0.5": float((values > 0.5).float().mean()),
        "frac_gt_0.8": float((values > 0.8).float().mean()),
        "max": float(values.max()),
    }


def residual_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    center: torch.Tensor,
) -> Dict[str, float]:
    pred = F.normalize(prediction.float() - center.float(), dim=-1, eps=1e-8)
    truth = F.normalize(target.float() - center.float(), dim=-1, eps=1e-8)
    return {"residual_cosine": float((pred * truth).sum(dim=-1).mean())}


def fit_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_selection: torch.Tensor,
    y_selection: torch.Tensor,
    center: torch.Tensor,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
) -> dict:
    """Train-only standardized ridge; lambda selected by selection residual cosine."""
    x_train = x_train.float().double()
    y_train = y_train.float().double()
    x_selection = x_selection.float().double()
    y_selection = y_selection.float().double()
    center = center.float().double()
    x_mean = x_train.mean(dim=0)
    x_std = x_train.std(dim=0).clamp_min(1e-6)
    xz = (x_train - x_mean) / x_std
    xtx = xz.T @ xz
    xty = xz.T @ y_train
    eye = torch.eye(xtx.shape[0], dtype=xtx.dtype)
    rows = []
    best = None
    for lam in lambdas:
        regularized = xtx + float(lam) * eye
        try:
            weights = torch.cholesky_solve(xty, torch.linalg.cholesky(regularized))
        except Exception:
            weights = torch.linalg.solve(regularized, xty)
        prediction = center + ((x_selection - x_mean) / x_std) @ weights
        metrics = residual_metrics(prediction, y_selection, center)
        row = {"lambda": float(lam), "selection": metrics}
        rows.append(row)
        if best is None or metrics["residual_cosine"] > best["selection"]["residual_cosine"]:
            best = {"lambda": float(lam), "selection": metrics, "weights": weights}
    if best is None:
        raise ValueError("ridge grid is empty")
    best["x_mean"] = x_mean
    best["x_std"] = x_std
    best["rows"] = rows
    return best


def apply_ridge(x: torch.Tensor, model: Mapping[str, Any], center: torch.Tensor) -> torch.Tensor:
    return center.float() + (
        (x.float().double() - model["x_mean"]) / model["x_std"]
    ) @ model["weights"]


@torch.no_grad()
def serving_es(
    cfvn: ContrastiveFaceVoiceNet,
    cvae: CVAE,
    face: torch.Tensor,
    device: str,
    batch_size: int = 1024,
) -> torch.Tensor:
    cfvn.eval()
    cvae.eval()
    outputs = []
    for start in range(0, len(face), batch_size):
        batch = face[start : start + batch_size].to(device)
        e_f_voice = cfvn(batch, normalize=True)
        mu_prior, _ = cvae.prior_net(e_f_voice)
        outputs.append(
            F.normalize(cvae.decoder(mu_prior), dim=-1, eps=1e-6).cpu()
        )
    if not outputs:
        return torch.zeros((0, cvae.speaker_dim), dtype=torch.float32)
    return torch.cat(outputs, dim=0)


def load_cvae(path: Path, device: str) -> CVAE:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = CVAE(
        face_dim=int(checkpoint.get("face_dim", 192)),
        speaker_dim=int(checkpoint.get("speaker_dim", 192)),
        latent_dim=int(checkpoint.get("latent_dim", 128)),
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def load_adapter(path: Path) -> StyleAdapter:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hparams", {})
    model = StyleAdapter(
        in_dim=int(hparams.get("in_dim", 192)),
        hidden_dim=int(hparams.get("hidden_dim", 256)),
        out_dim=int(hparams.get("out_dim", 256)),
        dropout=float(hparams.get("dropout", 0.0)),
        whiten_input=bool(hparams.get("whiten_input", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def _actor_centroids(
    values: torch.Tensor,
    speaker_ids: Sequence[str],
) -> Tuple[List[str], torch.Tensor]:
    groups: Dict[str, List[int]] = {}
    for index, speaker in enumerate(speaker_ids):
        groups.setdefault(str(speaker), []).append(index)
    names = sorted(groups)
    rows = [values[groups[name]].float().mean(dim=0) for name in names]
    matrix = torch.stack(rows)
    if values.shape[1] in (192, 512):
        matrix = F.normalize(matrix, dim=-1, eps=1e-8)
    return names, matrix


def data_quality(
    *,
    dataset,
    quality: np.ndarray,
    arcface: np.ndarray,
    es: torch.Tensor,
    style_targets: Mapping[str, Mapping[str, Any]],
    split_payload: Mapping[str, Any],
    demo_arcface: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, Any], List[str]]:
    roles = split_payload["roles"]
    required_actors = set(map(str, roles["train"])) | set(map(str, roles["selection"]))
    expected_actors = required_actors | set(map(str, roles["test"]))
    adapter_roles = split_role_mapping(split_payload)
    records: Dict[str, Dict[str, Any]] = {}
    speaker_ids = [str(value) for value in dataset.speaker_ids]

    for actor_id in sorted(set(speaker_ids) | expected_actors):
        indices = [i for i, value in enumerate(speaker_ids) if value == actor_id]
        reasons: List[str] = []
        face_count = len(indices)
        if face_count == 0:
            reasons.append("no_extracted_face_clips")
        elif face_count < MIN_FACE_CLIPS:
            reasons.append(f"face_clips={face_count}<{MIN_FACE_CLIPS}")
        frames_used = quality[indices, FRAMES_USED_COLUMN]
        stable = int((frames_used >= MIN_FRAMES_USED).sum())
        median_frames = float(np.median(frames_used)) if len(frames_used) else 0.0
        if stable < MIN_STABLE_CLIPS:
            reasons.append(f"stable_face_clips={stable}<{MIN_STABLE_CLIPS}")
        if median_frames < MIN_FRAMES_USED:
            reasons.append(f"median_frames_used={median_frames:.2f}<{MIN_FRAMES_USED}")

        target = style_targets.get(actor_id)
        style_clips = int(target["n_clips"]) if target else 0
        reliability = float(target["reliability"]) if target else float("nan")
        if target is None:
            reasons.append("missing_style_target")
        else:
            if style_clips < MIN_STYLE_CLIPS:
                reasons.append(f"style_clips={style_clips}<{MIN_STYLE_CLIPS}")
            if not math.isfinite(reliability) or reliability < MIN_STYLE_RELIABILITY:
                reasons.append(f"style_reliability={reliability:.3f}<0.70")
            if str(target["split"]) != adapter_roles.get(actor_id):
                reasons.append("style_target_split_mismatch")

        face_values = dataset.face_raw[indices]
        style_values = target["style"] if target is not None else None
        if not np.isfinite(face_values).all():
            reasons.append("nonfinite_face_features")
        if style_values is not None and not bool(torch.isfinite(style_values).all()):
            reasons.append("nonfinite_style_target")
        if not bool(torch.isfinite(es[indices]).all()):
            reasons.append("nonfinite_es")

        centroid = (
            np.asarray(arcface[indices], dtype=np.float32).mean(axis=0)
            if indices
            else None
        )
        norm = float(np.linalg.norm(centroid)) if centroid is not None else 0.0
        if centroid is None or norm <= 0.0 or not np.isfinite(centroid).all():
            reasons.append("invalid_arcface_centroid")
            max_demo_cosine = float("nan")
            worst_label = ""
        else:
            centroid = centroid / norm
            scores = {
                label: float(np.dot(centroid, vector / max(np.linalg.norm(vector), 1e-8)))
                for label, vector in demo_arcface.items()
            }
            worst_label = max(scores, key=scores.get)
            max_demo_cosine = scores[worst_label]
            if max_demo_cosine >= MAX_DEMO_ARCFACE_COSINE:
                reasons.append(
                    f"demo_face_cosine={max_demo_cosine:.3f}>=0.60"
                )

        is_required = actor_id in required_actors
        records[actor_id] = {
            "actor_id": actor_id,
            "split_role": (
                "train" if actor_id in set(map(str, roles["train"]))
                else "selection" if actor_id in set(map(str, roles["selection"]))
                else "report"
            ),
            "required": is_required,
            "face_clips": face_count,
            "stable_face_clips": stable,
            "median_frames_used": median_frames,
            "style_clips": style_clips,
            "style_reliability": reliability,
            "max_demo_arcface_cosine": max_demo_cosine,
            "worst_demo_face": worst_label,
            "pass": not reasons,
            "reasons": reasons,
        }

    required_failures = [
        actor for actor, record in records.items() if record["required"] and not record["pass"]
    ]
    report_failures = [
        actor for actor, record in records.items() if not record["required"] and not record["pass"]
    ]
    return {
        "thresholds": {
            "min_face_clips": MIN_FACE_CLIPS,
            "min_stable_face_clips": MIN_STABLE_CLIPS,
            "min_frames_used": MIN_FRAMES_USED,
            "min_style_clips": MIN_STYLE_CLIPS,
            "min_style_reliability": MIN_STYLE_RELIABILITY,
            "max_demo_arcface_cosine": MAX_DEMO_ARCFACE_COSINE,
        },
        "actors": [records[actor] for actor in sorted(records)],
        "required_failures": required_failures,
        "report_only_failures": report_failures,
        "ok": not required_failures,
    }, required_failures


def fallback_summary(
    split_payload: Mapping[str, Any],
    failed_actors: Iterable[str],
) -> Dict[str, Any]:
    failed = set(map(str, failed_actors))
    actor_records = {str(row["actor_id"]): row for row in split_payload["actors"]}
    train_pool = set(map(str, split_payload["roles"]["train"]))
    selection_pool = set(map(str, split_payload["roles"]["selection"]))
    surviving = (train_pool | selection_pool).difference(failed)
    train_count = 0
    selection_count = 0
    for gender in ("m", "f"):
        ids = sorted(
            actor_id
            for actor_id in surviving
            if str(actor_records[actor_id]["gender"]) == gender
        )
        n_train = math.floor(FALLBACK_TRAIN_FRACTION * len(ids))
        train_count += n_train
        selection_count += len(ids) - n_train
    return {
        "failed_official_train_actors": sorted(failed.intersection(train_pool | selection_pool)),
        "eligible_train_pool": len(surviving),
        "fallback_train_actors": train_count,
        "fallback_selection_actors": selection_count,
        "meets_minimums": (
            train_count >= MIN_TRAIN_ACTORS and selection_count >= MIN_SELECTION_ACTORS
        ),
        "minimums": {
            "train_actors": MIN_TRAIN_ACTORS,
            "selection_actors": MIN_SELECTION_ACTORS,
        },
    }


def sanity_check(
    *,
    dataset,
    scaler: dict,
    style_targets: Mapping[str, Mapping[str, Any]],
    split_payload: Mapping[str, Any],
    cfvn_path: Path,
    cvae_path: Path,
    adapter_path: Path,
    device: str,
) -> Dict[str, Any]:
    face = normalize_face(dataset.face_raw, scaler)
    cfvn = ContrastiveFaceVoiceNet.from_checkpoint(str(cfvn_path), device=device)
    if cfvn.face_dim != face.shape[1]:
        raise ValueError(
            f"CFVN expects {cfvn.face_dim}-D faces but the corpus has {face.shape[1]}"
        )
    cvae = load_cvae(cvae_path, device)
    if cvae.face_dim != cfvn.out_dim:
        raise ValueError(
            f"CVAE expects {cvae.face_dim}-D CFVN output but CFVN produces "
            f"{cfvn.out_dim}"
        )
    es = serving_es(cfvn, cvae, face, device)

    reference = _load_module(
        ROOT / "scripts" / "audit" / "compare_face_encoder_ceiling.py",
        "phase1_face_encoder_ceiling",
    )
    reference_es = reference._serving_es(cfvn, cvae, face, device)
    parity_max = float((es - reference_es).abs().max())
    parity_cosine = cosine(es.reshape(-1), reference_es.reshape(-1))
    if parity_max > SANITY_THRESHOLDS["parity_max_abs_diff"]:
        raise ValueError(
            f"serving e_s parity failed: max_abs_diff={parity_max:.3e}, "
            f"cosine={parity_cosine:.6f}"
        )

    names, centroids = _actor_centroids(es, dataset.speaker_ids)
    centroid_by_actor = {name: centroids[index] for index, name in enumerate(names)}
    train_ids = sorted(map(str, split_payload["roles"]["train"]))
    selection_ids = sorted(map(str, split_payload["roles"]["selection"]))
    missing = [actor for actor in train_ids + selection_ids if actor not in centroid_by_actor]
    if missing:
        raise ValueError(f"missing actor centroids: {missing[:5]}")
    targets = torch.stack(
        [style_targets[actor]["style"].float() for actor in train_ids]
    )
    center = targets.mean(dim=0)
    x_train = torch.stack([centroid_by_actor[actor] for actor in train_ids])
    y_train = targets
    x_selection = torch.stack([centroid_by_actor[actor] for actor in selection_ids])
    y_selection = torch.stack(
        [style_targets[actor]["style"].float() for actor in selection_ids]
    )

    s1_tail = centered_pair_tail(targets, center)
    ridge = fit_ridge(x_train, y_train, x_selection, y_selection, center)
    ridge_prediction = apply_ridge(x_selection, ridge, center)
    ridge_tail = centered_pair_tail(ridge_prediction, center)
    ridge_metrics = residual_metrics(ridge_prediction, y_selection, center)

    adapter = load_adapter(adapter_path)
    with torch.no_grad():
        canonical_prediction = adapter(x_selection.float())
    canonical_tail = centered_pair_tail(canonical_prediction, center)
    canonical_metrics = residual_metrics(canonical_prediction, y_selection, center)

    checks = {
        "S1_target_pair_p90": {
            "value": s1_tail["p90"],
            "threshold": f"<= {SANITY_THRESHOLDS['target_pair_p90_max']}",
            "pass": s1_tail["p90"] <= SANITY_THRESHOLDS["target_pair_p90_max"],
        },
        "S2_ridge_residual_cosine": {
            "value": ridge_metrics["residual_cosine"],
            "threshold": f">= {SANITY_THRESHOLDS['residual_cosine_min']}",
            "pass": ridge_metrics["residual_cosine"]
            >= SANITY_THRESHOLDS["residual_cosine_min"],
        },
        "S3_ridge_gain_over_canonical": {
            "value": ridge_metrics["residual_cosine"]
            - canonical_metrics["residual_cosine"],
            "threshold": f">= {SANITY_THRESHOLDS['residual_gain_min']}",
            "pass": (
                ridge_metrics["residual_cosine"]
                - canonical_metrics["residual_cosine"]
                >= SANITY_THRESHOLDS["residual_gain_min"]
            ),
        },
        "S4_ridge_pair_p90_gain": {
            "value": canonical_tail["p90"] - ridge_tail["p90"],
            "threshold": f">= {SANITY_THRESHOLDS['pair_p90_gain_min']}",
            "pass": (
                canonical_tail["p90"] - ridge_tail["p90"]
                >= SANITY_THRESHOLDS["pair_p90_gain_min"]
            ),
        },
        "S5_ridge_pair_p90": {
            "value": ridge_tail["p90"],
            "threshold": f"<= {SANITY_THRESHOLDS['pair_p90_max']}",
            "pass": ridge_tail["p90"] <= SANITY_THRESHOLDS["pair_p90_max"],
        },
    }
    return {
        "ok": all(check["pass"] for check in checks.values()),
        "checks": checks,
        "selection_actors": selection_ids,
        "train_actors": train_ids,
        "parity": {
            "max_abs_diff": parity_max,
            "cosine": parity_cosine,
            "threshold": SANITY_THRESHOLDS["parity_max_abs_diff"],
        },
        "S1_target_tail": s1_tail,
        "ridge": {
            "lambdas": list(RIDGE_LAMBDAS),
            "grid": ridge["rows"],
            "selected_lambda": ridge["lambda"],
            "residual_cosine": ridge_metrics["residual_cosine"],
            "centered_pair_tail": ridge_tail,
        },
        "canonical": {
            "residual_cosine": canonical_metrics["residual_cosine"],
            "centered_pair_tail": canonical_tail,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--style-targets", type=Path, default=DEFAULT_STYLE)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER)
    parser.add_argument("--cfvn", type=Path, default=DEFAULT_CFVN)
    parser.add_argument("--cvae", type=Path, default=DEFAULT_CVAE)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--demo-face-report", type=Path, default=DEFAULT_FACE_REPORT)
    parser.add_argument(
        "--demo-face-cache",
        type=Path,
        default=DEFAULT_DEMO_CACHE,
        help=(
            "Raw ArcFace features for the 19 demo faces, built by "
            "scripts/audit/compare_face_encoder_ceiling.py."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in (
        "features",
        "index",
        "split_manifest",
        "style_targets",
        "scaler",
        "cfvn",
        "cvae",
        "adapter",
        "demo_face_report",
        "demo_face_cache",
    ):
        path = getattr(args, name)
        if not Path(path).is_file():
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    split_payload = load_split_manifest(args.split_manifest)
    index = pd.read_csv(args.index, dtype=str)
    verify_index_against_split(index, split_payload)
    dataset = load_v2_dataset(args.features, args.index, face_key="face_features")
    with h5py.File(args.features, "r") as store:
        clip_ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in store["clip_ids"][:]
        ]
        quality = np.asarray(store["face_quality"][:], dtype=np.float32)
        arcface = np.asarray(store["arcface"][:], dtype=np.float32)
    if clip_ids != list(dataset.clip_ids):
        raise ValueError("HDF5 clip_ids and dataset row order disagree")
    if quality.shape[0] != len(dataset) or quality.shape[1] <= FRAMES_USED_COLUMN:
        raise ValueError("face_quality is missing the frames_used column")
    if arcface.shape != (len(dataset), 512):
        raise ValueError(f"arcface has shape {arcface.shape}, expected (N, 512)")

    scaler = validate_scaler_for_dataset(
        load_scaler_payload(
            args.scaler,
            expected_dim=dataset.face_raw.shape[1],
            face_key="face_features",
        ),
        dataset,
        face_key="face_features",
        allow_external=True,
    )
    style_targets = load_style_targets(args.style_targets, split_payload)
    missing_targets = sorted(
        set(map(str, dataset.speaker_ids)).difference(style_targets)
    )
    if missing_targets:
        raise ValueError(f"style targets are missing actors: {missing_targets[:5]}")
    demo_arcface, demo_cache = load_demo_arcface(
        args.demo_face_report, args.demo_face_cache
    )

    face = normalize_face(dataset.face_raw, scaler)
    cfvn = ContrastiveFaceVoiceNet.from_checkpoint(str(args.cfvn), device=device)
    cvae = load_cvae(args.cvae, device)
    es = serving_es(cfvn, cvae, face, device)

    quality_report, failed_required = data_quality(
        dataset=dataset,
        quality=quality,
        arcface=arcface,
        es=es,
        style_targets=style_targets,
        split_payload=split_payload,
        demo_arcface=demo_arcface,
    )
    fallback = fallback_summary(
        split_payload,
        quality_report["required_failures"] + quality_report["report_only_failures"],
    )
    sanity = None
    sanity_error = None
    if quality_report["ok"]:
        try:
            sanity = sanity_check(
                dataset=dataset,
                scaler=scaler,
                style_targets=style_targets,
                split_payload=split_payload,
                cfvn_path=args.cfvn,
                cvae_path=args.cvae,
                adapter_path=args.adapter,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001 - the report must record the block
            sanity_error = f"{type(exc).__name__}: {exc}"

    passed = bool(quality_report["ok"]) and bool(sanity and sanity["ok"])
    report = {
        "schema_version": "voix.crema_phase3_readiness.v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "level": "exploratory",
        "decision": "go" if passed else "no_go",
        "device": device,
        "artifacts": {
            "features": str(args.features),
            "features_sha256": sha256_file(args.features),
            "index": str(args.index),
            "index_sha256": sha256_file(args.index),
            "split_manifest": str(args.split_manifest),
            "split_manifest_sha256": sha256_file(args.split_manifest),
            "style_targets": str(args.style_targets),
            "style_targets_sha256": sha256_file(args.style_targets),
            "scaler": str(args.scaler),
            "scaler_sha256": sha256_file(args.scaler),
            "cfvn": str(args.cfvn),
            "cfvn_sha256": sha256_file(args.cfvn),
            "cvae": str(args.cvae),
            "cvae_sha256": sha256_file(args.cvae),
            "adapter": str(args.adapter),
            "adapter_sha256": sha256_file(args.adapter),
            "demo_face_report": str(args.demo_face_report),
            "demo_face_report_sha256": sha256_file(args.demo_face_report),
            "demo_face_cache": str(args.demo_face_cache),
            "demo_face_cache_sha256": sha256_file(args.demo_face_cache),
        },
        "split": {
            "hash": split_payload["split_hash"],
            "primary_hash": split_payload.get("primary_split_hash"),
            "fallback_applied": bool(split_payload.get("fallback_applied", False)),
            "counts": split_payload.get("counts"),
        },
        "data_quality": quality_report,
        "fallback": fallback,
        "sanity": sanity,
        "sanity_error": sanity_error,
        "limitations": [
            "This is a go/no-go screen, not a promotion gate.",
            "S2-S5 select and report the ridge on the same selection actors.",
            "The demo-face ArcFace screen is a heuristic, not proof of identity disjointness.",
            "The canonical VoxCeleb2 scaler is applied to CREMA-D without retuning.",
            "No audio is synthesized and no perceptual or MOS claim follows.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(args.output)

    print("=" * 72)
    print("CREMA-D Phase 3 readiness")
    print("=" * 72)
    print(f"Split hash: {split_payload['split_hash']}")
    print(
        f"Data quality: {'PASS' if quality_report['ok'] else 'FAIL'} | "
        f"required failures: {len(failed_required)} | "
        f"report-only failures: {len(quality_report['report_only_failures'])}"
    )
    if failed_required:
        print(f"  Failed: {', '.join(failed_required[:8])}")
        print(
            f"  Fallback: {fallback['fallback_train_actors']} train / "
            f"{fallback['fallback_selection_actors']} selection "
            f"(meets minimums={fallback['meets_minimums']})"
        )
    if sanity is None:
        print(f"Encoder sanity: SKIPPED ({sanity_error or 'data quality failed'})")
    else:
        for name, check in sanity["checks"].items():
            print(
                f"  {name}: {check['value']:.4f} ({check['threshold']}) "
                f"{'PASS' if check['pass'] else 'FAIL'}"
            )
        print(f"Encoder sanity: {'PASS' if sanity['ok'] else 'FAIL'}")
    print(f"Decision: {report['decision'].upper()}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
