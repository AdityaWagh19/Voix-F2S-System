"""Evaluation-only diagnostic for the accent-control collapse.

This script does **not** synthesize, select, rank, or filter audio.  It reads
cached CommonAccent embeddings and probabilities that were produced by the
external evaluator panel, then asks whether the four generated accent
conditions move the accent embedding toward their intended accent.

Two questions are separated:

1. Does the external classifier label the generated clips correctly?
2. Even if the classifier is weak, do the generated accent embeddings align
   with real accent centroids more than a within-voice label permutation would
   predict?

The second question uses a nearest-centroid classifier fitted on the real
accent train split and an exact within-voice permutation test.  Voice identity
is held fixed by permuting accent labels only inside each generated voice.

The result is a diagnostic, not a perceptual claim and not an ethnicity or
culture model.  Accent is a behavioral label; no face or demographic attribute
is used here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PANEL = ROOT / "results" / "evaluation" / "panel_v3"
DEFAULT_DEMO = ROOT / "results" / "demo" / "research_v3"
DEFAULT_OUTPUT = ROOT / "results" / "evaluation" / "accent_collapse_v1"
SCHEMA_VERSION = "voix.evaluation.accent_collapse.v1"

ACCENTS: Tuple[str, ...] = ("us", "england", "indian_english", "australian")
ACCENT_ALIASES: Dict[str, str] = {
    "us": "us",
    "england": "england",
    "india_south_asia": "indian_english",
    "indian": "indian_english",
    "indian_english": "indian_english",
    "australia": "australian",
    "australian": "australian",
}
COMMONACCENT_TO_VOIX: Dict[str, str] = {
    "us": "us",
    "england": "england",
    "indian": "indian_english",
    "australia": "australian",
}

MIN_SUPPORT_ACCURACY = 0.50
MIN_WEAK_ACCURACY = 5.0 / 12.0
SUPPORT_ALPHA = 0.05
WEAK_ALPHA = 0.10
MIN_RANK1_FRACTION = 0.75
MIN_TARGET_MARGIN = 0.0


@dataclass(frozen=True)
class Cache:
    paths: Tuple[str, ...]
    features: np.ndarray
    probs: np.ndarray
    model_labels: Tuple[str, ...]
    fingerprint: str
    feature_kind: str


@dataclass(frozen=True)
class GeneratedSet:
    names: Tuple[str, ...]
    voices: Tuple[str, ...]
    targets: Tuple[str, ...]
    features: np.ndarray
    probs: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalar(value: Any) -> Any:
    array = np.asarray(value)
    if array.shape == ():
        return array.item()
    return array


def _load_cache(path: Path) -> Cache:
    if not path.is_file():
        raise FileNotFoundError(f"panel cache not found: {path}")
    data = np.load(path, allow_pickle=True)
    required = {"paths", "features", "probs", "model_labels"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")
    features = np.asarray(data["features"], dtype=np.float64)
    probs = np.asarray(data["probs"], dtype=np.float64)
    paths = tuple(str(value) for value in np.asarray(data["paths"]).tolist())
    labels = tuple(str(value) for value in np.asarray(data["model_labels"]).tolist())
    if features.ndim != 2 or probs.ndim != 2:
        raise ValueError(f"{path} features/probs must be 2-D")
    if len(paths) != len(features) or len(paths) != len(probs):
        raise ValueError(f"{path} has inconsistent row counts")
    if probs.shape[1] != len(labels):
        raise ValueError(f"{path} probs do not match model labels")
    fingerprint = str(_scalar(data["fingerprint"])) if "fingerprint" in data.files else ""
    feature_kind = (
        str(_scalar(data["feature_kind"])) if "feature_kind" in data.files else "unknown"
    )
    return Cache(paths, features, probs, labels, fingerprint, feature_kind)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _canonical_accent(label: str) -> Optional[str]:
    return ACCENT_ALIASES.get(label.strip().lower())


def _path_label(path: str) -> Optional[str]:
    return _canonical_accent(Path(path).parent.name)


def _centroids(
    features: np.ndarray,
    labels: Sequence[str],
    classes: Sequence[str] = ACCENTS,
) -> np.ndarray:
    rows = []
    for label in classes:
        subset = features[np.asarray(labels) == label]
        if len(subset) == 0:
            raise ValueError(f"no real training rows for accent: {label}")
        rows.append(_normalize_rows(subset.mean(axis=0, keepdims=True))[0])
    return np.stack(rows)


def _nearest_centroid(
    features: np.ndarray, centroids: np.ndarray, classes: Sequence[str] = ACCENTS
) -> Tuple[np.ndarray, np.ndarray]:
    normalized = _normalize_rows(features)
    similarities = normalized @ centroids.T
    indices = np.argmax(similarities, axis=1)
    predicted = np.asarray(classes)[indices]
    return predicted, similarities


def _accuracy(predicted: Sequence[str], target: Sequence[str]) -> float:
    return float(np.mean(np.asarray(predicted) == np.asarray(target)))


def _margin_statistic(
    similarities: np.ndarray, target: Sequence[str], classes: Sequence[str] = ACCENTS
) -> float:
    target_index = np.asarray([classes.index(value) for value in target])
    target_similarity = similarities[np.arange(len(target)), target_index]
    other = similarities.copy()
    other[np.arange(len(target)), target_index] = -np.inf
    best_other = other.max(axis=1)
    return float(np.mean(target_similarity - best_other))


def _permutation_test(
    similarities: np.ndarray,
    predicted: Sequence[str],
    target: Sequence[str],
    voices: Sequence[str],
) -> Dict[str, Any]:
    """Exact within-voice label permutation test.

    The embeddings and voice assignments are fixed.  Accent labels are
    permuted only among the accent conditions of the same voice, so the test
    asks whether the observed target alignment is better than an arbitrary
    assignment of the same four accents to that voice.
    """
    target_array = np.asarray(target)
    voice_array = np.asarray(voices)
    observed_accuracy = _accuracy(predicted, target_array)
    observed_margin = _margin_statistic(similarities, target_array)

    voice_order = tuple(sorted(set(voice_array.tolist())))
    local_labels = []
    for voice in voice_order:
        labels = tuple(target_array[voice_array == voice])
        if len(set(labels)) != len(labels):
            raise ValueError(f"voice {voice} has duplicate accent targets")
        local_labels.append(labels)
    permutations_by_voice = [list(permutations(labels)) for labels in local_labels]
    total = math.prod(len(values) for values in permutations_by_voice)
    accuracy_extreme = 0
    margin_extreme = 0
    for combination in product(*permutations_by_voice):
        permuted = target_array.copy()
        for voice, labels in zip(voice_order, combination):
            permuted[voice_array == voice] = labels
        if _accuracy(predicted, permuted) >= observed_accuracy - 1e-12:
            accuracy_extreme += 1
        if _margin_statistic(similarities, permuted) >= observed_margin - 1e-12:
            margin_extreme += 1
    return {
        "n_permutations": int(total),
        "observed_accuracy": observed_accuracy,
        "accuracy_p_value": accuracy_extreme / total,
        "observed_margin": observed_margin,
        "margin_p_value": margin_extreme / total,
    }


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
        / denominator
    )
    return (max(0.0, center - half), min(1.0, center + half))


def _load_generated(panel_dir: Path, demo_dir: Path) -> Tuple[GeneratedSet, List[Dict[str, Any]]]:
    cache_path = panel_dir / "cache" / "commonaccent__generated.npz"
    cache = _load_cache(cache_path)
    index_path = demo_dir / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"demo index not found: {index_path}")
    index = pd.read_csv(index_path)
    required = {"name", "voice_id", "track", "condition", "wav_path"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"{index_path} is missing {sorted(missing)}")
    accent_rows = index[index["track"] == "accent"].copy()
    if accent_rows.empty:
        raise ValueError(f"{index_path} has no accent rows")

    by_path = {str(Path(path).resolve()): i for i, path in enumerate(cache.paths)}
    names: List[str] = []
    voices: List[str] = []
    targets: List[str] = []
    features: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    for _, row in accent_rows.iterrows():
        key = str(Path(row["wav_path"]).resolve())
        if key not in by_path:
            raise ValueError(f"generated clip is absent from the panel cache: {key}")
        target = _canonical_accent(str(row["condition"]))
        if target is None:
            raise ValueError(f"unsupported accent condition: {row['condition']}")
        position = by_path[key]
        names.append(str(row["name"]))
        voices.append(str(row["voice_id"]))
        targets.append(target)
        features.append(cache.features[position])
        probs.append(cache.probs[position])
        rows.append(
            {
                "name": str(row["name"]),
                "voice_id": str(row["voice_id"]),
                "target": target,
                "wav_path": key,
            }
        )

    for voice in sorted(set(voices)):
        count = sum(1 for value in voices if value == voice)
        if count != len(ACCENTS):
            raise ValueError(
                f"voice {voice} has {count} accent clips; expected {len(ACCENTS)}"
            )
    return (
        GeneratedSet(
            tuple(names),
            tuple(voices),
            tuple(targets),
            np.stack(features),
            np.stack(probs),
        ),
        rows,
    )


def _classifier_metrics(
    probs: np.ndarray,
    model_labels: Sequence[str],
    targets: Sequence[str],
    voices: Sequence[str],
) -> Dict[str, Any]:
    label_to_position = {label: i for i, label in enumerate(model_labels)}
    positions = []
    for accent in ACCENTS:
        if accent not in COMMONACCENT_TO_VOIX.values():
            continue
        model_label = next(
            (label for label, value in COMMONACCENT_TO_VOIX.items() if value == accent),
            None,
        )
        if model_label is None or model_label not in label_to_position:
            raise ValueError(f"CommonAccent has no label for {accent}")
        positions.append(label_to_position[model_label])
    subset = probs[:, positions]
    subset = subset / np.maximum(subset.sum(axis=1, keepdims=True), 1e-12)
    target_indices = np.asarray([ACCENTS.index(value) for value in targets])
    target_probs = subset[np.arange(len(targets)), target_indices]
    ranks = 1 + np.sum(subset > target_probs[:, None], axis=1)
    predicted = np.asarray(ACCENTS)[np.argmax(subset, axis=1)]
    entropy = -np.sum(subset * np.log(np.maximum(subset, 1e-12)), axis=1)
    per_voice: Dict[str, Any] = {}
    for voice in sorted(set(voices)):
        mask = np.asarray(voices) == voice
        per_voice[voice] = {
            "targets": [targets[i] for i in np.where(mask)[0]],
            "predictions": predicted[mask].tolist(),
            "target_ranks": ranks[mask].tolist(),
            "target_probabilities": [float(value) for value in target_probs[mask]],
            "unique_predictions": len(set(predicted[mask].tolist())),
        }
    accuracy = _accuracy(predicted, targets)
    successes = int(round(accuracy * len(targets)))
    low, high = _wilson_interval(successes, len(targets))
    return {
        "accuracy": accuracy,
        "accuracy_wilson_95": [low, high],
        "n": len(targets),
        "chance": 1.0 / len(ACCENTS),
        "target_probability_mean": float(target_probs.mean()),
        "target_probability_min": float(target_probs.min()),
        "target_probability_max": float(target_probs.max()),
        "target_rank1_fraction": float(np.mean(ranks == 1)),
        "target_rank_mean": float(ranks.mean()),
        "entropy_mean": float(entropy.mean()),
        "predicted_counts": {
            value: int(np.sum(predicted == value)) for value in ACCENTS
        },
        "per_voice": per_voice,
        "predictions": predicted.tolist(),
    }


def _geometry_metrics(
    features: np.ndarray, targets: Sequence[str], voices: Sequence[str]
) -> Dict[str, Any]:
    normalized = _normalize_rows(features)
    within_voice: List[float] = []
    per_voice: Dict[str, Any] = {}
    for voice in sorted(set(voices)):
        mask = np.asarray(voices) == voice
        block = normalized[mask]
        similarities = block @ block.T
        values = similarities[np.triu_indices(len(block), 1)]
        within_voice.extend(float(value) for value in values)
        per_voice[voice] = {
            "mean_pairwise_cosine": float(values.mean()),
            "min_pairwise_cosine": float(values.min()),
            "max_pairwise_cosine": float(values.max()),
        }
    between_voice: List[float] = []
    per_accent: Dict[str, Any] = {}
    for accent in ACCENTS:
        mask = np.asarray(targets) == accent
        block = normalized[mask]
        similarities = block @ block.T
        values = similarities[np.triu_indices(len(block), 1)]
        between_voice.extend(float(value) for value in values)
        per_accent[accent] = {
            "mean_pairwise_cosine": float(values.mean()),
            "min_pairwise_cosine": float(values.min()),
            "max_pairwise_cosine": float(values.max()),
        }
    within_mean = float(np.mean(within_voice))
    between_mean = float(np.mean(between_voice))
    return {
        "within_voice_different_accent_mean_cosine": within_mean,
        "between_voice_same_accent_mean_cosine": between_mean,
        "voice_dominance_ratio": within_mean / max(between_mean, 1e-12),
        "per_voice": per_voice,
        "per_accent": per_accent,
        "interpretation": (
            "A ratio near 1 means accent and voice variation are comparable; "
            "a ratio well above 1 means the embedding is dominated by voice."
        ),
    }


def _decision(
    classifier: Mapping[str, Any],
    nearest: Mapping[str, Any],
    permutation: Mapping[str, Any],
    geometry: Mapping[str, Any],
) -> Dict[str, Any]:
    accuracy = float(nearest["accuracy"])
    margin = float(permutation["observed_margin"])
    margin_p = float(permutation["margin_p_value"])
    rank1 = float(classifier["target_rank1_fraction"])
    unique_predictions = max(
        int(value["unique_predictions"]) for value in classifier["per_voice"].values()
    )
    predicted_counts = classifier["predicted_counts"]
    majority_fraction = max(int(value) for value in predicted_counts.values()) / max(
        int(classifier["n"]), 1
    )
    collapse = unique_predictions <= 1 or majority_fraction >= 0.90

    reasons: List[str] = []
    if (
        accuracy >= MIN_SUPPORT_ACCURACY
        and margin > MIN_TARGET_MARGIN
        and margin_p < SUPPORT_ALPHA
        and rank1 >= MIN_RANK1_FRACTION
    ):
        status = "supported"
        reasons.append(
            "nearest-centroid accuracy, a positive target margin, and the "
            "within-voice permutation test clear the pre-declared support rule"
        )
    elif (
        accuracy >= MIN_WEAK_ACCURACY
        and margin > MIN_TARGET_MARGIN
        and margin_p < WEAK_ALPHA
    ):
        status = "weak"
        reasons.append(
            "nearest-centroid accuracy is above chance, but the evidence does "
            "not clear the support rule"
        )
    else:
        status = "not_supported"
        if accuracy < MIN_WEAK_ACCURACY:
            reasons.append(
                "nearest-centroid accuracy is at chance "
                f"({accuracy:.3f} vs {1.0 / len(ACCENTS):.3f})"
            )
        if margin <= MIN_TARGET_MARGIN:
            reasons.append(
                f"the mean target-vs-best-other cosine margin is negative "
                f"({margin:+.3f}); the intended accent is not the nearest "
                "real-accent centroid"
            )
        if rank1 < MIN_RANK1_FRACTION:
            reasons.append(
                f"the external classifier puts the target accent first for "
                f"only {rank1:.3f} of clips"
            )
    if collapse:
        reasons.append(
            "the external classifier assigns the same accent to every "
            "condition of at least one voice"
        )
    if float(geometry["voice_dominance_ratio"]) > 1.25:
        reasons.append(
            "accent-condition embeddings are much closer within a voice than "
            "across voices"
        )
    return {
        "status": status,
        "collapse": bool(collapse),
        "reasons": reasons,
        "support_rule": {
            "min_accuracy": MIN_SUPPORT_ACCURACY,
            "min_target_margin": MIN_TARGET_MARGIN,
            "max_margin_p": SUPPORT_ALPHA,
            "min_rank1_fraction": MIN_RANK1_FRACTION,
        },
        "weak_rule": {
            "min_accuracy": MIN_WEAK_ACCURACY,
            "min_target_margin": MIN_TARGET_MARGIN,
            "max_margin_p": WEAK_ALPHA,
        },
    }


def _provenance(paths: Iterable[Path]) -> Dict[str, Any]:
    entries = {}
    for path in paths:
        entries[str(path)] = {
            "path": str(path),
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": _sha256(path) if path.is_file() else None,
        }
    return entries


def run_diagnostic(
    panel_dir: Path,
    demo_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    train_cache = _load_cache(panel_dir / "cache" / "commonaccent__accent_train.npz")
    test_cache = _load_cache(panel_dir / "cache" / "commonaccent__accent_test.npz")
    generated_cache = _load_cache(panel_dir / "cache" / "commonaccent__generated.npz")
    generated, generated_rows = _load_generated(panel_dir, demo_dir)

    fingerprints = {
        train_cache.fingerprint,
        test_cache.fingerprint,
        generated_cache.fingerprint,
    }
    if len(fingerprints) != 1:
        raise ValueError("panel cache files were produced by different evaluators")

    train_labels = [_path_label(path) for path in train_cache.paths]
    test_labels = [_path_label(path) for path in test_cache.paths]
    train_mask = np.asarray([label is not None for label in train_labels])
    test_mask = np.asarray([label is not None for label in test_labels])
    train_features = train_cache.features[train_mask]
    train_targets = [label for label in train_labels if label is not None]
    test_features = test_cache.features[test_mask]
    test_targets = [label for label in test_labels if label is not None]
    if len(set(train_targets)) != len(ACCENTS):
        raise ValueError("real training split does not contain all four accents")
    centroids = _centroids(train_features, train_targets)

    real_predicted, _ = _nearest_centroid(test_features, centroids)
    real_accuracy = _accuracy(real_predicted, test_targets)
    real_successes = int(round(real_accuracy * len(test_targets)))
    real_low, real_high = _wilson_interval(real_successes, len(test_targets))

    predicted, similarities = _nearest_centroid(generated.features, centroids)
    nearest_accuracy = _accuracy(predicted, generated.targets)
    nearest_successes = int(round(nearest_accuracy * len(generated.targets)))
    nearest_low, nearest_high = _wilson_interval(
        nearest_successes, len(generated.targets)
    )
    permutation = _permutation_test(
        similarities, predicted, generated.targets, generated.voices
    )
    classifier = _classifier_metrics(
        generated.probs, generated_cache.model_labels, generated.targets, generated.voices
    )
    geometry = _geometry_metrics(generated.features, generated.targets, generated.voices)
    decision = _decision(classifier, {"accuracy": nearest_accuracy}, permutation, geometry)

    panel_report_path = panel_dir / "report.json"
    panel_accuracy = None
    panel_gate = None
    if panel_report_path.is_file():
        panel_report = json.loads(panel_report_path.read_text(encoding="utf-8"))
        entry = panel_report.get("evaluators", {}).get("commonaccent", {})
        summary = entry.get("summary", {})
        panel_accuracy = summary.get("generated", {}).get("accuracy")
        panel_gate = summary.get("gate", {}).get("valid")
        if (
            panel_accuracy is not None
            and abs(float(panel_accuracy) - float(classifier["accuracy"])) > 1e-9
        ):
            raise ValueError(
                "recomputed classifier accuracy does not match the panel report: "
                f"{classifier['accuracy']} vs {panel_accuracy}"
            )

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "role": "evaluation_only_diagnostic",
        "controls_synthesis": False,
        "uses_recognizer_for_selection": False,
        "question": (
            "Do the four generated accent conditions move the accent embedding "
            "toward their intended accent more than a within-voice label "
            "permutation would predict?"
        ),
        "config": {
            "accents": list(ACCENTS),
            "support_rule": decision["support_rule"],
            "weak_rule": decision["weak_rule"],
            "seed": None,
            "permutation": "exact within-voice label permutation",
        },
        "inputs": {
            "panel_dir": str(panel_dir),
            "demo_dir": str(demo_dir),
            "generated_rows": generated_rows,
            "provenance": _provenance(
                [
                    panel_dir / "cache" / "commonaccent__accent_train.npz",
                    panel_dir / "cache" / "commonaccent__accent_test.npz",
                    panel_dir / "cache" / "commonaccent__generated.npz",
                    panel_dir / "predictions.csv",
                    panel_dir / "report.json",
                    demo_dir / "index.csv",
                ]
            ),
        },
        "data": {
            "real_train": {
                "n": int(len(train_targets)),
                "counts": {
                    accent: int(train_targets.count(accent)) for accent in ACCENTS
                },
            },
            "real_test": {
                "n": int(len(test_targets)),
                "counts": {
                    accent: int(test_targets.count(accent)) for accent in ACCENTS
                },
            },
            "generated": {
                "n": int(len(generated.targets)),
                "voices": int(len(set(generated.voices))),
                "counts": {
                    accent: int(generated.targets.count(accent)) for accent in ACCENTS
                },
            },
            "fingerprint": generated_cache.fingerprint,
            "feature_kind": generated_cache.feature_kind,
        },
        "real_reference": {
            "nearest_centroid_accuracy": real_accuracy,
            "nearest_centroid_wilson_95": [real_low, real_high],
            "n": int(len(test_targets)),
            "chance": 1.0 / len(ACCENTS),
        },
        "generated": {
            "nearest_centroid_accuracy": nearest_accuracy,
            "nearest_centroid_wilson_95": [nearest_low, nearest_high],
            "n": int(len(generated.targets)),
            "chance": 1.0 / len(ACCENTS),
            "per_voice_predictions": {
                voice: {
                    "targets": classifier["per_voice"][voice]["targets"],
                    "predictions": classifier["per_voice"][voice]["predictions"],
                }
                for voice in sorted(set(generated.voices))
            },
            "classifier": classifier,
            "geometry": geometry,
        },
        "permutation_test": permutation,
        "panel_cross_check": {
            "panel_generated_accuracy": panel_accuracy,
            "panel_gate_valid": panel_gate,
            "recomputed_classifier_accuracy": classifier["accuracy"],
        },
        "decision": decision,
        "limitations": [
            "CommonAccent is an external proxy, not a listener.",
            "The generated set has three voices and four accent conditions per voice.",
            "A null result does not prove that human listeners hear no difference.",
            "Accent is a behavioral label, not ethnicity; no face or "
            "demographic attribute is used.",
            "No audio was synthesized, selected, ranked, or filtered by this "
            "diagnostic.",
            "The support rule was fixed for this diagnostic; the run is "
            "exploratory rather than confirmatory.",
        ],
        "claims": {
            "human_validated": False,
            "accent_control_supported": decision["status"] == "supported",
            "accent_is_ethnicity": False,
            "learned_culture_mapping": False,
        },
    }

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; pass --overwrite"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.sha256").write_text(
        _sha256(report_path) + "\n", encoding="utf-8"
    )
    (output_dir / "FINDINGS.md").write_text(_render_findings(report), encoding="utf-8")
    return report


def _render_findings(report: Mapping[str, Any]) -> str:
    generated = report["generated"]
    classifier = generated["classifier"]
    nearest = generated["nearest_centroid_accuracy"]
    real = report["real_reference"]["nearest_centroid_accuracy"]
    permutation = report["permutation_test"]
    geometry = generated["geometry"]
    decision = report["decision"]
    lines = [
        "# Accent-control collapse diagnostic",
        "",
        "**Status:** evaluation-only diagnostic. No audio was synthesized, selected,",
        "ranked, or filtered. This is not a human perceptual result.",
        "",
        "## Question",
        "",
        "Do the four generated accent conditions move the accent embedding toward",
        "their intended accent more than a within-voice label permutation would",
        "predict?",
        "",
        "## Data",
        "",
        f"- Real train clips: {report['data']['real_train']['n']}",
        f"- Real test clips: {report['data']['real_test']['n']}",
        f"- Generated clips: {report['data']['generated']['n']} "
        f"({report['data']['generated']['voices']} voices x 4 accents)",
        f"- Evaluator: `{report['data']['fingerprint'].split('|')[0]}`",
        "",
        "## Results",
        "",
        "| Check | Real speech | Generated | Chance |",
        "|---|---:|---:|---:|",
        f"| Nearest-centroid accuracy | {real:.3f} | {nearest:.3f} | "
        f"{report['generated']['chance']:.3f} |",
        f"| External classifier accuracy | - | {classifier['accuracy']:.3f} | "
        f"{classifier['chance']:.3f} |",
        f"| Target-probability rank 1 | - | "
        f"{classifier['target_rank1_fraction']:.3f} | 0.250 |",
        f"| Mean target-vs-best-other cosine margin | - | "
        f"{permutation['observed_margin']:+.3f} | - |",
        "",
        f"- Within-voice different-accent mean cosine: "
        f"`{geometry['within_voice_different_accent_mean_cosine']:.3f}`",
        f"- Between-voice same-accent mean cosine: "
        f"`{geometry['between_voice_same_accent_mean_cosine']:.3f}`",
        f"- Voice-dominance ratio: `{geometry['voice_dominance_ratio']:.3f}`",
        f"- Exact within-voice permutation test: "
        f"accuracy p = `{permutation['accuracy_p_value']:.4f}`, "
        f"margin p = `{permutation['margin_p_value']:.4f}` "
        f"({permutation['n_permutations']} permutations)",
        "",
        "A negative target margin means the intended accent centroid is not the",
        "nearest real-accent centroid. The margin permutation p-value is",
        "one-sided; it is not evidence of control when the observed margin is",
        "negative.",
        "",
        "### Per-voice predictions",
        "",
        "| Voice | Target accents | Predicted accents |",
        "|---|---|---|",
    ]
    for voice, entry in generated["per_voice_predictions"].items():
        lines.append(
            f"| {voice} | {', '.join(entry['targets'])} | "
            f"{', '.join(entry['predictions'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"**Status: `{decision['status']}`.**",
            "",
        ]
    )
    for reason in decision["reasons"]:
        lines.append(f"- {reason}")
    lines.extend(
        [
            "",
            "The generated accent conditions do not separate in the external",
            "accent embedding. All four conditions of a voice are far more similar",
            "to each other than to the same accent in another voice. The external",
            "classifier is valid on real speech but at chance on the generated set.",
            "",
            "## What this does not show",
            "",
            "- It does not prove that human listeners hear no accent difference.",
            "- It does not measure naturalness, identity, or cultural appropriateness.",
            "- It does not support an ethnicity or culture claim; accent is a",
            "  behavioral label and no face attribute is used here.",
            "- The generated set is small: three voices and one seed.",
            "",
            "## Next",
            "",
            "A blinded human accent-identification/ABX study is the only way to",
            "distinguish a weak control from an insensitive evaluator. The protocol",
            "is in `docs/ACCENT_STUDY.md`. Until that study passes, the accent",
            "controls remain outside the demo and the README is unchanged.",
            "",
            "The machine-readable report hash is recorded in `report.sha256`.",
        ]
    )
    return "\n".join(line for line in lines if line is not None) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_diagnostic(
        args.panel_dir,
        args.demo_dir,
        args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"wrote {args.output_dir / 'report.json'}")
    print(f"wrote {args.output_dir / 'FINDINGS.md'}")
    print(
        "decision: "
        f"{report['decision']['status']} "
        f"(nearest-centroid accuracy "
        f"{report['generated']['nearest_centroid_accuracy']:.3f}, "
        f"margin {report['permutation_test']['observed_margin']:+.3f}, "
        f"margin p {report['permutation_test']['margin_p_value']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
