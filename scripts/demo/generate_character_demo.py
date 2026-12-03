"""Generate a face-derived voice-character demo for arbitrary face images.

The canonical face -> CFVN -> CVAE -> StyleAdapter path is unchanged.  A
demo-only calibration reads the frozen CFVN ``e_f_voice`` embedding, removes
the gender/age component, and maps the residual to a bounded pitch offset.
The default is one deterministic prior-mean sample per face.  Optional
sampling (``--temperature 1.0 --candidates 2``) uses the existing
embedding-space diversity selector for within-face variation.

This is a sketch, not an identity clone.  WER/ECAPA are computed only after
every audio file is written and are never used to synthesize, select, rank, or
filter a candidate.

Usage:
    python scripts/demo/generate_character_demo.py --faces face_a.jpg face_b.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.inference.candidate_selection import select_diverse_embeddings  # noqa: E402
from voix.inference.voice_character import (  # noqa: E402
    CALIBRATION_SCHEMA,
    character_from_embedding,
    file_sha256,
    load_calibration,
    vector_sha256,
)
from voix.models.style_calibration import (  # noqa: E402
    apply_translation,
    gender_for_code,
    load_calibration as load_style_calibration,
)

DEFAULT_TEXT = (
    "The human voice carries identity, emotion, and the rhythm of lived experience."
)
DEFAULT_CHARACTER_CALIBRATION = (
    ROOT / "results" / "audit" / "voice_character" / "calibration.json"
)
DEFAULT_STYLE_CALIBRATION = (
    ROOT / "results" / "audit" / "style_calibration" / "calibration.json"
)
DEFAULT_STYLE_BANK = (
    ROOT / "results" / "audit" / "style_calibration" / "real_style_bank.json"
)
DEFAULT_OUTPUT = ROOT / "results" / "demo" / "voice_character"
DEFAULT_FACE_IDS = ("C2_12", "C1_02", "C2_09")
DEMO_SCHEMA = "voix.voice_character_demo.v1"


def _resolve_face_path(face_id: str) -> Path:
    """Resolve a face ID to a local fixture, preferring an exact filename."""
    root = ROOT / "data" / "test_subjects"
    exact = root / f"{face_id}.jpg"
    if exact.is_file():
        return exact
    matches = sorted(root.glob(f"{face_id}_*.jpg")) if root.is_dir() else []
    return matches[0] if matches else exact


def _default_faces() -> List[Path]:
    return [_resolve_face_path(face_id) for face_id in DEFAULT_FACE_IDS]


def _set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _AudioQuality:
    """Load the existing audit measurement function without duplicating it."""

    def __init__(self) -> None:
        script = ROOT / "scripts" / "audit" / "audit_audio_quality.py"
        spec = importlib.util.spec_from_file_location("audit_audio_quality", script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {script}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.measure_clip = module.measure_clip


def _load_style_bank(path: Path, expected_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Load the real-style bank and verify it matches the calibration source."""
    if not path.is_file():
        raise FileNotFoundError(f"style bank not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"style bank has no entries: {path}")
    if expected_sha256:
        actual = _sha256_file(path)
        if actual != expected_sha256:
            raise ValueError(
                f"style bank hash mismatch: {actual} != {expected_sha256}"
            )
    return payload


def _style_norm_caps(bank: Mapping[str, Any]) -> Dict[str, float]:
    """Per-gender p95 style norm from the real-style bank.

    A calibrated style above this cap is rescaled before synthesis.  The guard
    is deterministic, uses no recognizer, and leaves in-distribution styles
    untouched.  It exists because a constant gender translation can push an
    unusual face style outside the real-style norm range, where StyleTTS2 can
    become unstable.
    """
    grouped: Dict[str, List[float]] = {}
    for entry in bank["entries"]:
        gender = str(entry["gender"])
        vector = np.asarray(entry["style_vector"], dtype=np.float64).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("style bank contains an empty or non-finite style")
        grouped.setdefault(gender, []).append(float(np.linalg.norm(vector)))
    missing = {"female", "male"} - set(grouped)
    if missing:
        raise ValueError(f"style bank is missing genders: {sorted(missing)}")
    return {
        gender: float(np.percentile(norms, 95))
        for gender, norms in grouped.items()
    }


def _cap_style_norm(
    style: torch.Tensor, cap: float
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Rescale a style vector only when it exceeds ``cap``."""
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"style norm cap must be finite and > 0, got {cap!r}")
    norm = float(torch.linalg.vector_norm(style).item())
    if norm <= cap:
        return style, {
            "cap": float(cap),
            "original_norm": norm,
            "applied": False,
            "scale": 1.0,
        }
    scale = float(cap) / norm
    return style * scale, {
        "cap": float(cap),
        "original_norm": norm,
        "applied": True,
        "scale": scale,
    }


def _compact_metrics(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "duration_s": raw.get("duration_s"),
        "f0_median_hz": raw.get("nat_f0_median_hz"),
        "f0_std_st": raw.get("nat_f0_std_st"),
        "f0_range_st": raw.get("nat_f0_range_st"),
        "f0_voiced_ratio": raw.get("nat_f0_voiced_ratio"),
        "noise_floor_dbfs": raw.get("noise_floor_dbfs"),
        "speech_level_dbfs": raw.get("speech_level_dbfs"),
        "snr_proxy_db": raw.get("snr_proxy_db"),
        "lufs": raw.get("lufs"),
        "true_peak_dbtp": raw.get("true_peak_dbtp"),
        "clipped_samples": raw.get("clipped_samples"),
    }


def _face_id(face_path: Path, used: set[str]) -> str:
    """Return a filesystem-safe, unique face identifier."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", face_path.stem).strip("_") or "face"
    match = re.match(r"^([A-Za-z]\d+_\d+)", stem)
    base = match.group(1) if match else stem
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _load_pipeline(args: argparse.Namespace):
    from voix.inference.pipeline import VoixPipeline

    device = None if args.device == "auto" else args.device
    pipeline = VoixPipeline(
        device=device,
        enable_watermarking=args.watermark,
        tts_use_neural=True,
        tts_allow_fallback=args.allow_fallback,
    )
    pipeline.tts.load()
    pipeline.provenance["runtime"]["backend"] = pipeline.tts.backend_name
    if pipeline.tts.backend_name != "neural" and not args.allow_fallback:
        raise RuntimeError(
            "The neural StyleTTS2 backend did not load. Refusing to write a "
            "fallback demo without an explicit --allow-fallback."
        )
    return pipeline


def _face_character(
    pipeline,
    face_path: Path,
    calibration: Mapping[str, Any],
    calibration_sha256: str,
):
    e_f, gender, age, e_geo = pipeline.extract_face_features(str(face_path))
    e_f = pipeline.normalize_face(e_f.to(pipeline.device))
    with torch.no_grad():
        e_f_voice = pipeline.cfvn(e_f, normalize=True)
    character = character_from_embedding(
        e_f_voice.detach().cpu().numpy(),
        gender,
        age,
        calibration,
        calibration_sha256=calibration_sha256,
    )
    return e_f_voice, character, int(gender), float(age), e_geo


def _style_sha256(style: torch.Tensor) -> str:
    return vector_sha256(style.detach().cpu().numpy())


def _synthesize_candidate(
    pipeline,
    *,
    text: str,
    style: torch.Tensor,
    gender: int,
    age: float,
    pitch_scale: float,
    seed: int,
    alpha: float,
    beta: float,
    diffusion_steps: int,
    loudness_lufs: float,
):
    _set_seed(seed)
    with torch.no_grad():
        return pipeline.tts.synthesize(
            text=text,
            style=style,
            gender=int(gender),
            age=float(age),
            alpha=float(alpha),
            beta=float(beta),
            duration_scale=1.0,
            diffusion_steps=int(diffusion_steps),
            loudness_lufs=float(loudness_lufs),
            f0_scale=float(pitch_scale),
            prosody_bias_strength=0.0,
        )


def _save_audio(path: Path, waveform: torch.Tensor, sample_rate: int) -> float:
    audio = waveform.detach().cpu().numpy().reshape(-1).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, int(sample_rate), subtype="PCM_16")
    return float(len(audio) / float(sample_rate))


def _pairwise_ecapa(paths: Sequence[Path]) -> Dict[str, Any]:
    """Evaluation-only ECAPA similarity matrix; never used for selection."""
    from voix.evaluation.metrics import _embed_wav_16k

    embeddings = [_embed_wav_16k(path, "cpu") for path in paths]
    rows: List[Dict[str, Any]] = []
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            similarity = torch.nn.functional.cosine_similarity(
                embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0)
            ).item()
            rows.append(
                {
                    "a": paths[i].name,
                    "b": paths[j].name,
                    "cosine": float(similarity),
                }
            )
    values = [row["cosine"] for row in rows]
    return {
        "evaluation_only": True,
        "note": (
            "ECAPA is computed after synthesis and is not used to select, "
            "rank, or filter audio."
        ),
        "pairwise": rows,
        "summary": {
            "n": len(rows),
            "mean": float(np.mean(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
        },
    }


def _wer(paths: Sequence[Path], text: str) -> Dict[str, Any]:
    """Evaluation-only Whisper WER; never used for selection."""
    from voix.evaluation.audio_metrics import transcribe_wer

    result = transcribe_wer(list(paths), text, model_size="base", device="cpu")
    return {
        "evaluation_only": True,
        "note": "Whisper WER is an intelligibility proxy, not MOS or identity accuracy.",
        "model": "whisper-base",
        "overall": result.get("wer"),
        "per_sample": result.get("per_sample_wer"),
        "transcripts": result.get("transcripts"),
    }


def _write_readme(path: Path, report: Mapping[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# Face-derived voice-character sketch")
    lines.append("")
    lines.append(
        "The neural model proposes a voice; a bounded face-derived character "
        "offset sets its pitch. This is a **sketch**, not an identity clone."
    )
    lines.append("")
    lines.append("## Design")
    lines.append("")
    design = report["design"]
    lines.append(f"- Faces: {design['faces']}")
    lines.append(f"- Candidates per face: {design['candidates_per_face']}")
    lines.append(f"- CVAE temperature: {design['temperature']}")
    lines.append(f"- Seed: {design['seed']}")
    lines.append(f"- Text: {design['text']}")
    lines.append(
        f"- Character calibration: `{design['character_calibration']['sha256']}` "
        f"(pitch bound {design['character_calibration']['pitch_bound_semitones']} st)"
    )
    lines.append(
        f"- Style calibration: `{design['style_calibration']['sha256']}`"
        if design.get("style_calibration")
        else "- Style calibration: disabled"
    )
    if design.get("style_bank"):
        caps = design["style_bank"]["norm_caps_p95"]
        lines.append(
            "- Style norm guard: calibrated styles are rescaled only when they "
            f"exceed the real-style p95 (female {caps['female']:.3f}, "
            f"male {caps['male']:.3f})."
        )
    lines.append("")
    if design["temperature"] <= 0.001:
        lines.append(
            "The default uses the deterministic CVAE prior mean: one reproducible "
            "sample per face. To hear within-face variation, run with "
            "`--temperature 1.0 --candidates 2`. That configuration was clean in "
            "testing; temperature 2.0 is more diverse but produced an unintelligible "
            "candidate in the prototype."
        )
        lines.append("")
    lines.append("## Faces")
    lines.append("")
    lines.append("| Face | Gender | Age | Pitch offset | Candidate | WER | Noise floor | SNR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for face in report["faces"]:
        character = face["character"]
        for candidate in face["candidates"]:
            metrics = candidate["metrics"]
            wer = candidate.get("wer")
            wer_text = f"{wer:.3f}" if isinstance(wer, (int, float)) else "—"
            lines.append(
                f"| {face['id']} | {face['gender_label']} | {face['age']:.1f} | "
                f"{character['pitch_semitones']:+.2f} st | "
                f"[{candidate['file_name']}](audio/{candidate['file_name']}) | "
                f"{wer_text} | {metrics['noise_floor_dbfs']:.1f} dBFS | "
                f"{metrics['snr_proxy_db']:.1f} dB |"
            )
    lines.append("")
    lines.append("## What this is")
    lines.append("")
    lines.append("- A deterministic, face-conditioned pitch sketch.")
    lines.append("- A bounded demo layer: the offset is limited to the calibrated bound.")
    lines.append(
        "- Style-guarded: out-of-distribution calibrated styles are rescaled to "
        "the real-style p95 norm before synthesis."
    )
    lines.append("- Reproducible for the same image, seed, and calibration.")
    lines.append("")
    lines.append("## What this is not")
    lines.append("")
    lines.append("- Not a learned face-to-voice identity match.")
    lines.append("- Not a claim that the voice belongs to the person in the image.")
    lines.append("- Not a human-validated naturalness or similarity result.")
    lines.append("- Not a substitute for a licensed, consented face/voice demo.")
    lines.append("")
    lines.append("## Evaluation-only note")
    lines.append("")
    lines.append(
        "WER and ECAPA are computed after all audio is written. They are not "
        "used to synthesize, select, rank, or filter candidates."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/demo/generate_character_demo.py \\")
    lines.append("  --faces <face-a.jpg> <face-b.jpg> \\")
    lines.append(f"  --output-dir {report['design']['output_dir']}")
    lines.append("```")
    lines.append("")
    lines.append("## Licensing and privacy")
    lines.append("")
    lines.append(
        "The canonical models are research-only and VoxCeleb2/InsightFace-derived. "
        "For any public or commercial demo, use non-celebrity or explicitly "
        "consented faces and complete a license review."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", type=Path, default=_default_faces())
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Candidates per face. Deterministic mode (temperature 0) requires 1.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="CVAE sampling temperature; 0 uses the deterministic prior mean.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--character-calibration",
        type=Path,
        default=DEFAULT_CHARACTER_CALIBRATION,
    )
    parser.add_argument(
        "--style-calibration",
        type=Path,
        default=DEFAULT_STYLE_CALIBRATION,
    )
    parser.add_argument("--style-bank", type=Path, default=DEFAULT_STYLE_BANK)
    parser.add_argument("--no-style-calibration", action="store_true")
    parser.add_argument("--style-calibration-alpha", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--beta", type=float, default=0.22)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--loudness-lufs", type=float, default=-23.0)
    parser.add_argument("--watermark", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run evaluation-only Whisper WER and ECAPA after synthesis.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    """Fail fast before any model is loaded or any file is written."""
    if args.candidates < 1:
        raise ValueError("--candidates must be >= 1")
    if args.temperature < 0.0:
        raise ValueError("--temperature must be >= 0")
    if args.temperature <= 0.001 and args.candidates != 1:
        raise ValueError(
            "deterministic mode (--temperature 0) supports one candidate per face; "
            "use --temperature > 0 for multiple candidates"
        )
    if not args.faces:
        raise ValueError("--faces must contain at least one image")
    for face in args.faces:
        if not face.is_file():
            raise FileNotFoundError(f"face image not found: {face}")
    if not args.character_calibration.is_file():
        raise FileNotFoundError(
            f"character calibration not found: {args.character_calibration}"
        )
    if not args.no_style_calibration and not args.style_bank.is_file():
        raise FileNotFoundError(f"style bank not found: {args.style_bank}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _validate_args(args)

    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; pass --overwrite"
        )
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    character_calibration = load_calibration(args.character_calibration)
    character_sha = _sha256_file(args.character_calibration)
    style_calibration = None
    style_sha = None
    style_bank_info = None
    style_caps = None
    if not args.no_style_calibration:
        if not args.style_calibration.is_file():
            raise FileNotFoundError(
                f"style calibration not found: {args.style_calibration}"
            )
        style_calibration = load_style_calibration(args.style_calibration)
        style_sha = _sha256_file(args.style_calibration)
        expected_bank_sha = (style_calibration.get("real_source") or {}).get(
            "sha256"
        )
        style_bank = _load_style_bank(args.style_bank, expected_bank_sha)
        style_caps = _style_norm_caps(style_bank)
        style_bank_info = {
            "path": str(args.style_bank),
            "sha256": _sha256_file(args.style_bank),
            "norm_caps_p95": style_caps,
        }

    quality = _AudioQuality()
    pipeline = _load_pipeline(args)
    sample_rate = int(pipeline.tts.sample_rate)

    report: Dict[str, Any] = {
        "schema_version": DEMO_SCHEMA,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "level": "exploratory_demo",
        "design": {
            "faces": len(args.faces),
            "candidates_per_face": int(args.candidates),
            "temperature": float(args.temperature),
            "seed": int(args.seed),
            "text": args.text,
            "alpha": float(args.alpha),
            "beta": float(args.beta),
            "diffusion_steps": int(args.diffusion_steps),
            "loudness_lufs_target": float(args.loudness_lufs),
            "prosody_bias_strength": 0.0,
            "output_dir": str(output_dir),
            "character_calibration": {
                "path": str(args.character_calibration),
                "sha256": character_sha,
                "schema_version": character_calibration["schema_version"],
                "method": character_calibration["method"],
                "projection_sha256": character_calibration["projection_sha256"],
                "residual_scale": character_calibration["residual_scale"],
                "pitch_bound_semitones": character_calibration[
                    "pitch_bound_semitones"
                ],
                "claims": character_calibration["claims"],
            },
            "style_calibration": (
                {
                    "path": str(args.style_calibration),
                    "sha256": style_sha,
                    "alpha": float(args.style_calibration_alpha),
                }
                if style_calibration is not None
                else None
            ),
            "style_bank": style_bank_info,
            "pipeline": pipeline.provenance,
        },
        "faces": [],
        "evaluation": None,
        "claims": {
            "face_conditioned": True,
            "bounded_pitch_sketch": True,
            "learned_identity_match": False,
            "human_validated": False,
            "mos_or_cmos": False,
        },
        "limitations": [
            "The character layer is a heuristic sketch, not a learned identity mapping.",
            "Pitch is the only character control; pace was dropped after a WER regression.",
            "No human MOS/CMOS or identification study has validated the output.",
            "The canonical models are research-only and VoxCeleb2/InsightFace-derived.",
            "Public demo use requires non-celebrity or consented faces and license review.",
        ],
    }

    all_paths: List[Path] = []
    used_ids: set[str] = set()
    for face_index, face_path in enumerate(args.faces):
        face_start = time.perf_counter()
        e_f_voice, character, gender, age, _e_geo = _face_character(
            pipeline, face_path, character_calibration, character_sha
        )
        face_id = _face_id(face_path, used_ids)
        face_entry: Dict[str, Any] = {
            "id": face_id,
            "path": str(face_path),
            "file_name": face_path.name,
            "sha256": _sha256_file(face_path),
            "gender": int(gender),
            "gender_label": "female" if gender == 0 else "male",
            "age": float(age),
            "character": character.to_dict(),
            "e_f_voice_sha256": vector_sha256(e_f_voice.detach().cpu().numpy()),
            "candidates": [],
        }
        print(
            f"[{face_index + 1}/{len(args.faces)}] {face_path.name}: "
            f"gender={gender} age={age:.1f} pitch={character.pitch_semitones:+.2f} st"
        )

        _set_seed(args.seed)
        if args.temperature <= 0.001:
            # Deterministic prior-mean mode: one reproducible sample from the
            # learned distribution, matching the v3 neutral baseline.
            with torch.no_grad():
                mu_prior, _ = pipeline.cvae.prior_net(e_f_voice)
                selected = pipeline.cvae.decoder(mu_prior)
        else:
            pool_size = max(int(args.candidates) * 3, 8)
            with torch.no_grad():
                pool = pipeline.cvae.sample_voices(
                    e_f_voice,
                    num_samples=pool_size,
                    temperature=float(args.temperature),
                )
                mu_prior, _ = pipeline.cvae.prior_net(e_f_voice)
                primary_mode = pipeline.cvae.decoder(mu_prior)
                selected = select_diverse_embeddings(
                    pool, int(args.candidates), reference=primary_mode
                )

        for candidate_index in range(int(args.candidates)):
            candidate_start = time.perf_counter()
            e_s = selected[candidate_index].unsqueeze(0)
            style_guard = None
            with torch.no_grad():
                derived_style = pipeline.adapter(e_s)
                style = derived_style
                if style_calibration is not None:
                    style = apply_translation(
                        style,
                        style_calibration,
                        gender_for_code(gender),
                        alpha=float(args.style_calibration_alpha),
                    )
                    style, style_guard = _cap_style_norm(
                        style, style_caps[gender_for_code(gender)]
                    )
            waveform = _synthesize_candidate(
                pipeline,
                text=args.text,
                style=style,
                gender=gender,
                age=age,
                pitch_scale=character.pitch_scale,
                seed=int(args.seed),
                alpha=float(args.alpha),
                beta=float(args.beta),
                diffusion_steps=int(args.diffusion_steps),
                loudness_lufs=float(args.loudness_lufs),
            )
            file_name = f"{face_id}__candidate{candidate_index + 1}.wav"
            wav_path = audio_dir / file_name
            duration = _save_audio(wav_path, waveform, sample_rate)
            metrics = _compact_metrics(quality.measure_clip(wav_path))
            all_paths.append(wav_path)
            face_entry["candidates"].append(
                {
                    "index": candidate_index + 1,
                    "file_name": file_name,
                    "wav_path": str(wav_path),
                    "audio_sha256": _sha256_file(wav_path),
                    "duration_sec": duration,
                    "f0_scale": character.pitch_scale,
                    "style_sha256": _style_sha256(derived_style),
                    "calibrated_style_sha256": _style_sha256(style),
                    "style_guard": style_guard,
                    "speaker_embedding_sha256": vector_sha256(
                        e_s.detach().cpu().numpy()
                    ),
                    "metrics": metrics,
                    "timing_s": time.perf_counter() - candidate_start,
                }
            )
            print(
                f"  candidate {candidate_index + 1}: {file_name} "
                f"({duration:.2f}s, noise {metrics['noise_floor_dbfs']:.1f} dBFS, "
                f"SNR {metrics['snr_proxy_db']:.1f} dB)"
            )
        face_entry["timing_s"] = time.perf_counter() - face_start
        report["faces"].append(face_entry)

    if args.evaluate:
        print("running evaluation-only ECAPA and Whisper WER...")
        report["evaluation"] = {
            "ecapa": _pairwise_ecapa(all_paths),
            "wer": _wer(all_paths, args.text),
        }
        per_clip_wer = (report["evaluation"]["wer"] or {}).get("per_sample") or []
        if len(per_clip_wer) == len(all_paths):
            cursor = 0
            for face in report["faces"]:
                for candidate in face["candidates"]:
                    candidate["wer"] = per_clip_wer[cursor]
                    cursor += 1

    report["artifacts"] = {"audio_files": len(all_paths)}
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8"
    )
    report_sha = _sha256_file(report_path)
    (output_dir / "report.sha256").write_text(report_sha + "\n", encoding="utf-8")
    _write_readme(output_dir / "README.md", _jsonable(report))
    print(f"wrote {report_path}")
    print(f"wrote {output_dir / 'README.md'}")
    print(f"report sha256 {report_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
