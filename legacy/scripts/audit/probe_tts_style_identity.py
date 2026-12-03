#!/usr/bin/env python3
"""Probe whether StyleTTS2 renders distinct voices from distinct real styles.

The face-derived adapter styles are not on the real-style manifold.  This probe
removes the adapter from the question: it feeds real AMI StyleTTS2 style vectors
(the same frozen style encoder used to build the training targets) through the
frozen TTS backend, then measures ECAPA similarity of the synthesized speech.

If low-cosine real styles still synthesize near-identical ECAPA embeddings, the
frozen TTS style-to-voice path is the bottleneck.  If they synthesize distinct
embeddings, the adapter/calibration style mapping is the bottleneck.

Selection is by style cosine only.  ECAPA is used after synthesis for
evaluation, never to choose styles or audio.

Example:
    python scripts/audit/probe_tts_style_identity.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "audit") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "audit"))
if str(ROOT / "scripts" / "demo") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "demo"))

from audit_audio_quality import measure_clip  # noqa: E402
from generate_research_demo import _ecapa_embedding  # noqa: E402
from voix.models.tts_backend import StyleTTS2Backend  # noqa: E402

DEFAULT_BANK = ROOT / "results" / "audit" / "style_calibration" / "real_style_bank.json"
DEFAULT_OUTPUT = ROOT / "results" / "audit" / "tts_style_identity_probe"
DEFAULT_TEXT = (
    "The human voice carries identity, emotion, and the rhythm of lived experience."
)
DEFAULT_CLIP_IDS = [
    "IS1000d_FIE081_0020",
    "ES2014a_FEE055_0010",
    "ES2002c_FEE005_0111",
    "IS1000a_MIO082_0106",
    "ES2003a_MEE010_0008",
    "ES2002d_MEE006_0086",
    "ES2002a_MEE008_0059",
    "ES2003a_MEE009_0065",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--clip-ids", nargs="+", default=list(DEFAULT_CLIP_IDS))
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--beta", type=float, default=0.22)
    parser.add_argument("--loudness-lufs", type=float, default=-23.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--reuse-audio",
        action="store_true",
        help="Reuse existing wav files under the output directory instead of synthesizing.",
    )
    return parser.parse_args(argv)


def _pairwise(vectors: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    ids = list(vectors)
    rows: List[Dict[str, Any]] = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            va = torch.as_tensor(vectors[a], dtype=torch.float32)
            vb = torch.as_tensor(vectors[b], dtype=torch.float32)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "ecapa_cosine": float(
                        F.cosine_similarity(va, vb, dim=0)
                    ),
                }
            )
    return rows


def _pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(np.asarray(x), np.asarray(y))[0, 1])


def _summary(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    bands = {
        "style_lt_0.5": [p for p in pairs if p["style_cosine"] < 0.5],
        "style_0.5_to_0.8": [
            p for p in pairs if 0.5 <= p["style_cosine"] < 0.8
        ],
        "style_ge_0.8": [p for p in pairs if p["style_cosine"] >= 0.8],
    }
    by_band = {}
    for name, rows in bands.items():
        cosines = [p["ecapa_cosine"] for p in rows]
        by_band[name] = {
            "n": len(rows),
            "ecapa_cosine_mean": float(np.mean(cosines)) if cosines else None,
            "ecapa_cosine_min": float(np.min(cosines)) if cosines else None,
            "ecapa_cosine_max": float(np.max(cosines)) if cosines else None,
        }
    return {
        "n_pairs": len(pairs),
        "pearson_style_ecapa": _pearson(
            [p["style_cosine"] for p in pairs],
            [p["ecapa_cosine"] for p in pairs],
        ),
        "by_style_band": by_band,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    bank = json.loads(args.bank.read_text(encoding="utf-8"))
    by_clip = {str(entry["clip_id"]): entry for entry in bank["entries"]}
    missing = [clip for clip in args.clip_ids if clip not in by_clip]
    if missing:
        raise KeyError(f"clip ids missing from bank: {missing}")
    selected = [by_clip[clip] for clip in args.clip_ids]

    audio_dir = args.output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    tts = StyleTTS2Backend(
        device=device,
        use_neural=True,
        allow_fallback=False,
    )
    if not args.reuse_audio:
        tts.load()
    print(f"[probe] device={device} sample_rate={tts.sample_rate}", flush=True)

    rows: List[Dict[str, Any]] = []
    try:
        for entry in selected:
            style = torch.as_tensor(
                entry["style_vector"], dtype=torch.float32
            ).reshape(1, -1)
            if style.shape[-1] != 256:
                raise ValueError(
                    f"style for {entry['clip_id']} has shape {tuple(style.shape)}"
                )
            gender = 0 if entry["gender"] == "female" else 1
            wav_path = audio_dir / f"{entry['clip_id']}.wav"
            if args.reuse_audio and wav_path.is_file():
                info = sf.info(str(wav_path))
                duration = float(info.frames / info.samplerate)
            else:
                torch.manual_seed(int(args.seed))
                torch.cuda.manual_seed_all(int(args.seed))
                with torch.no_grad():
                    waveform = tts.synthesize(
                        text=args.text,
                        style=style,
                        gender=gender,
                        age=30.0,
                        duration_scale=1.0,
                        diffusion_steps=int(args.diffusion_steps),
                        loudness_lufs=float(args.loudness_lufs),
                        f0_scale=1.0,
                        alpha=float(args.alpha),
                        beta=float(args.beta),
                        prosody_bias_strength=0.0,
                    )
                audio = (
                    waveform.detach().cpu().numpy().reshape(-1).astype(np.float32)
                )
                sf.write(
                    str(wav_path), audio, int(tts.sample_rate), subtype="PCM_16"
                )
                duration = float(len(audio) / float(tts.sample_rate))
            metrics = measure_clip(wav_path)
            rows.append(
                {
                    "clip_id": entry["clip_id"],
                    "speaker_id": entry["speaker_id"],
                    "gender": entry["gender"],
                    "style_norm": float(style.norm()),
                    "wav_path": str(wav_path),
                    "duration_s": duration,
                    "noise_floor_dbfs": float(metrics["noise_floor_dbfs"]),
                    "snr_proxy_db": float(metrics["snr_proxy_db"]),
                    "nat_f0_median_hz": float(metrics["nat_f0_median_hz"]),
                }
            )
            print(
                f"[probe] {entry['clip_id']} {entry['speaker_id']} "
                f"dur={duration:.2f}s noise={metrics['noise_floor_dbfs']:.1f} "
                f"snr={metrics['snr_proxy_db']:.1f}",
                flush=True,
            )
    finally:
        if not args.reuse_audio:
            tts.reset_shared_model()

    from speechbrain.inference.speaker import EncoderClassifier

    ecapa_dir = ROOT / "checkpoints" / "speechbrain" / "spkrec-ecapa"
    ecapa = EncoderClassifier.from_hparams(
        source=str(ecapa_dir),
        savedir=str(ecapa_dir),
        run_opts={"device": device},
    )
    vectors: Dict[str, np.ndarray] = {}
    for row in rows:
        vector = _ecapa_embedding(
            ecapa, Path(row["wav_path"]), int(tts.sample_rate)
        )
        vectors[row["clip_id"]] = np.asarray(vector, dtype=np.float64).reshape(-1)
        row["ecapa_vector"] = vectors[row["clip_id"]].tolist()

    audio_pairs = _pairwise(vectors)
    by_clip_row = {row["clip_id"]: row for row in rows}
    for pair in audio_pairs:
        a = by_clip_row[pair["a"]]
        b = by_clip_row[pair["b"]]
        style_a = torch.as_tensor(
            by_clip[pair["a"]]["style_vector"], dtype=torch.float32
        )
        style_b = torch.as_tensor(
            by_clip[pair["b"]]["style_vector"], dtype=torch.float32
        )
        pair["same_gender"] = a["gender"] == b["gender"]
        pair["style_cosine"] = float(
            F.cosine_similarity(style_a, style_b, dim=0)
        )

    same_gender = [p for p in audio_pairs if p["same_gender"]]
    cross_gender = [p for p in audio_pairs if not p["same_gender"]]
    report = {
        "schema_version": "voix.tts_style_identity_probe.v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": {
            "bank": str(args.bank),
            "sha256": _sha256(args.bank),
            "n_selected": len(selected),
        },
        "design": {
            "text": args.text,
            "seed": int(args.seed),
            "diffusion_steps": int(args.diffusion_steps),
            "alpha": float(args.alpha),
            "beta": float(args.beta),
            "loudness_lufs": float(args.loudness_lufs),
            "prosody_bias_strength": 0.0,
            "selection": "style cosine only; ECAPA is evaluation-only",
        },
        "entries": rows,
        "pairs": audio_pairs,
        "summary": {
            "same_gender": _summary(same_gender),
            "cross_gender": _summary(cross_gender),
        },
        "limitations": [
            "Real AMI styles are on the frozen StyleTTS2 manifold, but they are not paired with the demo faces.",
            "ECAPA is a speaker-embedding proxy, not a perceptual or MOS result.",
            "A high ECAPA cosine is evidence of insufficient voice separation, not proof that human listeners would confuse the voices.",
        ],
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
