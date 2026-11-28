"""Tests for the one-command character-demo launcher.

The launcher is loaded by path.  Synthesis is replaced with a fake subprocess;
report and audio verification run against temporary files so no model, GPU, or
real demo output is required.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "demo" / "run_character_demo.py"

spec = importlib.util.spec_from_file_location("run_character_demo", SCRIPT)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_run(tmp_path: Path) -> Path:
    """Write a minimal valid run directory and return it."""
    run = tmp_path / "run"
    (run / "audio").mkdir(parents=True)
    audio = run / "audio" / "face__candidate1.wav"
    audio.write_bytes(b"RIFF-fake-audio")

    calibration = tmp_path / "calibration.json"
    calibration.write_text('{"schema_version": "test"}', encoding="utf-8")

    report = {
        "design": {
            "character_calibration": {
                "path": str(calibration),
                "sha256": _sha(calibration.read_bytes()),
            }
        },
        "faces": [
            {
                "id": "C1_02",
                "gender_label": "male",
                "age": 24.7,
                "character": {"pitch_semitones": 1.12},
                "candidates": [
                    {
                        "wav_path": str(audio),
                        "audio_sha256": _sha(audio.read_bytes()),
                    }
                ],
            }
        ],
    }
    report_path = run / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    (run / "report.sha256").write_text(_sha(report_path.read_bytes()), encoding="utf-8")
    return run


def test_sha256_matches_hashlib(tmp_path: Path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"voix")
    assert launcher._sha256(path) == _sha(b"voix")


def test_verify_run_accepts_valid_run(tmp_path: Path):
    run = _write_run(tmp_path)
    report = launcher._verify_run(run)
    assert report["faces"][0]["id"] == "C1_02"


def test_verify_run_rejects_tampered_report(tmp_path: Path):
    run = _write_run(tmp_path)
    (run / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="report hash mismatch"):
        launcher._verify_run(run)


def test_verify_run_rejects_tampered_audio(tmp_path: Path):
    run = _write_run(tmp_path)
    (run / "audio" / "face__candidate1.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio hash mismatch"):
        launcher._verify_run(run)


def test_verify_run_rejects_tampered_calibration(tmp_path: Path):
    run = _write_run(tmp_path)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    calibration = Path(report["design"]["character_calibration"]["path"])
    calibration.write_text('{"schema_version": "changed"}', encoding="utf-8")
    # Re-sign the report so the failure must come from the calibration check.
    (run / "report.sha256").write_text(
        _sha((run / "report.json").read_bytes()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="character_calibration hash mismatch"):
        launcher._verify_run(run)


def test_verify_run_rejects_empty_candidates(tmp_path: Path):
    run = _write_run(tmp_path)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    report["faces"][0]["candidates"] = []
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (run / "report.sha256").write_text(
        _sha((run / "report.json").read_bytes()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no audio candidates"):
        launcher._verify_run(run)


def test_parse_args_splits_launcher_and_demo_options():
    args, rest = launcher.parse_args(
        ["--faces", "a.jpg", "b.jpg", "--evaluate", "--output-dir", "out", "--seed", "7"]
    )
    assert args.evaluate is True
    assert args.output_dir == Path("out")
    assert rest == ["--faces", "a.jpg", "b.jpg", "--seed", "7"]


def test_parse_args_skips_preflight_flag():
    args, rest = launcher.parse_args(["--skip-preflight", "--faces", "a.jpg"])
    assert args.skip_preflight is True
    assert rest == ["--faces", "a.jpg"]


def test_main_runs_preflight_demo_and_verification(tmp_path: Path, monkeypatch):
    calls = []
    output = tmp_path / "out"
    expected = {"faces": []}

    monkeypatch.setattr(launcher, "_preflight", lambda: calls.append("preflight") or {})
    monkeypatch.setattr(
        launcher, "_verify_run", lambda path: calls.append(("verify", path)) or expected
    )
    monkeypatch.setattr(
        launcher, "_print_summary", lambda report: calls.append(("summary", report))
    )

    def fake_run(command, check=False):
        calls.append(("demo", list(command)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    code = launcher.main(
        ["--faces", "a.jpg", "b.jpg", "--evaluate", "--output-dir", str(output)]
    )

    assert code == 0
    assert calls[0] == "preflight"
    demo = calls[1][1]
    assert demo[1].endswith("generate_character_demo.py")
    assert demo.count("--output-dir") == 1
    assert demo[demo.index("--output-dir") + 1] == str(output)
    assert demo.count("--evaluate") == 1
    assert "--faces" in demo and "a.jpg" in demo and "b.jpg" in demo
    assert calls[2] == ("verify", output)


def test_main_honors_skip_preflight(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "_preflight", lambda: calls.append("preflight") or {})
    monkeypatch.setattr(launcher, "_verify_run", lambda path: {"faces": []})
    monkeypatch.setattr(launcher, "_print_summary", lambda report: None)
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda command, check=False: SimpleNamespace(returncode=0),
    )

    code = launcher.main(
        ["--skip-preflight", "--faces", "a.jpg", "--output-dir", str(tmp_path / "out")]
    )

    assert code == 0
    assert calls == []


def test_main_returns_demo_failure_without_verifying(tmp_path: Path, monkeypatch):
    verified = []
    monkeypatch.setattr(launcher, "_preflight", lambda: {})
    monkeypatch.setattr(launcher, "_verify_run", lambda path: verified.append(path))
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda command, check=False: SimpleNamespace(returncode=3),
    )

    code = launcher.main(["--faces", "a.jpg", "--output-dir", str(tmp_path / "out")])

    assert code == 3
    assert verified == []


def test_help_delegates_to_demo_without_preflight(monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "_preflight", lambda: calls.append("preflight"))
    monkeypatch.setattr(
        launcher.subprocess,
        "call",
        lambda command: calls.append(command) or 0,
    )

    assert launcher.main(["--help"]) == 0
    assert calls[0][-1] == "--help"
    assert calls[0][1].endswith("generate_character_demo.py")
