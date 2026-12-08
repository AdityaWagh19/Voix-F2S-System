"""End-to-End Face-to-Voice Inference Pipeline for VOIX.

Connects the full generative stack with dynamic cross-platform hardware auto-configuration:
    Face Image / Embedding (560-D)
        -> CFVN (192-D face-derived voice identity)
        -> CVAE (K candidate speaker embeddings)
        -> StyleAdapter (256-D StyleTTS 2 style space)
        -> StyleTTS 2 Neural Vocoder (24 kHz speech synthesis, CUDA / MPS / CPU adaptive)
        -> AudioSeal Neural Watermarking (provenance embedding)
        -> Auditory Speech Waveforms (Voice 1, Voice 2, ..., Voice K)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voix.models.adapter import StyleAdapter
from voix.models.cvae import CVAE
from voix.models.contrastive_net import ContrastiveFaceVoiceNet
from voix.models.style_calibration import (
    apply_translation,
    cap_style_norm,
    gender_for_code,
    load_calibration as load_style_calibration,
)
from voix.models.tts_backend import StyleTTS2Backend
from voix.models.watermarking import AudioSealWatermarker
from voix.inference.candidate_selection import select_diverse_embeddings
from voix.data.feature_contract import (
    FACE_DIM,
    SCHEMA_VERSION,
    FaceFeatureBuilder,
    canonicalize,
    load_face_scaler,
)
from voix.utils.hardware import HardwareProfile, free_memory
from voix.utils.paths import package_path, project_path
from voix.utils.provenance import checkpoint_provenance, sha256_file

logger = logging.getLogger("voix.pipeline")


def _notify(
    callback: Optional[Callable[[str], None]],
    message: str,
) -> None:
    """Send a progress message without letting a printer break synthesis."""
    if callback is None:
        return
    try:
        callback(message)
    except Exception:  # pragma: no cover - defensive
        logger.debug("progress callback failed", exc_info=True)


class VoixPipeline:
    """Unified end-to-end VOIX synthesis pipeline with hardware auto-configuration.

    Args:
        cvae_checkpoint: Path to trained CVAE / Mapper weights.
        adapter_checkpoint: Path to trained StyleAdapter weights.
        scaler_path: Path to feature normalisation scaler.
        device: Optional execution device override ("cuda", "mps", "cpu", or None for auto).
        enable_watermarking: Whether to pass audio through AudioSeal (default: True).
        hardware_profile: Optional pre-configured HardwareProfile. If None, auto-detected.
    """

    def __init__(
        self,
        cvae_checkpoint: str = str(
            project_path("checkpoints", "cvae_cfvn_face192_latent128_diversity.pt")
        ),
        adapter_checkpoint: str = str(
            project_path("checkpoints", "style_adapter_cfvn_best.pt")
        ),
        scaler_path: str = str(
            project_path("data", "processed", "voxceleb2_v2", "face_scaler_v2.pt")
        ),
        cfvn_checkpoint: str = str(
            project_path("results", "checkpoints", "cfvn_v2_best.pt")
        ),
        device: Optional[str] = None,
        enable_watermarking: bool = True,
        hardware_profile: Optional[HardwareProfile] = None,
        tts_use_neural: Optional[bool] = None,
        tts_allow_fallback: Optional[bool] = None,
        validate_artifacts: bool = True,
        style_calibration_path: Optional[str] = None,
        use_style_calibration: Optional[bool] = None,
    ) -> None:
        # 1. Resolve Hardware Auto-Configuration.  Use the YAML-aware resolver:
        # calling detect_hardware() with no path silently ignored
        # configs/hardware.yaml and fell back to conservative defaults (5
        # diffusion steps instead of the budget-GPU profile's 20).
        if hardware_profile is not None:
            self.hardware = hardware_profile
        else:
            from voix.utils.config import get_hardware_profile

            self.hardware = get_hardware_profile()
        if device is not None:
            self.device = torch.device(device)
            tts_device = device
        else:
            self.device = self.hardware.device
            tts_device = self.hardware.tts_device

        self.enable_watermarking = enable_watermarking

        # 0. Fail fast when required learned artifacts are missing. Silent
        # fallbacks to random weights make every downstream metric meaningless.
        self.cvae_checkpoint = str(cvae_checkpoint)
        self.adapter_checkpoint = str(adapter_checkpoint)
        self.scaler_path = str(scaler_path)
        self.cfvn_checkpoint = str(cfvn_checkpoint)
        if validate_artifacts:
            required = {
                "CVAE checkpoint": self.cvae_checkpoint,
                "StyleAdapter checkpoint": self.adapter_checkpoint,
                "face scaler": self.scaler_path,
                "CFVN checkpoint": self.cfvn_checkpoint,
            }
            missing = [f"{name}: {path}" for name, path in required.items() if not os.path.exists(path)]
            if missing:
                raise FileNotFoundError(
                    "[VoixPipeline] Missing required model artifact(s):\n  - "
                    + "\n  - ".join(missing)
                    + "\nRetrain or restore these artifacts before starting the pipeline."
                )

        # Initialize visual extractors lazily
        self._arcface = None
        self._facemesh = None
        self._demog = None
        self._fusion = None

        # 2. Load the canonical FaceFeatureV2 scaler (speaker-disjoint train split)
        self.scaler = load_face_scaler(self.scaler_path)
        self.face_mean = self.scaler["face_mean"].to(self.device)
        self.face_std = self.scaler["face_std"].to(self.device)
        self._feature_builder: Optional[FaceFeatureBuilder] = None

        # 3. Load CVAE / Mapper.  Architecture comes from the checkpoint
        # metadata, not from a hardcoded serving assumption, so a retrained
        # latent size or face dimension cannot be silently misloaded.
        if not os.path.exists(self.cvae_checkpoint):
            raise FileNotFoundError(
                f"[VoixPipeline] CVAE checkpoint not found: {self.cvae_checkpoint}\n"
                f"Run trainer_cvae_v3_diversity.py to generate it."
            )
        try:
            ckpt = torch.load(self.cvae_checkpoint, weights_only=True, map_location=self.device)
        except Exception:
            ckpt = torch.load(self.cvae_checkpoint, weights_only=False, map_location=self.device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        cvae_face_dim = int(ckpt.get("face_dim", 192))
        cvae_speaker_dim = int(ckpt.get("speaker_dim", 192))
        cvae_latent_dim = int(ckpt.get("latent_dim", 128))
        self.cvae = CVAE(
            face_dim=cvae_face_dim,
            speaker_dim=cvae_speaker_dim,
            latent_dim=cvae_latent_dim,
        ).to(self.device)
        try:
            self.cvae.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"[VoixPipeline] CVAE checkpoint is incompatible with the "
                f"serving architecture: {self.cvae_checkpoint}\n{exc}"
            ) from exc
        self.cvae.eval()

        # 3b. Load ContrastiveFaceVoiceNet (560-D fused face -> 192-D ECAPA space)
        if not os.path.exists(self.cfvn_checkpoint):
            raise FileNotFoundError(
                f"[VoixPipeline] CFVN checkpoint not found: {self.cfvn_checkpoint}"
            )
        try:
            self.cfvn = ContrastiveFaceVoiceNet.from_checkpoint(
                self.cfvn_checkpoint,
                device=str(self.device),
            ).to(self.device)
        except Exception as e:
            raise RuntimeError(f"[VoixPipeline] Failed to load CFVN from {self.cfvn_checkpoint}: {e}") from e
        self.cfvn.eval()
        if self.cvae.face_dim != self.cfvn.out_dim:
            raise RuntimeError(
                f"[VoixPipeline] CVAE expects {self.cvae.face_dim}-D CFVN "
                f"embeddings but the CFVN produces {self.cfvn.out_dim}-D; "
                f"retrain them as a matching pair."
            )

        # 4. Load StyleAdapter using the architecture recorded at training time.
        if not os.path.exists(self.adapter_checkpoint):
            raise FileNotFoundError(
                f"[VoixPipeline] StyleAdapter checkpoint not found: {self.adapter_checkpoint}"
            )
        try:
            a_ckpt = torch.load(self.adapter_checkpoint, weights_only=True, map_location=self.device)
        except Exception:
            a_ckpt = torch.load(self.adapter_checkpoint, weights_only=False, map_location=self.device)
        a_state = a_ckpt["model_state_dict"] if "model_state_dict" in a_ckpt else a_ckpt
        hparams = a_ckpt.get("hparams", {})
        self.adapter = StyleAdapter(
            in_dim=int(hparams.get("in_dim", self.cfvn.out_dim)),
            hidden_dim=int(hparams.get("hidden_dim", 256)),
            out_dim=int(hparams.get("out_dim", 256)),
            dropout=float(hparams.get("dropout", 0.0)),
            whiten_input=bool(hparams.get("whiten_input", False)),
        ).to(self.device)
        try:
            self.adapter.load_state_dict(a_state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"[VoixPipeline] StyleAdapter checkpoint is incompatible with "
                f"the serving architecture: {self.adapter_checkpoint}\n{exc}"
            ) from exc
        self.adapter.eval()

        # 5. Load Synthesis Backend (Adaptive via Hardware Auto-Configuration)
        self.tts = StyleTTS2Backend(
            device=tts_device,
            use_neural=tts_use_neural,
            allow_fallback=tts_allow_fallback,
        )

        # 6. Watermarker is lazy: constructing AudioSeal is expensive and must
        # never happen when watermarking is disabled.
        self.watermarker = None
        if self.enable_watermarking:
            self._ensure_watermarker()

        # 7. Load inference config
        from voix.utils.config import load_config
        _cfg = load_config()
        self._inf_cfg = _cfg.get("inference", {})

        # 7b. Load the serving style-manifold calibration.  Face-derived styles
        # sit off the real-speech manifold; serving them directly produced
        # audible 8-12 kHz hiss and, for some faces, unstable multi-second
        # babble.  The package carries the calibrated deltas and the p95 norm
        # caps, so a wheel does not depend on research outputs.
        if use_style_calibration is None:
            use_style_calibration = bool(
                self._inf_cfg.get("style_calibration", True)
            )
        self.use_style_calibration = bool(use_style_calibration)
        self.style_calibration_path: Optional[str] = (
            str(style_calibration_path) if style_calibration_path else None
        )
        self.style_calibration = None
        self.style_calibration_sha256: Optional[str] = None
        self.style_norm_caps: Dict[str, float] = {}
        if self.use_style_calibration:
            resolved = (
                Path(style_calibration_path)
                if style_calibration_path
                else package_path(
                    "data", "calibration", "style_calibration_v1.json"
                )
            )
            self.style_calibration_path = str(resolved)
            if resolved.is_file():
                self.style_calibration = load_style_calibration(resolved)
                self.style_calibration_sha256 = sha256_file(resolved)
                caps = self.style_calibration.get("norm_caps_p95", {})
                self.style_norm_caps = {
                    gender: float(caps[gender])
                    for gender in ("female", "male")
                    if gender in caps
                }
            else:
                raise FileNotFoundError(
                    "Style calibration is enabled but the artifact is missing at "
                    f"{resolved}. Reinstall the package, pass a valid "
                    "style_calibration_path, or set inference.style_calibration: "
                    "false to serve uncalibrated styles (not recommended: they "
                    "produce audible high-band hiss)."
                )

        self._style_calibration_alpha = self._inf_cfg.get(
            "style_calibration_alpha"
        )
        if self._style_calibration_alpha is not None:
            self._style_calibration_alpha = float(self._style_calibration_alpha)
        self._style_norm_guard = bool(
            self._inf_cfg.get("style_norm_guard", True)
        )
        self._prosody_bias_strength = float(
            self._inf_cfg.get("prosody_bias_strength", 0.0)
        )
        self._loudness_lufs = float(
            self._inf_cfg.get("loudness_target_lufs", -23.0)
        )

        # 8. Structured provenance: every synthesis result records the exact
        # representation schema, checkpoint hashes, and runtime backend.
        self.provenance = checkpoint_provenance(
            {
                "face_scaler": self.scaler_path,
                "cfvn": self.cfvn_checkpoint,
                "cvae": self.cvae_checkpoint,
                "style_adapter": self.adapter_checkpoint,
            },
            device=str(self.device),
            backend=self.tts.backend_name,
            schema_version=SCHEMA_VERSION,
        )
        self.provenance["style_calibration"] = {
            "enabled": self.style_calibration is not None,
            "path": self.style_calibration_path,
            "sha256": self.style_calibration_sha256,
            "alpha": self._style_calibration_alpha,
            "norm_guard": self._style_norm_guard,
            "norm_caps_p95": dict(self.style_norm_caps),
        }
        logger.info(
            "VOIX pipeline ready: schema=%s device=%s backend=%s "
            "style_calibration=%s",
            SCHEMA_VERSION,
            self.device,
            self.tts.backend_name,
            "on" if self.style_calibration is not None else "off",
        )

    def _ensure_watermarker(self) -> AudioSealWatermarker:
        """Lazily construct the AudioSeal watermarker only when requested."""
        if self.watermarker is None:
            self.watermarker = AudioSealWatermarker(
                sample_rate=24000,
                device=str(self.device),
            )
        return self.watermarker

    def _ensure_feature_builder(self) -> FaceFeatureBuilder:
        """Lazily construct the canonical FaceFeatureV2 builder."""
        if self._feature_builder is None:
            self._feature_builder = FaceFeatureBuilder(device=self.device)
        return self._feature_builder

    def normalize_face(self, raw: torch.Tensor) -> torch.Tensor:
        """Apply the canonical FaceFeatureV2 z-score normalization."""
        return canonicalize(raw, self.face_mean, self.face_std)

    def extract_face_features(
        self,
        image_input: Union[str, Path, np.ndarray],
    ) -> tuple:
        """Extract and fuse facial features (ArcFace 512 + FaceMesh 32 + Demographics 16 -> 560-D) from an image.

        Args:
            image_input: File path to image or BGR numpy array.

        Returns:
            Tuple of (e_f, gender, age, e_geo):
                e_f: Fused 560-D face representation of shape (1, 560) on self.device.
                gender: Detected biological sex (1 = Male, 0 = Female).
                age: Estimated chronological age in years.
                e_geo: Craniofacial morphology vector of shape (32,).
        """
        import cv2
        from voix.data.face_extractor import (
            ArcFaceExtractor,
            FaceMeshExtractor,
            crop_face_bbox,
        )
        from voix.data.morphology import compute_craniofacial_ratios
        from voix.data.demographics import SoftDemographicEstimator

        if self._arcface is None:
            # Use CPUExecutionProvider for ArcFace on budget GPUs to preserve VRAM for vocoder
            use_gpu_arc = (
                self.device.type == "cuda"
                and self.hardware.onnx_execution_provider == "CUDAExecutionProvider"
            )
            self._arcface = ArcFaceExtractor(
                device_id=0 if use_gpu_arc else -1,
                cache_dir=str(project_path("checkpoints")),
            )
        if self._facemesh is None:
            task_path = str(project_path("checkpoints", "mediapipe", "face_landmarker.task"))
            self._facemesh = FaceMeshExtractor(
                model_path=task_path if os.path.exists(task_path) else None,
            )
        if self._demog is None:
            self._demog = SoftDemographicEstimator()

        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input))
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image at {image_input}")
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input
        else:
            raise TypeError("image_input must be a file path or numpy array")

        # 1. ArcFace 512-D identity and demographic posteriors
        e_id, gender, age, bbox = self._arcface.extract_full_with_bbox(img_bgr)
        if e_id is None:
            raise ValueError(f"No face detected in image: {image_input}")

        # 2. FaceMesh 32-D morphology on the same bbox crop as the corpus
        # extractor. Running the mesh on the full frame can pick a different
        # person when the image contains more than one face.
        face_crop = crop_face_bbox(img_bgr, bbox) if bbox is not None else img_bgr
        img_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        landmarks = self._facemesh.extract(img_rgb)
        if landmarks is not None:
            e_geo = compute_craniofacial_ratios(landmarks)
        else:
            e_geo = np.zeros(32, dtype=np.float32)

        # 3. Soft Demographics 16-D with real age & gender posteriors.
        # The corpus extractor uses the selected face bbox aspect ratio; use the
        # same value here so image and HDF5 inputs share one contract.
        from voix.data.demographics import aspect_ratio_from_bbox

        aspect_ratio = (
            aspect_ratio_from_bbox(bbox) if bbox is not None else 1.35
        )
        e_demo = self._demog.estimate(
            e_id,
            gender=gender,
            age=age,
            aspect_ratio=aspect_ratio,
        )

        # 4. Canonical FaceFeatureV2 fusion — identical to the HDF5 corpus path.
        builder = self._ensure_feature_builder()
        e_f = builder.fuse(e_id, e_geo, e_demo)

        return e_f, int(gender) if gender is not None else 1, float(age) if age is not None else 30.0, e_geo

    @torch.no_grad()
    def generate(
        self,
        face_input: Union[str, np.ndarray, torch.Tensor],
        text: str = "Welcome to VOIX. This voice was synthesized directly from your facial biometrics.",
        num_voices: int = 3,
        temperature: float = 1.0,
        watermark: Optional[bool] = None,
        gender: Optional[int] = None,
        age: Optional[float] = None,
        speaker_embedding: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        face_input_is_normalized: bool = False,
        selection: Optional[str] = None,
        loudness_lufs: Optional[float] = None,
        prosody_bias_strength: Optional[float] = None,
        target_f0: Optional[float] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Generate K diverse candidate voice waveforms for a single face representation.

        Args:
            face_input: 560-D *raw fused* face vector (torch.Tensor, np.ndarray),
                a face image path, or a demographic preset ID.
            face_input_is_normalized: Set True only when the tensor/array has
                already been normalized with the canonical FaceFeatureV2 scaler.
            text: Text prompt to synthesize.
            num_voices: Number of diverse voice candidates to generate (K).
            temperature: Sampling diversity temperature.
            watermark: Explicit flag to enable/disable AudioSeal watermarking.
            selection: Optional candidate-selection strategy.  ``"diverse"``
                samples a larger pool and returns one central mode plus the
                most dissimilar alternatives; ``None`` keeps the historical
                independent sampling.
            loudness_lufs: Optional integrated-loudness target override.
                Defaults to ``inference.loudness_target_lufs``.
            prosody_bias_strength: Optional gender/age residual override.
                Defaults to ``inference.prosody_bias_strength`` (0 disables it).
            target_f0: Optional absolute median F0.  Presets pass their declared
                ``pitch_target_hz`` so the metadata matches the audio.

        Returns:
            List of dicts containing voice waveforms, speaker embeddings, and metadata.
        """
        if selection not in (None, "diverse"):
            raise ValueError(
                f"selection must be None or 'diverse', got {selection!r}"
            )
        if watermark is None:
            watermark = self.enable_watermarking

        _notify(progress_callback, "Preparing face representation...")

        # Det gender/age defaults (set when face features are extracted)
        _det_gender = None
        _det_age = None
        _preset_target_f0: Optional[float] = None

        # Process face input into the canonical 560-D normalized tensor.
        # All tensors/arrays are interpreted as *raw fused* FaceFeatureV2 vectors
        # unless the caller explicitly marks them as already normalized.
        raw_face: torch.Tensor
        if isinstance(face_input, (str, Path)):
            str_path = str(face_input)
            if not os.path.exists(str_path) and not Path(str_path).is_file():
                # String corresponds to a demographic preset ID.
                try:
                    preset = self.get_demographic_preset(str_path)
                except KeyError as exc:
                    raise FileNotFoundError(f"Image file or preset not found: {str_path}") from exc
                raw_face = preset.embedding.to(self.device).float()
                if gender is None: gender = preset.gender
                if age is None: age = preset.age
                _preset_target_f0 = float(preset.pitch_target_hz)
            else:
                raw_face, _det_gender, _det_age, _ = self.extract_face_features(
                    str_path
                )
                if gender is None: gender = _det_gender
                if age is None: age = _det_age
            face_input_is_normalized = False
        elif isinstance(face_input, np.ndarray) and face_input.ndim == 3:
            raw_face, _det_gender, _det_age, _ = self.extract_face_features(
                face_input
            )
            if gender is None: gender = _det_gender
            if age is None: age = _det_age
            face_input_is_normalized = False
        elif isinstance(face_input, (np.ndarray, torch.Tensor)):
            raw_face = torch.as_tensor(face_input, dtype=torch.float32, device=self.device)
            if raw_face.dim() == 1:
                raw_face = raw_face.unsqueeze(0)
            if raw_face.ndim != 2 or raw_face.shape[-1] != FACE_DIM:
                raise ValueError(
                    f"face_input must have shape (B, {FACE_DIM}) or be an image path; "
                    f"got {tuple(raw_face.shape)}"
                )
        else:
            raise TypeError("face_input must be an image path, preset ID, 560-D tensor, or numpy array")

        if face_input_is_normalized:
            e_f = raw_face.to(self.device)
        else:
            e_f = self.normalize_face(raw_face.to(self.device))

        if target_f0 is None:
            target_f0 = _preset_target_f0
        _gender = int(gender) if gender is not None else 1
        _age = float(age) if age is not None else 30.0
        effective_loudness = (
            self._loudness_lufs if loudness_lufs is None else float(loudness_lufs)
        )
        effective_prosody_bias = (
            self._prosody_bias_strength
            if prosody_bias_strength is None
            else float(prosody_bias_strength)
        )

        # Map 560-D fused face -> 192-D ECAPA-space embedding via CFVN
        with torch.no_grad():
            e_f_voice = self.cfvn(e_f, normalize=True)  # (1, 192)

        _notify(progress_callback, "Face identity mapped to voice embedding.")

        if speaker_embedding is not None:
            # Use explicit fixed speaker embedding (e.g. Primary candidate identity)
            spk_t = speaker_embedding.to(self.device).float()
            if spk_t.dim() == 1:
                spk_t = spk_t.unsqueeze(0)
            if spk_t.shape[0] < num_voices:
                spk_t = spk_t.repeat(num_voices, 1)
            e_s_candidates_norm = F.normalize(spk_t, dim=-1)
        elif temperature <= 0.001:
            # Deterministic mode: prior mean mode without stochastic noise
            mu_prior, _ = self.cvae.prior_net(e_f_voice)
            e_s_base = self.cvae.decoder(mu_prior)
            e_s_candidates_norm = F.normalize(e_s_base, dim=-1)
            if e_s_candidates_norm.shape[0] < num_voices:
                e_s_candidates_norm = e_s_candidates_norm.repeat(num_voices, 1)
        else:
            if seed is not None:
                torch.manual_seed(seed)
            if selection == "diverse":
                # Sample a wider pool, then keep the central mode plus the
                # most dissimilar alternatives.  Independent K-sample draws
                # can collapse to near-duplicates (ECAPA cosine 0.939 in the
                # 15-asset demo), which defeats one-to-many generation.
                pool_size = max(num_voices * 3, 8)
                pool = self.cvae.sample_voices(
                    e_f_voice,
                    num_samples=pool_size,
                    temperature=temperature,
                )
                mu_prior, _ = self.cvae.prior_net(e_f_voice)
                primary_mode = self.cvae.decoder(mu_prior)
                e_s_candidates = select_diverse_embeddings(
                    pool,
                    num_voices,
                    reference=primary_mode,
                )
            else:
                e_s_candidates = self.cvae.sample_voices(
                    e_f_voice,
                    num_samples=num_voices,
                    temperature=temperature,
                )
            e_s_candidates_norm = F.normalize(e_s_candidates, dim=-1)

        e_s_candidates_raw = e_s_candidates_norm

        results = []

        # Staged Memory Isolation: Release visual extractors to free VRAM before vocoding
        if self.hardware.pipeline_mode == "staged_memory_isolated":
            self._arcface = None
            self._facemesh = None
            self._demog = None
            self._fusion = None
            free_memory(self.device)

        # 2. For each candidate voice, project style and synthesize speech
        _inf = self._inf_cfg
        # null/absent -> the detected hardware profile decides; a fixed YAML
        # value previously overrode the CPU and budget-GPU profiles.
        diffusion_steps = _inf.get("diffusion_steps") or self.hardware.diffusion_steps

        for k in range(num_voices):
            if self.hardware.torch_empty_cache_per_sample:
                free_memory(self.device)

            _notify(
                progress_callback,
                f"Synthesizing candidate {k + 1}/{num_voices}...",
            )

            e_s_k = e_s_candidates_norm[k].unsqueeze(0)
            e_s_raw_k = e_s_candidates_raw[k]

            # Dual-Head Style Adapter projection (192-D -> 256-D [timbre | prosody])
            s_hat_k = self.adapter(e_s_raw_k.unsqueeze(0))

            # Serving calibration: translate the face-derived style onto the
            # real-speech manifold for its gender, then optionally clamp the
            # norm to the real-style p95.  Uncalibrated styles produced audible
            # 8-12 kHz hiss and occasional unstable multi-second babble.
            style_gender = gender_for_code(_gender)
            calibration_info: Dict[str, Any] = {
                "enabled": self.style_calibration is not None,
                "gender": style_gender,
                "translated": False,
                "norm_guard": None,
                "style_norm": None,
            }
            if self.style_calibration is not None:
                s_hat_k = apply_translation(
                    s_hat_k,
                    self.style_calibration,
                    style_gender,
                    alpha=self._style_calibration_alpha,
                )
                calibration_info["translated"] = True
                cap = self.style_norm_caps.get(style_gender)
                if self._style_norm_guard and cap is not None:
                    s_hat_k, guard_info = cap_style_norm(s_hat_k, cap)
                    calibration_info["norm_guard"] = guard_info
            calibration_info["style_norm"] = float(
                torch.linalg.vector_norm(s_hat_k).item()
            )

            final_duration = _inf.get("duration_scale", 1.0)
            final_beta = float(np.clip(_inf.get("beta", 0.22), 0.10, 0.90))
            eff_alpha = _inf.get("alpha", 0.18)

            waveform = self.tts.synthesize(
                text=text,
                style=s_hat_k,
                gender=_gender,
                age=_age,
                beta=final_beta,
                alpha=eff_alpha,
                duration_scale=final_duration,
                diffusion_steps=diffusion_steps,
                loudness_lufs=effective_loudness,
                target_f0=target_f0,
                prosody_bias_strength=effective_prosody_bias,
            )

            _notify(
                progress_callback,
                f"Candidate {k + 1}/{num_voices} synthesized.",
            )
            is_wm = False
            wm_status = "disabled"
            if watermark:
                _notify(
                    progress_callback,
                    f"Embedding AudioSeal watermark for candidate "
                    f"{k + 1}/{num_voices}...",
                )
                wm = self._ensure_watermarker()
                try:
                    waveform = wm.embed(waveform)
                except Exception as exc:
                    raise RuntimeError(
                        "[VoixPipeline] Watermarking was requested but failed. "
                        "Refusing to return an unwatermarked waveform while "
                        f"reporting success. Original error: {type(exc).__name__}: {exc}"
                    ) from exc
                is_wm = True
                wm_status = "embedded"

            results.append({
                "voice_index": k + 1,
                "waveform": waveform.cpu(),
                "sample_rate": self.tts.sample_rate,
                "speaker_embedding": e_s_raw_k.cpu(),
                "style_embedding": s_hat_k.squeeze(0).cpu(),
                "is_watermarked": is_wm,
                "watermark_status": wm_status,
                "backend": self.tts.backend_name,
                "style_calibration": calibration_info,
                "provenance": self.provenance,
            })

        self.provenance["runtime"]["backend"] = self.tts.backend_name
        _notify(progress_callback, "Synthesis complete.")
        logger.info(
            "synthesized %d candidate(s): backend=%s schema=%s",
            len(results),
            self.tts.backend_name,
            SCHEMA_VERSION,
        )
        return results

    def list_demographic_presets(self) -> List[Dict[str, Any]]:
        """Return list of available reference demographic presets."""
        from voix.data.presets import list_demographic_presets
        return list_demographic_presets()

    def get_demographic_preset(self, preset_id: str):
        """Retrieve a specific demographic preset by ID."""
        from voix.data.presets import get_demographic_preset
        return get_demographic_preset(preset_id)

    def generate_from_preset(
        self,
        preset_id: str,
        text: str = "Welcome to VOIX. This voice was synthesized directly from your facial biometrics.",
        num_voices: int = 3,
        temperature: float = 1.0,
        watermark: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Synthesize candidate voices directly from a demographic preset ID."""
        preset = self.get_demographic_preset(preset_id)
        return self.generate(
            face_input=preset.embedding,
            text=text,
            num_voices=num_voices,
            temperature=temperature,
            watermark=watermark,
            gender=preset.gender,
            age=preset.age,
            target_f0=float(preset.pitch_target_hz),
        )

    def save_audio(
        self,
        results: List[Dict[str, Any]],
        output_dir: str = str(project_path("artifacts", "samples")),
        prefix: str = "voice",
    ) -> List[str]:
        """Save generated candidate waveforms to disk as 24 kHz WAV files."""
        os.makedirs(output_dir, exist_ok=True)
        saved_paths = []
        for item in results:
            idx = item["voice_index"]
            waveform = item["waveform"]
            if isinstance(waveform, torch.Tensor):
                wav = waveform.detach().cpu().squeeze().numpy()
            else:
                wav = np.asarray(waveform).squeeze()
            sr = item["sample_rate"]
            path = os.path.join(output_dir, f"{prefix}_{idx}.wav")
            sf.write(path, wav, sr)
            saved_paths.append(path)
        return saved_paths
