"""
Inference Pipeline for Deepfake & AI-Generated Image Detection
Unified Dual-CNN Ensemble combining:
1. Pretrained Native-Resolution ConvNeXt-Tiny CNN (mkk1135/ai-image-detector)
2. Local Keras EfficientNetV2B0 CNN (Modern AI + DF40 checkpoint)
"""

from pathlib import Path
from typing import Union, Dict, Any, Optional, List
import io
import numpy as np
from PIL import Image

from src.config import (
    BEST_MODEL_PATH,
    FINAL_MODEL_PATH,
    HF_CNN_MODEL_ID,
    HF_CNN_MAX_SIDE,
    ENSEMBLE_WEIGHT_CONVNEXT,
    ENSEMBLE_WEIGHT_EFFICIENTNET,
    DEFAULT_BACKEND,
    DEFAULT_THRESHOLD,
    PREDICTION_DISCLAIMER,
)
from src.preprocessing import validate_image_file, preprocess_image_for_inference

_FAKE_LABEL_KEYWORDS = ("ai", "fake", "deepfake", "synthetic", "artificial", "generated")
_REAL_LABEL_KEYWORDS = ("hum", "human", "real", "natural", "authentic")


class DeepfakePredictor:
    """
    Inference manager for deepfake and AI-generated image detection.
    By default loads the merged Dual-CNN Ensemble combining the pretrained native-resolution
    ConvNeXt-Tiny CNN and the local Keras EfficientNetV2B0 CNN checkpoint.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        backend: Optional[str] = None,
        hf_model_id: str = HF_CNN_MODEL_ID,
    ):
        # Honor explicit model_path strictly as local_keras backend for backward compatibility
        if model_path is not None:
            self.backend = "local_keras"
        else:
            self.backend = backend or DEFAULT_BACKEND

        self.hf_model_id = hf_model_id
        self.model_path = (
            self._resolve_model_path(model_path)
            if self.backend in ("local_keras", "ensemble")
            else None
        )
        # Local Keras model handle
        self.model = None
        # Pretrained ConvNeXt-Tiny handles (used directly in pretrained_cnn and ensemble modes)
        self.hf_model = None
        self.processor = None
        self._hf_fake_indices: List[int] = []
        self._hf_real_indices: List[int] = []
        self._load_error: Optional[str] = None
        self._keras_load_error: Optional[str] = None
        self._hf_load_error: Optional[str] = None
        self._loaded_mtime: float = 0.0
        self._attempt_load()

    def _resolve_model_path(self, explicit_path: Optional[Union[str, Path]]) -> Optional[Path]:
        """Resolves local Keras model path."""
        if explicit_path is not None:
            return Path(explicit_path)

        if BEST_MODEL_PATH.exists():
            return BEST_MODEL_PATH
        if FINAL_MODEL_PATH.exists():
            return FINAL_MODEL_PATH

        return None

    def _resolve_hf_label_indices(self, hf_model=None) -> None:
        """Maps Hugging Face model id2label entries to fake/real class indices."""
        target = hf_model if hf_model is not None else (self.hf_model or self.model)
        id2label = getattr(target.config, "id2label", {}) or {}
        fake_indices: List[int] = []
        real_indices: List[int] = []

        for idx, raw_label in id2label.items():
            idx_int = int(idx)
            label = str(raw_label).strip().lower()
            if any(k in label for k in _FAKE_LABEL_KEYWORDS):
                fake_indices.append(idx_int)
            elif any(k in label for k in _REAL_LABEL_KEYWORDS):
                real_indices.append(idx_int)

        if not fake_indices or not real_indices:
            raise ValueError(
                f"Could not map model id2label={id2label} to fake/real classes."
            )

        self._hf_fake_indices = fake_indices
        self._hf_real_indices = real_indices

    def _load_hf_model(self) -> bool:
        """Loads the pretrained native-resolution ConvNeXt-Tiny CNN model."""
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.processor = AutoImageProcessor.from_pretrained(self.hf_model_id)
            self.hf_model = AutoModelForImageClassification.from_pretrained(self.hf_model_id)
            self.hf_model.eval()
            self._resolve_hf_label_indices(self.hf_model)
            self._hf_load_error = None
            return True
        except Exception as e:
            self._hf_load_error = (
                f"Failed to load pretrained CNN '{self.hf_model_id}': {str(e)}"
            )
            self.hf_model = None
            self.processor = None
            return False

    def _load_keras_model(self) -> bool:
        """Loads the local Keras EfficientNetV2B0 CNN checkpoint."""
        self.model_path = self._resolve_model_path(self.model_path)
        if not self.model_path or not self.model_path.exists():
            self._keras_load_error = (
                f"Model file not found. Checked: {BEST_MODEL_PATH} and {FINAL_MODEL_PATH}. "
                "Please train a model using `python train.py` first."
            )
            self.model = None
            return False

        try:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(str(self.model_path))
            self._loaded_mtime = self.model_path.stat().st_mtime
            self._keras_load_error = None
            return True
        except Exception as e:
            self._keras_load_error = f"Failed to load model from {self.model_path}: {str(e)}"
            self.model = None
            return False

    def _attempt_load(self) -> bool:
        """Attempts to load the configured backend model(s) into memory."""
        backend = getattr(self, "backend", "local_keras")

        if backend == "ensemble":
            hf_ok = self._load_hf_model()
            keras_ok = self._load_keras_model()
            errors = [err for err in (self._hf_load_error, self._keras_load_error) if err]
            self._load_error = " | ".join(errors) if (not hf_ok and not keras_ok) else None
            return hf_ok or keras_ok

        if backend == "pretrained_cnn":
            ok = self._load_hf_model()
            if ok:
                self.model = self.hf_model
                self._load_error = None
            else:
                self.model = None
                self._load_error = self._hf_load_error
            return ok

        # Local Keras backend
        ok = self._load_keras_model()
        self._load_error = self._keras_load_error
        return ok

    @property
    def is_ready(self) -> bool:
        """True if model(s) are loaded and ready for inference."""
        backend = getattr(self, "backend", "local_keras")
        if backend == "ensemble":
            hf_ready = self.hf_model is not None and self.processor is not None
            keras_ready = self.model is not None
            return hf_ready or keras_ready
        if backend == "pretrained_cnn":
            return (self.hf_model is not None or self.model is not None) and self.processor is not None
        return self.model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def model_display_name(self) -> str:
        """Human-readable identifier for the active model."""
        backend = getattr(self, "backend", "local_keras")
        if backend == "ensemble":
            return "Dual-CNN Ensemble (ConvNeXt-Tiny + EfficientNetV2B0)"
        if backend == "pretrained_cnn":
            return getattr(self, "hf_model_id", HF_CNN_MODEL_ID)
        if self.model_path:
            return Path(str(self.model_path)).name
        return "local_keras"

    def reload(self) -> bool:
        """Manually forces a model reload."""
        backend = getattr(self, "backend", "local_keras")
        if backend in ("local_keras", "ensemble"):
            self.model_path = self._resolve_model_path(self.model_path)
        return self._attempt_load()

    def _prepare_pil_image(
        self, image_input: Union[str, Path, bytes, io.BytesIO, Image.Image]
    ):
        """Validates and converts input into an RGB PIL Image plus metadata."""
        if isinstance(image_input, Image.Image):
            img = image_input.convert("RGB") if image_input.mode != "RGB" else image_input
        else:
            is_valid, msg, img = validate_image_file(image_input)
            if not is_valid or img is None:
                raise ValueError(f"Image preprocessing failed: {msg}")

        metadata = {
            "original_width": img.width,
            "original_height": img.height,
            "mode": img.mode,
            "target_size": (224, 224),
        }
        return img, metadata

    def _predict_hf_cnn(self, pil_img: Image.Image, metadata: Dict[str, Any]) -> tuple:
        """Runs native-resolution ConvNeXt-Tiny inference and returns (fake_score, real_score)."""
        import torch

        infer_img = pil_img
        if infer_img.width > HF_CNN_MAX_SIDE or infer_img.height > HF_CNN_MAX_SIDE:
            crop_w = min(infer_img.width, HF_CNN_MAX_SIDE)
            crop_h = min(infer_img.height, HF_CNN_MAX_SIDE)
            left = (infer_img.width - crop_w) // 2
            top = (infer_img.height - crop_h) // 2
            infer_img = infer_img.crop((left, top, left + crop_w, top + crop_h))
            metadata["center_cropped_to"] = (crop_w, crop_h)

        metadata["convnext_input_size"] = (infer_img.width, infer_img.height)
        hf_mdl = self.hf_model or self.model
        inputs = self.processor(images=infer_img, return_tensors="pt")
        with torch.no_grad():
            logits = hf_mdl(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)[0].cpu().numpy()

        raw_fake = float(sum(probs[i] for i in self._hf_fake_indices))
        raw_real = float(sum(probs[i] for i in self._hf_real_indices))
        total = raw_fake + raw_real
        if total > 0:
            fake_score = raw_fake / total
            real_score = raw_real / total
        else:
            fake_score, real_score = 0.5, 0.5

        real_score = max(0.0, min(1.0, real_score))
        fake_score = max(0.0, min(1.0, 1.0 - real_score))
        return fake_score, real_score

    def _predict_keras_cnn(self, image_input) -> tuple:
        """Runs local Keras EfficientNetV2B0 inference and returns (fake_score, real_score, metadata)."""
        tensor_batch, metadata = preprocess_image_for_inference(image_input)
        # Sigmoid output in [0.0, 1.0] corresponds to Real class (index 1)
        raw_prediction = self.model.predict(tensor_batch, verbose=0)
        real_score = float(raw_prediction[0][0])
        real_score = max(0.0, min(1.0, real_score))
        fake_score = 1.0 - real_score
        return fake_score, real_score, metadata

    def predict(
        self,
        image_input: Union[str, Path, bytes, io.BytesIO, Image.Image],
        threshold: float = DEFAULT_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        Runs inference on a single image using the merged Dual-CNN Ensemble (default)
        or an explicitly requested single backend.
        """
        backend = getattr(self, "backend", "local_keras")

        # Auto-reload local Keras model if updated on disk
        if backend in ("local_keras", "ensemble") and self.model_path and self.model_path.exists():
            current_mtime = self.model_path.stat().st_mtime
            if current_mtime > getattr(self, "_loaded_mtime", 0):
                self._load_keras_model()

        # Ensure model(s) available
        if not self.is_ready:
            if backend in ("local_keras", "ensemble"):
                self.model_path = self._resolve_model_path(self.model_path)
            if not self._attempt_load():
                return {
                    "status": "error",
                    "error": self._load_error or "Model is not loaded.",
                    "prediction": "UNKNOWN",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }

        model_breakdown: Dict[str, Any] = {}
        models_agree: Optional[bool] = None

        # Step 1 & 2: Preprocess + Forward Pass
        if backend == "ensemble":
            try:
                pil_img, metadata = self._prepare_pil_image(image_input)
            except Exception as e:
                return {
                    "status": "error",
                    "error": f"Image preprocessing failed: {str(e)}",
                    "prediction": "INVALID_IMAGE",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }

            weighted_fake = 0.0
            weight_sum = 0.0
            sub_verdicts: List[bool] = []

            if self.hf_model is not None and self.processor is not None:
                try:
                    c_fake, c_real = self._predict_hf_cnn(pil_img, metadata)
                    weighted_fake += ENSEMBLE_WEIGHT_CONVNEXT * c_fake
                    weight_sum += ENSEMBLE_WEIGHT_CONVNEXT
                    c_is_fake = c_fake >= threshold
                    sub_verdicts.append(c_is_fake)
                    model_breakdown["ConvNeXt-Tiny (Native-Res CNN)"] = {
                        "model_name": self.hf_model_id,
                        "fake_score": round(c_fake, 4),
                        "real_score": round(c_real, 4),
                        "fake_score_percent": round(c_fake * 100, 2),
                        "real_score_percent": round(c_real * 100, 2),
                        "weight": ENSEMBLE_WEIGHT_CONVNEXT,
                        "verdict": "LIKELY DEEPFAKE" if c_is_fake else "LIKELY REAL",
                    }
                except Exception as e:
                    metadata["convnext_error"] = str(e)

            if self.model is not None:
                try:
                    k_fake, k_real, k_meta = self._predict_keras_cnn(pil_img)
                    metadata["efficientnet_input_size"] = k_meta.get("target_size", (224, 224))
                    weighted_fake += ENSEMBLE_WEIGHT_EFFICIENTNET * k_fake
                    weight_sum += ENSEMBLE_WEIGHT_EFFICIENTNET
                    k_is_fake = k_fake >= threshold
                    sub_verdicts.append(k_is_fake)
                    model_breakdown["EfficientNetV2B0 (Modern AI + DF40 CNN)"] = {
                        "model_name": Path(str(self.model_path)).name if self.model_path else "best_model.keras",
                        "fake_score": round(k_fake, 4),
                        "real_score": round(k_real, 4),
                        "fake_score_percent": round(k_fake * 100, 2),
                        "real_score_percent": round(k_real * 100, 2),
                        "weight": ENSEMBLE_WEIGHT_EFFICIENTNET,
                        "verdict": "LIKELY DEEPFAKE" if k_is_fake else "LIKELY REAL",
                    }
                except Exception as e:
                    metadata["efficientnet_error"] = str(e)

            if weight_sum <= 0:
                return {
                    "status": "error",
                    "error": "Both CNN models failed during inference.",
                    "prediction": "INFERENCE_ERROR",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }

            fake_score = max(0.0, min(1.0, weighted_fake / weight_sum))
            real_score = max(0.0, min(1.0, 1.0 - fake_score))
            if len(sub_verdicts) == 2:
                models_agree = sub_verdicts[0] == sub_verdicts[1]

        elif backend == "pretrained_cnn":
            try:
                pil_img, metadata = self._prepare_pil_image(image_input)
            except Exception as e:
                return {
                    "status": "error",
                    "error": f"Image preprocessing failed: {str(e)}",
                    "prediction": "INVALID_IMAGE",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }

            try:
                fake_score, real_score = self._predict_hf_cnn(pil_img, metadata)
            except Exception as e:
                return {
                    "status": "error",
                    "error": f"Inference execution failed: {str(e)}",
                    "prediction": "INFERENCE_ERROR",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }
        else:
            # Local Keras EfficientNetV2B0 backend
            try:
                fake_score, real_score, metadata = self._predict_keras_cnn(image_input)
            except ValueError as e:
                return {
                    "status": "error",
                    "error": f"Image preprocessing failed: {str(e)}",
                    "prediction": "INVALID_IMAGE",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }
            except Exception as e:
                return {
                    "status": "error",
                    "error": f"Inference execution failed: {str(e)}",
                    "prediction": "INFERENCE_ERROR",
                    "fake_score": 0.0,
                    "real_score": 0.0,
                    "threshold": threshold,
                    "disclaimer": PREDICTION_DISCLAIMER,
                }

        # Step 3: Decision Boundary
        is_borderline = 0.35 <= fake_score <= 0.65

        if fake_score >= threshold:
            prediction_label = "LIKELY DEEPFAKE"
            dominant_class = "fake"
            confidence_score = fake_score
            margin = fake_score - threshold
            explanation = (
                f"The model detected synthetic generation artifacts, lighting inconsistencies, or unnatural textures. "
                f"The AI/fake score ({fake_score * 100:.2f}%) meets or exceeds the decision threshold "
                f"of {threshold * 100:.1f}% by {margin * 100:.2f}%."
            )
        else:
            prediction_label = "LIKELY REAL"
            dominant_class = "real"
            confidence_score = real_score
            margin = threshold - fake_score
            explanation = (
                f"The model found consistent photographic coherence, natural lighting, and realistic textures. "
                f"The real score ({real_score * 100:.2f}%) places this image's AI/fake score ({fake_score * 100:.2f}%) "
                f"{margin * 100:.2f}% below the synthetic threshold ({threshold * 100:.1f}%)."
            )

        if is_borderline:
            explanation += (
                " Note: This score falls in a borderline uncertainty zone (35%–65%), "
                "so treat the verdict with extra caution."
            )

        if models_agree is False:
            explanation += (
                " Note: The two CNN models disagreed on this image, "
                "so check the individual model scores below."
            )

        return {
            "status": "success",
            "prediction": prediction_label,
            "dominant_class": dominant_class,
            "fake_score": round(fake_score, 4),
            "real_score": round(real_score, 4),
            "fake_score_percent": round(fake_score * 100, 2),
            "real_score_percent": round(real_score * 100, 2),
            "confidence_percent": round(confidence_score * 100, 2),
            "is_borderline": is_borderline,
            "models_agree": models_agree,
            "model_breakdown": model_breakdown,
            "threshold": threshold,
            "threshold_percent": round(threshold * 100, 1),
            "explanation": explanation,
            "metadata": metadata,
            "disclaimer": PREDICTION_DISCLAIMER,
            "backend": backend,
            "model_name": self.model_display_name,
            "model_path": (
                f"{self.hf_model_id} + {Path(str(self.model_path)).name}"
                if backend == "ensemble" and self.model_path
                else (str(self.model_path) if self.model_path else self.hf_model_id)
            ),
        }
