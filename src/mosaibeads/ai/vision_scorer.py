"""Load optional visual metrics from local weights when explicitly selected."""

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from math import exp, isfinite
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps


VisionEngine = Literal["math", "auto", "lpips", "dinov2", "openclip"]
ImagePairScorer = Callable[[NDArray[np.uint8], NDArray[np.uint8]], float]
_LOG = logging.getLogger(__name__)
_AUTO_ENGINES = ("lpips", "dinov2", "openclip")


@dataclass
class VisionStatus:
    requested: VisionEngine
    engine: str = "math"
    device: str = "cpu"
    reason: str | None = None


class VisionScorer:
    def __init__(self, status: VisionStatus, score: ImagePairScorer | None = None):
        self.status = status
        self._score = score

    @property
    def enabled(self) -> bool:
        return self._score is not None

    def __call__(self, reference: NDArray[np.uint8], preview: NDArray[np.uint8]) -> float:
        if self._score is not None:
            try:
                score = self._score(reference, preview)
                if isfinite(score):
                    return score
                raise ValueError("Invalid visual similarity score")
            except Exception as error:
                _LOG.warning("Visual scorer %s failed: %s", self.status.engine, type(error).__name__)
                self.status = VisionStatus(self.status.requested, reason="inference_failed")
                self._score = None
        # Callers discard AI-adjusted scores and keep their mathematical values
        # if any comparison makes the scorer unavailable.
        return 0.0


def _square(image: NDArray[np.uint8]) -> Image.Image:
    side = max(image.shape[:2])
    canvas = ImageOps.pad(Image.fromarray(image), (side, side), color=(127, 127, 127))
    return canvas


def _cosine_score(torch, features) -> float:
    similarity = float(torch.nn.functional.cosine_similarity(features[0:1], features[1:2]).item())
    return 100 * float(np.clip(similarity, 0, 1))


@lru_cache(maxsize=4)
def _load_model(engine: str, location: str, quick_gelu: bool = False) -> tuple[str, ImagePairScorer]:
    torch = import_module("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if engine == "lpips":
        torchvision = import_module("torchvision")
        weights = torchvision.models.SqueezeNet1_1_Weights.DEFAULT
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        lpips = import_module("lpips")
        model = lpips.LPIPS(net="squeeze", verbose=False).to(device).eval()

        def lpips_score(first, second):
            # SqueezeNet's pooling requires a minimum input size; padding
            # retains the entire image and preserves a shared reference frame.
            def tensor(image):
                pixels = np.array(_square(image).resize((224, 224), Image.Resampling.BILINEAR))
                return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1

            with torch.inference_mode():
                distance = float(model(tensor(first), tensor(second)).item())
            return 100 * exp(-max(0, distance)) if isfinite(distance) else distance

        return device, lpips_score

    if engine == "dinov2":
        transformers = import_module("transformers")
        processor = transformers.AutoImageProcessor.from_pretrained(location, local_files_only=True)
        model = transformers.AutoModel.from_pretrained(location, local_files_only=True).to(device).eval()

        def dino_score(first, second):
            inputs = processor(images=[_square(first), _square(second)], return_tensors="pt").to(device)
            with torch.inference_mode():
                features = model(**inputs).last_hidden_state[:, 0]
            return _cosine_score(torch, features)

        return device, dino_score

    if not location or not Path(location).is_file():
        raise FileNotFoundError("OpenCLIP local checkpoint")
    open_clip = import_module("open_clip")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=location, device=device, force_quick_gelu=quick_gelu
    )
    model.eval()

    def clip_score(first, second):
        batch = torch.stack([preprocess(_square(first)), preprocess(_square(second))]).to(device)
        with torch.inference_mode():
            features = model.encode_image(batch)
        return _cosine_score(torch, features)

    return device, clip_score


def create_vision_scorer(requested: VisionEngine) -> VisionScorer:
    """Return a scorer and effective engine status, without fetching weights."""
    if requested == "math":
        return VisionScorer(VisionStatus(requested))
    reason = "not_installed"
    for engine in _AUTO_ENGINES if requested == "auto" else (requested,):
        location = {
            "lpips": os.environ.get("TORCH_HOME", ""),
            "dinov2": os.environ.get("MOSAIBEADS_DINOV2_PATH", "facebook/dinov2-small"),
            "openclip": os.environ.get("MOSAIBEADS_OPENCLIP_WEIGHTS", ""),
        }[engine]
        try:
            quick_gelu = engine == "openclip" and os.environ.get("MOSAIBEADS_OPENCLIP_QUICK_GELU") == "1"
            device, score = _load_model(engine, location, quick_gelu)
            return VisionScorer(VisionStatus(requested, engine, device), score)
        except ImportError:
            continue
        except (OSError, ValueError):
            reason = "weights_unavailable"
        except Exception as error:
            _LOG.warning("Could not initialize visual scorer %s: %s", engine, type(error).__name__)
            reason = "initialization_failed"
    return VisionScorer(VisionStatus(requested, reason=reason))
