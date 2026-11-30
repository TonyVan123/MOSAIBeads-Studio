"""Search bounded conversion settings and return Pareto-optimal patterns."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import cv2

from ..core.metrics import PatternMetrics, PatternReference, evaluate_against_reference
from ..core.pipeline import BeadPattern, ConvertConfig, ImageSource, PreparedImage, convert_prepared_image, resolve_preset
from ..core.preprocess import load_image_rgba
from ..palettes import _PALETTE_IDS
from .vision_scorer import VisionScorer


TUNABLE_FIELDS = (
    "palette_id", "target_width", "max_colors", "image_type", "bg_mode",
    "lambda_dpid", "edge_crispness", "face_protect", "cleanup_strength",
    "saturation", "contrast", "dithering", "dither_strength",
)


@dataclass
class Candidate:
    pattern: BeadPattern
    metrics: PatternMetrics

    @property
    def craft_score(self) -> float:
        # Larger patterns take longer to assemble even at the same orphan
        # rate and palette complexity. Use a fixed 48×48 bead workload scale
        # so scores remain comparable across widths and tuning runs.
        workload = 100 / (1 + self.metrics.total_beads / (48 * 48))
        return float(0.65 * self.metrics.craftability_score + 0.35 * workload)

    @property
    def balance_score(self) -> float:
        fidelity = self.metrics.fidelity_score
        craft = self.craft_score
        return float(2 * fidelity * craft / (fidelity + craft))


@dataclass
class TuningResult:
    baseline: Candidate
    recommendations: dict[str, Candidate]
    coarse_count: int
    final_count: int
    frontier_size: int


def _options(config: ConvertConfig) -> dict[str, Sequence]:
    width = config.target_width
    cap = config.max_colors or 32
    return {
        "palette_id": _PALETTE_IDS if not (config.mard_kit_size or config.include_codes is not None or config.exclude_codes) else (),
        "target_width": (max(16, int(width * 0.78)), min(128, int(width * 1.28))),
        "max_colors": (max(4, cap // 2), min(64, cap + 10)),
        "image_type": ("auto", "portrait", "pet", "anime", "landscape", "logo"),
        "bg_mode": ("keep", "floodfill", "remove_bg"),
        "lambda_dpid": (0.18, 0.8),
        "edge_crispness": (0.1, 0.85),
        "face_protect": (False, True),
        "cleanup_strength": (0.15, 0.8),
        "saturation": (0.88, 1.18),
        "contrast": (0.9, 1.14),
        "dithering": ("none", "bayer", "floyd_steinberg"),
        "dither_strength": (0.08, 0.25),
    }


def _effective(config: ConvertConfig, field: str):
    value = getattr(config, field)
    if value is not None:
        return value
    if field == "face_protect":
        return config.image_type in ("auto", "portrait")
    return resolve_preset(config.image_type).get(field)


def _variant(base: ConvertConfig, seed: ConvertConfig, locked: frozenset[str], edits: dict) -> ConvertConfig:
    config = replace(seed, **{field: value for field, value in edits.items() if field not in locked})
    # A locked value inherited from a preset must stay the same even when the
    # search changes image type. Retain None whenever the preset still agrees.
    overrides = {}
    for field in locked:
        if _effective(config, field) != _effective(base, field):
            overrides[field] = _effective(base, field)
    return replace(config, **overrides)


def pareto_frontier(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Keep patterns for which no evaluated alternative improves both objectives."""
    eligible = [candidate for candidate in candidates if candidate.metrics.total_beads] or candidates
    result = []
    best_craftability = float("-inf")
    for candidate in sorted(
        eligible, key=lambda item: (-item.metrics.fidelity_score, -item.craft_score)
    ):
        if candidate.craft_score > best_craftability:
            result.append(candidate)
            best_craftability = candidate.craft_score
    return result


def _recommend(frontier: Sequence[Candidate]) -> dict[str, Candidate]:
    return {
        "fidelity": frontier[0],
        "balanced": max(frontier, key=lambda item: item.balance_score),
        "craftability": frontier[-1],
    }


def tune_image(
    source: ImageSource,
    config: ConvertConfig | None = None,
    *,
    locked_fields: Iterable[str] = (),
    scorer: VisionScorer | None = None,
) -> TuningResult:
    """Screen independent changes and then re-evaluate promising combinations."""
    base = config or ConvertConfig()
    locked = frozenset(locked_fields)
    unknown = locked.difference(TUNABLE_FIELDS)
    if unknown:
        raise ValueError(f"Unknown tuning locks: {', '.join(sorted(unknown))}")
    rgba = load_image_rgba(source)
    height, width = rgba.shape[:2]
    if not 1 <= base.target_width <= 128 or (base.target_height is not None and not 1 <= base.target_height <= 256):
        raise ValueError("Tuning supports widths from 1 to 128 and explicit heights from 1 to 256 beads")
    widths = (base.target_width,) if "target_width" in locked else (base.target_width, *_options(base)["target_width"])
    if base.target_height is None and height / width * max(widths) > 256:
        raise ValueError("Image is too tall for tuning at this width. Reduce the width or crop the source image.")
    if height * width > 16_000_000:
        raise ValueError("Tuning supports source images up to 16 megapixels")
    coarse = rgba
    if max(height, width) > 320:
        scale = 320 / max(height, width)
        coarse = cv2.resize(rgba, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)

    probe_image = PreparedImage(coarse)
    probe_reference = PatternReference(coarse, base.bg_color)
    final_image = probe_image if coarse is rgba else PreparedImage(rgba)
    final_reference = probe_reference if coarse is rgba else PatternReference(rgba, base.bg_color)

    def add(collection: list[Candidate], image: PreparedImage, reference: PatternReference, candidate_config: ConvertConfig) -> None:
        if any(item.pattern.config == candidate_config for item in collection):
            return
        pattern = convert_prepared_image(image, candidate_config)
        collection.append(Candidate(pattern, evaluate_against_reference(reference, pattern)))

    probes: list[Candidate] = []
    add(probes, probe_image, probe_reference, base)
    for field, values in _options(base).items():
        if field in locked:
            continue
        for value in values:
            if value == _effective(base, field):
                continue
            edits = {field: value}
            if field == "dithering" and value != "none" and not _effective(base, "dither_strength"):
                edits["dither_strength"] = 0.15
            if field == "dither_strength" and _effective(base, "dithering") == "none":
                edits["dithering"] = "bayer"
            add(probes, probe_image, probe_reference, _variant(base, base, locked, edits))

    leaders = list(_recommend(pareto_frontier(probes)).values())
    ranked = sorted(probes, key=lambda item: item.balance_score, reverse=True)
    finalist_configs = [base]
    for item in (*leaders, *ranked):
        if item.pattern.config not in finalist_configs:
            finalist_configs.append(item.pattern.config)
        if len(finalist_configs) >= 6:
            break

    full = []
    for trial in finalist_configs:
        reuse = next((item for item in probes if item.pattern.config == trial), None) if coarse is rgba else None
        if reuse is None:
            add(full, final_image, final_reference, trial)
        else:
            full.append(reuse)
    for seed in leaders:
        for partner in ranked[:3]:
            changes = {
                field: getattr(partner.pattern.config, field) for field in TUNABLE_FIELDS
                if getattr(seed.pattern.config, field) == getattr(base, field)
                and getattr(partner.pattern.config, field) != getattr(base, field)
            }
            if changes:
                add(full, final_image, final_reference, _variant(base, seed.pattern.config, locked, changes))

    if scorer is not None and scorer.enabled:
        enhanced = []
        for item in full:
            metrics = evaluate_against_reference(final_reference, item.pattern, ai_scorer=scorer)
            enhanced.append(Candidate(item.pattern, metrics))
            if not scorer.enabled:
                break
        # Keep candidates comparable if a model fails midway through inference.
        if scorer.enabled:
            full = enhanced
    frontier = pareto_frontier(full)
    return TuningResult(full[0], _recommend(frontier), len(probes), len(full), len(frontier))
