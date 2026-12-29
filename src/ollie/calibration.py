"""Calibrate alert thresholds on labeled local WAVs without changing preferences."""

import hashlib
from pathlib import Path

from . import evaluation, personal, rules
from .filtering import AlertFilter
from .live import score_window
from .noise import AdaptiveNoise
from .preprocessing import RATE, read_clip
from .yamnet import PATCH, STRIDE, Yamnet

MAX_THRESHOLDS = 20
MAX_CLIPS = 500


def sweep(
    target: str,
    root: Path,
    thresholds: list[float] | None = None,
    *,
    use_personal: bool = False,
    mode: str | None = None,
    reduce_noise: bool = False,
    adaptive_noise: bool = False,
) -> dict:
    defaults = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95] if use_personal else [0.2, 0.35, 0.5, 0.65, 0.8]
    values = sorted(set(defaults if thresholds is None else thresholds))
    if not values or len(values) > MAX_THRESHOLDS:
        raise ValueError("Choose 1–20 distinct thresholds.")
    # Validate before loading the model.
    for value in values:
        rules.Rule(threshold=value, mode=mode or "balanced")
    if reduce_noise and adaptive_noise:
        raise ValueError("Choose only one noise reduction mode.")
    clips = evaluation._clips(root)
    if len(clips) > MAX_CLIPS:
        raise ValueError(f"Calibration supports up to {MAX_CLIPS} clips.")
    matcher = personal.Matcher() if use_personal else None
    engine = Yamnet()
    if matcher is not None:
        if target not in matcher.names:
            raise ValueError("Unknown personal sound.")
        index = matcher.names.index(target)
        mode = mode or "balanced"
    else:
        if target.strip().startswith("@"):
            raise ValueError("Calibrate exactly one sound.")
        index, original = next(iter(rules.resolve(engine.labels, [target], None, mode).items()))
        target = engine.labels[index]
        mode = original.mode
    counts = {value: [0, 0, 0, 0] for value in values}
    seen = set()
    for path, expected in clips:
        samples = read_clip(path)
        digest = hashlib.sha256(samples).digest()
        if digest in seen:
            raise ValueError(f"Duplicate audio: {path}")
        seen.add(digest)
        minimum = PATCH if mode == "instant" else PATCH + STRIDE
        if len(samples) < minimum:
            raise ValueError(f"{path} needs at least {minimum / RATE:g} seconds.")
        filters = {
            value: AlertFilter({index: rules.Rule(threshold=value, mode=mode)})
            for value in values
        }
        detected = set()
        adaptive = AdaptiveNoise() if adaptive_noise else None
        for start in range(0, len(samples) - PATCH + 1, STRIDE):
            patch = samples[start : start + PATCH]
            if adaptive is not None:
                patch = adaptive.process(patch)
            # Inference is shared by all thresholds, not repeated per candidate.
            frame = score_window(
                engine,
                patch,
                use_builtin=not use_personal,
                matcher=matcher,
                reduce_noise=reduce_noise,
            )
            for value, alert in filters.items():
                if value not in detected and alert.process(frame, start / RATE) is not None:
                    detected.add(value)
            if len(detected) == len(values):
                break
        for value in values:
            hit = value in detected
            position = 0 if hit and expected else 1 if hit else 2 if expected else 3
            counts[value][position] += 1
    rows = [{"threshold": value, **evaluation.metrics(*counts[value])} for value in values]
    best = max(rows, key=lambda row: (row["f1"], -row["false_positive_rate"], row["threshold"]))
    return {
        "target": target,
        "personal": use_personal,
        "mode": mode,
        "denoise": reduce_noise,
        "adaptive_noise": adaptive_noise,
        "candidates": rows,
        "best_threshold": best["threshold"],
        "selection": "highest F1, then lowest false-positive rate, then highest threshold",
    }
