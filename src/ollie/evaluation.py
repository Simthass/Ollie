"""Repeatable, local measurements without microphone capture or notifications."""

import hashlib
import time
from pathlib import Path

import numpy as np

from . import personal, rules
from .filtering import AlertFilter
from .live import score_window
from .noise import AdaptiveNoise
from .preprocessing import RATE, read_clip
from .yamnet import PATCH, STRIDE, Yamnet


def _clips(root: Path) -> list[tuple[Path, bool]]:
    clips = []
    for group in ("positive", "negative"):
        directory = root / group
        files = sorted(
            p for p in directory.glob("*") if p.is_file() and p.suffix.lower() == ".wav"
        )
        if not files:
            raise ValueError(f"Add at least one PCM WAV to {directory}.")
        clips.extend((path, group == "positive") for path in files)
    return clips


def metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Both classes are required. Undefined precision is reported as null."""
    return {
        "clips": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (fp + tn),
    }


def evaluate(
    target: str,
    root: Path,
    *,
    use_personal: bool = False,
    threshold: float | None = None,
    mode: str | None = None,
    reduce_noise: bool = False,
    adaptive_noise: bool = False,
) -> dict:
    """Test one sound in isolation, starting each file with a fresh alert filter."""
    if reduce_noise and adaptive_noise:
        raise ValueError("Choose only one noise reduction mode.")
    clips = _clips(root)
    matcher = personal.Matcher() if use_personal else None
    engine = Yamnet()
    if matcher is not None:
        if target not in matcher.names:
            raise ValueError(f"Unknown personal profile {target!r}. Run ollie list --personal.")
        index = matcher.names.index(target)
        rule = rules.Rule(
            threshold=personal.SIMILARITY if threshold is None else threshold,
            mode=mode or "balanced",
        )
    else:
        if target.strip().startswith("@"):
            raise ValueError("Evaluate one sound at a time.")
        settings = rules.resolve(engine.labels, [target], threshold, mode)
        index, rule = next(iter(settings.items()))
        target = engine.labels[index]

    seen = {}
    missed, false_alerts = [], []
    positives = 0
    for path, expected in clips:
        try:
            samples = read_clip(path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        digest = hashlib.sha256(samples).digest()
        if digest in seen:
            raise ValueError(f"Duplicate audio in {path} and {seen[digest]}.")
        seen[digest] = path
        minimum = PATCH if rule.mode == "instant" else PATCH + STRIDE
        if len(samples) < minimum:
            raise ValueError(
                f"{path} needs at least {minimum / RATE:g} s for {rule.mode} mode."
            )
        positives += expected
        alerts = AlertFilter({index: rule})
        adaptive = AdaptiveNoise() if adaptive_noise else None
        for start in range(0, len(samples) - PATCH + 1, STRIDE):
            patch = samples[start : start + PATCH]
            if adaptive is not None:
                patch = adaptive.process(patch)
            frame = score_window(
                engine,
                patch,
                use_builtin=not use_personal,
                matcher=matcher,
                reduce_noise=reduce_noise,
            )
            if alerts.process(frame, start / RATE) is not None:
                if not expected:
                    false_alerts.append(path.name)
                break
        else:
            if expected:
                missed.append(path.name)
    fn, fp = len(missed), len(false_alerts)
    return {
        "target": target,
        "personal": use_personal,
        "threshold": rule.threshold,
        "mode": rule.mode,
        "denoise": reduce_noise,
        "adaptive_noise": adaptive_noise,
        **metrics(positives - fn, fp, fn, len(clips) - positives - fp),
        "missed": missed,
        "false_alerts": false_alerts,
    }


def benchmark(count: int = 20) -> dict:
    """Measure warmed CPU inference including worker activity between live windows."""
    if not 5 <= count <= 250:
        raise ValueError("Choose 5 to 250 windows.")
    engine = Yamnet()
    signal = (
        np.random.default_rng(42)
        .normal(0, 0.05, PATCH + STRIDE * (count - 1))
        .astype(np.float32)
    )
    period = STRIDE / RATE
    for _ in range(3):
        engine.infer(signal[:PATCH])
    time.sleep(period)
    durations = []
    start = time.perf_counter()
    cpu = time.process_time()
    for i in range(count):
        patch = signal[i * STRIDE : i * STRIDE + PATCH]
        tick = time.perf_counter()
        engine.infer(patch)
        durations.append(time.perf_counter() - tick)
        # Include the final idle interval in the process CPU measurement too.
        remaining = start + (i + 1) * period - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
    cpu_ms = 1000 * (time.process_time() - cpu) / count
    median, p95 = np.percentile(durations, (50, 95)) * 1000
    return {
        "windows": count,
        "period_ms": period * 1000,
        "median_ms": float(median),
        "p95_ms": float(p95),
        "cpu_ms_per_window": cpu_ms,
        "over_budget": sum(d > period for d in durations),
    }
