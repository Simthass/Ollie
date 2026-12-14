"""Command-line entry point for Ollie."""

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import models, profiles
from .audio import microphone, notify
from .detection import HOP, RATE, SAMPLES, WINDOW, features, match
from .preprocessing import read_clip
from .yamnet import Yamnet

COOLDOWN = 6.0


def learn(name: str) -> None:
    profiles.validate_name(name)
    examples = []
    while len(examples) < SAMPLES:
        input(f"Sample {len(examples) + 1}/{SAMPLES} — press Enter and wait for 'Now'. ")
        with microphone() as stream:
            stream.read(HOP)
            print("Now! Make the sound once within two seconds.", flush=True)
            data, overflow = stream.read(WINDOW)
        vector = features(data[:, 0])
        if overflow or vector is None:
            print("Audio dropped or too quiet. Try again.")
            continue
        examples.append(vector)
    profiles.save(name, np.stack(examples))
    print(f"Learned {name}. Run ollie listen to start.")


def listen(threshold: float) -> None:
    known = profiles.load()
    if not known:
        raise ValueError("No profiles yet. Run ollie learn doorbell first.")
    print("Listening for", ", ".join(known))
    cooldown = {}
    audio = np.zeros(WINDOW, dtype=np.float32)
    with microphone() as stream:
        while True:
            chunk, overflow = stream.read(HOP)
            if overflow:
                audio.fill(0)
            audio = np.roll(audio, -HOP)
            audio[-HOP:] = chunk[:, 0]
            result = match(audio, known, threshold)
            if result:
                name, score = result
                now = time.monotonic()
                if now >= cooldown.get(name, 0):
                    cooldown[name] = now + COOLDOWN
                    notify(name, score)


def manage_model(action: str) -> None:
    if action == "install":
        models.install()
    elif action == "remove":
        models.remove()
    elif action == "verify":
        engine = Yamnet()
        label, _ = engine.classify(np.zeros(RATE, dtype=np.float32), 1)[0]
        if label != "Silence":
            raise RuntimeError("YAMNet failed the silence check.")
        print(f"CPU inference passed. {len(engine.labels)} labels. Test result: {label}.")
    print(f"YAMNet {models.status()} • {models.directory()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ollie", description="Local sound alerts for Linux")
    parser.add_argument(
        "--version", action="version", version=f"Ollie {version('ollie-desktop')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("learn", help="Create or replace a sound profile").add_argument("name")
    commands.add_parser("listen", help="Watch for learned sounds").add_argument(
        "--threshold", type=float, default=0.85, help="Similarity cutoff (default 0.85)"
    )
    commands.add_parser("list", help="List saved profiles without opening the microphone")
    model = commands.add_parser("model", help="Manage local YAMNet files")
    model.add_argument("action", choices=["install", "status", "verify", "remove"])
    classify = commands.add_parser("classify", help="Score a mono or stereo PCM WAV offline")
    classify.add_argument("path", type=Path)
    classify.add_argument("--top", type=int, choices=range(1, 11), default=5)
    args = parser.parse_args(argv)
    try:
        if args.command == "model":
            manage_model(args.action)
        elif args.command == "classify":
            samples = read_clip(args.path)
            for label, score in Yamnet().classify(samples, args.top):
                print(f"{score:.4f}  {label}")
        elif args.command == "learn":
            learn(args.name)
        elif args.command == "list":
            print("\n".join(profiles.load()) or "No profiles yet.")
        elif 0 < args.threshold <= 1:
            listen(args.threshold)
        else:
            parser.error("Choose a threshold above 0 and at most 1.")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"ollie: {exc}\n")
    return 0
