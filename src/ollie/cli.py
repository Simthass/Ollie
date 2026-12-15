"""Command-line entry point for Ollie."""

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import catalog, models, profiles, rules
from .audio import microphone, notify
from .detection import HOP, RATE, SAMPLES, WINDOW, features, match
from .live import listen_ai
from .noise import denoise
from .preprocessing import read_clip
from .rules import AI_THRESHOLD, COOLDOWN
from .yamnet import Yamnet, load_labels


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


def add_preferences(commands) -> None:
    sounds = commands.add_parser("sounds", help="Browse and search YAMNet sounds")
    sounds.add_argument("query", nargs="?", default="", help="Words in a sound name")
    group = sounds.add_mutually_exclusive_group()
    group.add_argument("--categories", action="store_true", help="List group names and sizes")
    group.add_argument("--category", help="Limit search to a category, e.g. doors")

    editor = commands.add_parser("rules", help="Save AI watch and alert preferences")
    actions = editor.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="Show watched sounds and their settings")
    change = actions.add_parser("set", help="Add or update sounds or @categories")
    change.add_argument("--mode", choices=rules.MODES, help="Save an AI alert filter")
    change.add_argument("targets", nargs="+", metavar="SOUND")
    change.add_argument("--threshold", type=float, help="Minimum score, above 0 and at most 1")
    change.add_argument("--cooldown", type=float, help="Seconds between alerts (0 to 86400)")
    change.add_argument(
        "--desktop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable desktop pop-ups",
    )
    remove = actions.add_parser("remove", help="Stop watching sounds or @categories")
    remove.add_argument("targets", nargs="+", metavar="SOUND")
    actions.add_parser("reset", help="Delete saved AI rules and restore defaults")


def show_sounds(args) -> None:
    if args.categories:
        if args.query:
            raise ValueError("Use --category NAME to search within a group.")
        for name, indices in catalog.CATEGORIES.items():
            print(f"@{name:<16} {len(indices)}")
        return
    matches = catalog.search(load_labels(), args.query, args.category)
    if not matches:
        print("No matching sounds. Try ollie sounds --categories.")
    for category, name in matches:
        print(f"@{category:<16} {name}")


def manage_rules(args) -> None:
    if args.action == "reset":
        rules.path().unlink(missing_ok=True)
        print("Restored default AI alerts for " + ", ".join(rules.DEFAULT_WATCH))
        return
    labels = load_labels()
    if args.action == "set":
        settings = rules.update(
            labels,
            args.targets,
            threshold=args.threshold,
            cooldown=args.cooldown,
            desktop=args.desktop,
            mode=args.mode,
        )
    elif args.action == "remove":
        settings = rules.update(labels, args.targets, remove=True)
    else:
        settings = rules.load(labels)
    if not settings:
        print("No AI sounds selected. Use ollie rules set or ollie rules reset.")
        return
    print("Threshold  Cooldown  Desktop  Mode      Sound")
    for name, rule in settings.items():
        desktop = "on" if rule.desktop else "off"
        print(
            f"{rule.threshold:<10g} {rule.cooldown:>6g}s   {desktop:<7}  {rule.mode:<8}  {name}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ollie", description="Local sound alerts for Linux")
    parser.add_argument(
        "--version", action="version", version=f"Ollie {version('ollie-desktop')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_preferences(commands)
    commands.add_parser("learn", help="Create or replace a sound profile").add_argument("name")
    listener = commands.add_parser("listen", help="Monitor learned sounds or use YAMNet")
    listener.add_argument(
        "--ai", action="store_true", help="Use offline YAMNet without profiles"
    )
    listener.add_argument(
        "--threshold", type=float, help=f"Minimum score (profiles 0.85, AI {AI_THRESHOLD})"
    )
    listener.add_argument(
        "--mode",
        choices=rules.MODES,
        help="With --ai, override saved alert filtering for this run",
    )
    listener.add_argument(
        "--watch",
        action="append",
        default=[],
        metavar="LABEL",
        help="With --ai, temporarily select a label or @category. Repeat to combine.",
    )
    listener.add_argument(
        "--show-scores",
        action="store_true",
        help="With --ai, print the top 3 scores per window",
    )
    listener.add_argument(
        "--max-alerts",
        type=int,
        choices=range(1, 11),
        help="With --ai, report up to this many sounds per window (default 3)",
    )
    commands.add_parser("list", help="List saved profiles without opening the microphone")
    model = commands.add_parser("model", help="Manage local YAMNet files")
    model.add_argument("action", choices=["install", "status", "verify", "remove"])
    classify = commands.add_parser("classify", help="Score a mono or stereo PCM WAV offline")
    classify.add_argument("path", type=Path)
    classify.add_argument("--top", type=int, choices=range(1, 11), default=5)
    for command in (classify, listener):
        command.add_argument(
            "--denoise",
            action="store_true",
            help="Reduce steady background noise before YAMNet scoring",
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "sounds":
            show_sounds(args)
        elif args.command == "rules":
            manage_rules(args)
        elif args.command == "model":
            manage_model(args.action)
        elif args.command == "classify":
            samples = read_clip(args.path)
            if args.denoise:
                samples = denoise(samples)
            for label, score in Yamnet().classify(samples, args.top):
                print(f"{score:.4f}  {label}")
        elif args.command == "learn":
            learn(args.name)
        elif args.command == "list":
            print("\n".join(profiles.load()) or "No profiles yet.")
        elif args.threshold is not None and not 0 < args.threshold <= 1:
            parser.error("Choose a threshold above 0 and at most 1.")
        elif args.ai:
            listen_ai(
                args.threshold,
                args.watch,
                args.show_scores,
                args.mode,
                reduce_noise=args.denoise,
                max_alerts=args.max_alerts or 3,
            )
        elif args.watch or args.show_scores or args.mode or args.denoise or args.max_alerts:
            parser.error("Use --ai for watch, mode, scores, denoising and alert limits.")
        else:
            listen(args.threshold or 0.85)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"ollie: {exc}\n")
    return 0
