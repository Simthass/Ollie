"""Command-line entry point for Ollie."""

import argparse
import json
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import (
    alert_budget,
    calibration,
    catalog,
    devices,
    diagnostics,
    evaluation,
    feedback,
    history,
    insights,
    launcher,
    models,
    monitor,
    personal,
    presets,
    profile_library,
    profiles,
    quiet,
    rules,
    runtime,
    service,
    snooze,
    status_bar,
)
from .audio import _input_format, microphone, notify
from .detection import HOP, RATE, SAMPLES, WINDOW, features, match
from .live import listen_ai
from .noise import denoise
from .preprocessing import read_clip
from .rules import AI_THRESHOLD, COOLDOWN
from .yamnet import Yamnet, load_labels


def record(number: int, device: devices.Selector = None) -> np.ndarray:
    while True:
        input(f"Sample {number}/{SAMPLES} — press Enter and wait for 'Now'. ")
        with microphone() if device is None else microphone(device) as stream:
            stream.read(HOP)
            print("Now! Make the sound once within two seconds.", flush=True)
            data, overflow = stream.read(WINDOW)
        if not overflow:
            return data[:, 0]
        print("Audio dropped. Try again.")


def learn(
    name: str,
    *,
    use_personal: bool = False,
    files: list[Path] | None = None,
    device: devices.Selector = None,
) -> None:
    profiles.validate_name(name)
    if files and len({path.resolve() for path in files}) != SAMPLES:
        raise ValueError(f"Choose {SAMPLES} different WAV recordings.")
    engine = Yamnet() if use_personal else None
    examples = []
    while len(examples) < SAMPLES:
        i = len(examples)
        samples = read_clip(files[i]) if files else record(i + 1, device)
        vector = personal.example(engine, samples) if engine is not None else features(samples)
        if vector is None:
            if files:
                raise ValueError(f"Too quiet to learn from {files[i]}.")
            print("Too quiet. Try again.")
            continue
        examples.append(vector)
    if use_personal:
        personal.save(name, np.stack(examples))
    else:
        profiles.save(name, np.stack(examples))
    flag = " --personal" if use_personal else ""
    print(f"Learned {name}. Run ollie listen{flag} to start.")


def listen(threshold: float, device: devices.Selector = None) -> None:
    known = profiles.load()
    if not known:
        raise ValueError("No profiles yet. Run ollie learn doorbell first.")
    print("Listening for", ", ".join(known))
    cooldown = {}
    audio = np.zeros(WINDOW, dtype=np.float32)
    capture = microphone() if device is None else microphone(device)
    with capture as stream, runtime.session("classic") as heartbeat:
        while True:
            chunk, overflow = stream.read(HOP)
            if overflow:
                heartbeat.tick(gap=True)
                audio.fill(0)
            audio = np.roll(audio, -HOP)
            audio[-HOP:] = chunk[:, 0]
            result = match(audio, known, threshold)
            if not overflow:
                heartbeat.tick()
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


def add_measurements(commands):
    bench = commands.add_parser("benchmark", help="Measure CPU inference at live cadence")
    bench.add_argument("--windows", type=int, default=20, help="5–250 windows (default 20)")
    check = commands.add_parser("evaluate", help="Replay positive and negative WAV clips")
    check.add_argument("sound", help="One built-in label or a personal profile name")
    check.add_argument("directory", type=Path, help="Folder containing positive/ and negative/")
    check.add_argument("--mode", choices=rules.MODES)
    check.add_argument("--threshold", type=float, help="Override the built-in label threshold")
    check.add_argument("--similarity", type=float, help="Override personal similarity cutoff")
    for command in (bench, check):
        command.add_argument(
            "--json", action="store_true", help="Print machine-readable results"
        )
    return check


def measure(args) -> None:
    if args.command == "benchmark":
        result = evaluation.benchmark(args.windows)
        if args.json:
            print(json.dumps(result))
            return
        print(f"{result['windows']} windows at {result['period_ms']:g} ms intervals")
        print(f"Inference median {result['median_ms']:.2f} ms • p95 {result['p95_ms']:.2f} ms")
        print(
            f"Process CPU {result['cpu_ms_per_window']:.2f} ms/window • "
            f"{result['over_budget']} over budget"
        )
        return

    if args.personal and args.threshold is not None:
        raise ValueError("Use --similarity with personal profiles.")
    if not args.personal and args.similarity is not None:
        raise ValueError("Use --threshold with built-in labels.")
    result = evaluation.evaluate(
        args.sound,
        args.directory,
        use_personal=args.personal,
        threshold=args.similarity if args.personal else args.threshold,
        mode=args.mode,
        reduce_noise=args.denoise,
        adaptive_noise=args.adaptive_noise,
    )
    if args.json:
        print(json.dumps(result))
        return
    print(
        f"{result['target']} • {result['clips']} clips • {result['mode']} • "
        f"cutoff {result['threshold']:g}"
    )
    print("  ".join(f"{key.upper()} {result[key]}" for key in ("tp", "fp", "fn", "tn")))
    for key in ("accuracy", "precision", "recall", "f1", "false_positive_rate"):
        value = result[key]
        display = "N/A" if value is None else f"{value:.1%}"
        print(f"{key.replace('_', ' ').capitalize():<21} {display}")
    for key in ("missed", "false_alerts"):
        for name in result[key]:
            print(f"{key.replace('_', ' ').capitalize()} • {name}")


def add_history_commands(commands) -> None:
    events = commands.add_parser("history", help="Manage opt-in sound event history")
    events.add_argument(
        "action",
        nargs="?",
        default="show",
        choices=("show", "enable", "disable", "status", "clear"),
    )
    events.add_argument("--limit", type=int, default=50)
    events.add_argument("--sound", help="Exact sound name, case insensitive")
    events.add_argument("--source", choices=history.SOURCES)
    events.add_argument("--hours", type=float, help="Show events from the last N hours")
    events.add_argument("--json", action="store_true")
    report = commands.add_parser("insights", help="Summarize or export local sound events")
    report.add_argument("--hours", type=float, default=24)
    report.add_argument("--source", choices=history.SOURCES)
    report.add_argument("--sound", help="Exact sound name")
    report.add_argument("--format", choices=("text", "json", "csv"), default="text")
    notifications = commands.add_parser("notifications", help="Control desktop pop-ups")
    notifications.add_argument(
        "action", choices=("mute", "unmute", "status", "snooze", "resume")
    )
    notifications.add_argument("--minutes", type=int)


def manage_history(args) -> None:
    if args.command == "notifications":
        if args.action == "snooze":
            snooze.start(args.minutes if args.minutes is not None else 30)
        elif args.minutes is not None:
            raise ValueError("--minutes requires notifications snooze.")
        elif args.action == "resume":
            snooze.resume()
        elif args.action in ("mute", "unmute"):
            history.set_muted(args.action == "mute")
        until = snooze.deadline()
        muted = history.preferences()[1]
        print("Desktop notifications " + ("muted" if muted else "enabled"))
        if until is not None:
            print(f"Temporarily snoozed until {snooze.display(until)}.")
        return
    if args.action == "show":
        events = history.recent(
            limit=args.limit, sound=args.sound, source=args.source, hours=args.hours
        )
        if args.json:
            print(json.dumps(events, ensure_ascii=False))
        elif not events:
            print("No matching sound events. Use ollie history enable to record new events.")
        else:
            for event in events:
                when = datetime.fromtimestamp(event["timestamp"]).astimezone()
                print(
                    f"{when:%Y-%m-%d %H:%M:%S %z}  {event['source']:<8}  "
                    f"{event['score']:.3f}  {event['sound']}"
                )
        return
    if (
        args.json
        or args.sound is not None
        or args.source is not None
        or (args.hours is not None or args.limit != 50)
    ):
        raise ValueError("History filters are only available with history show.")
    if args.action == "clear":
        print(f"Deleted {history.clear()} sound events.")
        return
    if args.action != "status":
        history.set_recording(args.action == "enable")
    print("Sound history " + ("enabled" if history.preferences()[0] else "disabled"))


def add_devices(commands) -> None:
    manager = commands.add_parser("devices", help="Discover, select and test audio inputs")
    actions = manager.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list")
    listing.add_argument("--json", action="store_true")
    use = actions.add_parser("use")
    use.add_argument("id", type=int)
    actions.add_parser("status")
    actions.add_parser("reset")
    test = actions.add_parser("test")
    test.add_argument("--device", type=devices.selector)
    test.add_argument("--seconds", type=int, choices=range(1, 11), default=3)


def manage_devices(args) -> None:
    if args.action == "reset":
        devices.reset()
        print("Input preference reset to the system default. Restart any running listener.")
        return
    if args.action == "test":
        # Bounded, in-memory level check. The default capture lock still applies.
        peak = 0.0
        energy = 0.0
        count = 0
        drops = 0
        with microphone() if args.device is None else microphone(args.device) as stream:
            for _ in range(args.seconds * 5):
                block, dropped = stream.read(RATE // 5)
                if dropped:
                    drops += 1
                    continue
                peak = max(peak, float(np.max(np.abs(block))))
                energy += float(np.sum(block.astype(np.float64) ** 2))
                count += block.size
        if not count:
            raise RuntimeError("No usable audio received. Check the selected input.")
        rms = (energy / count) ** 0.5
        print(f"RMS {rms:.4f} • peak {peak:.4f} • dropped blocks {drops}")
        if peak < 0.001:
            print("Input is nearly silent. Check mute, gain and routing.")
        elif peak >= 0.99:
            print("Input may be clipping. Reduce microphone gain.")
        return
    sd = devices.backend()
    available = devices.inputs(sd)
    if args.action == "list":
        if args.json:
            print(json.dumps([asdict(device) for device in available], ensure_ascii=False))
        elif not available:
            print("No audio inputs found.")
        else:
            for device in available:
                marker = "*" if device.default else " "
                print(
                    f"{marker} {device.index:>3}  {device.name} ({device.host_api}) "
                    f"• {device.channels} ch • {device.rate:g} Hz"
                )
            print("* system default")
        return
    chosen = devices.select(available, args.id if args.action == "use" else None)
    if args.action == "use":
        try:
            _input_format(sd, chosen.index)
        except sd.PortAudioError as exc:
            raise RuntimeError(f"Cannot use input {chosen.name!r}. {exc}") from exc
        devices.save(chosen, available)
        print("Saved input preference. Restart any running listener.")
    source = "saved" if devices.preference() is not None else "system default"
    print(f"Input {chosen.index}: {chosen.name} ({chosen.host_api}) • {source}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ollie", description="Local sound alerts for Linux")
    parser.add_argument(
        "--version", action="version", version=f"Ollie {version('ollie-desktop')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    desktop = commands.add_parser("desktop", help="Open desktop and system tray controls")
    desktop.add_argument(
        "--tray", action="store_true", help="Start hidden if tray is available"
    )
    launch = commands.add_parser("launcher", help="Manage the Linux application launcher")
    launch.add_argument("action", choices=("install", "remove", "status"))
    launch.add_argument(
        "--autostart",
        action="store_true",
        help="Manage the optional login control-panel launcher instead",
    )
    add_preferences(commands)
    add_devices(commands)
    meter = commands.add_parser(
        "monitor", help="Show live microphone levels and capture health"
    )
    meter.add_argument("--device", type=devices.selector)
    meter.add_argument("--seconds", type=int, help="Stop after N seconds (1–3600)")
    meter.add_argument("--json", action="store_true", help="Stream newline-delimited JSON")
    doctor = commands.add_parser("doctor", help="Check local audio, AI and desktop setup")
    doctor.add_argument("--device", type=devices.selector)
    doctor.add_argument(
        "--inference", action="store_true", help="Run a local YAMNet silence test"
    )
    doctor.add_argument("--json", action="store_true")
    health = commands.add_parser("health", help="Show live listener capture health")
    health.add_argument("--json", action="store_true")
    quiet_command = commands.add_parser("quiet", help="Set daily notification quiet hours")
    actions = quiet_command.add_subparsers(dest="quiet_action", required=True)
    setting = actions.add_parser("set")
    setting.add_argument("start")
    setting.add_argument("end")
    actions.add_parser("status")
    actions.add_parser("off")
    review = commands.add_parser("feedback", help="Review saved detections")
    actions = review.add_subparsers(dest="feedback_action", required=True)
    mark = actions.add_parser("mark")
    mark.add_argument("id", type=int)
    mark.add_argument("verdict", choices=feedback.VERDICTS)
    for action in ("list", "summary"):
        command = actions.add_parser(action)
        command.add_argument("--hours", type=float, default=24)
    budget = commands.add_parser("alert-budget", help="Limit desktop popup attempts per minute")
    budget.add_argument("per_minute", nargs="?", type=int, help="0 means unlimited")
    bar = commands.add_parser("status-bar", help="Emit read-only Waybar JSON")
    bar.add_argument("--last-event", action="store_true", help="Include last saved sound")
    add_history_commands(commands)
    check = add_measurements(commands)
    calibrate = commands.add_parser("calibrate", help="Compare thresholds on labeled WAV clips")
    calibrate.add_argument("sound")
    calibrate.add_argument("directory", type=Path)
    calibrate.add_argument("--thresholds", nargs="+", type=float)
    calibrate.add_argument("--personal", action="store_true")
    calibrate.add_argument("--mode", choices=rules.MODES)
    calibrate.add_argument("--denoise", action="store_true")
    calibrate.add_argument("--json", action="store_true")
    background = commands.add_parser("service", help="Manage the systemd user listener")
    actions = background.add_subparsers(dest="action", required=True)
    install = actions.add_parser("install", help="Install or update the unit without starting")
    install.add_argument("--source", choices=service.SOURCES, default="ai")
    install.add_argument("--denoise", action="store_true")
    for action in (
        "start",
        "stop",
        "restart",
        "status",
        "enable",
        "disable",
        "logs",
        "uninstall",
    ):
        actions.add_parser(action)
    learner = commands.add_parser("learn", help="Create or replace a sound profile")
    learner.add_argument("name")
    learner.add_argument(
        "--files",
        nargs=SAMPLES,
        type=Path,
        metavar="WAV",
        help="With --personal, learn from three separate WAV files",
    )
    listener = commands.add_parser("listen", help="Monitor learned sounds or use YAMNet")
    for command in (learner, listener):
        command.add_argument(
            "--device", type=devices.selector, help="Temporary input ID or default"
        )
    listener.add_argument("--ai", action="store_true", help="Monitor built-in YAMNet labels")
    listener.add_argument(
        "--threshold", type=float, help=f"Minimum score (profiles 0.85, AI {AI_THRESHOLD})"
    )
    listener.add_argument(
        "--similarity",
        type=float,
        help=f"Personal match cutoff (default {personal.SIMILARITY})",
    )
    listener.add_argument(
        "--mode",
        choices=rules.MODES,
        help="Override alert filtering for --ai or --personal",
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
        help="Print the top 3 scores per window for each enabled model output",
    )
    listener.add_argument(
        "--max-alerts",
        type=int,
        choices=range(1, 11),
        help="With --ai or --personal, limit alerts per window (default 3)",
    )
    preset = commands.add_parser("preset", help="Manage named AI watch-rule presets")
    actions = preset.add_subparsers(dest="preset_action", required=True)
    actions.add_parser("list")
    for action in ("save", "use", "remove"):
        command = actions.add_parser(action)
        command.add_argument("name")
        if action == "save":
            command.add_argument("--replace", action="store_true")
    library = commands.add_parser("profile", help="Manage portable sound profiles")
    actions = library.add_subparsers(dest="profile_action", required=True)
    rename = actions.add_parser("rename")
    rename.add_argument("old")
    rename.add_argument("new")
    export = actions.add_parser("export")
    export.add_argument("name")
    for command in (rename, export):
        command.add_argument("--personal", action="store_true")
    importer = actions.add_parser("import")
    importer.add_argument("path", type=Path)
    importer.add_argument("--replace", action="store_true")
    listing = commands.add_parser("list", help="List saved profiles")
    forget = commands.add_parser("forget", help="Delete one saved profile")
    forget.add_argument("name")
    model = commands.add_parser("model", help="Manage local YAMNet files")
    model.add_argument("action", choices=["install", "status", "verify", "remove"])
    classify = commands.add_parser("classify", help="Score a mono or stereo PCM WAV offline")
    classify.add_argument("path", type=Path)
    classify.add_argument("--top", type=int, choices=range(1, 11), default=5)
    for command in (learner, listener, listing, forget, classify, check):
        command.add_argument(
            "--personal", action="store_true", help="Use personal YAMNet embedding profiles"
        )
    for command in (classify, listener, check):
        command.add_argument(
            "--denoise",
            action="store_true",
            help="Reduce steady background noise before YAMNet scoring",
        )
    for command in (listener, check, calibrate, install):
        command.add_argument("--adaptive-noise", action="store_true")
    args = parser.parse_args(argv)
    if getattr(args, "adaptive_noise", False) and args.denoise:
        parser.error("Choose only one noise reduction mode.")
    try:
        if args.command == "desktop":
            from .desktop import run

            return run(tray_only=args.tray)
        if args.command == "status-bar":
            print(json.dumps(status_bar.report(last_event=args.last_event), ensure_ascii=False))
            return 0
        if args.command == "alert-budget":
            if args.per_minute is not None:
                alert_budget.configure(args.per_minute)
            limit = alert_budget.configured()
            print(f"Popup budget: {limit}/minute" if limit else "Popup budget: unlimited")
            return 0
        if args.command == "feedback":
            if args.feedback_action == "mark":
                feedback.mark(args.id, args.verdict)
            elif args.feedback_action == "list":
                print(json.dumps(feedback.reviewed(args.hours), ensure_ascii=False))
            else:
                print(json.dumps(feedback.summary(args.hours), ensure_ascii=False))
            return 0
        if args.command == "calibrate":
            result = calibration.sweep(
                args.sound,
                args.directory,
                args.thresholds,
                use_personal=args.personal,
                mode=args.mode,
                reduce_noise=args.denoise,
                adaptive_noise=args.adaptive_noise,
            )
            if args.json:
                print(json.dumps(result, allow_nan=False))
            else:
                print("Threshold  F1       Recall   False-positive rate")
                for row in result["candidates"]:
                    print(
                        f"{row['threshold']:9g}  {row['f1']:7.1%}  "
                        f"{row['recall']:7.1%}  {row['false_positive_rate']:7.1%}"
                    )
                print(f"Best on supplied clips: {result['best_threshold']:g}")
                print("No settings changed. Validate against independent clips.")
            return 0
        if args.command == "quiet":
            if args.quiet_action == "set":
                quiet.set_hours(args.start, args.end)
            elif args.quiet_action == "off":
                quiet.off()
            print(quiet.description())
            return 0
        if args.command == "preset":
            if args.preset_action == "list":
                print("\n".join(presets.names()))
            elif args.preset_action == "save":
                presets.save(args.name, replace=args.replace)
            elif args.preset_action == "use":
                presets.use(args.name)
                print("Preset applied. Restart the listener.")
            else:
                presets.remove(args.name)
            return 0
        if args.command == "profile":
            if args.profile_action == "rename":
                profile_library.rename(args.old, args.new, args.personal)
                print("Renamed profile. Restart the listener.")
            elif args.profile_action == "export":
                print(
                    json.dumps(
                        profile_library.export_profile(args.name, args.personal),
                        allow_nan=False,
                    )
                )
            else:
                name = profile_library.import_profile(args.path, replace=args.replace)
                print(f"Imported {name}. Restart the listener.")
            return 0
        if args.command == "launcher":
            launcher.manage(args.action, autostart=args.autostart)
            return 0
        if args.command == "health":
            report = runtime.status()
            if args.json:
                print(json.dumps(report))
            else:
                print(f"Listener: {report['state']}")
                if "frames" in report:
                    print(
                        f"Source: {report['source']} • frames: {report['frames']} "
                        f"• gaps: {report['gaps']} • heartbeat: {report['age_seconds']}s ago"
                    )
            return 0 if report["state"] == "processing" else 1
        if args.command == "insights":
            import sys

            events = insights.query(args.hours, args.source, args.sound)
            if args.format == "csv":
                insights.export_csv(events, sys.stdout)
            else:
                report = insights.summarize(events)
                if args.format == "json":
                    print(json.dumps(report, ensure_ascii=False))
                else:
                    print(f"{report['total']} saved detections")
                    for sound in report["sounds"]:
                        print(f"{sound['count']:>5}  {sound['source']:<8}  {sound['sound']}")
            return 0
        if args.command == "monitor":
            return monitor.run(args.device, args.seconds, json_lines=args.json)
        if args.command == "doctor":
            result = diagnostics.report(args.device, verify=args.inference)
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                for check in result["checks"]:
                    print(f"[{check['status'].upper():4}] {check['name']}: {check['detail']}")
                    if check["action"]:
                        print(f"       {check['action']}")
                counts = result["summary"]
                print(
                    f"{counts['pass']} passed • {counts['warn']} warnings • "
                    f"{counts['fail']} failures"
                )
            return int(result["summary"]["fail"] > 0)
        if args.command == "devices":
            manage_devices(args)
            return 0
        if args.command in ("history", "notifications"):
            manage_history(args)
            return 0
        if args.command == "service":
            if args.action == "install":
                return service.manage(
                    args.action,
                    source=args.source,
                    reduce_noise=args.denoise,
                    adaptive_noise=args.adaptive_noise,
                )
            return service.manage(args.action)
        if args.command in ("benchmark", "evaluate"):
            measure(args)
        elif args.command == "sounds":
            show_sounds(args)
        elif args.command == "rules":
            manage_rules(args)
        elif args.command == "model":
            manage_model(args.action)
        elif args.command == "classify":
            samples = read_clip(args.path)
            if args.denoise:
                samples = denoise(samples)
            if args.personal:
                results = personal.Matcher().classify(Yamnet(), samples, args.top)
            else:
                results = Yamnet().classify(samples, args.top)
            for label, score in results:
                print(f"{score:.4f}  {label}")
        elif args.command == "learn":
            if args.files and not args.personal:
                parser.error("Use --personal with --files.")
            if args.files and args.device is not None:
                parser.error("--device cannot be used with --files.")
            learn(args.name, use_personal=args.personal, files=args.files, device=args.device)
        elif args.command == "list":
            print("\n".join(profiles.load(personal=args.personal)) or "No profiles yet.")
        elif args.command == "forget":
            profiles.forget(args.name, personal=args.personal)
            print(f"Removed {args.name}.")
        elif args.threshold is not None and not 0 < args.threshold <= 1:
            parser.error("Choose a threshold above 0 and at most 1.")
        elif args.similarity is not None and (
            not args.personal or not 0 < args.similarity <= 1
        ):
            parser.error("Use --personal and choose a similarity above 0 and at most 1.")
        elif args.personal and not args.ai and (args.watch or args.threshold is not None):
            parser.error(
                "Use --ai for --watch or --threshold. Personal sounds use --similarity."
            )
        elif args.ai or args.personal:
            listen_ai(
                args.threshold,
                args.watch,
                args.show_scores,
                args.mode,
                reduce_noise=args.denoise,
                adaptive_noise=args.adaptive_noise,
                max_alerts=args.max_alerts or 3,
                use_builtin=args.ai,
                similarity=(args.similarity or personal.SIMILARITY) if args.personal else None,
                device=args.device,
            )
        elif (
            args.watch
            or args.show_scores
            or args.mode
            or args.denoise
            or args.max_alerts
            or args.adaptive_noise
        ):
            parser.error("Use --ai for watch or --ai/--personal for AI options.")
        else:
            listen(args.threshold or 0.85, args.device)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 130
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"ollie: {exc}\n")
    return 0
