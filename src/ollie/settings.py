"""Validated desktop edits using the same persistent settings as the CLI."""

from . import devices, rules
from .audio import _input_format
from .yamnet import load_labels


def rule_list():
    labels = load_labels()
    return labels, rules.load(labels)


def edit_rule(name: str, rule: rules.Rule | None):
    labels = load_labels()
    if name not in labels:
        raise ValueError("Unknown sound label.")
    if rule is None:
        rules.update(labels, [name], remove=True)
    else:
        rules.update(
            labels,
            [name],
            threshold=rule.threshold,
            cooldown=rule.cooldown,
            desktop=rule.desktop,
            mode=rule.mode,
        )
    return rule_list()


def input_list():
    return devices.inputs(devices.backend()), devices.preference()


def choose_input(identity: devices.Identity | None):
    if identity is None:
        devices.reset()
    else:
        sd = devices.backend()
        available = devices.inputs(sd)
        matches = [item for item in available if item.identity == identity]
        if len(matches) != 1:
            raise ValueError("Input disappeared or is ambiguous. Refresh inputs.")
        try:
            _input_format(sd, matches[0].index)
        except sd.PortAudioError as exc:
            raise RuntimeError(f"Unsupported input: {exc}") from exc
        devices.save(matches[0], available)
    return input_list()
