"""Search and expand labels from Ollie's pinned YAMNet class map."""

from collections.abc import Sequence
from difflib import get_close_matches

# Ollie's browsing groups use the immutable indices of the SHA-verified class map.
# A category is expanded to label names before persistence.
CATEGORIES = {
    "voices": range(0, 36),
    "people": range(36, 67),
    "animals": (67, *range(81, 132)),
    "pets": range(68, 81),
    "instruments": (*range(133, 195), *range(203, 211)),
    "bells": range(195, 203),
    "music": (132, *range(211, 277)),
    "nature": range(277, 294),
    "transport": range(294, 337),
    "engines": range(337, 348),
    "doors": range(348, 356),
    "kitchen": range(356, 364),
    "household": range(364, 378),
    "office": range(378, 382),
    "phones": range(383, 389),
    "alarms": (382, *range(389, 398)),
    "machines": range(398, 412),
    "tools": range(412, 420),
    "impacts": (*range(420, 438), *range(459, 475)),
    "liquids": range(438, 451),
    "effects": (*range(451, 459), *range(475, 494), *range(495, 500)),
    "ambience": (494, *range(500, 521)),
}


def category_indices(name: str) -> Sequence[int]:
    key = name.strip().removeprefix("@").casefold()
    if key not in CATEGORIES:
        raise ValueError(f"Unknown category {name!r}. Run ollie sounds --categories.")
    return CATEGORIES[key]


def search(labels: Sequence[str], query: str, category: str | None) -> list[tuple[str, str]]:
    """Match case-insensitive words anywhere in a label, including punctuation."""
    words = query.casefold().split()
    groups = {i: group for group, indices in CATEGORIES.items() for i in indices}
    indices = range(len(labels)) if category is None else category_indices(category)
    return [
        (groups[i], labels[i])
        for i in indices
        if all(word in labels[i].casefold() for word in words)
    ]


def watch_indices(labels: Sequence[str], watch: Sequence[str]) -> list[int]:
    """Resolve exact labels and @groups once, preserving order without duplicates."""
    indices = {label.casefold(): i for i, label in enumerate(labels)}
    selected = []
    for name in watch:
        key = name.strip().casefold()
        if key.startswith("@"):
            selected.extend(category_indices(key))
            continue
        if key not in indices:
            matches = get_close_matches(key, indices, n=1)
            hint = f" Did you mean {labels[indices[matches[0]]]}?" if matches else ""
            raise ValueError(f"Unknown YAMNet label {name!r}.{hint}")
        selected.append(indices[key])
    return list(dict.fromkeys(selected))
