"""Read configs/settings.toml into a plain dictionary.

TOML is used (not JSON) so every assumption can carry a comment next to it.
`tomllib` is part of the Python standard library.
"""

import copy
import tomllib

from .paths import CONFIG_FILE


def load_settings() -> dict:
    """Return all settings as a nested dictionary (a fresh copy each call)."""
    with CONFIG_FILE.open("rb") as handle:
        return tomllib.load(handle)


def with_overrides(settings: dict, section: str, **changes) -> dict:
    """Return a copy of `settings` with some values in one section replaced.

    Used by the sensitivity analysis, e.g.
    with_overrides(settings, "budget", call_minutes=45).
    The original dictionary is never modified.
    """
    changed = copy.deepcopy(settings)
    for key, value in changes.items():
        if key not in changed[section]:
            raise KeyError(f"Unknown setting {section}.{key}")
        changed[section][key] = value
    return changed
