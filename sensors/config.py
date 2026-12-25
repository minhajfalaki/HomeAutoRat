"""config/sensors.yaml access. A value marked `pending: datasheet` raises PendingValue unless the config was loaded with
allow_pending=True (development only); every pending value used is recorded in `used_pending`, and the logger writes that list."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "config" / "sensors.yaml"


class PendingValue(RuntimeError):
    pass


class SensorConfig:
    def __init__(self, path: str | Path = DEFAULT, allow_pending: bool = False, overrides: dict | None = None):
        self.path = Path(path)
        self.raw = yaml.safe_load(open(self.path, encoding="utf-8"))
        self.allow_pending = allow_pending
        self.used_pending: list[str] = []
        self.overrides = overrides or {}          # "section.key" -> value (tests, robustness runs)

    def get(self, dotted: str):
        """The value of an entry (entries are {value, source|tuning|pending, ...} or plain values)."""
        if dotted in self.overrides:
            return self.overrides[dotted]
        node = self.raw
        for k in dotted.split("."):
            node = node[k]
        if isinstance(node, dict) and "value" in node:
            if node.get("pending"):
                if not self.allow_pending or node["value"] is None:
                    raise PendingValue(f"{dotted}: pending datasheet value (config/sensors.yaml)"
                                       + ("" if node["value"] is not None else ", and no provisional value"))
                if dotted not in self.used_pending:
                    self.used_pending.append(dotted)
            return node["value"]
        return node

    def section(self, name: str) -> dict:
        return self.raw[name]
