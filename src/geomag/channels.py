"""Каналы потребления по MCC: офлайн, онлайн/удалённый и смешанный.

Списки MCC заданы в ``configs/study.toml`` до оценки и не пересматриваются по результатам.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import load_config


@dataclass(frozen=True)
class Channels:
    offline: tuple[int, ...]
    online: tuple[int, ...]
    mixed: tuple[int, ...]
    online_excluded_in_robustness: tuple[int, ...]

    @property
    def online_robust(self) -> tuple[int, ...]:
        """Онлайн-канал без MCC, исключаемых в проверке робастности (связь, 4814)."""
        excl = set(self.online_excluded_in_robustness)
        return tuple(c for c in self.online if c not in excl)

    def label(self, mcc: int) -> str:
        """Подпись канала для MCC: online / offline / mixed / other."""
        if mcc in self.online:
            return "online"
        if mcc in self.offline:
            return "offline"
        if mcc in self.mixed:
            return "mixed"
        return "other"

    def validate(self) -> None:
        """Каналы не пересекаются."""
        sets = {"offline": set(self.offline), "online": set(self.online), "mixed": set(self.mixed)}
        names = list(sets)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                common = sets[a] & sets[b]
                if common:
                    raise ValueError(f"MCC {sorted(common)} входят и в {a}, и в {b}")


def get_channels(cfg: dict[str, Any] | None = None) -> Channels:
    cfg = cfg or load_config()
    ch = cfg["channels"]
    out = Channels(
        offline=tuple(ch["offline"]),
        online=tuple(ch["online"]),
        mixed=tuple(ch["mixed"]),
        online_excluded_in_robustness=tuple(ch.get("online_robustness_exclude", ())),
    )
    out.validate()
    return out
