from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when project configuration is missing or inconsistent."""


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    missing = [name for name in _ENV_PATTERN.findall(value) if name not in os.environ]
    if missing:
        raise ConfigError(f"Missing environment variable(s): {', '.join(sorted(set(missing)))}")
    return _ENV_PATTERN.sub(lambda match: os.environ[match.group(1)], value)


@dataclass(frozen=True)
class ProjectConfig:
    values: dict[str, Any]
    source_path: Path

    def section(self, name: str) -> dict[str, Any]:
        value = self.values.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"Missing configuration section: {name}")
        return deepcopy(value)

    def get(self, dotted_path: str, default: Any = None) -> Any:
        current: Any = self.values
        for part in dotted_path.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return deepcopy(current)


def load_config(path: str | Path) -> ProjectConfig:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise ConfigError(f"Configuration file does not exist: {source}")
    with source.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise ConfigError("Configuration root must be a mapping")
    for required in ("data", "expression", "evaluation", "evolution", "llm"):
        if required not in values:
            raise ConfigError(f"Missing configuration section: {required}")
    return ProjectConfig(values=_expand_environment(values), source_path=source)
