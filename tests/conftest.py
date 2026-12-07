"""Shared test setup.

Two things happen here before any test module is imported:

1. Optional third-party packages are stubbed *only when they are not installed*.
   The individual test modules used to replace ``httpx`` and friends with a
   ``MagicMock`` unconditionally, which broke FastAPI's ``TestClient`` (it needs
   the real ``httpx``) and meant the API tests could never run.
2. ``Settings`` is stopped from reading the developer's local ``.env`` so the
   suite behaves the same on a laptop, in Docker and in CI.
"""
from __future__ import annotations

import importlib
import os
import sys
from unittest.mock import MagicMock

os.environ.setdefault("TRADING_MODE", "paper")

for _module_name in ("feedparser", "gymnasium", "httpx", "yfinance"):
    try:
        importlib.import_module(_module_name)
    except Exception:  # pragma: no cover - depends on the local environment
        sys.modules[_module_name] = MagicMock()

from app.config import Settings, get_settings  # noqa: E402

Settings.model_config["env_file"] = None
get_settings.cache_clear()
