#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project Paths from .env
=======================
Loads KEY=VALUE lines from the project .env file into os.environ.

The file is located by NGD_ENV_FILE if set, otherwise <project>/.env.
A missing file is not an error: callers fall back to explicit arguments.

Usage:
    from lib.env import load_env
    load_env()
    ckpt_dir = os.environ.get("NGD_CKPT_DIR")

Author: Behnam Kazemivash
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Load the .env file into os.environ; return the resulting values."""
    path = Path(path or os.environ.get("NGD_ENV_FILE", PROJECT_ROOT / ".env"))
    values: dict[str, str] = {}
    if not path.is_file():
        return values

    for line in path.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, val = (s.strip() for s in line.split("=", 1))
        val = os.path.expandvars(val.strip("'\""))
        os.environ.setdefault(key, val)
        values[key] = os.environ[key]
    return values
