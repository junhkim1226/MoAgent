"""Path helpers for source checkouts and installed package use."""

from __future__ import annotations

import os
from pathlib import Path


def package_dir() -> Path:
    """Return the installed moagent package directory."""
    return Path(__file__).resolve().parent


def project_root() -> Path:
    """Return the data/work directory used by MoAgent.

    In a source checkout this is the repository root. In an installed package,
    it defaults to the current working directory. Set MOAGENT_BASE_DIR to
    override this explicitly.
    """
    env_value = os.environ.get("MOAGENT_BASE_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()

    pkg_dir = package_dir()
    if pkg_dir.parent.name == "src":
        return pkg_dir.parents[1]
    return Path.cwd().resolve()
