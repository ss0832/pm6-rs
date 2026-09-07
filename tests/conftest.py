# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared pytest configuration.

The `slow` marker is registered in ``pyproject.toml``; this gives it teeth. Without
``--runslow`` the long cases are deselected, so an ordinary ``pytest tests/`` is a
few minutes rather than the better part of an hour -- which matters because a suite
nobody runs locally is a suite that only fails in CI.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run the cases marked `slow`: molecular dynamics, the full CLI product",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
