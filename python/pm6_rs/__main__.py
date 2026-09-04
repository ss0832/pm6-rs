# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the pm6-rs command line as ``python -m pm6_rs``.

``pip install`` puts a ``pm6-rs`` console script on PATH — except when it does
not. A ``--user`` install drops it in a per-user Scripts/bin directory that is
frequently absent from PATH (pip says so itself, in a warning most people scroll
past), and inside a container or a CI step the same thing happens for want of an
activated environment.

``python -m pm6_rs`` needs none of that: if the package imported, this runs. It is
the same entry point the console script uses, so the two cannot drift.
"""

from __future__ import annotations

from .cli import _entry

if __name__ == "__main__":
    # `_entry` calls `sys.exit` itself, so there is no status to forward here.
    _entry()
