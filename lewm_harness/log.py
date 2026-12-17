"""Append-only experiment log (results/EXPERIMENTS.md).

Training and evaluation write one line each automatically; add your own notes with
`python scripts/lewm.py note "..."`. Never edit old lines: add a new one that corrects them.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from datetime import datetime, timezone

from .runs import REPO

LOG = Path(os.environ.get("LEWM_LOG", REPO / "results" / "EXPERIMENTS.md"))  # LEWM_LOG: tests only
HEADER = (
    "# Experiment log\n\n"
    "Append-only. One line per training session, evaluation or note. Newest at the bottom.\n\n"
    "| when (UTC) | kind | id | result | where | harness commit |\n"
    "|---|---|---|---|---|---|\n"
)


def _commit() -> str:
    try:
        # -dirty marks results produced with uncommitted harness changes
        return subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=7",
                               "--exclude", "*"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "-"


def log(kind: str, id_: str, result: str, where: str = "") -> None:
    if not LOG.exists():
        LOG.write_text(HEADER)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    clean = lambda s: str(s).replace("|", "/").replace("\n", " ")
    with LOG.open("a") as f:
        f.write(f"| {when} | {kind} | {clean(id_)} | {clean(result)} | {clean(where)} | {_commit()} |\n")
