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
    "Append-only, written by the code. One line per training session, evaluation or note; newest at the bottom.\n"
    "Results are summarised in RESULTS.md. Columns: id = run or eval id; where = its files; "
    "harness commit = the code version that produced it (-dirty: uncommitted changes).\n\n"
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


REPO_URL = "https://github.com/Afras99/lewm-experiments/commit/"


def _commit_link() -> str:
    c = _commit()
    # a clean commit links to its code on GitHub; -dirty has no commit to link to
    return f"[{c}]({REPO_URL}{c})" if c not in ("-",) and not c.endswith("-dirty") else c


def log(kind: str, id_: str, result: str, where: str = "") -> None:
    if not LOG.exists():
        LOG.write_text(HEADER)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    clean = lambda s: str(s).replace("|", "/").replace("\n", " ")
    with LOG.open("a") as f:
        f.write(f"| {when} | {kind} | {clean(id_)} | {clean(result)} | {clean(where)} | {_commit_link()} |\n")
