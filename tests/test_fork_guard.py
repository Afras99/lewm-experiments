import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHILD = """
import os, sys
sys.path.insert(0, {root!r})
import lancedb
if {guard}:
    from lewm_harness.train import _quiet_forked_workers
    _quiet_forked_workers()
pid = os.fork()
if pid == 0:
    os._exit(0)
os.waitpid(pid, 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_workers_do_not_print_lancedb_warning():
    pytest.importorskip("lancedb")
    def warnings_in_child(guard):
        r = subprocess.run([sys.executable, "-c", CHILD.format(root=str(ROOT), guard=guard)],
                           capture_output=True, text=True, timeout=120)
        return r.stderr.count("fork support is experimental")
    assert warnings_in_child(True) == 0
