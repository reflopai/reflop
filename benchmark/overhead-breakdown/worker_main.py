# SPDX-License-Identifier: Apache-2.0
"""Start reflop_worker outside reflopd, on the control socket (fd 3) and fd-passing socket (fd 4) it inherits.
With $LAB_WORKER_PROF set, the worker is instrumented (instrument.py) and writes its window totals there when it
exits. Run with the reflopd runtime's Python and PYTHONPATH=server/worker (direct.py does both)."""

import os
import sys

prof_path = os.environ.get("LAB_WORKER_PROF")
if prof_path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import instrument

    prof = instrument.Prof()
    instrument.install_worker(prof)
    instrument.dump_at_exit(prof, prof_path)

from reflop_worker.main import main  # noqa: E402

main()
