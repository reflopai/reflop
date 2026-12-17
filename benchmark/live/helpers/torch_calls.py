# SPDX-License-Identifier: Apache-2.0
"""Runs rows of live/torch_calls.py under `reflop run` (a16_torch_calls).

    reflop run python torch_calls.py [--absent i,j,...] <index> ...
    python torch_calls.py --list-absent        (natively: which APIs this PyTorch lacks)

Prints one JSON line per row, in order, as soon as it finishes: what the
program did ("ok", "raised", "timeout", or "absent" when the installed
PyTorch has no such API), the class of what it raised ("reflop" for a
reFLOP error) and the message."""

from __future__ import annotations

import importlib
import json
import os
import signal
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # benchmark/, for live.torch_calls

from live.torch_calls import CALLS, PRELUDE  # noqa: E402

TIMEOUT = 60  # seconds a row may take
RESTART = 75  # exit status: the rest of the rows need a new process


class RowTimeout(BaseException):
    pass


def _alarm(_sig, _frame):
    raise RowTimeout(f"the row ran past {TIMEOUT} s")


def present(api: str) -> bool:
    """The installed PyTorch has this dotted name (importing its modules)."""
    parts = api.split(".")
    obj = importlib.import_module(parts[0])
    for i, name in enumerate(parts[1:], 2):
        if hasattr(obj, name):
            obj = getattr(obj, name)
            continue
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            return False
    return True


def list_absent() -> None:
    """Natively (no reflop run): the rows whose API this PyTorch lacks."""
    print(json.dumps([i for i, c in enumerate(CALLS) if c.raises == "reflop" and not present(c.api())]))


def main() -> None:
    if sys.argv[1:] == ["--list-absent"]:
        list_absent()
        return
    from reflop.errors import ReflopError
    from reflop.trace import UnsupportedOperatorError

    args = sys.argv[1:]
    native_absent: set[int] = set()
    if args and args[0].startswith("--absent="):
        native_absent = {int(i) for i in args[0].removeprefix("--absent=").split(",") if i}
        args = args[1:]
    signal.signal(signal.SIGALRM, _alarm)
    for i in map(int, args):
        row = CALLS[i]
        ns: dict = {"__name__": "a16"}
        signal.alarm(TIMEOUT)
        try:
            # An API this PyTorch lacks is absent, not limited, unless the
            # row expects PyTorch's own error for it. Absent natively and
            # under the shim both: one the shim drops is a failure.
            if i in native_absent and not present(row.api()):
                print(json.dumps({"index": i, "call": row.call, "outcome": "absent", "error": "",
                                  "message": f"{row.api()} is not in PyTorch {__import__('torch').__version__}"}),
                      flush=True)
                continue
            exec(compile(PRELUDE, "<prelude>", "exec"), ns)  # noqa: S102 - the checked-in manifest
            exec(compile(row.program, f"<{row.call}>", "exec"), ns)  # noqa: S102
            out = {"outcome": "ok", "error": "", "message": ""}
        except RowTimeout as e:
            out = {"outcome": "timeout", "error": "", "message": str(e)}
        except (ReflopError, UnsupportedOperatorError) as e:
            out = {"outcome": "raised", "error": "reflop", "message": str(e)[:2000]}
        except BaseException as e:  # noqa: BLE001 - every failure is a result
            out = {"outcome": "raised", "error": type(e).__name__, "message": str(e)[:1000],
                   "traceback": traceback.format_exc()[-3000:]}
        finally:
            signal.alarm(0)
        print(json.dumps({"index": i, "call": row.call, **out}), flush=True)
        if out["outcome"] == "timeout" or (out["outcome"] == "raised" and row.expect == "pass"):
            # It may have left the session mid-request or a capture under
            # way: the later rows run in a new process, not in that state.
            # Its session is closed first (os._exit skips atexit), so it
            # does not wait on the Owner holding memory and a session slot.
            # Bounded: after a timeout a request may never come back, and
            # close() waits for the ones in flight.
            signal.alarm(10)
            try:
                import reflop

                reflop.close()
            except BaseException:  # noqa: BLE001, S110 - a wedged session: the Owner's TTL ends it
                pass
            signal.alarm(0)
            os._exit(RESTART)


if __name__ == "__main__":
    main()
