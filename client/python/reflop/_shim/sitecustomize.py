# SPDX-License-Identifier: Apache-2.0
# Loaded by `reflop run`: maps "cuda" to the reflop device in this process.
import os


def _chain() -> None:
    """Run the sitecustomize this one hides (the distribution's, conda's,
    coverage's), as Python would have without `reflop run`."""
    import importlib.machinery
    import importlib.util
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None or spec.origin == __file__:
        return
    try:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    except Exception as e:  # noqa: BLE001 - as site.py does: report and go on
        sys.stderr.write(f"Error in sitecustomize ({spec.origin}): {type(e).__name__}: {e}\n")


_chain()

if os.environ.get("REFLOP_SHIM") == "1":
    if os.environ.get("REFLOP_DEBUG", "") not in ("", "0"):
        # A hung program prints nothing (issue #8): `kill -USR1 <pid>` or
        # Ctrl-\ dumps every thread's Python stack and lets it run on.
        import faulthandler
        import signal

        for _name in ("SIGUSR1", "SIGQUIT"):
            _sig = getattr(signal, _name, None)
            if _sig is not None:
                try:
                    faulthandler.register(_sig, all_threads=True, chain=False)
                except (RuntimeError, ValueError, OSError):
                    pass
    try:
        from reflop import shim

        shim.install()
    except ModuleNotFoundError as e:
        # Another Python started by the program (a tool, a helper with its
        # own interpreter) inherits `reflop run`'s environment but not
        # reflop: nothing to do there.
        if e.name != "reflop" or os.environ.get("REFLOP_DEBUG", "") not in ("", "0"):
            import sys

            sys.stderr.write(f"reflop: shim not installed: {e}\n")
    except Exception as e:  # noqa: BLE001
        import sys

        sys.stderr.write(f"reflop: shim not installed: {e}\n")
