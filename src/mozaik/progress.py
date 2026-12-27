"""Progress bars that stay readable everywhere.

In a terminal or a notebook kernel (``%run`` in Colab or Jupyter) bars update in place. When
the output is a plain stream (``!python ...`` in Colab, a log file, CI), every refresh would be a
new line, so bars refresh at most every 30 seconds there and act as a periodic log.
"""

from __future__ import annotations

import sys

from tqdm.auto import tqdm as _tqdm

PLAIN_STREAM_INTERVAL = 30.0  # seconds between lines when bars cannot update in place


def interactive() -> bool:
    """True in a terminal or a notebook kernel, where a bar can redraw itself."""
    try:
        if sys.stderr.isatty():
            return True
    except (AttributeError, ValueError):
        pass
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False


class tqdm(_tqdm):  # noqa: N801 - drop-in replacement for tqdm.auto.tqdm
    def __init__(self, *args, **kwargs):
        if not interactive():
            kwargs.setdefault("mininterval", PLAIN_STREAM_INTERVAL)
            kwargs.setdefault("maxinterval", PLAIN_STREAM_INTERVAL * 2)
        super().__init__(*args, **kwargs)
