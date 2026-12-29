"""Stop training on a key press: ``q`` saves a checkpoint and exits cleanly.

* In a terminal a background thread reads single key presses (no Enter needed).
* When stdin is a pipe, e.g. the input box Colab shows under ``!python ...`` or ``!bash ...``,
  a line ``q`` (q, then Enter) does the same.
* Elsewhere (Colab ``%run``, ``nohup``, CI) no key can reach the process; there the trainer
  catches ``KeyboardInterrupt`` instead (Ctrl+C, or the Stop button in Colab).
"""

from __future__ import annotations

import os
import stat
import sys
import threading

STOP_KEYS = (b"q", b"Q")


class KeyStop:
    """Sets :attr:`requested` when ``q`` is pressed.

    Args:
        enabled: Listen at all (only the main process should).
        fd: Read from this file descriptor instead of a terminal stdin (used by tests).
    """

    def __init__(self, enabled: bool = True, fd: int | None = None) -> None:
        self._requested = threading.Event()
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._saved_mode = None
        self.mode: str | None = None  # "key" (terminal), "line" (pipe) or None
        if not enabled:
            return
        if fd is None:
            fd = self._terminal_stdin()
            if fd is None:
                fd = self._pipe_stdin()
            if fd is None:
                return
        else:
            self.mode = "line"
        self._fd = fd
        self._thread = threading.Thread(target=self._listen, name="mozaik-keystop", daemon=True)
        self._thread.start()

    def _terminal_stdin(self) -> int | None:
        """The stdin descriptor in cbreak mode (keys arrive without Enter), or None."""
        try:
            if sys.stdin is None or not sys.stdin.isatty():
                return None
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._saved_mode = termios.tcgetattr(fd)
            tty.setcbreak(fd)  # Ctrl+C keeps working: signals stay enabled
            self.mode = "key"
            return fd
        except (ImportError, OSError, ValueError, AttributeError):
            self._saved_mode = None
            return None

    def _pipe_stdin(self) -> int | None:
        """The stdin descriptor if it is a pipe someone can write to (Colab's input box)."""
        try:
            fd = sys.stdin.fileno()
            if not stat.S_ISFIFO(os.fstat(fd).st_mode):
                return None
        except (AttributeError, OSError, ValueError):
            return None
        self.mode = "line"
        return fd

    def _listen(self) -> None:
        import select

        while not self._closing.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.2)
                if not ready:
                    continue
                key = os.read(self._fd, 1)
            except (OSError, ValueError):
                return
            if not key:  # end of input
                return
            if key in STOP_KEYS:
                self._requested.set()
                return

    @property
    def listening(self) -> bool:
        return self._thread is not None

    @property
    def requested(self) -> bool:
        return self._requested.is_set()

    def request(self) -> None:
        self._requested.set()

    def close(self) -> None:
        """Stop listening and give the terminal back its normal mode."""
        self._closing.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._saved_mode is not None and self._fd is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_mode)
            except (ImportError, OSError, ValueError, TypeError):
                pass
            self._saved_mode = None

    def __enter__(self) -> KeyStop:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
