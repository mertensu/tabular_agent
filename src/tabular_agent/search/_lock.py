"""Cross-platform exclusive file lock (POSIX fcntl.flock, Windows msvcrt.locking)."""

from __future__ import annotations

import contextlib
import os
import threading
import time

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None  # type: ignore[assignment]

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _thread_lock_for(path: str) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def exclusive_file_lock(path: str, *, blocking: bool = True):
    """Acquire an exclusive file lock across threads and processes.

    Raises ``BlockingIOError`` immediately when ``blocking=False`` and the lock
    is already held.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    if fcntl is not None:
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        with open(path, "a+b") as handle:
            fcntl.flock(handle.fileno(), flags)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return

    if msvcrt is not None:
        tlock = _thread_lock_for(path)
        if not tlock.acquire(blocking=blocking):
            raise BlockingIOError(f"lock already held: {path}")
        try:
            with open(path, "a+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                fd = handle.fileno()
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if not blocking:
                            raise BlockingIOError(f"lock already held: {path}") from exc
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            tlock.release()
        return

    # Fallback if neither fcntl nor msvcrt exists: serialize threads in-process.
    tlock = _thread_lock_for(path)
    if not tlock.acquire(blocking=blocking):
        raise BlockingIOError(f"lock already held: {path}")
    try:
        yield
    finally:
        tlock.release()
