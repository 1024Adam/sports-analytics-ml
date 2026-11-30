"""Cross-process locks for local data and artifact paths."""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class FileLockTimeoutError(TimeoutError):
    """Raised when a path lock cannot be acquired within its configured timeout."""


@contextmanager
def file_lock(target: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Lock a target path across local processes until the context exits.

    Lock files live outside the data tree and are intentionally not unlinked: removing a lock
    inode while another process has it open could allow a third process to bypass the lock.
    """
    if timeout < 0:
        raise ValueError(f"timeout must be non-negative, got {timeout}.")

    canonical = str(target.resolve())
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    lock_dir = Path(tempfile.gettempdir()) / f"sports-ml-locks-{os.getuid()}"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{digest}.lock"
    lock_file = lock_path.open("a+b")
    deadline = time.monotonic() + timeout
    acquired = False

    try:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FileLockTimeoutError(
                        f"Timed out after {timeout:g}s waiting for lock on '{target}'."
                    ) from None
                time.sleep(min(0.05, remaining))
        yield
    finally:
        if acquired:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()
