from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Condition


class RWLock:
    """Writer preference prevents an endless stream of readers blocking writes."""

    def __init__(self) -> None:
        self.cv = Condition()
        self.readers = self.waiting = 0
        self.busy = False

    @contextmanager
    def read(self) -> Iterator[None]:
        """Share access until a writer queues."""
        with self.cv:
            self.cv.wait_for(lambda: not self.busy and not self.waiting)
            self.readers += 1
        try:
            yield
        finally:
            with self.cv:
                self.readers -= 1
                self.cv.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        """Wait for all readers and acquire exclusive access."""
        with self.cv:
            self.waiting += 1
            self.cv.wait_for(lambda: not self.busy and self.readers == 0)
            self.waiting -= 1
            self.busy = True
        try:
            yield
        finally:
            with self.cv:
                self.busy = False
                self.cv.notify_all()
