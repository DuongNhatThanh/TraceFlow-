from abc import ABC, abstractmethod
from queue import Queue
from typing import Optional

import numpy as np


class BaseCamera(ABC):

    def __init__(self, uri: str, queue_maxsize: int = 1):
        self.uri = uri
        self.queue: Queue = Queue(maxsize=queue_maxsize)
        self._running = False
        self._fps: Optional[float] = None
        self._width: Optional[int] = None
        self._height: Optional[int] = None

    @property
    def fps(self) -> Optional[float]:
        return self._fps

    @property
    def width(self) -> Optional[int]:
        return self._width

    @property
    def height(self) -> Optional[int]:
        return self._height

    @property
    def is_running(self) -> bool:
        return self._running

    @abstractmethod
    def start(self):
        pass

    @abstractmethod
    def stop(self):
        pass

    @abstractmethod
    def get_frame(self) -> Optional[np.ndarray]:
        pass

    @abstractmethod
    def release(self):
        pass
