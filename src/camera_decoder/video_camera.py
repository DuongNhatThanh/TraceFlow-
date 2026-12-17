import threading
import time
from queue import Empty
from typing import Optional

import cv2
import numpy as np

from camera_decoder.base import BaseCamera


class VideoCamera(BaseCamera):
    """Simple camera decoder module for testing."""

    def __init__(
        self,
        uri: str,
        queue_maxsize: int = 1,
        wait_for_queue: bool = True,
        respect_fps: bool = True,
    ):
        """
        Args:
            uri: Path to video file.
            queue_maxsize: Maximum size of the frame queue.
            wait_for_queue: If True, wait for queue to have space before appending.
                            If False, remove oldest frame when queue is full.
            respect_fps: If True, wait for target FPS before reading next frame.
                          If False, read frames as fast as possible.
        """
        super().__init__(uri, queue_maxsize)
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._frame_interval = 0.0
        self._wait_for_queue = wait_for_queue
        self._respect_fps = respect_fps
        self._total_frames: Optional[int] = None

    @property
    def total_frames(self) -> Optional[int]:
        return self._total_frames

    def _read_loop(self):
        last_frame_time = time.time()

        while self._running:
            if self._wait_for_queue:
                while not self.queue.empty() and self._running:
                    time.sleep(0.001)
            else:
                if not self.queue.empty():
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        pass

            ret, frame = self._cap.read()
            if not ret:
                self._running = False
                continue

            try:
                self.queue.put(frame, block=True, timeout=0.1)
            except Exception:
                continue

            if self._respect_fps and self._frame_interval > 0:
                elapsed = time.time() - last_frame_time
                sleep_time = max(0, self._frame_interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                last_frame_time = time.time()

    def start(self):
        if self._running:
            return

        self._cap = cv2.VideoCapture(self.uri)
        if not self._cap or not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.uri}")

        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self._respect_fps and self._fps > 0:
            self._frame_interval = 1.0 / self._fps
        else:
            self._frame_interval = 0.0

        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def get_frame(self) -> Optional[np.ndarray]:
        try:
            return self.queue.get_nowait()
        except Empty:
            return None

    def release(self):
        self.stop()
        if self._cap:
            self._cap.release()
            self._cap = None
