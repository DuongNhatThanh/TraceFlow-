import threading
from queue import Empty, Queue
from typing import Optional, Tuple

import cv2
import numpy as np


class VideoWriter:
    """Threaded video writer that writes frames asynchronously."""

    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        queue_maxsize: int = 10,
    ):
        """
        Args:
            output_path: Path to output video file.
            fps: Frames per second for the output video.
            width: Video width in pixels.
            height: Video height in pixels.
            queue_maxsize: Maximum size of the frame queue.
        """
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.queue_maxsize = queue_maxsize

        self._writer: Optional[cv2.VideoWriter] = None
        self._queue: Queue = Queue(maxsize=queue_maxsize)
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def _write_loop(self):
        """Background thread that writes frames from queue to video file."""
        while self._running:
            try:
                frame_data = self._queue.get(timeout=0.1)
            except Empty:
                continue

            if frame_data is None:
                break

            frame, mask, bbox, state, fps = frame_data

            if frame is None:
                continue

            output_frame = frame.copy()

            if mask is not None and bbox is not None:
                output_frame[mask > 0] = (
                    output_frame[mask > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
                )
                x1, y1, x2, y2 = bbox
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            if state is not None:
                cv2.putText(
                    output_frame,
                    f"State: {state}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            self._writer.write(output_frame)

    def start(self):
        if self._running:
            return

        self._writer = cv2.VideoWriter(
            self.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )

        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {self.output_path}")

        self._running = True
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._thread.start()

    def write_frame(
        self,
        frame: np.ndarray,
        mask: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        state: Optional[str] = None,
        fps: Optional[float] = None,
    ):
        """
        Enqueue a frame with annotations to be written to video.

        Args:
            frame: Frame to write (BGR format, shape: (H, W, 3))
            mask: Optional mask overlay (shape: (H, W), values: 0-255)
            bbox: Optional bounding box (x1, y1, x2, y2)
            state: Optional tracking state string
            fps: Optional FPS value to display
        """
        if not self._running:
            return

        try:
            self._queue.put_nowait((frame, mask, bbox, state, fps))
        except Exception:
            pass

    def stop(self):
        if not self._running:
            return

        self._running = False

        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def release(self):
        self.stop()
        if self._writer:
            self._writer.release()
            self._writer = None
