import time
from collections import deque
from typing import Optional

from utils.logger import Logger


class FPSTracker:
    def __init__(
        self,
        print_interval: float = 5.0,
        warmup_time: float = 2.0,
        window_size: float = 20.0,
        log_dir: str = "logs",
    ):
        """
        Args:
            print_interval: Time interval in seconds between FPS prints.
            warmup_time: Time in seconds to wait before starting FPS tracking.
            window_size: Time window in seconds for FPS calculation. Old records outside this window are removed.
            log_dir: Directory to store log files.
        """
        self.print_interval = print_interval
        self.warmup_time = warmup_time
        self.window_size = window_size
        self.timestamps: deque = deque()
        self.warmup_end_time: Optional[float] = None
        self.last_print_time: Optional[float] = None
        self._fps = 0.0
        self.logger = Logger(log_dir)

    def start(self):
        start_time = time.time()
        if self.warmup_time > 0:
            self.warmup_end_time = start_time + self.warmup_time
        else:
            self.warmup_end_time = start_time
        self.last_print_time = start_time

    def update(self):
        current_time = time.time()

        if not self.warmup_end_time:
            self.start()

        if current_time < self.warmup_end_time:
            return

        self.timestamps.append(current_time)

        # Remove timestamps outside the window
        cutoff_time = current_time - self.window_size
        while self.timestamps and self.timestamps[0] < cutoff_time:
            self.timestamps.popleft()

        if len(self.timestamps) > 1:
            time_span = self.timestamps[-1] - self.timestamps[0]
            self._fps = (len(self.timestamps) - 1) / time_span if time_span > 0 else 0.0
        else:
            self._fps = 0.0

        if current_time - self.last_print_time >= self.print_interval:
            message = f"[FPS] {self._fps:.2f} fps"
            self.logger.info(message)
            self.last_print_time = current_time

    def get_fps(self) -> float:
        return self._fps
