from typing import Optional, Tuple

import numpy as np
import torch

from sam2.build_sam import build_sam2_camera_predictor
from utils.logger import Logger


class SAM2Tracker:
    def __init__(self, checkpoint: str, model_cfg: str, log_dir: str = "logs"):
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.predictor = build_sam2_camera_predictor(
            model_cfg, checkpoint, vos_optimized=True
        )
        self._state = "tracking"
        self._previous_state = None
        self.logger = Logger(log_dir)

    def initialize(self, frame, initial_bbox):
        self.predictor.load_first_frame(frame)
        self.predictor.add_new_prompt(frame_idx=0, obj_id=1, bbox=initial_bbox)

    def _update_state(self, has_bbox: bool):
        new_state = "tracking" if has_bbox else "missing"
        if new_state != self._state:
            self._state = new_state
            message = f"[STATE] Changed to: {self._state}"
            self.logger.info(message)

    def track(
        self, frame
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:

        # out_mask_logits.shape = (1, 1, H, W)
        out_obj_ids, out_mask_logits = self.predictor.track(frame)

        # mask.shape == (H, W)
        mask = out_mask_logits[0, 0] > 0.0

        # xs: all column indices where the mask is foreground
        # ys: all row indices where the mask is foreground
        ys, xs = torch.where(mask)
        has_bbox = xs.numel() > 0

        self._update_state(has_bbox)

        if has_bbox:
            mask_np = mask.cpu().numpy().astype(np.uint8) * 255
            bbox = (
                xs.min().item(),
                ys.min().item(),
                xs.max().item(),
                ys.max().item(),
            )
            return mask_np, bbox
        return None, None

    def get_state(self) -> str:
        return self._state
