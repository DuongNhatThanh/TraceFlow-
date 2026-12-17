import argparse
import time

import numpy as np
import torch
import yaml

from camera_decoder import VideoCamera
from sam2_tracker import SAM2Tracker
from utils import FPSTracker, Logger, VideoWriter


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main(config_path: str):
    config = load_config(config_path)

    write_video = config.get("write_video", True)
    fill_skipped_frames = config.get("fill_skipped_frames", True)
    respect_fps = config.get("respect_fps", True)

    sam2_checkpoint = config["sam2_checkpoint"]
    model_cfg = config["model_cfg"]
    video_path = config["video_path"]
    bbox = np.array(config["bbox"], dtype=np.float32)

    logger = Logger()
    logger.info("Starting tracking pipeline")

    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    camera = VideoCamera(video_path, respect_fps=respect_fps)
    camera.start()

    time.sleep(1)
    frame = camera.get_frame()
    if frame is None:
        raise RuntimeError("Failed to read first frame")

    tracker = SAM2Tracker(sam2_checkpoint, model_cfg)
    tracker.initialize(frame, bbox)
    fps_tracker = FPSTracker()
    fps_tracker.start()

    writer = None
    if write_video:
        logger.warning(
            "Video writing enabled: FPS may be slower than normal due to writing overhead"
        )
        video_fps = int(camera.fps)
        width = camera.width
        height = camera.height
        output_path = config["output_path"]
        writer = VideoWriter(
            output_path,
            video_fps,
            width,
            height,
            queue_maxsize=10,
        )
        writer.start()

    target_fps = camera.fps
    frame_interval = 1.0 / target_fps

    while True:
        if not camera.is_running:
            break

        frame = camera.get_frame()

        if frame is None:
            continue

        inference_start = time.time()
        mask, bbox = tracker.track(frame)
        inference_time = time.time() - inference_start

        if writer is not None:
            state = tracker.get_state()
            fps = fps_tracker.get_fps()
            writer.write_frame(frame, mask, bbox, state, fps)

            if fill_skipped_frames:
                skipped_frames = int(inference_time / frame_interval)

                if skipped_frames > 0 and writer is not None:
                    for _ in range(skipped_frames):
                        skipped_frame = camera.get_frame()
                        if skipped_frame is None:
                            break

                        writer.write_frame(skipped_frame, mask, bbox, state, fps)

        fps_tracker.update()

    logger.info("Tracking pipeline completed")

    camera.release()

    if writer is not None:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Long-term single object tracking")
    parser.add_argument(
        "--config",
        type=str,
        default="main_configs/demo_1.yaml",
        help="Path to configuration YAML file",
    )
    args = parser.parse_args()
    main(args.config)
