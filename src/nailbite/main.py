import argparse
import json
import os
import signal
import time
from dataclasses import dataclass

import cv2

from nailbite.capture import FrameCapture
from nailbite.episode import EpisodeDetector
from nailbite.features import compute_features
from nailbite.inference import InferenceEngine
from nailbite.logging import EpisodeLogger
from nailbite.stimulus import Stimulus


@dataclass
class AppConfig:
    raw: dict


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return AppConfig(raw=data)


def main() -> int:
    parser = argparse.ArgumentParser(description="Nail-biting detector")
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--preview", action="store_true", help="Show webcam preview window")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config not found: {args.config}")

    config = load_config(args.config)

    cam_cfg = config.raw["camera"]
    inf_cfg = config.raw["inference"]
    mouth_cfg = config.raw["mouth_region"]
    contact_cfg = config.raw["contact"]
    episode_cfg = config.raw["episode"]
    log_cfg = config.raw["logging"]
    stimulus_cfg = config.raw["stimulus"]

    capture = FrameCapture(
        device=cam_cfg["device"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
    )
    engine = InferenceEngine(
        min_detection_confidence=inf_cfg["min_detection_confidence"],
        use_face_mesh=inf_cfg.get("use_face_mesh", False),
    )
    episodes = EpisodeDetector(
        min_start_s=episode_cfg["min_start_seconds"],
        end_gap_s=episode_cfg["end_gap_seconds"],
        min_duration_s=episode_cfg["min_duration_seconds"],
    )
    logger = EpisodeLogger(
        log_dir=log_cfg["log_dir"],
        save_thumbnails=log_cfg["save_thumbnails"],
        thumbnail_format=log_cfg.get("thumbnail_format", "jpg"),
        positive_subdir=log_cfg.get("positive_subdir", "positives"),
        candidate_subdir=log_cfg.get("candidate_subdir", "candidates"),
    )
    stimulus = Stimulus(
        sound_cfg=stimulus_cfg.get("sound", {}),
        notify_cfg=stimulus_cfg.get("desktop_notify", {}),
        email_cfg=stimulus_cfg.get("email", {}),
    )
    capture.start()

    print("Loaded config with keys:", ", ".join(config.raw.keys()))
    print("Capture started. Press 'q' to quit.")

    stop_requested = False

    def _handle_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    last_draw = time.time()
    frames = 0
    fps = 0.0
    frame_index = 0
    last_inference = {"hands": [], "face_bbox": None}
    last_features = {
        "mouth_rect": None,
        "mouth_inner_rect": None,
        "inside_mouth": False,
        "fingertips_in_mouth": 0,
        "hand_count": 0,
        "min_normalized_distance": None,
    }
    consecutive_contact = 0

    try:
        while True:
            if stop_requested:
                break

            frame, _ts = capture.read_latest()
            if frame is None:
                time.sleep(0.01)
                continue

            frame_index += 1
            if frame_index % max(1, inf_cfg["process_every_n_frames"]) == 0:
                last_inference = engine.run(frame)
                last_features = compute_features(
                    last_inference["hands"],
                    last_inference["face_bbox"],
                    mouth_cfg,
                    mouth_rect_override=last_inference.get("mouth_rect"),
                )

                contact_positive = bool(last_features["inside_mouth"])
                min_norm = last_features["min_normalized_distance"]
                if min_norm is not None and min_norm < contact_cfg["distance_threshold"]:
                    contact_positive = True
                if contact_cfg.get("require_inside_mouth", False):
                    contact_positive = bool(last_features["inside_mouth"])
                if last_features["fingertips_in_mouth"] < contact_cfg.get("min_fingertips_in_mouth", 1):
                    contact_positive = False
                if contact_cfg.get("require_hand_detected", False) and last_features["hand_count"] == 0:
                    contact_positive = False

                if contact_positive:
                    consecutive_contact += 1
                else:
                    consecutive_contact = 0

                min_frames = int(contact_cfg.get("min_consecutive_frames", 1))
                if min_frames > 1 and consecutive_contact < min_frames:
                    contact_positive = False

                now_ts = time.time()
                events = episodes.update(now_ts, contact_positive)
                for event in events:
                    if event["type"] == "start":
                        print("Episode started")
                    elif event["type"] == "end":
                        print(
                            "Episode ended",
                            f"duration={event['duration']:.2f}s",
                        )
                    elif event["type"] == "candidate_start":
                        print("Candidate started")
                    elif event["type"] == "candidate_abort":
                        print("Candidate aborted")

                    if event["type"] in ("start", "end"):
                        subdir = "positive"
                    elif event["type"].startswith("candidate"):
                        subdir = "candidate"
                    else:
                        subdir = None

                    thumb_path = logger.save_thumbnail(frame, event["type"], now_ts, subdir=subdir)
                    stimulus_result = None
                    if event["type"] == "start":
                        stimulus_result = stimulus.on_episode_start(thumb_path)
                    logger.log_event(
                        {
                            "type": event["type"],
                            "ts": now_ts,
                            "state": episodes.state,
                            "contact_positive": contact_positive,
                            "min_normalized_distance": last_features["min_normalized_distance"],
                            "inside_mouth": last_features["inside_mouth"],
                            "thumbnail": thumb_path,
                            "stimulus": stimulus_result,
                            "duration": event.get("duration"),
                            "start_ts": event.get("start_ts"),
                        }
                    )

            if args.preview:
                frames += 1
                now = time.time()
                if now - last_draw >= 1.0:
                    fps = frames / (now - last_draw)
                    frames = 0
                    last_draw = now

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                state_text = f"State: {episodes.state}"
                cv2.putText(
                    frame,
                    state_text,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                face_bbox = last_inference["face_bbox"]
                if face_bbox:
                    x, y, w, h = face_bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                mouth_rect = last_features["mouth_rect"]
                if mouth_rect:
                    mx, my, mw, mh = mouth_rect
                    cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (0, 255, 255), 2)
                mouth_inner = last_features["mouth_inner_rect"]
                if mouth_inner:
                    ix, iy, iw, ih = mouth_inner
                    cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), (0, 200, 255), 2)

                for hand in last_inference["hands"]:
                    for px, py in hand["landmarks"]:
                        cv2.circle(frame, (px, py), 2, (0, 255, 0), -1)

                cv2.imshow("nail-biting detector", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if cv2.getWindowProperty("nail-biting detector", cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                time.sleep(0.01)
    finally:
        capture.stop()
        engine.close()
        if args.preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
