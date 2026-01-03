"""Feature extraction from landmarks and face bbox."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

FINGERTIP_IDS = (4, 8, 12, 16, 20)


def _mouth_region(face_bbox: Tuple[int, int, int, int], cfg: dict) -> Tuple[int, int, int, int]:
    x, y, w, h = face_bbox
    mouth_x = int(x + cfg["x_offset"] * w)
    mouth_y = int(y + cfg["y_offset"] * h)
    mouth_w = int(cfg["width"] * w)
    mouth_h = int(cfg["height"] * h)
    return mouth_x, mouth_y, mouth_w, mouth_h


def _inner_rect(rect: Tuple[int, int, int, int], ratio: float) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    inner_w = int(w * ratio)
    inner_h = int(h * ratio)
    inner_x = x + (w - inner_w) // 2
    inner_y = y + (h - inner_h) // 2
    return inner_x, inner_y, inner_w, inner_h


def compute_features(
    hands: List[Dict[str, List[Tuple[int, int]]]],
    face_bbox: Optional[Tuple[int, int, int, int]],
    mouth_region_cfg: dict,
    mouth_rect_override: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, object]:
    if face_bbox is None:
        return {
            "mouth_rect": None,
            "mouth_inner_rect": None,
            "inside_mouth": False,
            "fingertips_in_mouth": 0,
            "hand_count": len(hands),
            "min_normalized_distance": None,
        }

    mouth_rect = mouth_rect_override or _mouth_region(face_bbox, mouth_region_cfg)
    inner_ratio = float(mouth_region_cfg.get("inner_ratio", 1.0))
    inner_ratio = max(0.1, min(inner_ratio, 1.0))
    inner_rect = _inner_rect(mouth_rect, inner_ratio)
    mouth_x, mouth_y, mouth_w, mouth_h = mouth_rect
    inner_x, inner_y, inner_w, inner_h = inner_rect
    mouth_cx = mouth_x + mouth_w / 2.0
    mouth_cy = mouth_y + mouth_h / 2.0
    face_h = face_bbox[3]

    inside = False
    inside_count = 0
    min_norm = None

    for hand in hands:
        points = hand["landmarks"]
        for idx in FINGERTIP_IDS:
            if idx >= len(points):
                continue
            px, py = points[idx]
            if inner_x <= px <= inner_x + inner_w and inner_y <= py <= inner_y + inner_h:
                inside = True
                inside_count += 1
            dx = px - mouth_cx
            dy = py - mouth_cy
            dist = (dx * dx + dy * dy) ** 0.5
            norm = dist / face_h if face_h else None
            if norm is not None and (min_norm is None or norm < min_norm):
                min_norm = norm

    return {
        "mouth_rect": mouth_rect,
        "mouth_inner_rect": inner_rect,
        "inside_mouth": inside,
        "fingertips_in_mouth": inside_count,
        "hand_count": len(hands),
        "min_normalized_distance": min_norm,
    }
