"""Inference module for hand landmarks and face bbox."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp


class InferenceEngine:
    def __init__(self, min_detection_confidence: float, use_face_mesh: bool):
        self.min_detection_confidence = min_detection_confidence
        self.use_face_mesh = use_face_mesh
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
        )
        if self.use_face_mesh:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_detection_confidence,
            )
            self._face = None
        else:
            self._face = mp.solutions.face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=min_detection_confidence,
            )
            self._face_mesh = None

    def close(self) -> None:
        self._hands.close()
        if self._face:
            self._face.close()
        if self._face_mesh:
            self._face_mesh.close()

    def run(self, frame_bgr) -> Dict[str, object]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width = frame_bgr.shape[:2]

        hands_result = self._hands.process(frame_rgb)
        face_result = None
        face_mesh_result = None
        if self._face:
            face_result = self._face.process(frame_rgb)
        if self._face_mesh:
            face_mesh_result = self._face_mesh.process(frame_rgb)

        hands: List[Dict[str, List[Tuple[int, int]]]] = []
        if hands_result.multi_hand_landmarks:
            for hand_landmarks in hands_result.multi_hand_landmarks:
                points: List[Tuple[int, int]] = []
                for lm in hand_landmarks.landmark:
                    x = min(max(int(lm.x * width), 0), width - 1)
                    y = min(max(int(lm.y * height), 0), height - 1)
                    points.append((x, y))
                hands.append({"landmarks": points})

        face_bbox: Optional[Tuple[int, int, int, int]] = None
        mouth_rect: Optional[Tuple[int, int, int, int]] = None

        if face_mesh_result and face_mesh_result.multi_face_landmarks:
            landmarks = face_mesh_result.multi_face_landmarks[0].landmark
            xs = [int(lm.x * width) for lm in landmarks]
            ys = [int(lm.y * height) for lm in landmarks]
            min_x, max_x = max(min(xs), 0), min(max(xs), width - 1)
            min_y, max_y = max(min(ys), 0), min(max(ys), height - 1)
            face_bbox = (min_x, min_y, max_x - min_x, max_y - min_y)

            mouth_ids = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78]
            mouth_xs = [int(landmarks[i].x * width) for i in mouth_ids]
            mouth_ys = [int(landmarks[i].y * height) for i in mouth_ids]
            m_min_x, m_max_x = max(min(mouth_xs), 0), min(max(mouth_xs), width - 1)
            m_min_y, m_max_y = max(min(mouth_ys), 0), min(max(mouth_ys), height - 1)
            mouth_rect = (m_min_x, m_min_y, m_max_x - m_min_x, m_max_y - m_min_y)
        elif face_result and face_result.detections:
            best = max(
                face_result.detections,
                key=lambda det: det.score[0] if det.score else 0.0,
            )
            rel_box = best.location_data.relative_bounding_box
            x = int(rel_box.xmin * width)
            y = int(rel_box.ymin * height)
            w = int(rel_box.width * width)
            h = int(rel_box.height * height)
            x = max(x, 0)
            y = max(y, 0)
            w = min(w, width - x)
            h = min(h, height - y)
            if w > 0 and h > 0:
                face_bbox = (x, y, w, h)

        return {"hands": hands, "face_bbox": face_bbox, "mouth_rect": mouth_rect}
