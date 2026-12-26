"""Find the head's position and facing direction with MediaPipe's face model.

Uses the same coordinates as track_hands: X toward the person's right, Y up,
Z out from the camera.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from track_hands import to_mp_image

MODEL = Path(__file__).parent / "models" / "face_landmarker.task"
# The vertical field of view MediaPipe assumes when it computes the face's pose.
MEDIAPIPE_VFOV = 63
CLOSEUP = 5  # width of the close-up, in face widths
MIN_CLOSEUP = 200


@dataclass
class Head:
    pixels: np.ndarray  # (478, 2) landmark positions in the image
    position: np.ndarray  # centre of the head in metres
    facing: np.ndarray  # unit vector pointing out of the face
    up: np.ndarray  # unit vector pointing out of the top of the head


class HeadTracker:
    def __init__(self):
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_facial_transformation_matrixes=True,
            )
        )
        self._section = None  # (corner, size) where the face was last found
        self._calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._landmarker.close()

    def locate(self, frame, timestamp, hfov, face_pixels=None):
        """Return the Head in this frame, or None.

        The face model shrinks its input a lot, so it misses small faces in a big frame.
        Given roughly where the face is, it looks at just that part of the picture.
        Otherwise it searches square sections, which reaches about 2 metres.
        """
        height, width = frame.shape[:2]
        size = min(height, width)
        spare = np.array([width - size, height - size])
        sections = [(spare // 2, size), (spare * 0, size), (spare, size)]
        # Stay with a section while it works, so the model can follow the face smoothly.
        if self._section and self._section[1] <= size:
            sections.insert(0, self._section)
        if face_pixels is not None:
            closeup = self._closeup(face_pixels, width, height)
            # When the close-up moves, the model first looks where the face used to be. Try twice.
            sections = [closeup, closeup] + sections[-3:]
        for section in sections:
            (x, y), size = section
            # Several calls can share a frame, but each needs a later timestamp.
            self._calls = max(self._calls + 1, timestamp * 5)
            image = to_mp_image(frame[y:y + size, x:x + size])
            result = self._landmarker.detect_for_video(image, self._calls)
            if result.face_landmarks:
                self._section = section
                return to_head(result, np.array([x, y]), size, width, height, hfov)
        self._section = None
        return None

    def _closeup(self, face_pixels, width, height):
        """A square around the face, kept still until the face moves or changes size."""
        center = face_pixels.mean(axis=0)
        wanted = np.ptp(face_pixels, axis=0).max() * CLOSEUP
        if self._section:
            corner, size = self._section
            off_center = np.abs(center - corner - size / 2).max() / size
            if off_center < 0.2 and 0.6 < size / wanted < 1.7:
                return self._section
        size = int(np.clip(wanted, MIN_CLOSEUP, min(width, height)))
        corner = np.clip(center - size / 2, 0, [width - size, height - size]).astype(int)
        return corner, size


def to_head(result, corner, size, width, height, hfov):
    pixels = corner + size * np.array([[p.x, p.y] for p in result.face_landmarks[0]])
    # MediaPipe's pose is in cm for its own imaginary camera, centred on the section.
    # Keep the head on the same pixel, but re-aim and rescale it for the real camera.
    pose = np.array(result.facial_transformation_matrixes[0])
    x, y, z = pose[:3, 3] * [1, 1, -1]
    assumed_focal = size / 2 / np.tan(np.radians(MEDIAPIPE_VFOV) / 2)
    focal = width / 2 / np.tan(np.radians(hfov) / 2)
    offset = corner + size / 2 - [width / 2, height / 2]
    across = offset[0] + assumed_focal * x / z
    up = -offset[1] + assumed_focal * y / z
    ray = np.array([across / focal, up / focal, -1])
    position = ray * z * focal / assumed_focal / 100
    axes = turn_between(np.array([x / z, y / z, -1]), ray) @ pose[:3, :3]
    axes /= np.linalg.norm(axes, axis=0)
    # MediaPipe has X right in the image and Z toward the camera; flip to the user's view.
    flip = [-1, 1, -1]
    return Head(pixels, position * flip, axes[:, 2] * flip, axes[:, 1] * flip)


def turn_between(a, b):
    """The smallest rotation that turns direction a into direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        return np.eye(3)
    return cv2.Rodrigues(axis / sine * np.arctan2(sine, a @ b))[0]
