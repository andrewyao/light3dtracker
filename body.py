"""Find the body's joints with MediaPipe's pose model and place them in camera space.

Uses the same coordinates as track_hands: X toward the person's right, Y up,
Z out from the camera.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from track_hands import to_mp_image

MODEL = Path(__file__).parent / "models" / "pose_landmarker_full.task"
SIDES = ("Left", "Right")
# Landmark numbers in the pose model, as (left, right).
JOINTS = {"Shoulder": (11, 12), "Elbow": (13, 14), "Wrist": (15, 16),
          "Hip": (23, 24), "Knee": (25, 26), "Ankle": (27, 28)}
KNUCKLES = {"Left": [17, 19], "Right": [18, 20]}  # little and index finger
FACE = slice(0, 11)
EARS = [7, 8]
STEADY = [0, 7, 8, 11, 12]  # nose, ears and shoulders: visible even at a desk
MIN_VISIBILITY = 0.5
# A hand belongs to an arm if its wrist is this close, as a fraction of the image width.
MAX_WRIST_GAP = 0.08


@dataclass
class Body:
    pixels: np.ndarray  # (33, 2) landmark positions in the image
    shape: np.ndarray  # (33, 3) the model's own joint positions in metres, centred on the hips
    visible: np.ndarray  # (33,) whether each landmark is in the picture


class BodyTracker:
    def __init__(self):
        self._landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
            )
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._landmarker.close()

    def detect(self, frame, timestamp):
        """Return the Body in this frame, or None."""
        result = self._landmarker.detect_for_video(to_mp_image(frame), timestamp)
        if not result.pose_landmarks:
            return None
        height, width = frame.shape[:2]
        image, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
        pixels = np.array([[p.x * width, p.y * height] for p in image])
        inside = ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
        return Body(
            pixels,
            np.array([[p.x, p.y, p.z] for p in world]),
            inside & (np.array([p.visibility for p in image]) > MIN_VISIBILITY),
        )


def place_joints(body, width, height, hfov, hands, head):
    """Return visible joints as {"LeftElbow": (pixel, metres)}, joined to the given hands.

    Also corrects the hands where the body shows they are wrong: swapped left/right
    labels, and distances the arm could not reach.
    A hand too small for the hand model gets a "LeftHand" joint instead.
    """
    shape, visible, pixels = body.shape, body.visible.copy(), body.pixels.copy()
    focal = width / 2 / np.tan(np.radians(hfov) / 2)
    slopes = (pixels - [width / 2, height / 2]) / focal
    rays = np.column_stack([-slopes, np.ones(len(slopes))])  # each reaches Z = 1
    # The model's depths are relative to the hips. The head's distance pins them down.
    if head:
        depths = shape[:, 2] + head.position[2] - shape[EARS, 2].mean()
    else:
        depths = shape[:, 2] + body_distance(shape[STEADY], slopes[STEADY])
    points = rays * depths[:, None]

    numbers = {side: {name: pair[i] for name, pair in JOINTS.items()} for i, side in enumerate(SIDES)}
    wrists = {side: pixels[n["Wrist"]] for side, n in numbers.items() if visible[n["Wrist"]]}
    owners = match_hands(hands, wrists, MAX_WRIST_GAP * width)
    joints = {}
    for side, n in numbers.items():
        shoulder, elbow, wrist = n["Shoulder"], n["Elbow"], n["Wrist"]
        hand = owners.get(side)
        if hand:
            upper = np.linalg.norm(shape[elbow] - shape[shoulder])
            fore = np.linalg.norm(shape[wrist] - shape[elbow])
            if visible[shoulder]:
                hand.points = hand.points + pull_within_reach(
                    hand.points[0], depths[wrist], points[shoulder], upper + fore)
            points[wrist], pixels[wrist] = hand.points[0], hand.pixels[0]
            if visible[shoulder] and visible[elbow]:
                points[elbow] = place_elbow(
                    rays[elbow], depths[elbow], points[shoulder], points[wrist], upper, fore)
        elif visible[wrist] and all(h.side != side for h in hands):
            palm = [wrist, *KNUCKLES[side]]
            joints[side + "Hand"] = (pixels[palm].mean(axis=0), points[palm].mean(axis=0))
        for name, i in n.items():
            if visible[i]:
                joints[side + name] = (pixels[i], points[i])
    return joints


def body_distance(body, slopes):
    """Least-squares distance at which the body's shape lines up with the image."""
    equations = np.zeros((2 * len(body), 3))
    equations[0::2, 0] = 1
    equations[1::2, 1] = 1
    equations[:, 2] = -slopes.ravel()
    target = (slopes * body[:, 2:] - body[:, :2]).ravel()
    return np.linalg.lstsq(equations, target, rcond=None)[0][2]


def pull_within_reach(wrist, body_depth, shoulder, reach):
    """The shift along its line of sight that brings a wrist within reach of its shoulder.

    Small hands in the image give poor distances, so they can land beyond the arm's length.
    """
    depths = np.linspace(wrist[2], body_depth, 41)
    candidates = wrist / wrist[2] * depths[:, None]
    gaps = np.linalg.norm(candidates - shoulder, axis=1)
    reachable = np.flatnonzero(gaps <= reach)
    return candidates[reachable[0] if len(reachable) else gaps.argmin()] - wrist


def place_elbow(ray, depth, shoulder, wrist, upper, fore):
    """Slide the elbow along its line of sight to where both arm segments fit best."""
    candidates = ray * (depth + np.linspace(-0.4, 0.4, 81))[:, None]
    misfit = (
        (np.linalg.norm(candidates - shoulder, axis=1) - upper) ** 2
        + (np.linalg.norm(candidates - wrist, axis=1) - fore) ** 2
        + 0.1 * (candidates[:, 2] - depth) ** 2
    )
    return candidates[misfit.argmin()]


def match_hands(hands, wrists, max_gap):
    """Pair hands with wrists by position in the image, fixing the hands' labels to match."""
    owners = {}
    for hand in hands:
        gaps = {side: np.linalg.norm(hand.pixels[0] - wrist) for side, wrist in wrists.items()}
        if not gaps:
            return {}
        side = min(gaps, key=gaps.get)
        # When the wrists are close together, position can't tell them apart; keep the label.
        if len(gaps) == 2 and gaps[side] > max(gaps.values()) / 2:
            side = hand.side
        if gaps.get(side, max_gap) < max_gap:
            if side in owners:
                return {}
            owners[side] = hand
    if len(owners) == len(hands):
        for side, hand in owners.items():
            hand.side = side
    return {side: hand for side, hand in owners.items() if hand.side == side}
