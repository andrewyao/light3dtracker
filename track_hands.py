"""Track hand positions in 3D from a single camera using MediaPipe Hands.

Coordinates are in metres from the camera, as seen by a person facing it:
  X  + toward your right
  Y  + up
  Z  + distance out from the camera toward you
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from scene3d import COLORS, Scene

MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"
CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
LANDMARKS = ["wrist"] + [
    f"{finger}_{joint}"
    for finger, joints in [
        ("thumb", ("cmc", "mcp", "ip", "tip")),
        *((f, ("mcp", "pip", "dip", "tip")) for f in ("index", "middle", "ring", "pinky")),
    ]
    for joint in joints
]
# Wrist and knuckles: their average stays put when the fingers bend.
PALM = [0, 5, 9, 13, 17]
MAX_FAILED_READS = 60
WINDOW = "Hand tracker"
INSET_WIDTH = 400


@dataclass
class Hand:
    side: str  # "Left" or "Right": the person's own hand
    pixels: np.ndarray  # (21, 2) landmark positions in the image
    points: np.ndarray  # (21, 3) landmark positions in metres

    @property
    def position(self):
        return self.points[PALM].mean(axis=0)


def create_landmarker(mode):
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=mode,
            num_hands=2,
        )
    )


def to_mp_image(frame):
    return mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def assign_sides(handedness):
    """MediaPipe can give both hands the same label; the less certain one is the other hand."""
    best = [h[0] for h in handedness]
    sides = [c.category_name for c in best]
    if len(sides) == 2 and sides[0] == sides[1]:
        weaker = 0 if best[0].score < best[1].score else 1
        sides[weaker] = "Left" if sides[weaker] == "Right" else "Right"
    return sides


def locate_hands(result, width, height, hfov):
    """Turn a MediaPipe result into hands positioned relative to the camera.

    MediaPipe gives the hand's shape in metres, but centred on the hand itself.
    Solving for the pose that projects that shape onto the detected pixels
    recovers where the hand is, including its distance.
    """
    focal = width / 2 / np.tan(np.radians(hfov) / 2)
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    hands = []
    for side, image_lms, world_lms in zip(
        assign_sides(result.handedness), result.hand_landmarks, result.hand_world_landmarks
    ):
        pixels = np.array([[p.x * width, p.y * height] for p in image_lms])
        shape = np.array([[p.x, p.y, p.z] for p in world_lms])
        ok, rvec, tvec = cv2.solvePnP(shape, pixels, camera, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        points = shape @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
        # OpenCV uses X right in the image and Y down; flip both to the user's view.
        hands.append(Hand(side, pixels, points * [-1, -1, 1]))
    return hands


def camera_picture(frame, hands, size):
    """Return a small mirrored copy of the frame with hand skeletons drawn on it."""
    scale = size / max(frame.shape[:2])
    picture = cv2.flip(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), 1)
    width = picture.shape[1]
    for hand in hands:
        px = [(int(width - 1 - x * scale), int(y * scale)) for x, y in hand.pixels]
        for c in CONNECTIONS:
            cv2.line(picture, px[c.start], px[c.end], COLORS[hand.side], 2, cv2.LINE_AA)
    return picture


def draw(frame, hands, scene):
    """Return the 3D scene with the mirrored camera picture inset and coordinates listed."""
    scene.update({hand.side: hand.position for hand in hands})
    view = scene.render()

    inset = camera_picture(frame, hands, INSET_WIDTH)
    h, w = inset.shape[:2]
    view[12:12 + h, -12 - w:-12] = inset

    for row, hand in enumerate(sorted(hands, key=lambda h: h.side)):
        cv2.putText(view, describe(hand), (20, 40 + 32 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, COLORS[hand.side], 2, cv2.LINE_AA)
    return view


def describe(hand):
    x, y, z = hand.position * 100
    return f"{hand.side:<5} X {x:+6.1f}  Y {y:+6.1f}  Z {z:6.1f} cm"


def run_image(path, hfov):
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Could not read image: {path}")
    height, width = frame.shape[:2]
    with create_landmarker(vision.RunningMode.IMAGE) as landmarker:
        hands = locate_hands(landmarker.detect(to_mp_image(frame)), width, height, hfov)
    for hand in hands:
        print(describe(hand))
    if not hands:
        print("No hands found.")
    out = Path(path).with_name(Path(path).stem + "_tracked.png")
    if not cv2.imwrite(str(out), draw(frame, hands, Scene())):
        sys.exit(f"Could not write {out}")
    print(f"Saved {out}")


def run_camera(index, hfov, writer):
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        sys.exit(
            f"Could not open camera {index}.\n"
            "- Check that a webcam is plugged in, or an iPhone is nearby for Continuity Camera.\n"
            "- Allow your terminal app in System Settings > Privacy & Security > Camera, "
            "then restart it.\n"
            "- If you have several cameras, try --camera 1."
        )
    start = time.monotonic()
    timestamp = -1
    failed_reads = 0
    scene = Scene()
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, scene.on_mouse)
    try:
        with create_landmarker(vision.RunningMode.VIDEO) as landmarker:
            print("Tracking. Drag to turn the 3D view. Press q or Esc in the video window to quit.")
            while True:
                ok, frame = capture.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads > MAX_FAILED_READS:
                        sys.exit(f"Camera {index} stopped sending frames.")
                    time.sleep(0.03)
                    continue
                failed_reads = 0
                elapsed = time.monotonic() - start
                timestamp = max(timestamp + 1, int(elapsed * 1000))
                height, width = frame.shape[:2]
                result = landmarker.detect_for_video(to_mp_image(frame), timestamp)
                hands = locate_hands(result, width, height, hfov)
                if writer:
                    for hand in hands:
                        for name, point in [("palm", hand.position), *zip(LANDMARKS, hand.points)]:
                            writer.writerow([f"{elapsed:.3f}", hand.side, name,
                                             *(f"{v:.4f}" for v in point)])
                cv2.imshow(WINDOW, draw(frame, hands, scene))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Track hands in X, Y, Z from one camera.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--hfov", type=float, default=60,
                        help="camera's horizontal field of view in degrees (default 60)")
    parser.add_argument("--csv", help="also record every landmark to this CSV file")
    parser.add_argument("--image", help="process one image file instead of the camera")
    args = parser.parse_args()
    if not 0 < args.hfov < 180:
        parser.error("--hfov must be between 0 and 180")
    if args.image and args.csv:
        parser.error("--csv only works with the camera")

    if args.image:
        run_image(args.image, args.hfov)
    elif args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "hand", "landmark", "x_m", "y_m", "z_m"])
            run_camera(args.camera, args.hfov, writer)
    else:
        run_camera(args.camera, args.hfov, None)


if __name__ == "__main__":
    main()
