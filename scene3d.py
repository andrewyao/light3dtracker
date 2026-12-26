"""A 3D view of the hands as spheres in a room, drawn with OpenCV.

Uses the tracker's coordinates: X toward your right, Y up, Z out from the
camera toward you. The default viewpoint is behind you, looking at the camera.
"""

from collections import deque

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
FOCAL = 1000
COLORS = {"Left": (255, 160, 60), "Right": (60, 180, 255)}
BACKGROUND = (28, 24, 22)
GRID = (78, 68, 62)
TEXT = (190, 180, 175)

FLOOR = -0.4
HALF_WIDTH = 0.6
DEPTH = 1.2
CENTER = np.array([0, -0.12, DEPTH / 2])
VIEW_DISTANCE = 2.4
SPHERE_RADIUS = 0.05
TRAIL_LENGTH = 30
SMOOTHING = 0.5  # weight of the newest position; lower is steadier but laggier


class Scene:
    def __init__(self):
        self.yaw = 0.45
        self.pitch = 0.4
        self.trails = {side: deque(maxlen=TRAIL_LENGTH) for side in COLORS}
        self._drag_from = None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag_from = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag_from = None
        elif event == cv2.EVENT_MOUSEMOVE and self._drag_from:
            self.yaw -= (x - self._drag_from[0]) * 0.006
            self.pitch = float(np.clip(self.pitch + (y - self._drag_from[1]) * 0.006, 0.02, 1.5))
            self._drag_from = (x, y)

    def update(self, positions):
        """Take the current {side: xyz}; a hand that is missing disappears."""
        for side, trail in self.trails.items():
            if side not in positions:
                trail.clear()
            elif trail:
                trail.append(trail[-1] + SMOOTHING * (positions[side] - trail[-1]))
            else:
                trail.append(positions[side])

    def render(self):
        view = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
        self._draw_room(view)
        hands = [(side, trail[-1]) for side, trail in self.trails.items() if trail]
        for side, position in hands:
            self._draw_shadow(view, position, COLORS[side])
            self._draw_trail(view, self.trails[side], COLORS[side])
        for side, position in sorted(hands, key=lambda h: -self._depth(h[1])):
            self._draw_sphere(view, position, COLORS[side])
        return view

    def _to_view(self, points):
        """Rotate world points into view space: x right, y up, z into the screen."""
        x, y, z = (np.atleast_2d(points) - CENTER).T
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        right = x * cy - z * sy
        toward = x * sy + z * cy
        up = y * cp - toward * sp
        toward = y * sp + toward * cp
        return np.stack([right, up, VIEW_DISTANCE - toward], axis=1)

    def _depth(self, point):
        return self._to_view(point)[0, 2]

    def _project(self, points):
        v = self._to_view(points)
        depth = np.maximum(v[:, 2], 0.1)
        px = np.stack([WIDTH / 2 + FOCAL * v[:, 0] / depth, HEIGHT / 2 - FOCAL * v[:, 1] / depth], 1)
        return np.clip(px, -10000, 10000).astype(int)

    def _line(self, view, a, b, color, thickness=1):
        p, q = self._project(np.array([a, b], float)).tolist()
        cv2.line(view, p, q, color, thickness, cv2.LINE_AA)

    def _label(self, view, text, point, color=TEXT, scale=0.5, offset=(8, -8)):
        x, y = self._project(point)[0].tolist()
        cv2.putText(view, text, (x + offset[0], y + offset[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)

    def _draw_room(self, view):
        for x in np.linspace(-HALF_WIDTH, HALF_WIDTH, 7):
            self._line(view, (x, FLOOR, 0), (x, FLOOR, DEPTH), GRID)
        for z in np.linspace(0, DEPTH, 7):
            self._line(view, (-HALF_WIDTH, FLOOR, z), (HALF_WIDTH, FLOOR, z), GRID)
            self._label(view, f"{z * 100:.0f}", (HALF_WIDTH, FLOOR, z), scale=0.4, offset=(8, 4))

        corner = np.array([-HALF_WIDTH, FLOOR, 0])
        for axis, name, color in (((0.25, 0, 0), "X", (90, 90, 235)),
                                  ((0, 0.25, 0), "Y", (100, 210, 100)),
                                  ((0, 0, 0.25), "Z", (235, 140, 90))):
            self._line(view, corner, corner + axis, color, 2)
            self._label(view, name, corner + axis, color)

        w, h, d = 0.05, 0.03, 0.08
        lens = [(-w, -h, d), (w, -h, d), (w, h, d), (-w, h, d)]
        for a, b in zip(lens, lens[1:] + lens[:1]):
            self._line(view, a, b, TEXT)
            self._line(view, (0, 0, 0), a, TEXT)
        self._line(view, (0, 0, 0), (0, FLOOR, 0), GRID)
        self._label(view, "camera", (0, h, 0), offset=(-25, -12))

    def _draw_shadow(self, view, position, color):
        ground = np.array([position[0], FLOOR, position[2]])
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = ground + SPHERE_RADIUS * np.stack([np.cos(angles), 0 * angles, np.sin(angles)], 1)
        dim = tuple(int(c * 0.4) for c in color)
        cv2.fillConvexPoly(view, self._project(ring).astype(np.int32), dim, cv2.LINE_AA)
        self._line(view, position, ground, dim, 1)

    def _draw_trail(self, view, trail, color):
        points = self._project(np.array(trail)).tolist()
        for i, (a, b) in enumerate(zip(points, points[1:]), 1):
            fade = i / len(points)
            shade = tuple(int(bg + (c - bg) * fade * 0.7) for c, bg in zip(color, BACKGROUND))
            cv2.line(view, a, b, shade, 1 + int(3 * fade), cv2.LINE_AA)

    def _draw_sphere(self, view, position, color):
        x, y = self._project(position)[0].tolist()
        radius = min(FOCAL * SPHERE_RADIUS / max(self._depth(position), 0.1), HEIGHT)
        # Shrinking circles drift toward the light at the upper left.
        for t in np.linspace(0, 1, 16):
            shade = tuple(int(min(255, c * (0.4 + 0.65 * t) + 130 * t**4)) for c in color)
            center = (int(x - 0.35 * radius * t), int(y - 0.35 * radius * t))
            cv2.circle(view, center, max(1, int(radius * (1 - 0.93 * t))), shade, -1, cv2.LINE_AA)
