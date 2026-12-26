"""Live body tracking dashboard in the browser. Everything stays on this computer."""

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from mediapipe.tasks.python import vision

from body import FACE, SIDES, BodyTracker, place_joints
from head import HeadTracker
from track_hands import (
    COLORS,
    MAX_FAILED_READS,
    camera_picture,
    create_landmarker,
    locate_hands,
    to_mp_image,
)

PAGE = Path(__file__).parent / "ui.html"
PICTURE_WIDTH = 640
HEAD_COLOR = (170, 190, 0)
FACE_OUTLINE = [(c.start, c.end) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL]
HFOV_RANGE = (30, 120)
BODY_COLOR = (170, 150, 130)
LIMBS = [
    *((side + a, side + b, COLORS[side]) for side in SIDES for a, b in (("Shoulder", "Elbow"), ("Elbow", "Wrist"))),
    *((side + a, side + b, BODY_COLOR) for side in SIDES
      for a, b in (("Shoulder", "Hip"), ("Hip", "Knee"), ("Knee", "Ankle"))),
    ("LeftShoulder", "RightShoulder", BODY_COLOR),
    ("LeftHip", "RightHip", BODY_COLOR),
]


class Feed:
    """The newest tracking result, shared between the camera loop and the browser."""

    def __init__(self, hfov):
        self.hfov = hfov
        self._changed = threading.Condition()
        self._version = 0
        self._latest = (json.dumps({"camera": False}), None)

    def publish(self, message, jpeg=None):
        with self._changed:
            self._latest = (json.dumps(message), jpeg)
            self._version += 1
            self._changed.notify_all()

    def updates(self):
        """Yield (json, jpeg) for each new result, skipping any the reader was too slow for."""
        seen = -1
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._version != seen)
                seen, latest = self._version, self._latest
            yield latest


def make_handler(feed, port):
    allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self._host_ok():
                return
            if self.path == "/":
                self._start("text/html; charset=utf-8")
                self.wfile.write(PAGE.read_bytes())
            elif self.path == "/events":
                self._stream("text/event-stream", lambda text, jpeg: f"data: {text}\n\n".encode())
            elif self.path == "/video":
                self._stream(
                    "multipart/x-mixed-replace; boundary=frame",
                    lambda text, jpeg: jpeg and b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._host_ok():
                return
            if self.path != "/hfov":
                self.send_error(404)
                return
            try:
                value = float(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                value = None
            if value is None or not HFOV_RANGE[0] <= value <= HFOV_RANGE[1]:
                self.send_error(400, "Field of view must be between 30 and 120")
                return
            feed.hfov = value
            self.send_response(204)
            self.end_headers()

        def _host_ok(self):
            """Refuse other hostnames, so a website can't reach the camera by DNS rebinding."""
            if self.headers.get("Host") in allowed_hosts:
                return True
            self.send_error(403)
            return False

        def _start(self, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _stream(self, content_type, encode):
            self._start(content_type)
            try:
                for update in feed.updates():
                    chunk = encode(*update)
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return Handler


def draw_path(picture, frame_width, pixels, connections, color):
    """Draw connected landmarks on the mirrored camera picture."""
    width = picture.shape[1]
    scale = width / frame_width
    px = [(int(width - 1 - x * scale), int(y * scale)) for x, y in pixels]
    for start, end in connections:
        cv2.line(picture, px[start], px[end], color, 2, cv2.LINE_AA)


def to_cm(points):
    return (points * 100).round(2).tolist()


def track(feed, capture, hand_landmarker, head_tracker, body_tracker, clock):
    """Publish results until the camera stops sending frames."""
    failed_reads = 0
    while failed_reads <= MAX_FAILED_READS:
        ok, frame = capture.read()
        if not ok:
            failed_reads += 1
            time.sleep(0.03)
            continue
        failed_reads = 0
        timestamp = clock()
        hfov = feed.hfov
        height, width = frame.shape[:2]
        result = hand_landmarker.detect_for_video(to_mp_image(frame), timestamp)
        hands = locate_hands(result, width, height, hfov)
        # Calibration needs the hand model's own distance, before the body adjusts it.
        palm_distances = [round(hand.position[2] * 100, 2) for hand in hands]
        body = body_tracker.detect(frame, timestamp)
        head = head_tracker.locate(frame, timestamp, hfov, body.pixels[FACE] if body else None)
        joints = place_joints(body, width, height, hfov, hands, head) if body else {}

        positions = {side: to_cm(joints[side + "Hand"][1]) for side in SIDES if side + "Hand" in joints}
        positions |= {hand.side: to_cm(hand.position) for hand in hands}
        picture = camera_picture(frame, hands, PICTURE_WIDTH)
        for start, end, color in LIMBS:
            if start in joints and end in joints:
                draw_path(picture, width, [joints[start][0], joints[end][0]], [(0, 1)], color)
        if head:
            positions["Head"] = to_cm(head.position)
            draw_path(picture, width, head.pixels, FACE_OUTLINE, HEAD_COLOR)
        _, jpeg = cv2.imencode(".jpg", picture)
        feed.publish(
            {
                "camera": True,
                "t": timestamp / 1000,
                "hfov": hfov,
                "positions": positions,
                "palmDistances": palm_distances,
                "fingers": {hand.side: to_cm(hand.points) for hand in hands},
                "joints": {name: to_cm(point) for name, (_, point) in joints.items()},
                "facing": head.facing.round(4).tolist() if head else None,
                "up": head.up.round(4).tolist() if head else None,
            },
            jpeg.tobytes(),
        )


def make_clock():
    """Milliseconds since start, always increasing, as MediaPipe's video mode requires."""
    start = time.monotonic()
    last = -1

    def clock():
        nonlocal last
        last = max(last + 1, int((time.monotonic() - start) * 1000))
        return last

    return clock


def main():
    parser = argparse.ArgumentParser(description="Live body tracking dashboard.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--hfov", type=float, default=60,
                        help="starting horizontal field of view in degrees (default 60)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = parser.parse_args()
    if not HFOV_RANGE[0] <= args.hfov <= HFOV_RANGE[1]:
        parser.error("--hfov must be between 30 and 120")

    feed = Feed(args.hfov)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(feed, args.port))
    except OSError as error:
        sys.exit(f"Could not use port {args.port} ({error.strerror}). Try --port {args.port + 1}.")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{args.port}"

    # macOS needs the camera on the main thread, so the web server runs in the background.
    clock = make_clock()
    try:
        with (
            create_landmarker(vision.RunningMode.VIDEO) as hand_landmarker,
            HeadTracker() as head_tracker,
            BodyTracker() as body_tracker,
        ):
            print(f"The tracker is at {url}. Press Ctrl+C here to stop.", flush=True)
            if not args.no_open:
                webbrowser.open(url)
            while True:
                capture = cv2.VideoCapture(args.camera)
                # Ask for the tall 4:3 picture, which shows more of the body than widescreen.
                # Cameras without it use their closest size.
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1440)
                if capture.isOpened():
                    track(feed, capture, hand_landmarker, head_tracker, body_tracker, clock)
                capture.release()
                feed.publish({"camera": False})
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
