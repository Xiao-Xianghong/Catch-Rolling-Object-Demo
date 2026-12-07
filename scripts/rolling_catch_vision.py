"""Online instance segmentation and timestamped RGB-D tracking."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from pxr import UsdGeom

from rolling_catch_scene import CAMERA, CAMERA_SIZE, ROOT


@dataclass
class Track:
    time: float
    position: np.ndarray
    velocity: np.ndarray
    displacement: float
    width: float
    height: float


class ModelWorker:
    def __init__(self):
        root = Path(os.environ.get("ROLLING_PERCEPTION_ROOT", ROOT)).resolve()
        runtime = root / "envs/text_perception"
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
            env.pop(key, None)
        env["ROLLING_PERCEPTION_ROOT"] = str(root)
        env["PYTHONPATH"] = str(runtime / "lib/python3.10/site-packages")
        if device := env.get("ROLLING_VISION_CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = device
        self.process = subprocess.Popen(
            [str(runtime / "bin/python"), str(Path(__file__).with_name("rolling_catch_models.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def infer(self, rgb):
        try:
            pickle.dump((rgb.shape, rgb.tobytes()), self.process.stdin, protocol=5)
            self.process.stdin.flush()
            packed = pickle.load(self.process.stdout)
            shape = rgb.shape[:2]
            return {name: np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=np.prod(shape))
                    .reshape(shape).astype(bool) for name, data in packed.items()}
        except (EOFError, BrokenPipeError) as exc:
            raise RuntimeError("Grounding DINO / SAM 2 worker exited. See the Isaac Sim log.") from exc

    def close(self):
        self.process.terminate()


class RGBDTracker:
    def __init__(self, intrinsics, transform):
        width, height = CAMERA_SIZE
        y, x = np.indices((height, width), dtype=np.float32)
        optical = np.stack(((x + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0],
                            -(y + 0.5 - intrinsics[1, 2]) / intrinsics[1, 1],
                            -np.ones_like(x)), axis=-1)
        self.origin = transform[:3, 3].astype(np.float32)
        self.world_to_camera = transform[:3, :3].T
        self.intrinsics = intrinsics
        self.rays = optical @ transform[:3, :3].astype(np.float32).T
        self.histories = defaultdict(lambda: deque(maxlen=4))
        self.starts = {}
        self.models = ModelWorker()

    def update(self, now, rgb, depth, preview=False):
        rgb = np.ascontiguousarray(rgb[..., :3])
        depth = depth.reshape(rgb.shape[:2])
        masks = self.models.infer(rgb)
        tracks, boxes = {}, {}
        for name, mask in masks.items():
            y, x = np.nonzero(mask)
            left, right = max(0, x.min() - 2), min(rgb.shape[1], x.max() + 3)
            top, bottom = max(0, y.min() - 2), min(rgb.shape[0], y.max() + 3)
            rows, cols = slice(top, bottom), slice(left, right)
            mask = mask[rows, cols]
            values = depth[rows, cols]
            inner = binary_erosion(mask)
            valid = (inner if inner.sum() >= 8 else mask) & np.isfinite(values) & (values > 0)
            if valid.sum() < 8:
                continue
            median = np.median(values[valid])
            # Reject depth discontinuities inside the instance silhouette.
            sigma = np.median(np.abs(values[valid] - median))
            valid &= np.abs(values - median) <= max(.007, 3.5 * sigma)
            if valid.sum() < 8:
                continue
            cloud = self.origin + self.rays[rows, cols][valid] * values[valid, None]
            lower, upper = np.quantile(cloud, [.05, .95], axis=0)
            center = (lower + upper) / 2
            mask_y, mask_x = np.nonzero(mask)
            # Correct the visible surface toward the interior with the observed
            # silhouette scale, without using model dimensions or a support plane.
            pixel_span = min(np.ptp(mask_x) / self.intrinsics[0, 0],
                             np.ptp(mask_y) / self.intrinsics[1, 1])
            ray = center - self.origin
            center += .33 * median * pixel_span * ray / np.linalg.norm(ray)
            history = self.histories[name]
            if history:
                last_time, last_position = history[-1]
                gap = now - last_time
                if gap > .16:
                    history.clear()
                elif np.linalg.norm(center - last_position) > .015 + 1.4 * gap:
                    continue
            history.append((now, center))
            self.starts.setdefault(name, center.copy())
            times = np.array([t for t, _ in history])
            samples = np.array([p for _, p in history])
            centered_time = times - times.mean()
            velocity = np.zeros(3)
            if len(history) >= 3 and times[-1] - times[0] >= .032:
                velocity = centered_time @ samples / (centered_time @ centered_time)
            jaw_width = (upper[1] - lower[1]) * 1.10
            object_height = max(upper[2] - lower[2], median * pixel_span * .70)
            tracks[name] = Track(now, center, velocity, self.starts[name][0] - center[0],
                                 jaw_width, object_height)
            boxes[name] = (left, top, right - 1, bottom - 1)
        return tracks, self.annotate(rgb, tracks, boxes) if preview else None

    def project(self, point):
        x, y, z = self.world_to_camera @ (point - self.origin)
        i = self.intrinsics
        return np.array([i[0, 2] - i[0, 0] * x / z, i[1, 2] + i[1, 1] * y / z])

    def annotate(self, rgb, tracks, boxes):
        from PIL import Image, ImageDraw

        image = Image.fromarray(rgb).convert("RGBA")
        draw = ImageDraw.Draw(image)
        for name, (x1, y1, x2, y2) in boxes.items():
            track = tracks[name]
            moving = abs(track.displacement) > .008 and np.linalg.norm(track.velocity) >= .065
            color = "#ff4949" if moving else "#4af078"
            draw.rectangle((x1, y1, x2, y2), outline="#202020", width=4)
            draw.rectangle((x1 + 1, y1 + 1, x2 - 1, y2 - 1), outline=color, width=2)
            if moving:
                direction = self.project(track.position + track.velocity * .15) - self.project(track.position)
                length = np.linalg.norm(direction)
                if length < 1:
                    continue
                unit = direction / length
                start = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                tip = start + unit * np.clip(length, 24, 65)
                side = np.array([-unit[1], unit[0]]) * 6
                draw.line((tuple(start), tuple(tip)), fill="#202020", width=6)
                draw.line((tuple(start), tuple(tip)), fill=color, width=3)
                tail = tip - unit * 11
                draw.polygon([tuple(tip + unit * 3), tuple(tail + side), tuple(tail - side)],
                             fill=color, outline="#202020")
        return np.asarray(image)


class RollingCamera:
    def __init__(self, stage):
        from isaacsim.sensors.camera import Camera

        self.camera = Camera(CAMERA, resolution=CAMERA_SIZE)
        self.camera.initialize()
        self.camera.add_distance_to_image_plane_to_frame()
        transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(CAMERA))).T
        self.tracker = RGBDTracker(np.asarray(self.camera.get_intrinsics_matrix()), transform)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rolling-rgbd")
        self.pending = None
        self.last_frame = None
        self.clock_offset = None
        self.tracks = {}
        self.frames = 0
        self.preview = None
        self.preview_time = 0.0

    def step(self, now, preview=False):
        if self.pending is not None and self.pending.done():
            tracks, self.preview = self.pending.result()
            self.preview_time = self.pending_time
            self.tracks.update(tracks)
            self.pending = None
            self.frames += 1
        if self.pending is None:
            frame = self.camera.get_current_frame()
            rgb = frame.get("rgba", frame.get("rgb"))
            depth = frame.get("distance_to_image_plane")
            stamp = float(frame["rendering_time"])
            if stamp != self.last_frame and rgb is not None and depth is not None:
                if np.asarray(rgb).shape[:2] == CAMERA_SIZE[::-1] and np.asarray(depth).size == np.prod(CAMERA_SIZE):
                    self.last_frame = stamp
                    if self.clock_offset is None:
                        self.clock_offset = now - stamp
                    time = min(now, stamp + self.clock_offset)
                    self.pending_time = time
                    self.pending = self.worker.submit(self.tracker.update, time, np.array(rgb), np.array(depth), preview)
        return {name: track for name, track in self.tracks.items() if now - track.time <= .24}

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.tracker.models.close()
        self.camera.destroy()
