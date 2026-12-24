"""External baseline trackers behind one interface.

step(bgr) takes one frame and returns an (N, 3) array of [track_id, x, y] in pixels of that frame, with pixel centres
at integer coordinates (OpenCV's convention, and the one the project's ground truth uses). All trackers are causal.

Parameters are fixed per scene family ("real" for the five MP4 calibration clips, "dense" for Gate Q and the starling
clip) and never per clip. They are either the library's defaults or the values written here.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

NO_TRACKS = np.zeros((0, 3))


class CentroidSort:
    """SORT (Bewley et al. 2016) on centroids: constant-velocity Kalman filter plus Hungarian assignment.

    SORT's box state is reduced to [x, y, vx, vy] and its IoU gate becomes a Euclidean gate. Noise constants are those
    of the reference implementation for x, y and their velocities (abewley/sort): R = 1, Q = diag(1, 0.01),
    P0 = diag(10, 10000), min_hits = 3. x and y share one 2x2 covariance because their dynamics and noise are equal,
    which is algebraically the same filter as the 4-state one (test_trackers.py checks it against cv2.KalmanFilter).
    """

    def __init__(self, gate_px, max_age, emit_coasted, min_hits=3, q_vel=0.01):
        self.gate, self.max_age, self.emit_coasted, self.min_hits = gate_px, max_age, emit_coasted, min_hits
        self.q_vel = q_vel
        self.pos, self.vel = np.zeros((0, 2)), np.zeros((0, 2))
        self.pp, self.pv, self.vv = np.zeros(0), np.zeros(0), np.zeros(0)
        self.ids, self.hits, self.age = (np.zeros(0, int) for _ in range(3))
        self.confirmed = np.zeros(0, bool)
        self.next_id, self.frame = 1, 0

    def step(self, det):
        self.frame += 1
        self.pos = self.pos + self.vel
        self.pp = self.pp + 2 * self.pv + self.vv + 1.0
        self.pv = self.pv + self.vv
        self.vv = self.vv + self.q_vel
        self.age = self.age + 1

        ti = di = np.zeros(0, int)
        if len(self.pos) and len(det):
            cost = cdist(self.pos, det)
            ti, di = linear_sum_assignment(np.where(cost <= self.gate, cost, 1e6))
            ok = cost[ti, di] <= self.gate
            ti, di = ti[ok], di[ok]

        s = self.pp[ti] + 1.0
        kp, kv = self.pp[ti] / s, self.pv[ti] / s
        innov = det[di] - self.pos[ti]
        self.pos[ti] += kp[:, None] * innov
        self.vel[ti] += kv[:, None] * innov
        self.vv[ti] -= kv * self.pv[ti]
        self.pv[ti] *= 1 - kp
        self.pp[ti] *= 1 - kp
        missed = np.ones(len(self.pos), bool)
        missed[ti] = False
        self.hits[ti] += 1
        self.hits[missed] = 0
        self.age[ti] = 0
        self.confirmed |= (self.hits >= self.min_hits) | ((self.hits > 0) & (self.frame <= self.min_hits))

        new = np.setdiff1d(np.arange(len(det)), di)
        n = len(new)
        self.pos = np.vstack([self.pos, det[new]])
        self.vel = np.vstack([self.vel, np.zeros((n, 2))])
        self.pp = np.append(self.pp, np.full(n, 10.0))
        self.pv = np.append(self.pv, np.zeros(n))
        self.vv = np.append(self.vv, np.full(n, 1e4))
        self.ids = np.append(self.ids, np.arange(self.next_id, self.next_id + n))
        self.hits = np.append(self.hits, np.ones(n, int))
        self.age = np.append(self.age, np.zeros(n, int))
        self.confirmed = np.append(self.confirmed, np.full(n, self.frame <= self.min_hits))
        self.next_id += n

        keep = self.age <= self.max_age
        for name in ("pos", "vel", "pp", "pv", "vv", "ids", "hits", "age", "confirmed"):
            setattr(self, name, getattr(self, name)[keep])
        out = self.confirmed if self.emit_coasted else self.confirmed & (self.age == 0)
        return np.column_stack([self.ids[out], self.pos[out]]) if out.any() else NO_TRACKS


# Gate: 50 px of a 640 px frame on the real clips, 8 px on the dense scenes (target spacing there is about 12 px).
# Coasted tracks are emitted on the real clips and not on the dense ones, because that is what the kernel's own
# published rows count (calibrate_mp4.mjs "Display+Coast", benchmark_1000.mjs confirmed-only).
def sort_config(family, w, **override):
    if family == "real":
        cfg = dict(gate_px=50.0 * w / 640, max_age=10, emit_coasted=True)
    else:
        cfg = dict(gate_px=8.0, max_age=3, emit_coasted=False)
    return {**cfg, **override}


def component_centroids(mask, min_area):
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return centroids[1:][stats[1:, cv2.CC_STAT_AREA] >= min_area]


class Mog2Sort:
    """cv2.createBackgroundSubtractorMOG2() defaults, connected components, CentroidSort."""

    def __init__(self, family, w, detect_shadows=True, **override):
        self.bg = cv2.createBackgroundSubtractorMOG2(detectShadows=detect_shadows)
        self.real = family == "real"
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.min_area = 25.0 * (w / 640) ** 2 if self.real else 2
        self.sort = CentroidSort(**sort_config(family, w, **override))

    def step(self, bgr):
        mask = np.where(self.bg.apply(bgr) == 255, 255, 0).astype(np.uint8)  # 127 marks shadow
        if self.real:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        return self.sort.step(component_centroids(mask, self.min_area))


def minority_is_dark(gray):
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.count_nonzero(gray > level) > gray.size / 2


class OtsuSort:
    """Global Otsu threshold (objects are the minority side), connected components, CentroidSort."""

    def __init__(self, family, w, **override):
        self.sort = CentroidSort(**sort_config(family, w, **override))

    def step(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.count_nonzero(mask) > mask.size / 2:
            mask = cv2.bitwise_not(mask)
        return self.sort.step(component_centroids(mask, 2))


class LucasKanade:
    """The algorithm and constants of OpenCV's samples/python/lk_track.py.

    Shi-Tomasi corners every 5 frames away from live points, pyramidal LK with a 1 px forward-backward check. The only
    change is maxCorners on the dense family, where the sample's 500 would cap recall below 50% by construction.
    """

    LK = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def __init__(self, family, w):
        self.features = dict(maxCorners=500 if family == "real" else 4000, qualityLevel=0.3, minDistance=7, blockSize=7)
        self.pts, self.ids = np.zeros((0, 1, 2), np.float32), np.zeros(0, int)
        self.next_id, self.frame, self.prev = 1, 0, None

    def step(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if len(self.pts):
            p1, _, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **self.LK)
            p0r, _, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **self.LK)
            good = np.abs(self.pts - p0r).reshape(-1, 2).max(-1) < 1
            self.pts, self.ids = p1[good], self.ids[good]
        if self.frame % 5 == 0:
            mask = np.full_like(gray, 255)
            for x, y in np.int32(self.pts).reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), 5, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, mask=mask, **self.features)
            if new is not None:
                self.pts = np.concatenate([self.pts, new.astype(np.float32)])
                self.ids = np.append(self.ids, np.arange(self.next_id, self.next_id + len(new)))
                self.next_id += len(new)
        self.prev, self.frame = gray, self.frame + 1
        return np.column_stack([self.ids, self.pts.reshape(-1, 2)]) if len(self.ids) else NO_TRACKS


class Trackpy:
    """trackpy (Crocker-Grier): locate() with a 5 px feature diameter, link_iter() with a 5 px range and memory 3.

    An 8 px range (the SORT gate) makes trackpy raise SubnetOversizeException at this density. Its documented remedy,
    a smaller range plus adaptive search, is used on every scene.
    """

    def __init__(self, family, w):
        import trackpy

        trackpy.quiet()
        self.tp = trackpy
        self.coords = None
        self.linked = trackpy.link_iter(
            self._feed(), search_range=5, memory=3, adaptive_stop=1.0, adaptive_step=0.95
        )

    def _feed(self):
        while True:
            yield self.coords

    def step(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = self.tp.locate(gray, diameter=5, invert=minority_is_dark(gray))
        self.coords = found[["y", "x"]].to_numpy()
        _, ids = next(self.linked)
        if len(ids) == 0:
            return NO_TRACKS
        return np.column_stack([np.asarray(ids) + 1, self.coords[:, 1], self.coords[:, 0]])


class YoloByteTrack:
    """Ultralytics COCO detector with its built-in ByteTrack, all classes, called through model.track()."""

    models = {}

    def __init__(self, family, w, weights, device, low_conf=False):
        from pathlib import Path

        from ultralytics import YOLO

        self.kwargs = dict(tracker="bytetrack.yaml")
        if low_conf:
            tracker = Path(__file__).with_name("bytetrack_lowconf.yaml")
            self.kwargs = dict(tracker=str(tracker), conf=0.01, max_det=3000)
        self.device = device
        key = (weights, device, low_conf)
        if key not in self.models:
            self.models[key] = YOLO(weights)
        self.model = self.models[key]
        if self.model.predictor is not None:
            self.model.predictor.trackers[0].reset()

    def step(self, bgr):
        boxes = self.model.track(bgr, persist=True, device=self.device, verbose=False, **self.kwargs)[0].boxes
        if boxes.id is None or len(boxes) == 0:
            return NO_TRACKS
        xywh = boxes.xywh.cpu().numpy()
        # Box edges are in pixel-corner coordinates; the ground truth has pixel centres at integers.
        return np.column_stack([boxes.id.cpu().numpy(), xywh[:, 0] - 0.5, xywh[:, 1] - 0.5])


class StaticGrid:
    """Control, not a tracker: fixed points every 48 px (of 640) that ignore the image."""

    def __init__(self, family, w):
        step = 48 * w // 640
        ys, xs = np.mgrid[step // 2 : w * 9 // 16 : step, step // 2 : w : step]
        self.out = np.column_stack([np.arange(1, xs.size + 1), xs.ravel(), ys.ravel()])

    def step(self, bgr):
        return self.out


REAL, DENSE = ("real",), ("dense", "starling")
TRACKERS = {
    "opencv-mog2-sort": (Mog2Sort, REAL + DENSE),
    "opencv-otsu-sort": (OtsuSort, DENSE),
    "opencv-lk": (LucasKanade, REAL + DENSE),
    "trackpy": (Trackpy, DENSE),
    "yolo26n-bytetrack": (YoloByteTrack, REAL + DENSE),
    "yolo26n-bytetrack-lowconf": (YoloByteTrack, REAL + DENSE),
    "yolo26x-bytetrack": (YoloByteTrack, REAL + DENSE),
    "yolo26x-bytetrack-lowconf": (YoloByteTrack, REAL + DENSE),
    "control-static-grid": (StaticGrid, REAL),
}


def make_tracker(name, family, w, weights_dir=None, device="cpu", **override):
    cls = TRACKERS[name][0]
    param_family = "real" if family == "real" else "dense"
    if cls is YoloByteTrack:
        weights = str(weights_dir / f"{name.split('-')[0]}.pt")
        return cls(param_family, w, weights, device, low_conf=name.endswith("lowconf"))
    return cls(param_family, w, **override)
