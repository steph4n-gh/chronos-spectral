"""Checks CentroidSort's shared-covariance Kalman filter against cv2.KalmanFilter with the same constants."""

import cv2
import numpy as np

from trackers import CentroidSort


def test_filter_matches_opencv():
    kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    kf.measurementMatrix = np.eye(2, 4)
    kf.processNoiseCov = np.diag([1, 1, 0.01, 0.01])
    kf.measurementNoiseCov = np.eye(2)
    kf.errorCovPost = np.diag([10, 10, 1e4, 1e4])
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal([3, -2], 1.0, (60, 2)), axis=0) + 100
    kf.statePost = np.array([*path[0], 0, 0]).reshape(4, 1)
    sort = CentroidSort(gate_px=1e3, max_age=10, emit_coasted=True)
    sort.step(path[:1])
    for i, z in enumerate(path[1:]):
        kf.predict()
        det = np.zeros((0, 2))
        if i % 7 != 3:  # also exercise coasting
            kf.correct(z.reshape(2, 1))
            det = z[None]
        out = sort.step(det)
        want = kf.statePost if len(det) else kf.statePre
        assert len(out) == 1 and out[0, 0] == 1
        np.testing.assert_allclose(out[0, 1:], want[:2, 0], rtol=1e-9)


if __name__ == "__main__":
    test_filter_matches_opencv()
    print("ok")
