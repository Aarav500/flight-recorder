"""Counterfactual copies of ContractionTubeDetector (POST HOC; NOT the shipped detector).

Copied from flightrecorder/detector/contraction_tube.py:13-70 (frozen at c3924d9) with two switches added:
  skip  - the first `skip` frames are dropped before the warmup starts (Va, Vc: 20, adv_drift's window);
  dims  - the tube's axes (Vb, Vc: kl_accel and entropy_trend only).
With skip=0 and all three axes it must reproduce the package detector exactly; burn_in_audit.py checks that on
every run before using it. flightrecorder/ is not edited.
"""
from __future__ import annotations

import numpy as np

ALL_DIMS = ("kl_accel", "entropy_trend", "adv_drift")


class VariantTube:
    def __init__(self, warmup=30, rho=3.0, tau=1.0, k=0.5, h=5.0, cusum_signal="kl_accel", persistence=5,
                 dims=ALL_DIMS, skip=0):
        self.warmup = warmup; self.rho = rho; self.tau = tau
        self.k = k; self.h = h; self.cusum_signal = cusum_signal
        self.persistence = persistence
        self.dims = tuple(dims); self.skip = int(skip)
        self._buf = []
        self._center = None; self._scale = None
        self._cu_mean = None; self._cu_std = None
        self._S = 0.0; self._dwell = 0
        self._onset_step = None; self._n = 0; self._seen = 0
        self._cu_buf = []

    def _fit_from_buffer(self):
        m = np.array(self._buf, float)
        self._center = np.median(m, axis=0)
        self._scale = np.median(np.abs(m - self._center), axis=0) + 1e-6
        cu = np.array(self._cu_buf, float)
        self._cu_mean = float(np.mean(cu)); self._cu_std = float(np.std(cu)) + 1e-6

    def update(self, frame):
        """Returns (step, onset, onset_step, tube_distance, cusum, scored)."""
        self._seen += 1
        if self._seen <= self.skip:
            return (frame.step, False, self._onset_step, 0.0, 0.0, False)
        self._n += 1
        m = np.array([getattr(frame, d) for d in self.dims], float)
        if self._center is None:
            self._buf.append(m)
            self._cu_buf.append(float(getattr(frame, self.cusum_signal)))
            if self._n >= self.warmup:
                self._fit_from_buffer()
            return (frame.step, False, self._onset_step, 0.0, 0.0, False)
        z = (m - self._center) / self._scale
        outside = np.maximum(np.abs(z) - self.rho, 0.0)
        tube_distance = float(np.linalg.norm(outside))
        cu_z = (getattr(frame, self.cusum_signal) - self._cu_mean) / self._cu_std
        self._S = max(0.0, self._S + cu_z - self.k)
        tube_hit = tube_distance > self.tau
        cusum_hit = self._S > self.h
        self._dwell = self._dwell + 1 if (tube_hit and cusum_hit) else 0
        if self._dwell >= self.persistence and self._onset_step is None:
            self._onset_step = frame.step
            return (frame.step, True, self._onset_step, tube_distance, self._S, True)
        return (frame.step, False, self._onset_step, tube_distance, self._S, True)
