"""Method C: slow visual estimate of the gyro bias.

The gyro rotation of a window is R_g = Exp(b T) R (b: rate error, camera frame, rad/s).
The corrected rotation is R_c = Exp(-b_hat T) R_g. Each time the image gives a trustworthy
rotation R_v (method A), the residual  m = -Log(R_v R_c^T) / T  ~ b - b_hat  is one noisy
measurement of the remaining bias, and b_hat follows it with a first-order low-pass filter
of time constant tau:  b_hat <- b_hat + g m,  g = 1 - exp(-dt / tau).

Steady state for white measurement noise sigma_m (per update, rad/s) every dt seconds and a
bias random walk of intensity q (rad/s / sqrt(s)), per axis:
    var(b - b_hat) ~ sigma_m^2 dt / (2 tau) + q^2 tau / 2,   minimised at  tau* = sigma_m sqrt(dt) / q.
"""
import math

import numpy as np

from .geometry import exp_so3, log_so3


class BiasFilter:
    def __init__(self, tau_s, max_step_deg=2.0):
        self.tau = float(tau_s)
        self.bias = np.zeros(3)
        self.max_step = math.radians(max_step_deg)

    def correct(self, R_gyro, T):
        return exp_so3(-self.bias * T) @ R_gyro

    def update(self, R_vis, R_corr, T, dt):
        r = log_so3(R_vis @ R_corr.T)
        if np.linalg.norm(r) > self.max_step:          # gross visual failure
            return False
        g = 1.0 - math.exp(-dt / self.tau)
        self.bias = self.bias - g * r / T
        return True


def predicted_tau(sigma_m, dt, q):
    return sigma_m * math.sqrt(dt) / q


def predicted_bias_std(sigma_m, dt, q, tau):
    """Per-axis steady-state std of b - b_hat."""
    return math.sqrt(sigma_m ** 2 * dt / (2 * tau) + q ** 2 * tau / 2)
