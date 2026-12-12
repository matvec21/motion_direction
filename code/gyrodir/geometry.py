"""Two-view geometry used in the paper.

Conventions (camera frame: x right, y down, z forward):
    X_new = R X_old + t            R, t: relative pose of the old camera in the new one
    x_new^T [t]_x R x_old = 0      epipolar constraint on normalized rays
    d = -t / |t|                   direction of the camera displacement, new camera frame
Only the direction of t is observable from two monocular views.
"""

import math

import cv2
import numpy as np


# ----------------------------------------------------------------------------- SO(3)
def hat(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(v):
    v = np.asarray(v, float)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3) + hat(v)
    K = hat(v / a)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def log_so3(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-7:
        return 0.5 * w
    return a / (2.0 * math.sin(a)) * w


def angle_deg(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


# ----------------------------------------------------------------------------- helpers
def rays(px, K):
    """Pixels (N,2) -> homogeneous normalized rays (N,3), z = 1."""
    return np.column_stack(((px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(px))))


def sampson_px(x_old, x_new, R, t, focal):
    """Sampson distance of E = [t]_x R in pixels (approx.: normalized units x focal)."""
    E = hat(t) @ R
    Ex = x_old @ E.T            # E x_old
    Etx = x_new @ E             # E^T x_new
    num = np.einsum('ij,ij->i', x_new, Ex)
    den = Ex[:, 0] ** 2 + Ex[:, 1] ** 2 + Etx[:, 0] ** 2 + Etx[:, 1] ** 2
    return focal * np.abs(num) / np.sqrt(np.maximum(den, 1e-18))


def depths(x_old, x_new, R, t):
    """Depths (lambda_old, lambda_new) of  lambda_new x_new = lambda_old R x_old + t (least squares)."""
    a = x_old @ R.T
    A = np.stack([a, -x_new], axis=2)          # (N,3,2): lambda_old a - lambda_new x_new = -t
    AtA = np.einsum('nki,nkj->nij', A, A)
    Atb = np.einsum('nki,k->ni', A, -t)
    det = AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] ** 2
    det = np.where(np.abs(det) < 1e-15, 1e-15, det)
    l_old = (AtA[:, 1, 1] * Atb[:, 0] - AtA[:, 0, 1] * Atb[:, 1]) / det
    l_new = (AtA[:, 0, 0] * Atb[:, 1] - AtA[:, 0, 1] * Atb[:, 0]) / det
    return l_old, l_new


def derotated_parallax_px(x_old, x_new, R, focal):
    """Image displacement left after removing rotation R (pixels, per point)."""
    p = x_old @ R.T
    p = p[:, :2] / p[:, 2:3]
    return focal * np.linalg.norm(x_new[:, :2] - p, axis=1)


# ----------------------------------------------------------------------------- solvers
class Result:
    __slots__ = ('direction', 'inliers', 'reason', 'rotation')

    def __init__(self, direction, inliers, reason, rotation=None):
        self.direction, self.inliers, self.reason, self.rotation = direction, inliers, reason, rotation

    @property
    def ok(self):
        return self.direction is not None


def _null_vector(rows):
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[-1], s


def known_rotation(px_old, px_new, K, R, threshold_px=1.5, iterations=200, min_inliers=20, seed=0):
    """Translation direction with the rotation R given (e.g. by the gyroscope).

    Each correspondence gives one linear constraint (R x_old  x  x_new) . t = 0.
    threshold_px = inf  -> plain least squares over all points (method B-LSQ).
    otherwise           -> 2-point RANSAC, then least squares refit on the inliers (B-RANSAC).
    """
    focal = 0.5 * (K[0, 0] + K[1, 1])
    xo, xn = rays(px_old, K), rays(px_new, K)
    rows = np.cross(xo @ R.T, xn)
    n = len(rows)
    if n < max(2, min_inliers):
        return Result(None, np.zeros(n, bool), 'few_points')
    if math.isinf(threshold_px):
        mask = np.ones(n, bool)
    else:
        rng = np.random.default_rng(seed)
        best, best_count = None, -1
        for _ in range(iterations):
            i, j = rng.choice(n, 2, replace=False)
            t = np.cross(rows[i], rows[j])
            nt = np.linalg.norm(t)
            if nt < 1e-12:
                continue
            m = sampson_px(xo, xn, R, t / nt, focal) < threshold_px
            c = int(m.sum())
            if c > best_count:
                best, best_count = m, c
        if best is None or best_count < min_inliers:
            return Result(None, np.zeros(n, bool), 'low_inliers')
        mask = best
        for _ in range(2):                      # refit and re-select
            t, _ = _null_vector(rows[mask])
            m = sampson_px(xo, xn, R, t, focal) < threshold_px
            if m.sum() < min_inliers:
                break
            mask = m
    t, _ = _null_vector(rows[mask])
    l_old, l_new = depths(xo[mask], xn[mask], R, t)
    pos = np.mean((l_old > 0) & (l_new > 0))
    neg = np.mean((l_old < 0) & (l_new < 0))
    if max(pos, neg) < 0.5:
        return Result(None, mask, 'ambiguous_sign')
    if neg > pos:
        t = -t
    return Result(-t / np.linalg.norm(t), mask, 'ok', R)


def linear_sensitivity(x_old, x_new, R):
    """First-order map S (3x3) from a rotation error eps (rad, new frame; R_used = Exp(eps) R)
    to the change of the least-squares translation direction t:  dt = S eps.

    Rows a_i = (R x_i) x x'_i, A t0 = 0.  With R_used, a_i += (eps x R x_i) x x'_i =: J_i eps,
    and the first-order solution of min |(A + dA) t|, |t| = 1, is  dt = -(P A^T A P)^+ A^T J eps.
    Because d = -t, |S eps| is also the angle (rad) between the estimated and true direction.
    """
    y = x_old @ R.T
    A = np.cross(y, x_new)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    t0 = vt[-1]
    J = np.zeros((len(A), 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        J[:, k] = np.cross(np.cross(e, y), x_new) @ t0
    P = np.eye(3) - np.outer(t0, t0)
    M = P @ A.T @ A @ P
    return -np.linalg.pinv(M, rcond=1e-10) @ A.T @ J


def essential(px_old, px_new, K, threshold_px=1.0, min_inliers=20):
    """Method A: rotation and translation direction from the images only (USAC + recoverPose)."""
    if len(px_old) < max(5, min_inliers):
        return Result(None, np.zeros(len(px_old), bool), 'few_points')
    E, mask = cv2.findEssentialMat(px_old, px_new, K, method=cv2.USAC_DEFAULT, prob=0.999,
                                   threshold=threshold_px, maxIters=1000)
    if E is None or E.shape != (3, 3):
        return Result(None, np.zeros(len(px_old), bool), 'no_essential')
    _, R, t, pose_mask = cv2.recoverPose(E, px_old, px_new, K, mask=mask.copy())
    inl = pose_mask.ravel() > 0
    if inl.sum() < min_inliers:
        return Result(None, inl, 'low_inliers', R)
    t = t.ravel()
    return Result(-t / np.linalg.norm(t), inl, 'ok', R)
