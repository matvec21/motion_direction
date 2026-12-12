"""Real flight: time to contact and the gyro-only direction (method B) vs the image-only one (A).

Uses a recorded flight video, its camera calibration and the per-pair comparison of image and
gyro rotation produced by the earlier alignment of this flight (axis mapping, time offset):
for each accepted pair (t0, t1, dt ~ 0.5 s) the residual rate  res = (gyro - image) / dt  in gyro
axes. Hence the gyro rotation of the pair is  R_g = Exp(C^T res dt) R_v,  C = camera_to_body.

For every pair: own KLT tracks, method A (R_v, d_v), time to contact tau from the parallax left
after removing R_v, method B with R_g, and the predictions  |S eps|  and  0.85 |res_perp| tau.

    python code/experiments/exp_real_flight.py --video flight.mp4 --calib calib.npz
        --pairs pair_diagnostics.csv --summary summary.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from gyrodir.geometry import (angle_deg, derotated_parallax_px, essential, exp_so3, known_rotation,  # noqa: E402
                              linear_sensitivity, rays)
from gyrodir.tracking import LK  # noqa: E402

RES = ROOT / 'code' / 'results'
SIZE = (800, 600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--summary', required=True)
    a = ap.parse_args()
    cal = np.load(a.calib)
    K = cal['matrix'].copy()
    K[0] *= SIZE[0] / int(cal['width'])
    K[1] *= SIZE[1] / int(cal['height'])
    dist = cal['distortion']
    C = np.array(json.loads(Path(a.summary).read_text())['camera_to_body'])
    pairs = pd.read_csv(a.pairs)
    pairs = pairs[pairs.valid == True].reset_index(drop=True)  # noqa: E712
    res_cols = [f'uncorrected_rotation_residual_{k}_deg_s' for k in 'xyz']
    t_start, t_end = pairs.t0.min() - 0.2, pairs.t1.max() + 0.2

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_start * 1000)
    want = sorted(set(pairs.t0) | set(pairs.t1))
    frames = {}                                  # pair time -> gray frame (nearest decoded frame)
    wi, prev_t, prev_img = 0, None, None
    while wi < len(want):
        ok, img = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        gray = cv2.cvtColor(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        while wi < len(want) and t >= want[wi]:
            pick = gray if prev_t is None or abs(t - want[wi]) <= abs(prev_t - want[wi]) else prev_img
            frames[want[wi]] = pick
            wi += 1
        prev_t, prev_img = t, gray
        if t > t_end:
            break

    rows = []
    for _, p in pairs.iterrows():
        if p.t0 not in frames or p.t1 not in frames:
            continue
        g0, g1 = frames[p.t0], frames[p.t1]
        pts = cv2.goodFeaturesToTrack(g0, 600, 0.01, 8)
        if pts is None:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **LK)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **LK)
        fb = np.linalg.norm(pts.reshape(-1, 2) - p0b.reshape(-1, 2), axis=1)
        keep = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if keep.sum() < 40:
            continue
        po = cv2.undistortPoints(pts[keep], K, dist, P=K).reshape(-1, 2).astype(np.float64)
        pn = cv2.undistortPoints(p1[keep], K, dist, P=K).reshape(-1, 2).astype(np.float64)
        A = essential(po, pn, K)
        if not A.ok or A.inliers.sum() < 40:
            continue
        T = float(p.t1 - p.t0)
        m = A.inliers
        xo, xn = rays(po[m], K), rays(pn[m], K)
        Rv, dv = A.rotation, A.direction
        par = derotated_parallax_px(xo, xn, Rv, K[0, 0])
        ray = xo / np.linalg.norm(xo, axis=1)[:, None]
        sin_r = np.linalg.norm(np.cross(ray, Rv.T @ dv), axis=1)
        sel = sin_r > 0.05
        tau = T * np.sum(sin_r[sel]) / max(np.sum(par[sel] / K[0, 0]), 1e-12)
        res = np.radians(p[res_cols].to_numpy(float))
        eps = C.T @ res * T                                       # gyro error over the pair, camera axes
        Rg = exp_so3(eps) @ Rv
        B = known_rotation(po[m], pn[m], K, Rg, threshold_px=math.inf)
        S = linear_sensitivity(xo, xn, Rv)
        eperp = np.linalg.norm(eps - (eps @ dv) * dv) / T
        rows.append(dict(t0=p.t0, T=T, n=int(m.sum()), parallax_px=float(np.median(par)), tau=tau,
                         res_norm_deg_s=math.degrees(np.linalg.norm(res)),
                         B_vs_A=angle_deg(B.direction, dv) if B.ok else np.nan,
                         lin=math.degrees(np.linalg.norm(S @ eps)),
                         law=math.degrees(0.85 * eperp * tau)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'real_flight_pairs.csv', index=False)
    print(len(df), 'pairs')
    print(df[['parallax_px', 'tau', 'res_norm_deg_s', 'B_vs_A', 'lin', 'law']].describe().round(2))


if __name__ == '__main__':
    main()
