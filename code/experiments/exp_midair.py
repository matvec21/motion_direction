"""Mid-Air experiments on cached tracks (run midair_tracks.py first).

  windows : per window ground truth, method A, true translational parallax, time to contact,
            first-order sensitivity S; constant gyro rate errors for B-LSQ and B-RANSAC.
  drift   : the 14 trajectories played back to back as one ~20 min flight with a slowly
            drifting gyro bias; method B, method C for several time constants, method A.

    python code/experiments/exp_midair.py windows E:/midair [--jobs 3]
    python code/experiments/exp_midair.py drift
"""
import argparse
import math
import multiprocessing as mp
import pickle
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from gyrodir.correction import BiasFilter  # noqa: E402
from gyrodir.geometry import (angle_deg, derotated_parallax_px, essential, exp_so3, known_rotation,  # noqa: E402
                              linear_sensitivity, log_so3, rays)
from gyrodir.midair import FPS, K_MIDAIR, Trajectory, all_trajectories  # noqa: E402
from gyrodir.tracking import correspondences, load_tracks  # noqa: E402

RES = ROOT / 'code' / 'results'
GAPS = (5, 10, 20)                     # frames: 0.2, 0.4, 0.8 s
STRIDE = 5
MAGS = (0.1, 0.25, 0.5, 1.0, 2.0)      # deg/s
MIN_DIST_M = 0.5
FOCAL = K_MIDAIR[0, 0]


def window_record(tr, tracks, k0, k1):
    po, pn = correspondences(tracks, k0, k1)
    if len(po) < 30:
        return None
    R, d, dist = tr.relative(k0, k1)
    if dist < MIN_DIST_M:
        return None
    T = (k1 - k0) / FPS
    xo, xn = rays(po, K_MIDAIR), rays(pn, K_MIDAIR)
    # outliers w.r.t. the true geometry (tracking errors), used to define the clean point set
    true_fit = known_rotation(po, pn, K_MIDAIR, R, threshold_px=1.5, iterations=200, seed=k0)
    clean = true_fit.inliers if true_fit.ok else np.ones(len(po), bool)
    par = derotated_parallax_px(xo, xn, R, FOCAL)                    # true translational parallax
    ray = xo / np.linalg.norm(xo, axis=1)[:, None]
    # d is in the new frame; the angle to the motion direction is taken in the old frame
    d_old = R.T @ d
    sin_r = np.linalg.norm(np.cross(ray, d_old), axis=1)
    ang = par / FOCAL                                                 # parallax angle (small)
    m = clean & (sin_r > 0.05)
    tau = T * np.sum(sin_r[m]) / max(np.sum(ang[m]), 1e-12)          # time to contact (weighted)
    a = essential(po, pn, K_MIDAIR)
    S = linear_sensitivity(xo[clean], xn[clean], R)
    return dict(traj=tr.key, k0=k0, k1=k1, T=T, dist=dist, n=len(po), clean=float(clean.mean()),
                R=R, d=d, po=po, pn=pn, mask=clean, tau=tau, parallax_px=float(np.median(par[clean])),
                A_ok=a.ok, A_err=angle_deg(a.direction, d) if a.ok else np.nan,
                A_R=a.rotation, A_inl=int(a.inliers.sum()), S=S)


def run_windows(args):
    root, climate, name = args
    tr = Trajectory(root, climate, name)
    if (RES / 'midair_windows' / f'{tr.key}.csv').exists():
        return tr.key, 'cached'
    tracks = load_tracks(RES / 'tracks' / f'{tr.key}.npz')
    rng = np.random.default_rng(zlib.crc32(tr.key.encode()))
    recs, rows = [], []
    for gap in GAPS:
        for k0 in range(0, len(tracks) - gap, STRIDE):
            w = window_record(tr, tracks, k0, k0 + gap)
            if w is None:
                continue
            if gap == 10:
                recs.append(w)
            d, R, T = w['d'], w['R'], w['T']
            base = dict(traj=w['traj'], k0=k0, gap=gap, T=T, dist=w['dist'], n=w['n'], tau=w['tau'],
                        parallax_px=w['parallax_px'], A_err=w['A_err'])
            for mag in (0.0,) + MAGS:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                dw = math.radians(mag) * axis
                Rg = exp_so3(dw * T) @ R
                r = dict(base, bias=mag, dperp=math.degrees(np.linalg.norm(dw - (dw @ d) * d)),
                         lin=math.degrees(np.linalg.norm(w['S'] @ (dw * T))))
                for name_, thr in (('lsq', math.inf), ('ransac', 1.5)):
                    res = known_rotation(w['po'], w['pn'], K_MIDAIR, Rg, threshold_px=thr, iterations=200, seed=k0)
                    r[name_] = angle_deg(res.direction, d) if res.ok else np.nan
                    r[name_ + '_inl'] = float(res.inliers.mean())
                rows.append(r)
    with open(RES / 'midair_windows' / f'{tr.key}.pkl', 'wb') as fh:
        pickle.dump(recs, fh)
    pd.DataFrame(rows).to_csv(RES / 'midair_windows' / f'{tr.key}.csv.gz', index=False)
    return tr.key, len(rows)


def windows(a):
    (RES / 'midair_windows').mkdir(parents=True, exist_ok=True)
    jobs = [(a.midair, c, n) for c, n in all_trajectories(a.midair)]
    with mp.Pool(a.jobs) as pool:
        for key, n in pool.imap_unordered(run_windows, jobs):
            print(key, n, flush=True)


# ------------------------------------------------------------------------------------------ drift
def bias_process(rng, n, dt, b0, q):
    """b(t) = b0 + Wiener process with intensity q (rad/s per sqrt(s)) per axis."""
    steps = rng.normal(0, q * math.sqrt(dt), (n, 3))
    return b0 + np.cumsum(steps, axis=0)


def drift(a):
    recs = []
    for p in sorted((RES / 'midair_windows').glob('*.pkl')):
        with open(p, 'rb') as fh:
            recs.extend(pickle.load(fh))
    dt = STRIDE / FPS                                               # one window every 0.2 s
    n = len(recs)
    # measurement noise of the visual rotation, per axis, as a rate (rad/s)
    # the filter is linear, so its error depends on the variance of the measurement, not on a robust
    # spread: the visual rotation noise is heavy-tailed (MAD sigma ~5x below the standard deviation)
    vis = np.array([log_so3(w['A_R'] @ w['R'].T) for w in recs if w['A_ok'] and w['A_inl'] >= 40])
    Ts = np.array([w['T'] for w in recs if w['A_ok'] and w['A_inl'] >= 40])
    keep = np.linalg.norm(vis, axis=1) < math.radians(2.0)          # same gate as BiasFilter.update
    vis = vis[keep] / Ts[keep, None]
    sigma_m = float(np.sqrt(np.mean(vis.var(0))))
    sigma_m_mad = float(np.mean(1.4826 * np.median(np.abs(vis - np.median(vis, 0)), 0)))
    print(f'windows {n}, flight {n * dt / 60:.1f} min, visual rate noise sigma_m = {math.degrees(sigma_m):.3f} deg/s')
    b0_norm = math.radians(a.b0)
    taus = (0.5, 1, 2, 5, 10, 20, 50, 100)
    rows = []
    for q_deg in a.q:
        q = math.radians(q_deg)
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            axis = rng.normal(size=3)
            b = bias_process(rng, n, dt, b0_norm * axis / np.linalg.norm(axis), q)
            filters = {tau: BiasFilter(tau) for tau in taus}
            for i, w in enumerate(recs):
                R, d, T, po, pn, mask = w['R'], w['d'], w['T'], w['po'], w['pn'], w['mask']
                Rg = exp_so3(b[i] * T) @ R                          # gyro integrated over the window
                errs = {}

                def solve(Rot):
                    res = known_rotation(po[mask], pn[mask], K_MIDAIR, Rot, threshold_px=math.inf)
                    return angle_deg(res.direction, d) if res.ok else np.nan

                errs['B'] = solve(Rg)
                use = w['A_ok'] and w['A_inl'] >= 40
                for tau, f in filters.items():
                    Rc = f.correct(Rg, T)
                    errs[f'C{tau:g}'] = solve(Rc)
                    errs[f'bias_err_C{tau:g}'] = math.degrees(np.linalg.norm(f.bias - b[i]))
                    if use:
                        f.update(w['A_R'], Rc, T, dt)
                rows.append(dict(q=q_deg, seed=seed, i=i, t=i * dt, traj=w['traj'], A=w['A_err'],
                                 bias_true=math.degrees(np.linalg.norm(b[i])), tau_c=w['tau'], **errs))
            print('q', q_deg, 'seed', seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'midair_drift.csv.gz', index=False)
    pd.Series(dict(sigma_m_deg_s=math.degrees(sigma_m), sigma_m_mad_deg_s=math.degrees(sigma_m_mad), dt=dt, b0=a.b0)).to_json(RES / 'midair_drift_meta.json')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('windows')
    w.add_argument('midair')
    w.add_argument('--jobs', type=int, default=3)
    dr = sub.add_parser('drift')
    dr.add_argument('--b0', type=float, default=0.57, help='initial bias norm, deg/s (stationary mean)')
    dr.add_argument('--q', type=float, nargs='+', default=[0.0, 0.002, 0.02, 0.06], help='deg/s per sqrt(s)')
    dr.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    windows(a) if a.cmd == 'windows' else drift(a)


if __name__ == '__main__':
    main()
