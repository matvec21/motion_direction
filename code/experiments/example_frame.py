"""Pick one Mid-Air frame pair for the problem-statement figure and save what the plot needs.

Writes code/results/example_pair.npz (points, true R and d, the gyro rotation with an
added bias, the resulting estimate) and example_frame.jpg (the second frame, half resolution),
so that paper/plot_results.py can draw the figure without the dataset.

    python code/experiments/example_frame.py --midair E:/Games/w/midair
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from gyrodir.geometry import angle_deg, exp_so3, known_rotation, log_so3  # noqa: E402
from gyrodir.midair import K_MIDAIR, Trajectory  # noqa: E402
from gyrodir.tracking import correspondences, load_tracks  # noqa: E402

RES = ROOT / 'code' / 'results'
GAP, BIAS_DEG_S = 10, 2.0          # T = 0.4 s; a large bias so that the shift is visible


def project(v):
    p = K_MIDAIR @ (v / v[2])
    return p[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--midair', required=True)
    ap.add_argument('--climate', default='Kite_training/sunny')
    ap.add_argument('--name', default='trajectory_0000')
    a = ap.parse_args()
    tr = Trajectory(a.midair, a.climate, a.name)
    tracks = load_tracks(RES / 'tracks' / f'{tr.key}.npz')
    T = GAP / 25.0
    best = None
    for k0 in range(0, tr.n_frames - GAP, 5):
        po, pn = correspondences(tracks, k0, k0 + GAP)
        if len(po) < 150:
            continue
        R, d, dist = tr.relative(k0, k0 + GAP)
        off_axis = math.degrees(math.acos(min(1., d[2])))
        rot = math.degrees(np.linalg.norm(log_so3(R)))
        if dist < 1.5 or off_axis > 20 or rot < 2:
            continue
        # bias axis perpendicular to the motion, so the estimate moves visibly on the image
        axis = np.cross(d, [0., 1., 0.])
        axis /= np.linalg.norm(axis)
        Rg = exp_so3(math.radians(BIAS_DEG_S) * T * axis) @ R
        true = known_rotation(po, pn, K_MIDAIR, R, threshold_px=math.inf)
        est = known_rotation(po, pn, K_MIDAIR, Rg, threshold_px=math.inf)
        if not (true.ok and est.ok):
            continue
        e_true, e = angle_deg(true.direction, d), angle_deg(est.direction, d)
        score = e - 5 * e_true + 0.01 * len(po)
        if e_true < 0.5 and 2 < e < 8 and (best is None or score > best[0]):
            best = (score, k0, po, pn, R, Rg, d, est.direction, e, rot, off_axis)
    if best is None:
        sys.exit('no suitable pair')
    _, k0, po, pn, R, Rg, d, d_hat, e, rot, off_axis = best
    img = cv2.imread(str(tr.image_path(k0 + GAP)))
    cv2.imwrite(str(RES / 'example_frame.jpg'), cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    np.savez(RES / 'example_pair.npz', po=po, pn=pn, R=R, Rg=Rg, d=d, d_hat=d_hat, K=K_MIDAIR,
             T=T, bias=BIAS_DEG_S, k0=k0, key=tr.key)
    print(f'{tr.key} k0={k0}: {len(po)} points, rotation {rot:.1f} deg, motion {off_axis:.1f} deg off axis, '
          f'error with {BIAS_DEG_S} deg/s: {e:.2f} deg; d at {project(d).round()}, d_hat at {project(d_hat).round()}')


if __name__ == '__main__':
    main()
