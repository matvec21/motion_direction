"""Real gyroscope: bias at rest, its slow change, and the noise of the visual rotation in flight.

Inputs (not part of the repository, paths as arguments):
  --stationary   folder with stationary sessions (motors off), each with telemetry.csv
                 (columns gyro_body_x/y/z in deg/s, fc_snapshot_time_us) and telemetry_summary.json
  --flight-pairs pair_diagnostics.csv: per visual pair (dt ~ 0.5 s) the residual rate between the
                 image rotation and the integrated gyro, deg/s, after the global axis/time alignment
  --flight-windows bias_windows.csv: residual bias in sliding 20 s windows of the same flight

    python code/experiments/exp_real_gyro.py --stationary <dir> --flight-pairs <csv> --flight-windows <csv>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'code' / 'results'
AX = ['gyro_body_x', 'gyro_body_y', 'gyro_body_z']


def allan(x, fs, taus):
    """Overlapping Allan deviation of a rate signal x (deg/s) sampled at fs."""
    theta = np.cumsum(x) / fs
    out = []
    for tau in taus:
        m = int(round(tau * fs))
        if m < 1 or 2 * m >= len(theta):
            out.append(np.nan)
            continue
        d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
        out.append(np.sqrt(np.mean(d ** 2) / (2 * tau ** 2)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stationary', required=True)
    ap.add_argument('--flight-pairs', required=True)
    ap.add_argument('--flight-windows', required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sessions = []
    taus = np.logspace(-2, 1, 25)
    adev = []
    for d in sorted(Path(a.stationary).iterdir()):
        t = pd.read_csv(d / 'telemetry.csv', usecols=AX + ['fc_snapshot_time_us'])
        meta = json.loads((d / 'telemetry_summary.json').read_text())
        g = t[AX].astype(float).to_numpy()
        ts = t['fc_snapshot_time_us'].to_numpy() * 1e-6
        fs = (len(ts) - 1) / (ts[-1] - ts[0])
        adev.append(np.stack([allan(g[:, k] - g[:, k].mean(), fs, taus) for k in range(3)]))
        sessions.append(dict(session=d.name, start_s=meta['started_ns'] * 1e-9, duration_s=float(ts[-1] - ts[0]),
                             rate_hz=float(fs), mean_deg_s=g.mean(0).tolist(), std_deg_s=g.std(0).tolist(),
                             norm_deg_s=float(np.linalg.norm(g.mean(0)))))
    t0 = sessions[0]['start_s']
    for s in sessions:
        s['start_rel_s'] = s['start_s'] - t0
    means = np.array([s['mean_deg_s'] for s in sessions])
    starts = np.array([s['start_rel_s'] for s in sessions])
    # random-walk intensity from the change of the bias between sessions: var(db) = q^2 dt
    dbs, dts = [], []
    for i in range(len(sessions)):
        for j in range(i + 1, len(sessions)):
            dbs.append(means[j] - means[i])
            dts.append(starts[j] - starts[i])
    dbs, dts = np.array(dbs), np.array(dts)
    q_between = float(np.sqrt(np.mean(np.sum(dbs ** 2, 1) / 3 / dts)))      # deg/s/sqrt(s), per axis
    adev = np.nanmean(np.stack(adev), axis=0)                                 # 3 x len(taus)

    p = pd.read_csv(a.flight_pairs)
    p = p[p.valid == True]  # noqa: E712
    cols = [f'uncorrected_rotation_residual_{k}_deg_s' for k in 'xyz']
    res = p[cols].to_numpy()
    med = np.median(res, 0)
    mad_sigma = 1.4826 * np.median(np.abs(res - med), 0)
    w = pd.read_csv(a.flight_windows)
    wb = w[['bias_x_deg_s', 'bias_y_deg_s', 'bias_z_deg_s']].to_numpy()

    out = dict(
        stationary=sessions,
        stationary_mean_norm_deg_s=float(np.linalg.norm(means.mean(0))),
        stationary_between_sessions_span_s=float(starts[-1]),
        stationary_max_axis_change_deg_s=float(np.max(np.ptp(means, 0))),
        q_between_deg_s_per_sqrt_s=q_between,
        allan_taus_s=taus.tolist(), allan_deg_s=adev.tolist(),
        flight_pairs=int(len(p)), flight_pair_dt_s=float(p.dt.median()),
        flight_residual_median_deg_s=med.tolist(), flight_residual_sigma_deg_s=mad_sigma.tolist(),
        flight_parallax_px=dict(median=float(p.parallax_px.median()), p25=float(p.parallax_px.quantile(.25)),
                                p75=float(p.parallax_px.quantile(.75))),
        flight_windows=int(len(w)), flight_window_bias_mean=wb.mean(0).tolist(),
        flight_window_bias_ptp=np.ptp(wb, 0).tolist(),
        flight_window_span_s=float(w.video_t_s.max() - w.video_t_s.min()),
    )
    (OUT / 'real_gyro.json').write_text(json.dumps(out, indent=1))
    np.savez(OUT / 'real_gyro_series.npz', taus=taus, adev=adev, starts=starts, means=means,
             win_t=w.video_t_s.to_numpy(), win_bias=wb)
    print(json.dumps({k: v for k, v in out.items() if k not in ('allan_taus_s', 'allan_deg_s', 'stationary')}, indent=1))
    print('allan (norm-ish, x/y/z) at', [f'{t:.2f}' for t in taus[::4]])
    print(np.round(adev[:, ::4], 4))


if __name__ == '__main__':
    main()
