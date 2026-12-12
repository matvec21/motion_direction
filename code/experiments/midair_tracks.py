"""Track all Mid-Air trajectories once and cache the tracks (input of every Mid-Air experiment).

    python code/experiments/midair_tracks.py E:/midair [--jobs 8]
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from gyrodir.midair import Trajectory, all_trajectories  # noqa: E402
from gyrodir.tracking import save_tracks, track_sequence  # noqa: E402

CACHE = ROOT / 'code' / 'results' / 'tracks'


def run(args):
    root, climate, name = args
    tr = Trajectory(root, climate, name)
    out = CACHE / f'{tr.key}.npz'
    if out.exists():
        return tr.key, 'cached'
    cv2.setNumThreads(1)
    frames = (cv2.imread(str(tr.image_path(k)), cv2.IMREAD_GRAYSCALE) for k in range(tr.n_frames))
    save_tracks(out, track_sequence(frames))
    return tr.key, 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('midair')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(a.midair, c, n) for c, n in all_trajectories(a.midair)]
    with mp.Pool(a.jobs) as pool:
        for key, status in pool.imap_unordered(run, jobs):
            print(key, status, flush=True)


if __name__ == '__main__':
    main()
