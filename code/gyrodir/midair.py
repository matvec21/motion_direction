"""Mid-Air loader (Fonder & Van Droogenbroeck, 2019): left colour camera + ground truth.

Ground truth (100 Hz): position in a world NED frame, attitude quaternion (w, x, y, z) body -> world,
body frame forward-right-down. The camera looks along the body x axis; camera frame is
x right, y down, z forward, i.e. body = C2B @ camera. Camera: 25 fps, 1024 x 1024, 90 deg FOV.
"""
from pathlib import Path

import h5py
import numpy as np

C2B = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
K_MIDAIR = np.array([[512., 0, 512.], [0, 512., 512.], [0, 0, 1.]])
FPS = 25.0
GT_PER_FRAME = 4          # 100 Hz ground truth / 25 fps


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Trajectory:
    def __init__(self, root, climate, name):
        """root: Mid-Air folder; climate: 'Kite_training/sunny' or 'PLE_training/fall'; name: trajectory_XXXX."""
        self.root, self.climate, self.name = Path(root), climate, name
        self.image_dir = self.root / climate / 'color_left' / name
        with h5py.File(self.root / climate / 'sensor_records.hdf5', 'r') as f:
            g = f[name]['groundtruth']
            self.position = np.array(g['position'])
            self.quat = np.array(g['attitude'])
        self.n_frames = len(list(self.image_dir.glob('*.JPEG')))

    @property
    def key(self):
        return f"{self.climate.split('/')[-1]}_{self.name}"

    def image_path(self, k):
        return self.image_dir / f'{k:06d}.JPEG'

    def cam_to_world(self, k):
        return quat_to_R(self.quat[k * GT_PER_FRAME]) @ C2B

    def relative(self, k0, k1):
        """True R (old -> new camera), unit motion direction d (new camera frame), path length (m)."""
        R0, R1 = self.cam_to_world(k0), self.cam_to_world(k1)
        R = R1.T @ R0
        dp = self.position[k1 * GT_PER_FRAME] - self.position[k0 * GT_PER_FRAME]
        dist = float(np.linalg.norm(dp))
        d = R1.T @ dp / max(dist, 1e-12)
        return R, d, dist

    def body_rate(self, k):
        """Not used for the error model; available for checks."""
        raise NotImplementedError


def all_trajectories(root):
    out = []
    for climate in ('Kite_training/sunny', 'PLE_training/fall'):
        for p in sorted((Path(root) / climate / 'color_left').glob('trajectory_*')):
            out.append((climate, p.name))
    return out
