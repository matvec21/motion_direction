"""Sparse KLT tracks over an image sequence (Shi-Tomasi corners, pyramidal LK, forward-backward check).

The result is stored per frame as (track ids, pixel positions); a correspondence set for any
window (k0, k1) is the intersection of the ids alive in both frames. A track id is only kept while
it is tracked in every intermediate frame.
"""
import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def track_sequence(frames, max_corners=600, min_corners=350, min_distance=12, quality=0.01, fb_px=1.0):
    """frames: iterable of grayscale images. Returns list of (ids int32[N], xy float32[N,2])."""
    out = []
    prev = None
    ids = np.zeros(0, np.int32)
    xy = np.zeros((0, 2), np.float32)
    next_id = 0
    for gray in frames:
        if prev is not None and len(xy):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, xy.reshape(-1, 1, 2), None, **LK)
            p0, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **LK)
            p1 = p1.reshape(-1, 2)
            fb = np.linalg.norm(xy - p0.reshape(-1, 2), axis=1)
            h, w = gray.shape
            keep = ((st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_px) &
                    (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h))
            ids, xy = ids[keep], p1[keep].astype(np.float32)
        if len(xy) < min_corners:
            mask = np.full(gray.shape, 255, np.uint8)
            for x, y in xy:
                cv2.circle(mask, (int(x), int(y)), min_distance, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, max_corners - len(xy), quality, min_distance, mask=mask)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                ids = np.concatenate([ids, np.arange(next_id, next_id + len(new), dtype=np.int32)])
                xy = np.concatenate([xy, new])
                next_id += len(new)
        out.append((ids.copy(), xy.copy()))
        prev = gray
    return out


def save_tracks(path, tracks):
    counts = np.array([len(i) for i, _ in tracks], np.int64)
    np.savez_compressed(path, counts=counts,
                        ids=np.concatenate([i for i, _ in tracks]) if len(tracks) else np.zeros(0, np.int32),
                        xy=np.concatenate([x for _, x in tracks]) if len(tracks) else np.zeros((0, 2), np.float32))


def load_tracks(path):
    d = np.load(path)
    ptr = np.concatenate([[0], np.cumsum(d['counts'])])
    ids, xy = d['ids'], d['xy']
    return [(ids[ptr[k]:ptr[k + 1]], xy[ptr[k]:ptr[k + 1]]) for k in range(len(ptr) - 1)]


def correspondences(tracks, k0, k1):
    """Pixel pairs of the tracks alive in frames k0 and k1."""
    i0, x0 = tracks[k0]
    i1, x1 = tracks[k1]
    common, a, b = np.intersect1d(i0, i1, assume_unique=True, return_indices=True)
    return x0[a].astype(np.float64), x1[b].astype(np.float64)
