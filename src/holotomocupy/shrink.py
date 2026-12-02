"""Linear shrinkage model: shrink(t) = A*t + B per (distance, axis), with
t = theta_index / (ntheta - 1) in [0, 1] and demag = (1 + shrink) / nm.
tp is [ndist, 2, 2]: tp[:, 0] = A, tp[:, 1] = B, last axis (y, x)."""
import numpy as np
import cupy as cp


def t_grid(ntheta, dtype='float32'):
    """Normalised angle index t in [0, 1]."""
    return np.arange(ntheta, dtype=dtype) / max(ntheta - 1, 1)


def fit(shrink):
    """Least-squares tp for shrink [ndist, ntheta, 2]; also returns the RMS
    misfit [ndist, 2], which is ~0 when the stored profile is linear."""
    ndist, ntheta = shrink.shape[:2]
    M = np.column_stack([t_grid(ntheta, 'float64'), np.ones(ntheta)])
    tp = np.zeros((ndist, 2, 2), dtype='float32')
    rms = np.zeros((ndist, 2))
    for d in range(ndist):
        for ax in range(2):
            y = shrink[d, :, ax].astype('float64')
            ab = np.linalg.lstsq(M, y, rcond=None)[0]
            tp[d, :, ax] = ab
            rms[d, ax] = np.sqrt(np.mean((M @ ab - y) ** 2))
    return tp, rms


def evaluate(tp, t):
    """shrink [ndist, len(t), 2] for t of shape [len(t), 1]; numpy or cupy."""
    return tp[:, 0, :][:, None, :] * t[None] + tp[:, 1, :][:, None, :]


def describe(tp):
    """One log line with A, B per distance and axis."""
    tp = cp.asnumpy(tp) if isinstance(tp, cp.ndarray) else np.asarray(tp)
    return "  ".join(f"d{j}: y=(A={tp[j, 0, 0]:+.4e} B={tp[j, 1, 0]:+.4e})"
                     f"  x=(A={tp[j, 0, 1]:+.4e} B={tp[j, 1, 1]:+.4e})"
                     for j in range(tp.shape[0]))
