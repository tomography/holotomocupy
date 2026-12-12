"""Out-of-grid detector mask: drop pixels whose cubic B-spline footprint leaves
the projection plane, one box per (distance, angle).  Stored as two 1-D factors
(mask_1d) plus the box they came from (mask_box), never as a dense array."""
import numpy as np
import cupy as cp
from mpi4py import MPI

from .logger_config import logger
from .utils import make_pinned


def build(ed, pos, n, nz, ndobj, nzobj, margin):
    """ed, pos: [ndist, ntheta, 2] (y, x).  Returns mask_1d [ndist, ntheta, nz+n]
    float32 and mask_box [ndist, ntheta, 4] int32 (y0, y1, x0, x1)."""
    ed, pos = np.asarray(ed, 'float64'), np.asarray(pos, 'float64')
    ndist, nt = ed.shape[:2]
    ay = np.arange(nz, dtype='float64') - (nz - 1) * 0.5
    ax = np.arange(n, dtype='float64') - (n - 1) * 0.5

    # taps floor(v)-1 .. floor(v)+2 fit in [0, N-1] iff 1 <= v < N-2
    def axis(idx, e, p, N):
        v = e[:, None] * idx[None, :] - p[:, None] + (N - 1) * 0.5
        return (v >= 1.0 + margin) & (v < (N - 2) - margin)

    mask_1d = np.empty((ndist, nt, nz + n), dtype='float32')
    mask_box = np.empty((ndist, nt, 4), dtype='int32')
    for k in range(ndist):
        my = axis(ay, ed[k, :, 0], pos[k, :, 0], nzobj)
        mx = axis(ax, ed[k, :, 1], pos[k, :, 1], ndobj)
        mask_1d[k, :, :nz], mask_1d[k, :, nz:] = my, mx
        for m, o in ((my, 0), (mx, 2)):
            cnt = m.sum(axis=1)
            mask_box[k, :, o] = np.where(cnt > 0, m.argmax(axis=1), 0)
            mask_box[k, :, o + 1] = mask_box[k, :, o] + cnt
    return mask_1d, mask_box


def report(mask_1d, mask_box, ed, pos, n, nz, ndobj, nzobj, margin, comm):
    """Log the kept fraction per distance, reduced over all ranks."""
    ed, pos = np.asarray(ed, 'float64'), np.asarray(pos, 'float64')
    ndist, nt = mask_1d.shape[:2]
    if nt > 0:
        keep = mask_1d[:, :, :nz].mean(axis=2) * mask_1d[:, :, nz:].mean(axis=2)
        stat = np.stack([keep.sum(axis=1), keep.min(axis=1), keep.max(axis=1),
                         np.full(ndist, float(nt))])
        gl = np.concatenate([ed.max(axis=1).ravel(), np.abs(pos).max(axis=1).ravel()])
    else:  # neutral elements for a rank with no angles
        stat = np.stack([np.zeros(ndist), np.full(ndist, np.inf),
                         np.full(ndist, -np.inf), np.zeros(ndist)])
        gl = np.zeros(4 * ndist)
    stat = np.ascontiguousarray(stat, dtype='float64')
    for row, op in zip(stat, (MPI.SUM, MPI.MIN, MPI.MAX, MPI.SUM)):
        comm.Allreduce(MPI.IN_PLACE, row, op=op)
    gl = np.ascontiguousarray(gl, dtype='float64')
    comm.Allreduce(MPI.IN_PLACE, gl, op=MPI.MAX)
    empty = comm.allreduce(int((mask_box[..., 1] <= mask_box[..., 0]).sum()
                               + (mask_box[..., 3] <= mask_box[..., 2]).sum()), op=MPI.SUM)
    if comm.rank != 0:
        return

    mean = stat[0] / np.maximum(stat[3], 1)
    ed_max = gl[:2 * ndist].reshape(ndist, 2)
    r_max = gl[2 * ndist:].reshape(ndist, 2)
    for k in range(ndist):
        logger.warning(
            f"data mask dist {k}: eff_demag<=(y {ed_max[k, 0]:.5f}, x {ed_max[k, 1]:.5f}) "
            f"|pos|<={r_max[k].max():.2f}px margin={margin:g}px -> keeps "
            f"{100 * mean[k]:.1f}% (min {100 * stat[1][k]:.1f}%, max {100 * stat[2][k]:.1f}%)")
    logger.warning(f"data mask: keeps {100 * mean.mean():.1f}% of the data; F0 still "
                   f"divides by the full size, so errors are not comparable with an unmasked run")
    if mean.mean() < 0.999:
        logger.warning(f"data mask: ndobj={ndobj} < n*max(eff_demag_x)="
                       f"{n * ed_max[:, 1].max():.0f}, or the sample moves too far; "
                       f"only a larger object grid can use the dropped pixels")
    if empty:
        logger.warning(f"data mask: {empty} (dist, angle, axis) boxes are EMPTY")


def alloc(ndist, ntheta, nz, n):
    """All-ones mask_1d (pinned) and the matching full keep boxes: a solver that
    never calls setup is simply unmasked."""
    mask_1d = make_pinned([ndist, ntheta, nz + n], dtype='float32')
    mask_1d[:] = 1
    mask_box = np.empty((ndist, ntheta, 4), dtype='int32')
    mask_box[..., 0], mask_box[..., 1] = 0, nz
    mask_box[..., 2], mask_box[..., 3] = 0, n
    return mask_1d, mask_box


def setup(rec, ed, pos, ndobj):
    """Fill rec.mask_1d / mask_box from pos and ed ([ndist, ntheta, 2], y/x),
    then load rec.detector_mask."""
    import tifffile
    rec._det_w = (cp.asarray(tifffile.imread(rec.detector_mask), dtype='float32')
                  if rec.detector_mask else None)
    if not getattr(rec, 'mask_oob', True):
        rec.mask_1d[:] = 1
        rec.mask_box[..., 0], rec.mask_box[..., 1] = 0, rec.nz
        rec.mask_box[..., 2], rec.mask_box[..., 3] = 0, rec.n
        if rec.rank == 0:
            logger.warning("data mask: disabled (mask_oob=False)")
        return
    margin = float(getattr(rec, 'mask_oob_margin', 2.0))
    geo = (ed, np.asarray(cp.asnumpy(pos)), rec.n, rec.nz, ndobj, rec.nzobj, margin)
    rec.mask_1d[:], rec.mask_box[:] = build(*geo)
    report(rec.mask_1d, rec.mask_box, *geo, rec.cl_mpi.comm)
