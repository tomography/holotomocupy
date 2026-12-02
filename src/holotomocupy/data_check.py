"""Data-quality report for the measured intensity: bad frames, NaN/Inf, hot/dead pixels."""
import numpy as np
import cupy as cp
import cupyx.scipy.ndimage as ndi
from mpi4py import MPI

from .logger_config import logger


def report_data(data, comm, k_out=5.0, k_pix=8.0):
    """Log a data-quality report for the local theta-slice of data [ntheta, nz, n]
    (pinned numpy), gathered over comm; returns the flags on rank 0, None elsewhere."""
    nloc, nz, n = data.shape
    rank = comm.Get_rank()
    npix = nz * n
    st = np.zeros([nloc, 6], dtype='float64')
    sum_img = cp.zeros([nz, n], dtype='float64')
    cnt_img = cp.zeros([nz, n], dtype='float64')
    step = 8
    for k in range(0, nloc, step):
        d = cp.asarray(data[k:k + step])
        fin = cp.isfinite(d)
        cnt = cp.maximum(fin.sum(axis=(1, 2)), 1)
        d0 = cp.where(fin, d, 0).astype('float64')
        mean = d0.sum(axis=(1, 2)) / cnt
        var = (cp.where(fin, d0 - mean[:, None, None], 0)**2).sum(axis=(1, 2)) / cnt
        st[k:k + step, 0] = mean.get()
        st[k:k + step, 1] = cp.sqrt(var).get()
        st[k:k + step, 2] = cp.where(fin, d, cp.inf).min(axis=(1, 2)).get()
        st[k:k + step, 3] = cp.where(fin, d, -cp.inf).max(axis=(1, 2)).get()
        st[k:k + step, 4] = (npix - fin.sum(axis=(1, 2))).get()
        st[k:k + step, 5] = (fin & (d <= 0)).sum(axis=(1, 2)).get()
        sum_img += d0.sum(axis=0)
        cnt_img += fin.sum(axis=0)
        del d, fin, d0

    all_st = comm.gather(st, root=0)
    sum_np = np.stack([sum_img.get(), cnt_img.get()])
    tot_img = np.zeros_like(sum_np) if rank == 0 else None
    comm.Reduce(sum_np, tot_img, op=MPI.SUM, root=0)
    del sum_img, cnt_img
    if rank != 0:
        return None

    st = np.concatenate(all_st, axis=0)
    mean, std, dmin, dmax, nonfin, nonpos = st.T
    contrast = std / np.where(mean != 0, mean, np.nan)
    idx = np.arange(len(st))

    def _robust_z(x):
        med = np.nanmedian(x)
        mad = 1.4826 * np.nanmedian(np.abs(x - med))
        return np.abs(x - med) / mad if mad > 0 else np.zeros_like(x)

    def _ids(mask, cap=20):
        ii = idx[mask]
        s = ", ".join(map(str, ii[:cap]))
        return s + (f", ... (+{len(ii) - cap})" if len(ii) > cap else "")

    bad_frame = (_robust_z(mean) > k_out) | (_robust_z(contrast) > k_out)

    mimg = cp.asarray(tot_img[0] / np.maximum(tot_img[1], 1), dtype='float32')
    resid = mimg - ndi.median_filter(mimg, size=5)
    z = (resid - cp.median(resid)) / (1.4826 * cp.median(cp.abs(resid - cp.median(resid))) + 1e-30)
    hot = (z > k_pix).get()
    dead = (z < -k_pix).get()

    lines = [
        f"data quality ({len(st)} frames, {nz}x{n} px):",
        f"  mean      : {np.nanmean(mean):.4g}  (frames {np.nanmin(mean):.4g} .. "
        f"{np.nanmax(mean):.4g}, rel. spread {np.nanstd(mean) / np.nanmean(mean):.2%})",
        f"  contrast  : median {np.nanmedian(contrast):.4g}  "
        f"(frames {np.nanmin(contrast):.4g} .. {np.nanmax(contrast):.4g})",
        f"  range     : {np.nanmin(dmin):.4g} .. {np.nanmax(dmax):.4g}",
        f"  hot/dead  : {int(hot.sum())} / {int(dead.sum())} px "
        f"(> {k_pix:g} sigma vs 5x5 median of the mean image)",
        f"  outliers  : {int(bad_frame.sum())} frame(s) (> {k_out:g} robust sigma)",
    ]
    logger.info("\n".join(lines))

    gmean = float(np.nanmean(mean))
    not_normalized = not (0.5 < gmean < 2.0)
    if not_normalized:
        logger.warning(f"data: mean {gmean:.4g} is not ~1, data not normalized?")
    if nonfin.sum() > 0:
        logger.error(f"data: {int(nonfin.sum())} NaN/Inf pixels in "
                     f"{int((nonfin > 0).sum())} frame(s): {_ids(nonfin > 0)} "
                     f"-- err will be NaN")
    if nonpos.sum() > 0:
        logger.warning(f"data: {int(nonpos.sum())} pixels <= 0 in "
                       f"{int((nonpos > 0).sum())} frame(s): {_ids(nonpos > 0)}")
    if bad_frame.any():
        logger.warning(f"data: outlier frames (theta index): {_ids(bad_frame)}")
    if hot.any() or dead.any():
        yx = np.argwhere(hot | dead)[:10]
        logger.warning(f"data: hot/dead pixels (y, x), first {len(yx)}: "
                       f"{', '.join(f'({y},{x})' for y, x in yx)}")

    return dict(nonfinite_frames=idx[nonfin > 0], nonpos_frames=idx[nonpos > 0],
                outlier_frames=idx[bad_frame], hot_pixels=np.argwhere(hot),
                dead_pixels=np.argwhere(dead), not_normalized=not_normalized)

