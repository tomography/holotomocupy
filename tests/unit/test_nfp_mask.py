#!/usr/bin/env python
"""RecNFP's out-of-grid detector mask drops exactly the pixels it should.

nobj == n and zero positions: pixel i samples the object at v = i, and the
cubic stencil needs 1 + margin <= v < n - 2 - margin, so with margin 2 the kept
rows and columns are i = 3 .. n-5 (n - 7 of each), computed here by hand.
"""
import os
import sys

import numpy as np
import cupy as cp
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, run                                    # noqa: E402

from mpi4py import MPI                                            # noqa: E402
from holotomocupy.rec_nfp_mpi import RecNFP                       # noqa: E402

N, NPOS, MARGIN = 64, 8, 2
comm = MPI.COMM_WORLD


def _make(**kw):
    return RecNFP(SimpleNamespace(
        energy=17.1, detector_pixelsize=1.4760147601476e-6 * 4,
        focustodetectordistance=1.217, z1=5.110e-3,
        ntheta=NPOS, nz=N, n=N, nzobj=N, nobj=N,
        rho=[1, 2, 0.1], niter=1, nchunk=4, checkpoint_step=-1, error_step=-1,
        start_iter=0, psf_sigma=0.0, shift_type='cubic', mask_oob_margin=MARGIN,
        path_out=os.environ.get('HTC_SCRATCH', '/tmp') + '/htc_unit_nfp_mask',
        comm=comm, **kw))


rng = np.random.default_rng(3)
prb = (1.0 + 0.1 * rng.standard_normal((N, N))).astype('complex64')
proj = (0.1 * rng.standard_normal((N, N)) * np.exp(1j * rng.standard_normal((N, N)))
        ).astype('complex64')


def _setup(cl):
    cl.vars['prb'][:] = cp.asarray(prb)
    cl.vars['proj'][:] = cp.asarray(proj)
    cl.vars['pos'][:] = 0
    cl.gen_data(cl.vars, cl.data)         # exact data: F0 == 0 before corruption
    cl.precalc(cl.vars)               # also builds the mask


def test_mask_keeps_the_inner_pixels():
    cl = _make()
    _setup(cl)
    keep = np.arange(3, N - 4)            # 1+margin <= i < n-2-margin
    for j in range(cl.local_ntheta):
        rows, cols = cl.mask_1d[0, j, :N], cl.mask_1d[0, j, N:]
        check('rows kept == 3..n-5', np.flatnonzero(rows).tolist() == keep.tolist())
        check('cols kept == 3..n-5', np.flatnonzero(cols).tolist() == keep.tolist())


def test_masked_pixels_do_not_enter_F0():
    bad = None
    errs = {}
    for oob in (True, False):
        cl = _make(mask_oob=oob)
        _setup(cl)
        if bad is None:
            bad = (cl.mask_1d[0, 0, :N, None] * cl.mask_1d[0, 0, None, N:]) == 0
        cl.data[:, bad] += 5.0            # garbage only where the mask is 0
        errs[oob] = cl.min(cl.vars['prb'], cl.vars['proj'], cl.vars['pos'])
    check('some pixels are masked', bad.any(), f'{int(bad.sum())} of {N * N}')
    check('masked F0 ignores the corrupted pixels', errs[True] < 1e-6 * errs[False],
          f'masked {errs[True]:.3e}  unmasked {errs[False]:.3e}')


if __name__ == '__main__':
    sys.exit(run(globals()))
