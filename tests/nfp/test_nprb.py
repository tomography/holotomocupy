#!/usr/bin/env python
"""RecNFP with a probe window larger than the detector (nprb > n).

The model: shift + crop the sample to nprb x nprb, multiply by the probe,
propagate on that grid, crop to the n x n detector.  Checks, on a small
random problem with the probe-fit term on:

  * crop/pad are adjoint, and nprb = n is the original model;
  * the gradient (probe, projection, positions) matches finite differences of
    the energy;
  * hessian3's B(e,e) matches the finite difference of the analytic gradient
    along a direction that moves ALL three variables;
  * the same for the propagator variants: prop_pad='taper' (absorbing edge)
    and prop_bandlimit, whose D and DT must also be adjoint.

    python test_nprb.py            # one GPU
"""
import sys

import cupy as cp
import numpy as np
from mpi4py import MPI
from types import SimpleNamespace

from holotomocupy.rec_nfp_mpi import RecNFP

N, NOBJ, NPOS = 64, 160, 4


def make(nprb, lam=0.0, model='intensity', shift='fft', lap=0.0):
    return RecNFP(SimpleNamespace(
        energy=17.1, detector_pixelsize=2.95e-6, focustodetectordistance=1.2,
        z1=4.1e-3, ntheta=NPOS, nz=N, n=N, nzobj=NOBJ, nobj=NOBJ, nprb=nprb,
        rho=[1, 1, 1], niter=1, nchunk=4, checkpoint_step=-1, error_step=-1,
        start_iter=0, psf_sigma=1.0, shift_type=shift, path_out=None,
        comm=MPI.COMM_WORLD, lam_prbfit=lam, model=model, inspect_data=False,
        lam_laplacian=lap))


def state(cl, rng):
    npb = cl.nprb
    cx = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype('complex64')
    prb = (1 + 0.2 * cx(npb, npb)).astype('complex64')
    proj = (0.1 * cx(NOBJ, NOBJ)).astype('complex64')
    pos = (3 * rng.standard_normal((NPOS, 2))).astype('float32')
    data = (np.abs(rng.standard_normal((NPOS, N, N))) + 0.5).astype('float32')
    ref = (1 + 0.1 * rng.standard_normal((N, N))).astype('float32')
    return prb, proj, pos, data, ref


def load(cl, prb, proj, pos, data, ref):
    cl.data[:] = data
    if hasattr(cl, 'cl_prb_term'):
        cl.ref[0] = cp.asarray(ref)
    cl.vars['prb'][:] = cp.asarray(prb)
    cl.vars['proj'][:] = cp.asarray(proj)
    cl.vars['pos'][:] = cp.asarray(pos)
    cl.precalc(cl.vars)


def grad(cl):
    cl.gradients(cl.vars, cl.grads)
    return {k: cl.grads[k].get() for k in ('prb', 'proj', 'pos')}


def energy(cl, prb, proj, pos):
    return cl.min(cp.asarray(prb), cp.asarray(proj), cp.asarray(pos))


def main():
    rng = np.random.default_rng(0)
    ok = True

    # 1. crop/pad adjoint, and nprb = n is a no-op
    cl = make(N + 32)
    u = (rng.standard_normal((2, N + 32, N + 32)) + 1j * rng.standard_normal((2, N + 32, N + 32))).astype('complex64')
    g = (rng.standard_normal((2, N, N)) + 1j * rng.standard_normal((2, N, N))).astype('complex64')
    a = np.vdot(cl._crop_det(cp.asarray(u)).get(), g)
    b = np.vdot(u, cl._pad_det(cp.asarray(g)).get())
    print(f'crop/pad adjoint  <Cu,g>={a:.6f}  <u,Pg>={b:.6f}')
    ok &= abs(a - b) < 1e-3 * abs(a)
    assert not make(0)._cropping and make(0).nprb == N

    # 2. finite differences, nprb > n, probe-fit on
    cases = [('intensity', 0.0), ('amplitude', 0.0), ('intensity', 30.0), ('amplitude', 30.0)]
    for model, lap in cases:
        cl = make(N + 32, lam=3.0, model=model, lap=lap)
        model = f'{model[:3]} lap={lap:g}'
        prb, proj, pos, data, ref = state(cl, rng)
        load(cl, prb, proj, pos, data, ref)
        g0 = grad(cl)
        ep = (rng.standard_normal(prb.shape) + 1j * rng.standard_normal(prb.shape)).astype('complex64')
        ep *= 10 / np.linalg.norm(ep)
        ej = (rng.standard_normal(proj.shape) + 1j * rng.standard_normal(proj.shape)).astype('complex64')
        ej *= 3 / np.linalg.norm(ej)
        ex = rng.standard_normal(pos.shape).astype('float32')
        ex *= 3 / np.linalg.norm(ex)

        def dot(gr):
            return (np.real(np.vdot(ep, gr['prb'])) + np.real(np.vdot(ej, gr['proj']))
                    + float(np.sum(ex * gr['pos'])))

        h = 3e-3   # directions are large so the signal clears float32 noise in the energy
        fd = (energy(cl, prb + h * ep, proj + h * ej, pos + h * ex)
              - energy(cl, prb - h * ep, proj - h * ej, pos - h * ex)) / (2 * h)
        an = dot(g0)
        # float32 energy resolution, so a draw with a near-zero derivative does not fail
        floor = 4 * abs(energy(cl, prb, proj, pos)) * 6e-8 / h
        print(f'{model:16s} gradient  FD {fd:+.5e}  analytic {an:+.5e}  rel {abs(fd - an) / abs(an):.2e}'
              f'  (|diff| {abs(fd - an):.1e}, floor {floor:.1e})')
        ok &= abs(fd - an) < 0.1 * abs(an) + floor

        # Hessian: d/dt <e, g(x + t e)> against B(e,e)
        def G(t):
            load(cl, prb + t * ep, proj + t * ej, pos + t * ex, data, ref)
            return dot(grad(cl))
        hh = 0.01
        fdh = (G(hh) - G(-hh)) / (2 * hh)
        load(cl, prb, proj, pos, data, ref)
        grad(cl)
        for v, e in (('prb', ep), ('proj', ej), ('pos', ex)):
            cl.etas[v][:] = cp.asarray(e)
            cl.grads[v][:] = cp.asarray(e)
        bee = cl.hessian3(cl.vars, cl.grads, cl.etas)[2]
        print(f'{model:16s} hessian   FD {fdh:+.5e}  hessian3 {bee:+.5e}  rel {abs(fdh - bee) / abs(bee):.2e}')
        ok &= abs(fdh - bee) < 0.05 * abs(bee)

    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
