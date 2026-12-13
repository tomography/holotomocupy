"""Fused cuFFTDx operators vs the cuPy path: relative difference and time.

    python test_fused.py [n npsi nb]      (default 2048 2560 8)

The shift is checked at m = 1 and m != 1, for per-image objects (Rec) and for one object broadcast over
the images (NFP).  At m != 1 the difference is the cuPy path's own float32 error (~3e-4).
"""
import sys

import cupy as cp

from holotomocupy.propagation import Propagation
from holotomocupy.shift_fft import ShiftFFT

cp.fft.config.get_plan_cache().set_size(0)          # as in rec_mpi / rec_nfp_mpi
n, N, nb = (int(v) for v in (sys.argv[1:4] if len(sys.argv) > 3 else (2048, 2560, 8)))
rng = cp.random.default_rng(0)


def cplx(*s):
    return (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype('complex64')


def timeit(f, rep=10):
    f()
    t0, t1 = cp.cuda.Event(), cp.cuda.Event()
    t0.record()
    for _ in range(rep):
        f()
    t1.record()
    t1.synchronize()
    return cp.cuda.get_elapsed_time(t0, t1) / rep


def compare(name, f, old, new):
    a, b = f(old), f(new)
    a, b = (a, b) if isinstance(a, list) else ([a], [b])
    err = max(float(cp.linalg.norm(y - x) / cp.linalg.norm(x)) for x, y in zip(a, b))
    t0, t1 = timeit(lambda: f(old)), timeit(lambda: f(new))
    print(f"  {name:12s} rel diff {err:.1e}   cupy {t0:7.2f} ms   fused {t1:7.2f} ms   {t0 / t1:4.1f}x", flush=True)


print(f"Propagation n={n} nb={nb}")
old = Propagation(n, n, nb, 1, 3.3e-11, 1e-8, [4e-3], fused=False)
new = Propagation(n, n, nb, 1, 3.3e-11, 1e-8, [4e-3], fused=True)
x = cplx(nb, n, n)
compare('D', lambda op: op.D(x, 0), old, new)
compare('DT', lambda op: op.DT(x, 0), old, new)
del old, new, x
cp.get_default_memory_pool().free_all_blocks()

old = ShiftFFT(n, N, n, N, nb, fused=False)
new = ShiftFFT(n, N, n, N, nb, fused=True)
c, c1, c2, g = cplx(N, N), cplx(N, N), cplx(N, N), cplx(nb, n, n)
r = (rng.random((nb, 2)) * 40 - 20).astype('float32')
dr1, dr2 = rng.standard_normal((nb, 2)).astype('float32'), rng.standard_normal((nb, 2)).astype('float32')
dm1, dm2 = 1e-3 * dr1[:, ::-1].copy(), 1e-3 * dr2[:, ::-1].copy()     # magnification directions
for mag in (1.0, 1.2145):
    m = new.unit_mag(nb) if mag == 1 else cp.full((nb, 2), mag, 'float32')
    for kind in ('per-image', 'broadcast'):
        o, o1, o2 = (cp.broadcast_to(a, (nb, N, N)) for a in (c, c1, c2))
        if kind == 'per-image':
            o, o1, o2 = (cp.ascontiguousarray(a) for a in (o, o1, o2))
        print(f"ShiftFFT npsi={N} n={n} nb={nb} m={mag}, {kind} object")
        compare('S', lambda op: op.S(o, r, m), old, new)
        compare('dcurlySc', lambda op: op.dcurlySc(o, r, m, o1, dr1), old, new)
        compare('d2curlySc', lambda op: op.d2curlySc(o, r, m, o1, dr1, o2, dr2), old, new)
        compare('dcurlySadjc', lambda op: op.dcurlySadjc(o, r, m, g), old, new)
        if kind == 'per-image':                 # m refined (rho[tp] > 0): Rec only
            compare('dcurlySmc', lambda op: op.dcurlySmc(o, r, m, o1, dr1, dm1), old, new)
            compare('d2curlySmc', lambda op: op.d2curlySmc(o, r, m, o1, dr1, dm1, o2, dr2, dm2), old, new)
            compare('dcurlySadjmc', lambda op: op.dcurlySadjmc(o, r, m, g), old, new)
        del o, o1, o2
    compare('Sadj', lambda op: op.Sadj(g, r, m), old, new)
