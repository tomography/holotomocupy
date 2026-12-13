"""Fused fp32 D / DT for Propagation (cuda/prop_fused.cu, cuFFTDx).

Same operator as Propagation.D / DT, in three kernels instead of pad + 2-D FFT + multiply + inverse +
crop, with a [nb, n, 2n] work buffer instead of [nb, 2n, 2n].  Square even detector only, FFT size 2n
split as in fft_lines.py; otherwise the constructor raises and Propagation keeps its cuPy path.
"""
import cupy as cp

from . import fft_lines


class PropFused:
    """D(psi, hy, hx) / DT(g, hy, hx): [nb, n, n] -> [nb, n, n].  hy, hx [2n] are Propagation's
    fker_y[j], fker_x[j]; DT conjugates them in the kernel."""

    def __init__(self, n, nz):
        if n != nz or n % 2:
            raise ValueError("square even detector only")
        self.n = n
        self.lib = fft_lines.build('prop_fused.cu', 2 * n)
        # fail here, not mid-reconstruction, if the kernels do not fit this GPU
        x, h = cp.zeros((1, n, n), 'complex64'), cp.ones(2 * n, 'complex64')
        self.D(x, h, h)
        self.DT(x, h, h)

    def _run(self, f, x, hy, hx):
        x = cp.ascontiguousarray(x, dtype='complex64')
        tmp = cp.empty((x.shape[0], self.n, 2 * self.n), 'complex64')
        out = cp.empty_like(x)
        fft_lines.call(f, x, tmp, out, hy, hx, x.shape[0])
        return out

    def D(self, psi, hy, hx):
        return self._run(self.lib.D_run, psi, hy, hx)

    def DT(self, g, hy, hx):
        return self._run(self.lib.DT_run, g, hy, hx)
