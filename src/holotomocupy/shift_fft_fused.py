"""Fused fp32 S / Sadj for ShiftFFT (cuda/shift_fft_fused.cu, cuFFTDx), and its derivatives.

Same operator as ShiftFFT.S / Sadj, in 2 (m = 1) or 4 (m != 1) kernels instead of ~20 cupy calls.
Square even object grid only, npsi split as in fft_lines.py; otherwise the constructor raises and
ShiftFFT keeps its cupy path.  The phase tables are computed in float64.

The derivatives dS, d2S (mix passes of the same .cu): with d = -2 pi i k / N per axis, every term is a
y factor (1, d or d^2) times an x factor times an object spectrum, so a row pass forms one image per y
factor (x part of S) and a column pass applies the y factors and adds (y part of S).  The spectra come
from cuFFT, once for an object shared by all images (cp.broadcast_to, as rec_nfp_mpi passes it).
"""
import cupy as cp
import cupyx.scipy.fft as cufft

from . import fft_lines

# z = s * exp(i pi x) as complex64 (x float64; sincospi stays exact for large x)
_exp_ipi = cp.ElementwiseKernel('float64 x, float64 s', 'complex64 z',
                                'double sn, cs; sincospi(x, &sn, &cs); z = complex<float>(s * cs, s * sn)', 'exp_ipi')

# p = conj(a) * b; b may broadcast over a
_conj_mul = cp.ElementwiseKernel('complex64 a, complex64 b', 'complex64 p', 'p = conj(a) * b', 'conj_mul')


class ShiftFFTFused:
    """S(c, r, m): [nb, npsi, npsi] -> [nb, nz, n];  Sadj(g, r, m): the adjoint.
    r, m: [nb, 2] (y, x); m = None means m = 1 (phase ramp), otherwise chirp-z."""

    def __init__(self, n, npsi, nz, nzpsi):
        if npsi != nzpsi or npsi % 2 or n > npsi or nz > nzpsi:
            raise ValueError("square even object grid >= the detector only")
        self.n, self.N, self.nz = n, npsi, nz
        self.NL = fft_lines.smallest_native(npsi + max(n, nz) - 1)     # chirp correlation length
        self.dk = (-2j * cp.pi / npsi * cp.fft.fftfreq(npsi, 1 / npsi)).astype('complex64')   # d/dr factor
        self._plans = {}                                               # kept cuFFT plans, see _fft
        self.lib = fft_lines.build('shift_fft_fused.cu', npsi, FFT_L=self.NL)
        # fail here, not mid-reconstruction, if the kernels do not fit this GPU
        r, m = cp.zeros((1, 2), 'float32'), cp.full((1, 2), 1.1, 'float32')
        c, g = cp.zeros((1, npsi, npsi), 'complex64'), cp.zeros((1, nz, n), 'complex64')
        for mm in (None, m):
            self.Sadj(g, r, mm)
            self.d2S(c, r, mm, c, r, c, r)                             # its row pass holds 3 lines per block

    def _tables(self, r, m=None):
        """Per-image tables [nb, .] for the x axis (column 1 of r, m), then the y axis (column 0).
        m = None: phase ramps [phx, phy].  Otherwise chirp-z [prex, postx, hhx, prey, posty, hhy]."""
        N = self.N
        k = cp.fft.fftfreq(N, 1 / N)                                   # signed frequency index
        r = cp.asarray(r, dtype='float64')
        tabs = []
        for col, NO in ((1, self.n), (0, self.nz)):
            rr = r[:, col:col + 1]
            if m is None:                                              # exp(-2 pi i k (r - (N - NO)/2) / N)
                tabs.append(_exp_ipi(2 * k / N * ((N - NO) / 2 - rr), 1.0))
                continue
            mm = cp.asarray(m, dtype='float64')[:, col:col + 1]
            beta = mm / N
            bb = (N - 1) / 2 - rr - mm * (NO - 1) / 2
            i = cp.arange(NO, dtype='float64')
            j = cp.arange(N + NO - 1, dtype='float64') - N // 2
            h = cp.zeros((len(rr), self.NL), 'complex64')              # chirp exp(i pi beta j^2), padded to NL
            h[:, :N + NO - 1] = _exp_ipi(beta * j * j, 1.0 / self.NL)
            tabs += [_exp_ipi(2 * k / N * bb - beta * k * k, 1.0),     # pre
                     _exp_ipi(-beta * i * i, 1.0),                     # post
                     self._fft(h, (1,))]                               # hh
        return tabs

    def S(self, c, r, m=None):
        if c.strides[0] == 0:                               # one object for every image: one FFT
            return self.S_sum([self._fft(c[:1])], [[1]], [1], r, m)
        c = cp.ascontiguousarray(c, dtype='complex64')
        nb = c.shape[0]
        tmp = cp.empty((nb, self.N, self.n), 'complex64')
        out = cp.empty((nb, self.nz, self.n), 'complex64')
        if m is None:
            fft_lines.call(self.lib.S_unit, c, tmp, out, self.n, self.nz, *self._tables(r), nb)
        else:
            big = cp.empty((nb, self.N, self.N), 'complex64')
            fft_lines.call(self.lib.S_chirp, c, tmp, big, out, self.n, self.nz, *self._tables(r, m), nb)
        return out

    def Sadj(self, g, r, m=None):
        g = cp.ascontiguousarray(g, dtype='complex64')
        nb = g.shape[0]
        tmp = cp.empty((nb, self.N, self.n), 'complex64')
        out = cp.empty((nb, self.N, self.N), 'complex64')
        f = self.lib.Sadj_unit if m is None else self.lib.Sadj_chirp
        fft_lines.call(f, g, tmp, out, self.n, self.nz, *self._tables(r, m), nb)
        return out

    # ---- derivatives.  c, c1, c2 [nb, N, N], or one object broadcast over the images.

    def S_sum(self, spectra, xf, yf, r, m=None):
        """S applied to sum_j yf[j] * sum_i xf[i][j] * spectra[i]: the row pass forms image j with factors
        xf[i][j] (None = 0) and the x part of S, the column pass adds yf[j] * image j and applies the y part.
        Factors broadcast to [nb, N] (frequency along the pass axis).  spectra [nb, N, N] or [1, N, N]."""
        nb, k = len(r), len(spectra)
        shared = int(spectra[0].shape[0] == 1)                         # one spectrum for all images
        spectra = spectra + [None] * (3 - k)
        if m is None:
            phx, phy = self._tables(r)
            postx = hhx = posty = hhy = None
        else:
            phx, postx, hhx, phy, posty, hhy = self._tables(r, m)     # ph = the pre tables
        tx = [None] * 9                                                # tx[3 i + j], the 3 x 3 table of the kernel
        for i in range(k):
            for j in range(k):
                if xf[i][j] is not None:
                    tx[3 * i + j] = phx * xf[i][j]
        ty = [phy * f for f in yf] + [None] * (3 - k)
        mid = [cp.empty((nb, self.N, self.n), 'complex64') for _ in range(k)] + [None] * (3 - k)
        out = cp.empty((nb, self.nz, self.n), 'complex64')
        chirp = int(m is not None)
        fft_lines.call(self.lib.mix_rows, k, chirp, shared, *spectra, *mid, *tx, postx, hhx, self.n, nb)
        fft_lines.call(self.lib.mix_cols, k, chirp, *mid, out, *ty, posty, hhy, self.n, self.nz, nb)
        return out

    def dS(self, c, r, m, c1, dr):
        """S(c1) + dr_y S(d_y c) + dr_x S(d_x c): ShiftFFT.dcurlySc."""
        dr = cp.asarray(dr).astype('complex64')
        dry, drx = dr[:, :1], dr[:, 1:]                                # [nb, 1] factors
        d = self.dk
        # image 0 (y factor 1) from drx d c + c1, image 1 (y factor dry d) from c
        one = c.strides[0] == 0 and c1.strides[0] == 0                 # one object for all images
        spectra = [self._fft(x[:1] if one else x) for x in (c, c1)]
        return self.S_sum(spectra, [[d * drx, 1], [1, None]], [1, d * dry], r, m)

    def d2S(self, c, r, m, c1, dr1, c2, dr2):
        """S(IFFT2(C D1 D2 + C1 D1 + C2 D2)), D = dr_y d_y + dr_x d_x: ShiftFFT.d2curlySc."""
        dr1, dr2 = cp.asarray(dr1).astype('complex64'), cp.asarray(dr2).astype('complex64')
        y1, x1, y2, x2 = dr1[:, :1], dr1[:, 1:], dr2[:, :1], dr2[:, 1:]
        d = self.dk
        # images by y factor 1, d, d^2, from: x1 x2 d^2 c + x1 d c1 + x2 d c2, (y1 x2 + x1 y2) d c + y1 c1 + y2 c2,
        # y1 y2 c
        xf = [[d * d * (x1 * x2), d * (y1 * x2 + x1 * y2), y1 * y2],
              [d * x1, y1, None],
              [d * x2, y2, None]]
        one = c.strides[0] == 0 and c1.strides[0] == 0 and c2.strides[0] == 0
        spectra = [self._fft(x[:1] if one else x) for x in (c, c1, c2)]
        return self.S_sum(spectra, xf, [1, d, d * d], r, m)

    def dS_pos_adj(self, c, sadj_g):
        """[nb, 2]: redot(g, S(d_y c)), redot(g, S(d_x c)), the position part of ShiftFFT.dcurlySadjc, as
        redot(S*(g), d_a c) given sadj_g = S*(g) (S is linear in c).  By Parseval:
        Re sum conj(FFT2(S*(g))) d_a FFT2(c) / N^2."""
        P = self._fft(sadj_g)
        _conj_mul(P, self._fft(c[:1] if c.strides[0] == 0 else c), P)
        out = cp.empty((P.shape[0], 2), 'float32')
        out[:, 0] = (P.sum(axis=2) @ self.dk).real / self.N ** 2       # d_y: dk along axis 1
        out[:, 1] = (P.sum(axis=1) @ self.dk).real / self.N ** 2
        return out

    def _fft(self, x, axes=(-2, -1), inverse=False):
        """cuFFT along axes with a plan kept per shape: the callers switch cupy's plan cache off."""
        x = cp.ascontiguousarray(x, dtype='complex64')
        key = (x.shape, axes)
        if key not in self._plans:
            self._plans[key] = cufft.get_fft_plan(x, axes=axes, value_type='C2C')
        with self._plans[key]:
            return cufft.ifftn(x, axes=axes) if inverse else cufft.fftn(x, axes=axes)
