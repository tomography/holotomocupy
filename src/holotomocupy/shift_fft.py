"""FFT-based shift operator with chirp-z (Bluestein) magnification.

Drop-in alternative for `holotomocupy.shift.Shift`: same public API and
constructor, but the shift is exact for a band-limited input (no 4x4 tap
stencil, so no interpolation error to bias the position gradient).  At
m = 1 it is one batched 2-D FFT pair with a separable linear phase; at
m != 1 a separable chirp-z per axis, matching the `s_kernel` convention
x_in = m_x·(tx - (n-1)/2) - r_x + (npsi-1)/2.

⚠ PERIODIC BOUNDARY.  The shift runs on the input (nzpsi × npsi) grid, so
whatever leaves one edge re-enters the opposite one -- unlike `Shift`, whose
`sym_idx` mirrors.  Size the object grid as n + 2·(max |pos|) + margin.
"""

import cupy as cp
import cupyx.scipy.fft as cufft
from .utils import redot
from .logger_config import logger
from .shift_fft_fused import ShiftFFTFused


def ascontig(x):
    """cp.ascontiguousarray that also handles numpy/pinned inputs."""
    return cp.ascontiguousarray(cp.asarray(x))


# Fused elementwise kernels — one CUDA pass each, so the chains of broadcast
# multiplies below never materialize their intermediates.
apply_sep_phase = cp.ElementwiseKernel(
    'complex64 c, complex64 py, complex64 px',
    'complex64 out',
    'out = c * py * px',
    'shift_fft_apply_sep_phase',
)

# imag(conj(a) * b), over float32 lanes.
imag_conj_prod = cp.ElementwiseKernel(
    'complex64 a, complex64 b',
    'float32 out',
    'out = a.real() * b.imag() - a.imag() * b.real()',
    'shift_fft_imag_conj_prod',
)

# The four big-array ops of dcurlySc in one pass.
combine_dcurlySc = cp.ElementwiseKernel(
    'complex64 c, complex64 d, complex64 c1, complex64 py, complex64 px',
    'complex64 out',
    'out = (c * d + c1) * py * px',
    'shift_fft_combine_dcurlySc',
)

# The d2curlySc terms in one pass.  Each coefficient meets the shift in its
# OWN slot -- see the SLOT PAIRING note on ShiftFFT.d2curlySc.
combine_d2curlySc = cp.ElementwiseKernel(
    'complex64 c, complex64 c1, complex64 c2, '
    'complex64 d1, complex64 d2, complex64 py, complex64 px',
    'complex64 out',
    'out = (c * d1 * d2 + c1 * d1 + c2 * d2) * py * px',
    'shift_fft_combine_d2curlySc',
)


class ShiftFFT():
    """Fourier-shift-theorem shift operator, chirp-z when m != 1.

    Periodic BC on the (nzpsi × npsi) grid; coeff() is the identity.
    """

    def __init__(self, n, npsi, nz, nzpsi, nchunk=None, fused=True):
        self.n = n
        self.npsi = npsi
        self.nz = nz
        self.nzpsi = nzpsi

        # cuFFT plan reuse for the batch.
        if nchunk is not None:
            tmp = cp.empty([nchunk, nzpsi, npsi], dtype='complex64')
            self.plan       = cufft.get_fft_plan(tmp, axes=(-2, -1), value_type='C2C')
            self.plan_batch = nchunk
            del tmp
        else:
            self.plan       = None
            self.plan_batch = None

        # 2π·k/N per axis.  The output-region offset eff_d is folded into the
        # per-call phase, so the output is the top-left [:nz, :n] slice.
        self.fy = (2 * cp.pi * cp.fft.fftfreq(nzpsi)).astype('float32')
        self.fx = (2 * cp.pi * cp.fft.fftfreq(npsi )).astype('float32')
        self.negi_fy = ((-1j) * self.fy).astype('complex64')
        self.negi_fx = ((-1j) * self.fx).astype('complex64')
        self.eff_dy = (nzpsi - nz) * 0.5
        self.eff_dx = (npsi  - n ) * 0.5
        self.inv_N = cp.float32(1.0 / (nzpsi * npsi))

        # Output pixel coordinate from the tile centre.  With sample position
        # u_a = m_a·(t_a − (N_out−1)/2) − r_a + (N_in−1)/2 this gives
        # ∂/∂m_a = −tau_a(t)·∂/∂r_a, as in dsm_kernel.
        self.tau_y = (cp.arange(nz, dtype='float32') - (nz - 1) * 0.5)
        self.tau_x = (cp.arange(n , dtype='float32') - (n  - 1) * 0.5)

        # ---- Chirp-z (Bluestein) precomputations, used when any m[t] != 1.
        # Per axis: signed fftfreq κ and κ² (pre-chirp), ty² (post-chirp),
        # (j - N//2)² (kernel h); L is the convolution length.
        self.L_x = self._next_pow2(npsi + n  - 1)
        self.L_y = self._next_pow2(nzpsi + nz - 1)
        self.k_signed_x = (cp.fft.fftfreq(npsi ) * cp.float32(npsi )).astype('float32')
        self.k_signed_y = (cp.fft.fftfreq(nzpsi) * cp.float32(nzpsi)).astype('float32')
        self.k_sq_x  = (self.k_signed_x ** 2).astype('float32')
        self.k_sq_y  = (self.k_signed_y ** 2).astype('float32')
        self.ty_sq_x = (cp.arange(n , dtype='float32') ** 2).astype('float32')
        self.ty_sq_y = (cp.arange(nz, dtype='float32') ** 2).astype('float32')
        self.j_sq_x  = ((cp.arange(npsi  + n  - 1, dtype='float32') - npsi  // 2) ** 2).astype('float32')
        self.j_sq_y  = ((cp.arange(nzpsi + nz - 1, dtype='float32') - nzpsi // 2) ** 2).astype('float32')

        # Back direction (Sback: small -> large), same machinery with the two
        # grids swapped, so it needs its own tables.
        self.L_xb = self._next_pow2(n  + npsi  - 1)
        self.L_yb = self._next_pow2(nz + nzpsi - 1)
        self.k_signed_xb = (cp.fft.fftfreq(n ) * cp.float32(n )).astype('float32')
        self.k_signed_yb = (cp.fft.fftfreq(nz) * cp.float32(nz)).astype('float32')
        self.k_sq_xb  = (self.k_signed_xb ** 2).astype('float32')
        self.k_sq_yb  = (self.k_signed_yb ** 2).astype('float32')
        self.ty_sq_xb = (cp.arange(npsi , dtype='float32') ** 2).astype('float32')
        self.ty_sq_yb = (cp.arange(nzpsi, dtype='float32') ** 2).astype('float32')
        self.j_sq_xb  = ((cp.arange(n  + npsi  - 1, dtype='float32') - n  // 2) ** 2).astype('float32')
        self.j_sq_yb  = ((cp.arange(nz + nzpsi - 1, dtype='float32') - nz // 2) ** 2).astype('float32')

        self._unit_mag = {}          # ntheta -> owned ones((ntheta, 2))

        # fused: S/Sadj and the derivatives on cuFFTDx kernels (shift_fft_fused.py) if cuFFTDx is found and
        # the size splits, else cuPy
        self._fused = None
        if fused:
            try:
                self._fused = ShiftFFTFused(n, npsi, nz, nzpsi)
            except (ValueError, RuntimeError, OSError) as e:
                logger.info(f"ShiftFFT: cupy path ({e})")

        self.coeff_cache  = {}

    @staticmethod
    def _next_pow2(n):
        """Smallest 2-3-5-7-smooth integer >= n -- cuFFT's fast radices.

        Bluestein only needs L >= N_in + N_out - 1; a power of two is a habit,
        not a requirement, and these grids land just past a smooth number
        (2559 -> 2560, not 4096), worth ~1.6x per transform.  Name kept.
        """
        if n <= 1:
            return 1
        best = 1 << (n - 1).bit_length()           # the power of two, as a bound
        p5 = 1
        while p5 < best:
            p7 = p5
            while p7 < best:
                p3 = p7
                while p3 < best:
                    v = p3
                    while v < n:                   # climb in 2s to reach n
                        v *= 2
                    best = min(best, v)
                    p3 *= 3
                p7 *= 7
            p5 *= 5
        return best

    def unit_mag(self, ntheta):
        """Cached ones((ntheta, 2)) for callers that never magnify.

        Owned for the operator's lifetime, so it is never freed and `m is`
        cannot alias a later array -- that is what makes _is_unit_mag's
        identity check sound.
        """
        m = self._unit_mag.get(ntheta)
        if m is None:
            m = cp.ones((ntheta, 2), dtype='float32')
            self._unit_mag[ntheta] = m
        return m

    def _is_unit_mag(self, m):
        """All of m (ntheta, 2) equal to 1 → FFT-shift fast path, else chirp-z.

        The device comparison syncs and sits at the top of every S/Sadj call,
        so a buffer from unit_mag() short-circuits it.
        """
        if m is self._unit_mag.get(m.shape[0]):
            return True
        m_arr = cp.asarray(m)
        # Tolerant, so a numpy float64 1.0 still hits the fast path.
        return bool(cp.all(cp.abs(m_arr - 1) < 1e-7))

    # ------------------------------------------------------------------
    # FFT helpers
    # ------------------------------------------------------------------

    def fft2(self, x):
        if self.plan is not None and x.shape[0] == self.plan_batch:
            with self.plan:
                return cufft.fft2(x)
        return cp.fft.fft2(x)

    def ifft2(self, x):
        if self.plan is not None and x.shape[0] == self.plan_batch:
            with self.plan:
                return cufft.ifft2(x)
        return cp.fft.ifft2(x)

    def phase_separable(self, r):
        """Per-theta phase exp(-i (fy*(ry - eff_dy) + fx*(rx - eff_dx))) as
        separable factors py[ntheta, nzpsi] and px[ntheta, npsi]."""
        r = cp.asarray(r)
        ry_eff = (r[:, 0] - self.eff_dy).astype('float32')
        rx_eff = (r[:, 1] - self.eff_dx).astype('float32')
        py = cp.exp((-1j) * self.fy[cp.newaxis, :] * ry_eff[:, cp.newaxis]).astype('complex64')
        px = cp.exp((-1j) * self.fx[cp.newaxis, :] * rx_eff[:, cp.newaxis]).astype('complex64')
        return py, px

    def to_complex(self, x):
        return x if x.dtype == cp.complex64 else x.astype('complex64')

    def from_complex(self, x):
        # Fresh contig array, so the caller does not hold the parent ifft
        # buffer alive through a view.
        return cp.ascontiguousarray(x)

    def pad_output(self, g):
        """Place output g (nz, n) at the top-left of the FFT grid."""
        gc = self.to_complex(ascontig(g))
        padded = cp.zeros([gc.shape[0], self.nzpsi, self.npsi], dtype='complex64')
        padded[:, :self.nz, :self.n] = gc
        return padded

    def deriv_factor(self, Delta):
        """D[t,y,x] = -i (fy[y]·Δy[t] + fx[x]·Δx[t]) on the FFT grid.

        One expression, so the [ntheta, nzpsi, npsi] tensor materializes once;
        an in-place += cannot work, neither operand has the broadcast shape."""
        Delta = cp.asarray(Delta)
        Dy = Delta[:, 0].astype('complex64')      # [ntheta]
        Dx = Delta[:, 1].astype('complex64')
        return (self.negi_fy[cp.newaxis, :, cp.newaxis] * Dy[:, cp.newaxis, cp.newaxis]
              + self.negi_fx[cp.newaxis, cp.newaxis, :] * Dx[:, cp.newaxis, cp.newaxis])

    # Chirp-z (Bluestein) magnification, separable per axis: evaluate the
    # band-limited interpolant at y = m[t]·ty + b[t].  With β = m/N_in, the
    # identity 2κ·ty = (κ+ty)² − κ² − ty² turns the sum into a pre-chirp, a
    # cross-correlation with h[j] = exp(iπ β j²) and a post-chirp.

    def _chirpz_lastaxis(self, X, m, b, axis_xy, adjoint, spectrum=False):
        """Chirp-z transform along the last axis.

        X is [B, K, N_in] (forward) or [B, K, N_out] (adjoint), m and b are
        [B] (b = (N_in−1)/2 − r − m·(N_out−1)/2), axis_xy picks the index
        tables ('x', 'y', or the back-direction 'xb', 'yb').

        `spectrum` says X is ALREADY the DFT along the last axis: the
        derivative paths hold fft2(c) and would otherwise inverse-transform
        it only for this to transform it straight back.
        """
        if axis_xy == 'x':
            N_in, N_out, L = self.npsi,  self.n,  self.L_x
            k_signed = self.k_signed_x
            k_sq, ty_sq, j_sq = self.k_sq_x, self.ty_sq_x, self.j_sq_x
        elif axis_xy == 'y':
            N_in, N_out, L = self.nzpsi, self.nz, self.L_y
            k_signed = self.k_signed_y
            k_sq, ty_sq, j_sq = self.k_sq_y, self.ty_sq_y, self.j_sq_y
        elif axis_xy == 'xb':                      # back: small -> large
            N_in, N_out, L = self.n,  self.npsi,  self.L_xb
            k_signed = self.k_signed_xb
            k_sq, ty_sq, j_sq = self.k_sq_xb, self.ty_sq_xb, self.j_sq_xb
        else:                                      # 'yb'
            N_in, N_out, L = self.nz, self.nzpsi, self.L_yb
            k_signed = self.k_signed_yb
            k_sq, ty_sq, j_sq = self.k_sq_yb, self.ty_sq_yb, self.j_sq_yb

        B = X.shape[0]
        K = X.shape[1]
        beta = (cp.asarray(m).astype('float32') / cp.float32(N_in))   # [B]
        b    = cp.asarray(b).astype('float32')                        # [B]

        # Pre-twist exp(2πi κ b/N_in − iπ β κ²), one elementwise exp.
        phase_pre = ((2.0 * cp.pi / N_in) * b[:, None] * k_signed[None, :]
                     - cp.pi * beta[:, None] * k_sq[None, :]).astype('float32')   # [B, N_in]
        pre_twist = cp.exp(1j * phase_pre).astype('complex64')                    # [B, N_in]

        # Post-chirp exp(−iπ β ty²) at the output samples.
        post = cp.exp(-1j * cp.pi * beta[:, None] * ty_sq[None, :]).astype('complex64')  # [B, N_out]

        # Bluestein kernel exp(+iπ β j²) on j = idx − N_in//2, zero-padded
        # to L for the circular FFT-correlation.
        h = cp.exp(1j * cp.pi * beta[:, None] * j_sq[None, :]).astype('complex64')   # [B, J]
        h_pad = cp.zeros((B, L), dtype='complex64')
        h_pad[:, : N_in + N_out - 1] = h
        H_hat = cp.fft.fft(h_pad, axis=-1)                                            # [B, L]

        if not adjoint:
            # Forward: X[B,K,N_in] → g[B,K,N_out]
            C = X if spectrum else cp.fft.fft(X, axis=-1)                             # [B, K, N_in]
            a = C * pre_twist[:, None, :]
            a = cp.fft.fftshift(a, axes=-1)       # κ = idx − N_in//2, centered
            a_pad = cp.zeros((B, K, L), dtype='complex64')
            a_pad[:, :, :N_in] = a
            # Σ_n a_pad[n]·h_pad[n+ty] = ifft(H_hat · A_pos)[ty], with A_pos
            # the unnormalized +sign transform.  The "ifft(conj(fft(a))·fft(h))"
            # form that looks equivalent is only correct for REAL a.
            A_pos = cp.fft.ifft(a_pad, axis=-1, norm='forward')
            corr  = cp.fft.ifft(A_pos * H_hat[:, None, :], axis=-1)                   # [B, K, L]
            g = corr[:, :, :N_out] * post[:, None, :] * cp.float32(1.0 / N_in)
            return g

        # Adjoint: the L²-adjoint of each forward step, in reverse order.
        #     (fft)* = ifft(·, norm='forward'),  (ifft)* = fft(·, norm='forward'),
        #     (ifft_fwd)* = fft(·), since ifft_fwd = N·ifft.
        g = X
        scaled = g * cp.conj(post)[:, None, :] * cp.float32(1.0 / N_in)               # [B, K, N_out]
        corr_adj = cp.zeros((B, K, L), dtype='complex64')
        corr_adj[:, :, :N_out] = scaled
        A_pos_adj = (cp.conj(H_hat)[:, None, :]
                     * cp.fft.fft(corr_adj, axis=-1, norm='forward'))
        a_pad_adj = cp.fft.fft(A_pos_adj, axis=-1)
        a_centered_adj = a_pad_adj[:, :, :N_in]                                       # [B, K, N_in]
        a_adj = cp.fft.ifftshift(a_centered_adj, axes=-1)
        C_adj = a_adj * cp.conj(pre_twist)[:, None, :]
        X_adj = cp.fft.ifft(C_adj, axis=-1, norm='forward')
        return X_adj

    def _chirpz_2d(self, X, m, ry, rx, adjoint, spectrum=False):
        """Separable 2-D chirp-z: the last-axis helper twice, with swaps to
        keep the FFTs contiguous.  m is (ntheta, 2), axis 1 = (my, mx)."""
        m  = cp.asarray(m).astype('float32')
        my = cp.ascontiguousarray(m[:, 0])
        mx = cp.ascontiguousarray(m[:, 1])
        ry = cp.asarray(ry).astype('float32')
        rx = cp.asarray(rx).astype('float32')
        b_x = (cp.float32((self.npsi  - 1) * 0.5) - rx - mx * cp.float32((self.n  - 1) * 0.5))
        b_y = (cp.float32((self.nzpsi - 1) * 0.5) - ry - my * cp.float32((self.nz - 1) * 0.5))

        if not adjoint:
            # x first, then y after the swap.  With `spectrum` both leading
            # FFTs drop out: the x pass only touches the last axis, so y is
            # still a spectrum when the y pass receives it.
            X = self.to_complex(ascontig(X))                       # [B, nzpsi, npsi]
            Y = self._chirpz_lastaxis(X, mx, b_x, 'x', adjoint=False,
                                      spectrum=spectrum)                # [B, nzpsi, n]
            Y = cp.ascontiguousarray(cp.swapaxes(Y, -2, -1))            # [B, n, nzpsi]
            Y = self._chirpz_lastaxis(Y, my, b_y, 'y', adjoint=False,
                                      spectrum=spectrum)                # [B, n, nz]
            Y = cp.ascontiguousarray(cp.swapaxes(Y, -2, -1))            # [B, nz, n]
            return Y

        # Adjoint: reverse the order, y first on a swapped view.
        X = self.to_complex(ascontig(X))                                # [B, nz, n]
        Y = cp.ascontiguousarray(cp.swapaxes(X, -2, -1))                # [B, n, nz]
        Y = self._chirpz_lastaxis(Y, my, b_y, 'y', adjoint=True)         # [B, n, nzpsi]
        Y = cp.ascontiguousarray(cp.swapaxes(Y, -2, -1))                # [B, nzpsi, n]
        Y = self._chirpz_lastaxis(Y, mx, b_x, 'x', adjoint=True)         # [B, nzpsi, npsi]
        return Y

    # ------------------------------------------------------------------
    # Coefficient-space cache (identity coeff, but API-compatible)
    # ------------------------------------------------------------------

    def coeff(self, psi):
        """FFT shift needs no B-spline prefilter — identity."""
        return psi

    def coeff_cached(self, psi):
        key = id(psi)
        cached = self.coeff_cache.get(key)
        if cached is None:
            cached = self.coeff(psi)
            self.coeff_cache[key] = cached
        return cached

    def coeff_cache_reset(self):
        self.coeff_cache = {}

    # ------------------------------------------------------------------
    # Forward / adjoint shift  S / S*
    # ------------------------------------------------------------------

    def S(self, c, r, m):
        if self._fused is not None:
            return self._fused.S(c, r, None if self._is_unit_mag(m) else m)
        if not self._is_unit_mag(m):
            r = cp.asarray(r)
            out = self._chirpz_2d(c, m, r[:, 0], r[:, 1], adjoint=False)
            return self.from_complex(out)
        py, px = self.phase_separable(r)
        C = self.fft2(self.to_complex(ascontig(c)))
        apply_sep_phase(C, py[:, :, cp.newaxis], px[:, cp.newaxis, :], C)
        s = self.ifft2(C)
        del C
        return self.from_complex(s[:, :self.nz, :self.n])

    def Sadj(self, spsi, r, m):
        if self._fused is not None:
            return self._fused.Sadj(spsi, r, None if self._is_unit_mag(m) else m)
        if not self._is_unit_mag(m):
            r = cp.asarray(r)
            out = self._chirpz_2d(spsi, m, r[:, 0], r[:, 1], adjoint=True)
            return self.from_complex(out)
        py, px = self.phase_separable(r)
        S = self.fft2(self.pad_output(spsi))
        apply_sep_phase(S, cp.conj(py)[:, :, cp.newaxis],
                           cp.conj(px)[:, cp.newaxis, :], S)
        return self.from_complex(self.ifft2(S))

    def curlyS(self, psi, r, m):
        return self.S(psi, r, m)   # coeff is identity in FFT mode

    # Back-projection shift (small grid -> large grid), for the Paganin guess
    # and step 5's stitch.  NOT Sadj: it resamples in the opposite direction
    # rather than transposing the operator.

    def coeff_back(self, psi):
        return psi

    def _chirpz_2d_back(self, X, m, ry, rx):
        """Separable 2-D chirp-z for the back direction.

        Sback samples the small grid at u = (t - (N_big-1)/2 + r)/m +
        (N_small-1)/2, which is the forward form with m' = 1/m, r' = -r/m.
        """
        m = cp.asarray(m).astype('float32')
        my = cp.ascontiguousarray(1.0 / m[:, 0])
        mx = cp.ascontiguousarray(1.0 / m[:, 1])
        ry = -cp.asarray(ry).astype('float32') * my
        rx = -cp.asarray(rx).astype('float32') * mx
        b_x = (cp.float32((self.n  - 1) * 0.5) - rx - mx * cp.float32((self.npsi  - 1) * 0.5))
        b_y = (cp.float32((self.nz - 1) * 0.5) - ry - my * cp.float32((self.nzpsi - 1) * 0.5))

        X = self.to_complex(ascontig(X))                            # [B, nz, n]
        Y = self._chirpz_lastaxis(X, mx, b_x, 'xb', adjoint=False)  # [B, nz, npsi]
        Y = cp.ascontiguousarray(cp.swapaxes(Y, -2, -1))            # [B, npsi, nz]
        Y = self._chirpz_lastaxis(Y, my, b_y, 'yb', adjoint=False)  # [B, npsi, nzpsi]
        return cp.ascontiguousarray(cp.swapaxes(Y, -2, -1))         # [B, nzpsi, npsi]

    def Sback(self, c, r, m):
        """Interpolate from the small (nz, n) grid to the large (nzpsi, npsi) one.

        DIFFERS FROM Shift.Sback OUTSIDE THE SMALL GRID: where the back-map
        lands beyond [0, n) the B-spline kernel leaves zero, while this one
        is periodic and wraps.  Inside, the two agree to ~1e-4.  At m < 1 the
        large grid reaches well outside the small one, so the caller must
        mask or weight (the demo stitch divides by the per-pixel coverage).
        """
        if not self._is_unit_mag(m):
            return self.from_complex(self._chirpz_2d_back(c, m, cp.asarray(r)[:, 0],
                                                          cp.asarray(r)[:, 1]))
        # Place the frame where Sadj places it, then shift by +r rather than
        # -r: pad_output already folds in the eff_d offset.
        py, px = self.phase_separable(cp.asarray(r))
        C = self.fft2(self.pad_output(c))
        apply_sep_phase(C, cp.conj(py)[:, :, cp.newaxis],
                           cp.conj(px)[:, cp.newaxis, :], C)
        return self.from_complex(self.ifft2(C))

    def curlySback(self, psi, r, m):
        return self.Sback(self.coeff_back(psi), r, m)

    # ------------------------------------------------------------------
    # Coefficient-space variants
    # ------------------------------------------------------------------

    def curlySc(self, c, r, m):
        return self.S(c, r, m)

    def dcurlySc(self, c, r, m, c1, Deltar):
        """∂S(c,r)/∂c · c1 + ∂S(c,r)/∂r · Δr."""
        unit = self._is_unit_mag(m)
        if self._fused is not None:
            return self._fused.dS(c, r, None if unit else m, c1, Deltar)
        if not unit:
            # By linearity of S in its input, this is
            # S(c1 + Δry·∂c/∂y + Δrx·∂c/∂x, r, m), and deriv_factor fuses
            # both spatial derivatives into one spectral multiply.  Summing
            # in the SPECTRUM lets the chirp-z consume it directly.
            c  = self.to_complex(ascontig(c))
            c1 = self.to_complex(ascontig(c1))
            D  = self.deriv_factor(Deltar)
            combined = self.fft2(c1) + self.fft2(c) * D
            r = cp.asarray(r)
            return cp.ascontiguousarray(
                self._chirpz_2d(combined, m, r[:, 0], r[:, 1], adjoint=False,
                                spectrum=True).astype('complex64'))

        py, px = self.phase_separable(r)
        C  = self.fft2(self.to_complex(ascontig(c)))
        C1 = self.fft2(self.to_complex(ascontig(c1)))
        D  = self.deriv_factor(Deltar)
        combine_dcurlySc(C, D, C1,
                         py[:, :, cp.newaxis], px[:, cp.newaxis, :], C)
        del D, C1
        s = self.ifft2(C)
        del C
        return self.from_complex(s[:, :self.nz, :self.n])

    def dcurlySadjc(self, c, r, m, Deltaphi):
        """Adjoint of (c1, Δr) → dcurlySc(c, r, m, c1, Δr) applied to Δφ.
        Returns [out1, out2] where out1 = Sadj(Δφ) and
        out2[t, 0/1] = redot(Δφ, ∂S/∂(ry/rx)·c)."""
        unit = self._is_unit_mag(m)
        if self._fused is not None:
            out1 = self._fused.Sadj(Deltaphi, r, None if unit else m)
            return [out1, self._fused.dS_pos_adj(c, out1)]
        if not unit:
            # out2[t,i] = redot(Δφ, S(∂c/∂rᵢ, r, m)), the spatial derivatives
            # by FFT differentiation.
            ntheta_loc = c.shape[0]
            Deltaphi_c = self.to_complex(ascontig(Deltaphi))
            out1 = self.Sadj(Deltaphi_c, r, m)

            C = self.fft2(self.to_complex(ascontig(c)))
            d_y_c = self.ifft2(C * self.negi_fy[None, :, None])
            d_x_c = self.ifft2(C * self.negi_fx[None, None, :])
            del C
            dy = self.S(d_y_c, r, m)
            dx = self.S(d_x_c, r, m)

            out2 = cp.empty([ntheta_loc, 2], dtype='float32')
            out2[:, 0] = redot(Deltaphi_c, dy, axis=(1, 2))
            out2[:, 1] = redot(Deltaphi_c, dx, axis=(1, 2))
            return [out1, out2]

        ntheta = c.shape[0]
        py, px = self.phase_separable(r)
        py_b = py[:, :, cp.newaxis]
        px_b = px[:, cp.newaxis, :]

        # Reused for out1 (Sadj) and out2 (the Parseval redots).
        Phat = self.fft2(self.pad_output(Deltaphi))

        Sbuf = Phat.copy()            # copy so Phat survives out1
        apply_sep_phase(Sbuf, cp.conj(py_b), cp.conj(px_b), Sbuf)
        out1 = self.from_complex(self.ifft2(Sbuf))
        del Sbuf

        Cshift = self.fft2(self.to_complex(ascontig(c)))
        apply_sep_phase(Cshift, py_b, px_b, Cshift)

        PhatC_im = imag_conj_prod(Phat, Cshift)
        del Phat, Cshift

        # out2 via Parseval; sum-then-dot per axis, so the fy[None,:,None] *
        # PhatC_im broadcast temp of the naive form is never built.
        sum_x = PhatC_im.sum(axis=2)   # [ntheta, nzpsi]
        sum_y = PhatC_im.sum(axis=1)   # [ntheta, npsi]
        del PhatC_im

        out2 = cp.empty([ntheta, 2], dtype='float32')
        out2[:, 0] = self.inv_N * (sum_x @ self.fy)
        out2[:, 1] = self.inv_N * (sum_y @ self.fx)
        return [out1, out2]

    def d2curlySc(self, c, r, m, c1, Deltar1, c2, Deltar2):
        """Second directional derivative on (c, r), m constant.  ∂²S/∂c² = 0, so

            Crop(ifft((C·D1·D2 + C1·D1 + C2·D2)·P))

        SLOT PAIRING -- the caller must CROSS the coefficients, exactly as for
        Shift.d2curlySc.  Like d2s_kernel, each coefficient meets the shift in
        its OWN slot, so a caller wanting the mixed B(y, z) passes

            d2curlySc(c, r, m, c_z, dr_y, c_y, dr_z)

        Getting it backwards is invisible on the diagonal, where the two
        conventions agree; only the polarization identity sees it."""
        unit = self._is_unit_mag(m)
        if self._fused is not None:
            return self._fused.d2S(c, r, None if unit else m, c1, Deltar1, c2, Deltar2)
        if not unit:
            # Same algebra, by linearity of S, with the combined input handed
            # to the chirp-z as a spectrum.
            C  = self.fft2(self.to_complex(ascontig(c )))
            C1 = self.fft2(self.to_complex(ascontig(c1)))
            C2 = self.fft2(self.to_complex(ascontig(c2)))
            D1 = self.deriv_factor(Deltar1)
            D2 = self.deriv_factor(Deltar2)
            combined = C * D1 * D2 + C1 * D1 + C2 * D2
            del C, C1, C2, D1, D2
            r = cp.asarray(r)
            return cp.ascontiguousarray(
                self._chirpz_2d(combined, m, r[:, 0], r[:, 1], adjoint=False,
                                spectrum=True).astype('complex64'))

        py, px = self.phase_separable(r)
        D1 = self.deriv_factor(Deltar1)
        D2 = self.deriv_factor(Deltar2)
        C  = self.fft2(self.to_complex(ascontig(c)))
        C1 = self.fft2(self.to_complex(ascontig(c1)))
        C2 = self.fft2(self.to_complex(ascontig(c2)))
        combine_d2curlySc(C, C1, C2, D1, D2,
                          py[:, :, cp.newaxis], px[:, cp.newaxis, :], C)
        del D1, D2, C1, C2
        s = self.ifft2(C)
        del C
        return self.from_complex(s[:, :self.nz, :self.n])

    # Magnification-aware *c variants, with m differentiable -- see Rec.F4 in
    # rec_mpi.py.  The direction e_a = Δr_a − tau_a·Δm_a varies over the output,
    # so each derivative field is shifted (_shift_spec) and then weighted.
    # Δm == 0 short-circuits to the *c methods (every rho[tp] = 0 config).

    @staticmethod
    def _is_zero(Delta):
        return not bool(cp.any(cp.asarray(Delta) != 0))

    def _shift_spec(self, C, r, m):
        """S applied to an input whose SPECTRUM on the (nzpsi × npsi) grid is C.

        CONSUMES C -- it is overwritten in place on the m = 1 path.  Every
        caller below passes a freshly built temporary."""
        if self._fused is not None:
            return self._fused.S_sum([C], [[1]], [1], r, None if self._is_unit_mag(m) else m)
        if not self._is_unit_mag(m):
            # Hand the spectrum straight to the chirp-z: saves the ifft2 pair
            # and the leading FFT of each axis, four transforms of ten.
            r = cp.asarray(r)
            return cp.ascontiguousarray(
                self._chirpz_2d(C, m, r[:, 0], r[:, 1], adjoint=False,
                                spectrum=True).astype('complex64'))
        py, px = self.phase_separable(r)
        apply_sep_phase(C, py[:, :, cp.newaxis], px[:, cp.newaxis, :], C)
        s = self.ifft2(C)
        return cp.ascontiguousarray(s[:, :self.nz, :self.n])

    def _eff_dirs(self, Deltar, Deltam):
        """Per-pixel effective r-direction e_a = Δr_a − tau_a · Δm_a, returned
        as broadcastable [ntheta, nz, 1] and [ntheta, 1, n] factors."""
        Deltar = cp.asarray(Deltar)
        Deltam = cp.asarray(Deltam)
        ey = (Deltar[:, 0, cp.newaxis] - self.tau_y[cp.newaxis, :]
              * Deltam[:, 0, cp.newaxis]).astype('complex64')[:, :, cp.newaxis]
        ex = (Deltar[:, 1, cp.newaxis] - self.tau_x[cp.newaxis, :]
              * Deltam[:, 1, cp.newaxis]).astype('complex64')[:, cp.newaxis, :]
        return ey, ex

    def _grad_fields(self, C, r, m):
        """(G_y, G_x) on the output grid, G_a = ∂curlySc(c, r, m)/∂r_a, given
        the input spectrum C = fft2(c)."""
        Gy = self._shift_spec(C * self.negi_fy[cp.newaxis, :, cp.newaxis], r, m)
        Gx = self._shift_spec(C * self.negi_fx[cp.newaxis, cp.newaxis, :], r, m)
        return Gy, Gx

    def dcurlySmc(self, c, r, m, c1, Deltar, Deltam):
        """Single-pass (c, r, m) directional derivative:
            curlySc(c1, r, m)
          + d/dr curlySc(c, r, m) · Δr
          + d/dm curlySc(c, r, m) · Δm

        Deltam is (chunk, 2), axis 1 = (my, mx).  Equals dcurlySc with Δr
        replaced by the per-pixel effective direction Δr − tau·Δm."""
        if self._is_zero(Deltam):
            return self.dcurlySc(c, r, m, c1, Deltar)

        C   = self.fft2(self.to_complex(ascontig(c)))
        out = self._shift_spec(self.fft2(self.to_complex(ascontig(c1))), r, m)
        Gy, Gx = self._grad_fields(C, r, m)
        del C
        ey, ex = self._eff_dirs(Deltar, Deltam)
        Gy *= ey
        out += Gy
        del Gy
        Gx *= ex
        out += Gx
        del Gx
        return out

    def dcurlySadjmc(self, c, r, m, Deltaphi):
        """Adjoint of dcurlySmc.  Returns [out1, out2_r, out2_m] with
            <dcurlySmc(c, r, m, c1, Δr, Δm), g>
              = <c1, out1> + <Δr, out2_r> + <Δm, out2_m>.

        out2_m is out2_r's reduction with the tau weight in front -- see
        dsmadj_kernel, which writes dtm = −tau·dt for the same reason."""
        ntheta = c.shape[0]
        Deltaphi_c = self.to_complex(ascontig(Deltaphi))

        out1 = self.Sadj(Deltaphi_c, r, m)

        C = self.fft2(self.to_complex(ascontig(c)))
        Gy, Gx = self._grad_fields(C, r, m)
        del C

        out2_r = cp.empty([ntheta, 2], dtype='float32')
        out2_m = cp.empty([ntheta, 2], dtype='float32')

        # Re(conj(Δφ)·G_a) once per axis, two reductions over it: the plain
        # sum is out2_r, the tau-weighted sum is −out2_m.
        Ry = (Deltaphi_c.conj() * Gy).real
        del Gy
        out2_r[:, 0] = Ry.sum(axis=(1, 2))
        out2_m[:, 0] = -(Ry.sum(axis=2) @ self.tau_y)
        del Ry

        Rx = (Deltaphi_c.conj() * Gx).real
        del Gx
        out2_r[:, 1] = Rx.sum(axis=(1, 2))
        out2_m[:, 1] = -(Rx.sum(axis=1) @ self.tau_x)
        del Rx

        return [out1, out2_r, out2_m]

    def d2curlySmc(self, c, r, m, c1, Deltar1, Deltam1, c2, Deltar2, Deltam2):
        """Second directional derivative on (c, r, m).  With ∂²S/∂c² = 0 and
        e_a = Δr_a − tau_a·Δm_a the per-pixel effective direction,

            Σ_ab H_ab · e1_a · e2_b  +  Σ_a G_a(c1)·e1_a  +  Σ_a G_a(c2)·e2_a

        where G_a = ∂S/∂r_a and H_ab = ∂²S/∂r_a∂r_b.

        SLOT PAIRING -- own-slot, as in d2curlySc: a caller wanting B(y, z)
        passes (c_z, dr_y, dm_y) then (c_y, dr_z, dm_z)."""
        if self._is_zero(Deltam1) and self._is_zero(Deltam2):
            return self.d2curlySc(c, r, m, c1, Deltar1, c2, Deltar2)

        e1y, e1x = self._eff_dirs(Deltar1, Deltam1)
        e2y, e2x = self._eff_dirs(Deltar2, Deltam2)

        negi_fy = self.negi_fy[cp.newaxis, :, cp.newaxis]
        negi_fx = self.negi_fx[cp.newaxis, cp.newaxis, :]

        # H terms: second spatial derivatives of c, shifted.
        C = self.fft2(self.to_complex(ascontig(c)))
        out = self._shift_spec(C * (negi_fy * negi_fy), r, m)
        out *= e1y
        out *= e2y                                             # H_yy·e1y·e2y

        Hyx = self._shift_spec(C * (negi_fy * negi_fx), r, m)
        t = Hyx * e1y
        t *= e2x
        out += t
        t = Hyx * e1x
        t *= e2y
        out += t
        del Hyx, t

        Hxx = self._shift_spec(C * (negi_fx * negi_fx), r, m)
        Hxx *= e1x
        Hxx *= e2x
        out += Hxx
        del Hxx

        # G terms: first derivatives against each slot's own coefficient.
        del C
        for ck, ey, ex in ((c1, e1y, e1x), (c2, e2y, e2x)):
            Ck = self.fft2(self.to_complex(ascontig(ck)))
            Gy, Gx = self._grad_fields(Ck, r, m)
            del Ck
            Gy *= ey
            out += Gy
            del Gy
            Gx *= ex
            out += Gx
            del Gx

        return out
