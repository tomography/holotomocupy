import math
import numpy as np
import cupy as cp
import cupyx.scipy.fft as cufft
from .cuda_kernels import (gather_kernel, sample_tiles_kernel,
                           scatter_binned_kernel)
from .utils import redot, logger

# RT's largest tile, and the cap on samples per block.  Both measured on an
# A100 over n = 256..4736; 64 is also as large as 48 kB of shared memory allows.
TILE    = 64
SUBSIZE = 2048


def choose_E(nd):
    """Smallest guard band E >= 2 with nd + 2E 7-smooth, so cuFFT avoids Bluestein."""
    for E in range(2, 257):
        m = nd + 2 * E
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return E
    raise ValueError(f"no 7-smooth nd + 2E for nd={nd}")


class Tomo:
    """Functionality for Radon transforms and exp"""

    def __init__(self, n, nz, theta, mask_r, method='init', E=None):
        """Radon transform of an n x n object onto nd detector pixels.

        method 'init': nd = n, integer frequency grid, nfreq = nd.
        method 'dr1':  nd = 1.5n, half-integer grid on nfreq = nd + 2E,
                       double-ray taper.  E defaults to choose_E(nd).
        """
        if method not in ('init', 'dr1'):
            raise ValueError(f"method must be 'init' or 'dr1', got {method!r}")
        if n % (4 if method == 'dr1' else 2):
            raise ValueError(f"n must be a multiple of {4 if method == 'dr1' else 2} "
                             f"for method {method}, got {n}")
        nd = n * 3 // 2 if method == 'dr1' else n
        eps = 1e-3  # accuracy of usfft
        mu = -math.log(eps) / (2 * n * n)
        m  = math.ceil(2 * n / math.pi * math.sqrt(-mu * math.log(eps) + (mu * n) ** 2 / 4))

        # interpolation kernel
        t = cp.linspace(-1 / 2, 1 / 2, n, endpoint=False).astype("float32")
        dx, dy = cp.meshgrid(t, t)
        phi = cp.exp((mu * (n * n) * (dx * dx + dy * dy)).astype("float32")) * (1 - n % 4)
        # The two fftshift-by-multiply stages leave a sign (-1)^((n+nd)/2).
        phi *= 1 - 2 * (((n + nd) // 2) % 2)

        # (+1,-1) sign arrays for fftshift-via-multiply
        c2dtmp      = (1 - 2 * ((cp.arange(1, 2 * n + 1) % 2))).astype("int8")
        c2dfftshift = cp.outer(c2dtmp, c2dtmp)

        # 1-D detector-frequency axis: pre/post multipliers around the 1-D FFT.
        if method == 'init':
            E, nfreq = 0, nd
            c1pre = (1 - 2 * ((cp.arange(1, nd + 1) % 2))).astype("int8")
            c1post = c1post_adj = c1pre
        else:
            E = choose_E(nd) if E is None else int(E)
            nfreq  = nd + 2 * E
            k   = np.arange(nfreq)
            sgn = 1 - 2 * (k % 2)
            # double-ray taper: rays half a detector pixel apart
            c1pre  = cp.asarray((np.cos(np.pi * (k - (nfreq - 1) / 2) / (2 * nfreq)) * sgn
                                 ).astype('float32'))
            post   = (-1j * (-1) ** E * sgn * np.exp(1j * np.pi * k / nfreq)
                      ).astype('complex64')
            c1post = cp.asarray(post)
            # RT: conjugate, crop to the detector, and take nd/nfreq of the norm
            c1post_adj = cp.asarray((np.conj(post[E:nd + E]) * (nd / nfreq)
                                     ).astype('complex64'))
            logger.info(f"Tomo dr1: nd={nd} E={E} nfreq={nfreq}")

        mua = cp.array([mu], dtype="float32")

        # Lazily-filled caches for the fbp path (filter response by name, cuFFT
        # plan by shape). rec_mpi sets the global cupy plan cache size to 0.
        self._filters   = {}
        self._fft_plans = {}

        self.n      = n
        self.nd     = nd
        self.ntheta = len(theta)
        self.theta  = cp.array(theta.astype("float32"))

        self.method = method
        self.E      = E
        self.nfreq  = nfreq

        self._kpars = (nfreq, int(method == 'dr1'))   # kernel tail args

        if mask_r > 0:
            t1d = np.linspace(-1, 1, self.n)
            x, y = np.meshgrid(t1d, t1d)
            circ  = (x**2 + y**2 < mask_r).astype("float32")
            g     = np.exp(-(20**2) * (x**2 + y**2))
            fcirc = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(circ)))
            fg    = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(g)))
            mask  = np.fft.fftshift(np.fft.ifft2(np.fft.fftshift(fcirc * fg))).real.astype("float32")
            mask /= np.amax(mask)
        else:
            mask = 1.0

        self.mask = mask
        phi *= cp.array(mask / (n * np.sqrt(n * self.ntheta)))
        self.pars = m, mua, phi, c2dfftshift
        self._c1pre, self._c1post, self._c1post_adj = c1pre, c1post, c1post_adj
        self._buf_fde = cp.empty([nz, 2 * n, 2 * n], dtype="complex64")

        self._nz       = nz
        self._buf_sino = cp.zeros([self.ntheta, nz, nfreq], dtype="complex64")
        self._plan_2d  = cufft.get_fft_plan(self._buf_fde,  axes=(-2, -1), value_type='C2C')
        self._plan_1d  = cufft.get_fft_plan(self._buf_sino, axes=(-1,),    value_type='C2C')

        self._bins = None             # RT's index, built on first use

    # ----------------------------------------------------------------- bins

    def _build_bins(self):
        """Sample lists per tile of the padded grid, for the binned scatter.

        Each sample is listed in every tile its 2m+1 stencil touches, so a
        block can clip to its own tile.  Built once per `Tomo` and amortised
        over every RT; counting before placing avoids a 3.0 GB global sort.
        """
        # nf, not nd: the scatter walks the frequency axis, which is longer
        # than the detector once dr1's guard band is on.
        n, nd, twon = self.n, self.nd, 2 * self.n
        nf          = self.nfreq
        m, subsize  = self.pars[0], SUBSIZE
        span = 2 * m + 1
        # Every tile must be at least a stencil wide, or a stencil could
        # straddle three tiles and sample_tiles only records four corners.
        # Skip b+1 divisible by 32: that row stride puts every shared-memory
        # row on the same bank (20% on RT at n=2500).
        b = next((t for t in range(min(TILE, twon - 1), span - 1, -1)
                  if (twon % t == 0 or twon % t >= span) and (t + 1) % 32), 0)
        if b < span:
            raise ValueError(
                f"RT: no tile <= {TILE} fits n={n} (2n={twon}, stencil {span})")
        ntx   = -(-twon // b)             # ceil: the last tile may be partial
        ntile = ntx * ntx
        grid  = lambda na: (math.ceil(nf / 32), math.ceil(na / 32), 1)
        # Chunked over angles so the transient 4-per-sample candidate array
        # stays bounded.
        chunk = max(1, 2097152 // nf)
        spans = [(a0, min(chunk, self.ntheta - a0))
                 for a0 in range(0, self.ntheta, chunk)]

        # Pass 1: how many (sample, tile) pairs land in each tile.
        counts = cp.zeros(ntile, dtype='int64')
        for a0, na in spans:
            out = cp.empty(na * nf * 4, dtype='int32')
            sample_tiles_kernel(grid(na), (32, 32, 1),
                                (out, self.theta, m, n, a0, na, b, ntx,
                                 *self._kpars))
            counts += cp.bincount(out[out >= 0], minlength=ntile)
            del out

        # Pass 2: place each pair at its final offset, ordered by sample index
        # to keep the scatter kernel's reads of g coalesced.
        offs = cp.concatenate((cp.zeros(1, 'int64'), cp.cumsum(counts)))
        bin_samples = cp.empty(int(offs[-1]), dtype='int32')
        cursor = offs[:-1].copy()
        for a0, na in spans:
            out = cp.empty(na * nf * 4, dtype='int32')
            sample_tiles_kernel(grid(na), (32, 32, 1),
                                (out, self.theta, m, n, a0, na, b, ntx,
                                 *self._kpars))
            keep = out >= 0
            tid  = out[keep]
            sid  = cp.repeat(cp.arange(a0 * nf, (a0 + na) * nf, dtype='int32'),
                             4)[keep]
            del out, keep
            # Radix sort, so it is stable: the four slots of one sample keep
            # their order.
            order = cp.argsort(tid)
            tid_s = tid[order]
            cnt   = cp.bincount(tid, minlength=ntile)
            del tid
            # Chunk-local offset i - local[t] within tile t, so the global one
            # is i + (cursor[t] - local[t]): one gather, no second sort.
            local = cp.cumsum(cnt) - cnt
            dest  = cp.arange(tid_s.size, dtype='int64') + (cursor - local)[tid_s]
            bin_samples[dest] = sid[order]
            cursor += cnt
            del order, tid_s, cnt, local, dest, sid

        # Pass 3: polar density goes as 1/r, so central tiles hold ~100x what
        # rim tiles do.  Split long bins into subproblems that combine through
        # global atomics, or the GPU waits on a few tiles.
        counts = cp.asnumpy(counts).astype('int64')
        start  = np.concatenate(([0], np.cumsum(counts)))
        nsubs  = -(-counts // subsize)                     # ceil, 0 when empty
        tile   = np.repeat(np.arange(ntile), nsubs)
        k      = (np.arange(nsubs.sum())
                  - np.repeat(np.cumsum(nsubs) - nsubs, nsubs))
        beg    = start[tile] + k * subsize
        end    = np.minimum(beg + subsize, start[tile + 1])

        self._bins = dict(
            b=b, ntx=ntx, subsize=subsize,
            samples=bin_samples,
            tile=cp.asarray(tile, dtype='int32'),
            beg=cp.asarray(beg, dtype='int32'),
            end=cp.asarray(end, dtype='int32'),
            atomic=cp.asarray(nsubs[tile] > 1, dtype='uint8'),
            nsub=len(tile), ntile=ntile, counts=counts,
            shmem=2 * b * (b + 1) * 4,     # two padded planes, see the kernel
        )
        logger.info(f"Tomo binned scatter: {self.bin_stats()}")

    def bin_stats(self):
        """One-line summary of the binned scatter's index."""
        z = self._bins
        c = z['counts']
        nz_ = c[c > 0]
        mb = sum(a.nbytes for a in (z['samples'], z['tile'], z['beg'],
                                    z['end'], z['atomic'])) / 2**20
        return (f"tile {z['b']}x{z['b']}: {z['ntile']} tiles, "
                f"{100 * len(nz_) / z['ntile']:.0f}% non-empty, "
                f"samples/tile median {int(np.median(nz_))} max {int(nz_.max())}, "
                f"{z['nsub']} subproblems "
                f"({100 * float(cp.mean(z['atomic'])):.0f}% combining), "
                f"index {mb:.0f} MB, duplication "
                f"{c.sum() / (self.ntheta * self.nfreq):.2f}x")

    def R(self, obj):
        """Radon transform"""
        nz = obj.shape[0]
        n  = self.n
        m, mua, phi, c2dfftshift = self.pars

        # STEP0: fill full fde buffer, zero-padding extra z-slices
        self._buf_fde.fill(0)
        cp.multiply(obj, phi, out=self._buf_fde[:nz, n // 2 : 3 * n // 2, n // 2 : 3 * n // 2])
        # STEP1: 2D FFT on full buffer (always matches plan)
        self._buf_fde *= c2dfftshift
        with self._plan_2d:
            cufft.fft2(self._buf_fde, overwrite_x=True)
        self._buf_fde *= c2dfftshift
        # STEP2: NUFFT gather into full buf_sino (extra slices are zero, no effect).
        # No memset needed: the gather kernel starts each thread from g0 = 0 and
        # *assigns* g[g_ind], covering every element of _buf_sino.
        gather_kernel(
            (math.ceil(self.nfreq / 32), math.ceil(self.ntheta / 32), self._nz),
            (32, 32, 1),
            (self._buf_sino, self._buf_fde, self.theta, m, mua, n,
             self.ntheta, self._nz, *self._kpars),
        )
        # STEP3: 1D IFFT on full buf_sino.  For init both arrays are the same
        # +-1 fftshift; dr1's also carry the taper and the grid's modulation.
        self._buf_sino *= self._c1pre
        with self._plan_1d:
            cufft.ifft(self._buf_sino, overwrite_x=True)
        self._buf_sino *= self._c1post
        # STEP4: normalization, crop.  The inverse transform divides by nfreq
        # but the Fourier step is 1/n at any pitch, so nd/n puts it back; what
        # is left is the 1/4 Riemann weight.  The crop is a no-op at E = 0.
        E = self.E
        result = self._buf_sino[:, :nz, E:E + self.nd] * (self.nd / (4 * n))
        if obj.dtype == 'float32':
            result = result.real
        return cp.ascontiguousarray(result)

    def RT(self, data):
        """Adjoint Radon transform"""
        nz = data.shape[1]
        n  = self.n
        E  = self.E
        m, mua, phi, c2dfftshift = self.pars

        # STEP1: copy into full buf_sino, zero-pad, 1D FFT.  The whole buffer
        # is zeroed, not just the unused z-slices: dr1's detector write leaves
        # the guard band untouched, and stale values there would be wrong on
        # the second call only.  The arrays are R's, conjugated.
        self._buf_sino.fill(0)
        self._buf_sino[:, :nz, E:E + self.nd] = \
            (data * self._c1post_adj).astype('complex64')
        with self._plan_1d:
            cufft.fft(self._buf_sino, overwrite_x=True)
        self._buf_sino *= self._c1pre
        # STEP2: NUFFT scatter from full buf_sino (extra slices are zero,
        # contribute nothing).  The fill is needed because a split tile
        # accumulates into f rather than storing, and empty tiles are skipped.
        self._buf_fde.fill(0)
        if self._bins is None:
            self._build_bins()
        z = self._bins
        scatter_binned_kernel(
            (z['nsub'], self._nz), (256,),
            (self._buf_fde, self._buf_sino, self.theta,
             z['samples'], z['tile'], z['beg'], z['end'], z['atomic'],
             m, mua, n, self.ntheta, self._nz, z['b'], z['ntx'],
             *self._kpars),
            shared_mem=z['shmem'],
        )
        # STEP3: 2D IFFT on full buffer (always matches plan)
        self._buf_fde *= c2dfftshift
        with self._plan_2d:
            cufft.ifft2(self._buf_fde, overwrite_x=True)
        self._buf_fde *= c2dfftshift
        # STEP4: unpadding, crop to nz
        result = self._buf_fde[:nz, n // 2 : 3 * n // 2, n // 2 : 3 * n // 2] * phi
        if data.dtype == 'float32':
            result = result.real
        return cp.ascontiguousarray(result)

    def _fbp_filter(self, filter_name):
        """1-D frequency response for `filter_name`, built once and cached.

        Depends only on nd, so rebuilding it per call (as this used to) is pure
        waste on the fbp path.
        """
        h = self._filters.get(filter_name)
        if h is not None:
            return h
        nd = self.nd
        f  = cp.fft.fftfreq(nd).astype('float32')  # f in [-0.5, 0.5)
        af = cp.abs(f)*4*nd

        if filter_name == 'ramp':
            # Ram-Lak: |ω|
            h = af
        elif filter_name == 'shepp':
            # Shepp-Logan: |ω| × sinc(ω)
            # cp.sinc uses normalized sinc: sinc(x) = sin(πx)/(πx), sinc(0) = 1
            h = af * cp.sinc(f)
        elif filter_name == 'parzen':
            # Parzen (B-spline order-4) window applied to the ramp.
            # u = 2|f| maps [0, 0.5] → [0, 1].  Note this is |f|, NOT af: af
            # carries the ramp's own 4*nd gain, and feeding that to the window
            # sent 2*(1-u)**3 to ~1e9 and made 'parzen' unusable at any real nd.
            u = 2 * cp.abs(f)
            w = cp.where(u <= 0.5,
                         1 - 6*u**2 + 6*u**3,   # inner region
                         2*(1 - u)**3)            # outer region (tapers to 0 at Nyquist)
            h = af * w
        else:
            raise ValueError(
                f"Unknown filter '{filter_name}'. Choose: ramp, shepp, parzen."
            )

        h = h.astype('complex64')
        self._filters[filter_name] = h
        return h

    def _filter_sino(self, data, filter_name):
        """Apply a 1-D frequency-domain filter along the detector axis (last axis).

        Parameters
        ----------
        data : cupy ndarray, shape [ntheta, nz, nd], float32 or complex64
        filter_name : str  — 'ramp', 'shepp', or 'parzen'

        Returns
        -------
        Filtered array with the same shape and dtype as `data`.
        """
        h = self._fbp_filter(filter_name)
        # One temporary instead of three: the complex64 view allocates it, the
        # filter multiply is in place, and both transforms run in place. rec_mpi
        # sets the global cuFFT plan cache to 0, so the plan is memoized here.
        d = data if data.dtype == cp.complex64 else data.astype('complex64')
        with self._fft_plan(tuple(d.shape)):
            out  = cufft.fft(d, axis=-1, overwrite_x=(d is not data))
            out *= h
            out  = cufft.ifft(out, axis=-1, overwrite_x=True)

        if cp.iscomplexobj(data):
            return out.astype(data.dtype, copy=False)
        return out.real.astype(data.dtype, copy=False)

    def _fft_plan(self, shape):
        """cuFFT C2C plan over the last axis for `shape`, memoized."""
        plan = self._fft_plans.get(shape)
        if plan is None:
            _tmp = cp.empty(shape, dtype='complex64')
            plan = cufft.get_fft_plan(_tmp, axes=(-1,), value_type='C2C')
            self._fft_plans[shape] = plan
            del _tmp
        return plan

    def fbp(self, data, filter_name='ramp'):
        """Filtered back-projection: apply a 1-D filter then RT.

        Parameters
        ----------
        data : array_like [ntheta, nz, nd], float32 or complex64
            Sinogram projections (numpy or cupy).
        filter_name : str
            'ramp'   — Ram-Lak ramp filter |ω|
            'shepp'  — Shepp-Logan:        |ω| × sinc(ω)
            'parzen' — Parzen B-spline-4:  |ω| × w_parzen(2ω)

        Returns
        -------
        Reconstruction array [nz, n, n], same dtype as `data`.
        """
        # n/nd: the forward transform inside RT sums nd detector samples where
        # the object grid has n, so RT (and hence R^T R) scales with nd/n.
        norm_const = np.float32(np.sqrt(self.n / self.ntheta) * self.n / self.nd)
        data = cp.asarray(data)
        res = self.RT(self._filter_sino(data, filter_name))
        res *= norm_const
        return  res

    def rec_tomo(self, d, niter=1):
        """Iterative CG tomography reconstruction for initial guess"""

        def minf(Ru, d):
            return np.linalg.norm(Ru - d) ** 2

        u  = cp.zeros([d.shape[1], self.n, self.n], dtype=d.dtype)
        Ru = self.R(u)
        for k in range(niter):
            if k % 32 == 0:
                logger.info(f"rec_tomo iter {k}: err={minf(Ru, d):.6e}")
            tmp   = 2 * (Ru - d)
            grad  = self.RT(tmp)
            Rgrad = self.R(grad)
            if k == 0:
                eta  = -grad
                Reta = -Rgrad
            else:
                beta = redot(Rgrad, Reta) / redot(Reta, Reta)
                eta  = beta * eta  - grad
                Reta = beta * Reta - Rgrad
            alpha = -redot(grad, eta) / (2 * redot(Reta, Reta))
            u  += alpha * eta
            Ru += alpha * Reta

        return u
