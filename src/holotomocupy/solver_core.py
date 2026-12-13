"""Pieces shared by Rec and RecNFP: the cascade levels F0-F2, the BH loop and the CG step.

Misfit.  With J = K|x|^2 (K the detector PSF blur), d the measured INTENSITY
and a = sqrt(J), the per-pixel misfit g(J) is

    intensity   (J - d)^2
    amplitude   (sqrt(J) - sqrt(d))^2

and the derivatives need only two weights, g'(J)/2 (`pw`) and g''(J)/2 (`cw`);
see docs/source/pipeline.md.  `W` is the detector mask (None = all ones).  In
the amplitude model a is floored at AMP_FLOOR where it is a denominator, so
sqrt(d)/(4a^3) cannot diverge where no signal is predicted; the energy stays
exact.  err is NOT comparable between the two models.
"""
import time

import numpy as np
import cupy as cp
import nvtx

from .logger_config import logger
from .psf import psf_blur, psf_taps
from .utils import redot, reprod

AMP_FLOOR = np.float32(1e-3)


@cp.fuse()
def _energy_int(J, d):
    t = J - d
    return t * t


@cp.fuse()
def _energy_amp(J, d):
    t = cp.sqrt(J) - cp.sqrt(d)
    return t * t


@cp.fuse()
def _pw_amp(J, d, floor):
    a = cp.maximum(cp.sqrt(J), floor)
    return 0.5 * (1.0 - cp.sqrt(d) / a)


@cp.fuse()
def _cw_amp(v, J, d, floor):
    a = cp.maximum(cp.sqrt(J), floor)
    return (0.25 * cp.sqrt(d) / (a * a * a)) * v


def energy(J, d, model, W=None):
    """sum W g(J)."""
    e = (_energy_amp if model == 'amplitude' else _energy_int)(J, d)
    return cp.sum(e if W is None else W * e)


def pw(J, d, model, W=None):
    """W g'(J)/2: (J - d) for intensity, (a - sqrt(d))/(2a) for amplitude."""
    r = _pw_amp(J, d, AMP_FLOOR) if model == 'amplitude' else J - d
    return r if W is None else W * r


def cw(v, J, d, model, W=None):
    """W g''(J)/2 * v: v for intensity, sqrt(d)/(4a^3) * v for amplitude."""
    r = _cw_amp(v, J, d, AMP_FLOOR) if model == 'amplitude' else v
    return r if W is None else W * r


@cp.fuse()
def _d2F0_terms(t, p, x, y, z):
    return 2 * t * reprod(x, y) + p * reprod(z, y)


@cp.fuse()
def _scaled_px(x, p, scale):
    return (scale * p) * x


@cp.fuse()
def _exp_i(x22):
    return cp.exp(1j * x22)


@cp.fuse()
def _dexp_i(x22, y22):
    x12 = cp.exp(1j * x22)
    return x12, x12 * 1j * y22


@cp.fuse()
def _d2exp_i(x22, y22, z22, w22):
    e = cp.exp(1j * x22)
    y12 = e * (-y22 * z22)
    if w22 is not None:
        y12 = y12 + e * 1j * w22
    return y12


@cp.fuse()
def _gexp_i(x22, y12):
    return (-1j) * y12 * cp.conj(cp.exp(1j * x22))


class CascadeLevels:
    """Cascade levels F0 (misfit), F1 (propagation) and F2 (exp(i phase)),
    identical in both solvers.  Each level has the functional F, its
    differential dF, second differential d2F_dF and adjoint gF.

    The host provides cl_prop, apply_F_from, data_size, model, psf_w, nz and
    _dist_idx (the propagator distance this pass runs at), and calls
    _clear_mask once at allocation.

    F0 = 1/N sum W g(K|x|^2), W the detector mask (see the header above)."""

    _det_w = None   # detector_mask weight [nz, n] (data_mask), None = off

    # ---- F0: x0 -> 1/N sum W g(K|x0|^2) -----------------------------------

    def _init_misfit(self, args):
        """Set psf_sigma, psf_w and model from args.  Call before anything that
        takes the same taps (PrbfitTerm).  A missing key means no blur and the
        intensity model."""
        # ONE Gaussian on the detector intensity, sigma in px of the grid the
        # data is on; 0 gives psf_w None, i.e. no blur.
        self.psf_sigma, self.psf_w = psf_taps(getattr(args, 'psf_sigma', 0.0))
        if self.psf_w is not None and self.rank == 0:
            logger.info(f"PSF: one Gaussian on the detector intensity, "
                        f"sigma={self.psf_sigma:g} det.px ({self.psf_w.size} taps)")
        self.model = getattr(args, 'model', 'intensity')
        if self.model not in ('intensity', 'amplitude'):
            raise ValueError(f"model must be 'intensity' or 'amplitude', "
                             f"got {self.model!r}")
        if self.model == 'amplitude' and self.rank == 0:
            logger.info("misfit model: AMPLITUDE, 1/N sum W (sqrt(K|psi|^2) - "
                        "sqrt(d))^2 -- err is ~4x smaller than under the "
                        "intensity model and the two are NOT comparable")

    def _set_mask(self, m):
        """Row and column factors of one mask_1d chunk m [chunk, nz+n]; the
        cascade kernels call this before F0 touches the chunk."""
        self._mask_y, self._mask_x = m[:, :self.nz, None], m[:, None, self.nz:]

    def _clear_mask(self):
        """Ones, so F0 outside a kernel is unmasked."""
        self._mask_y = self._mask_x = cp.ones(1, dtype='float32')

    def _data_mask(self):
        """W = my*mx (* detector_mask weight) of the chunk set by _set_mask."""
        W = self._mask_y * self._mask_x
        return W if self._det_w is None else W * self._det_w

    def _blur(self, x):
        """K x; K^T = K (see psf.psf_blur), so one call serves both directions."""
        return psf_blur(x, self.psf_w)

    def _F0_p(self, x, d):
        """p = K[W g'(J)/2], the weight both derivatives use."""
        return self._blur(pw(self._blur(reprod(x, x)), d, self.model,
                             self._data_mask()))

    def F0(self, x, d):
        """F0 = 1/N sum W g(J),  J = K|x|^2."""
        J = self._blur(reprod(x, x))
        return 1 / self.data_size * energy(J, d, self.model, self._data_mask())

    def dF0(self, x, y, d, return_x=False):
        """dF0[y] = 4/N sum p Re(conj(x) y)."""
        return 4 / self.data_size * redot(self._F0_p(x, d) * x, y)

    def d2F_dF0(self, x, y, z, w, d):
        """d2F0[y,z] = 4/N sum { 2 t Re(conj(x) y) + p Re(conj(z) y) }
                       + 4/N sum p Re(conj(x) w)        (the w slot, = dF0[w])

            p = K[W g'(J)/2]
            t = K[W g''(J)/2 K Re(conj(x) z)]   <- TWO nested blurs, the mask
                                                   and curvature between them
        """
        W = self._data_mask()
        J = self._blur(reprod(x, x))
        p = self._blur(pw(J, d, self.model, W))
        t = self._blur(cw(self._blur(reprod(x, z)), J, d, self.model, W))
        v = _d2F0_terms(t, p, x, y, z)
        if w is not None:
            v += p * reprod(x, w)
        return 4 / self.data_size * cp.sum(v)

    def gF0(self, x, y):
        """grad F0 = (4/N) p x.  y is the data d."""
        x = self.apply_F_from(x, 1)
        return _scaled_px(x, self._F0_p(x, y), np.float32(4 / self.data_size))

    # ---- F1: (x11, x12) = (prb, exp_proj)  ->  D(x11 * x12) ----------------

    # nprb > n: the propagated field is nprb x nprb; _crop_det takes the detector
    # window out of it, _pad_det is the adjoint.  Identity unless _cropping.
    def _check_nprb(self, ny, nx):
        """Resolve self.nprb (0 = the detector size) and validate it against
        the detector and the projection grid (ny x nx)."""
        self.nprb = int(self.nprb) if self.nprb else max(self.n, self.nz)
        if self.nprb < max(self.n, self.nz) or (self.nprb - self.n) % 2 or (self.nprb - self.nz) % 2:
            raise ValueError(f"nprb={self.nprb} must be >= the detector size "
                             f"({self.nz}x{self.n}) and differ from it by an even number")
        if nx < self.nprb or ny < self.nprb:
            raise ValueError(f"projection grid {ny}x{nx} is smaller than "
                             f"the probe window nprb={self.nprb}")
        self._cropping = self.nprb != self.n or self.nprb != self.nz

    def _crop_det(self, u):
        if not getattr(self, '_cropping', False):
            return u
        oy, ox = (self.nprb - self.nz) // 2, (self.nprb - self.n) // 2
        return cp.ascontiguousarray(u[..., oy:oy + self.nz, ox:ox + self.n])

    def _pad_det(self, g):
        if not getattr(self, '_cropping', False):
            return g
        oy, ox = (self.nprb - self.nz) // 2, (self.nprb - self.n) // 2
        out = cp.zeros(g.shape[:-2] + (self.nprb, self.nprb), dtype=g.dtype)
        out[..., oy:oy + self.nz, ox:ox + self.n] = g
        return out

    def F1(self, x):
        x11, x12 = x
        return self._crop_det(self.cl_prop.D(x11 * x12, self._dist_idx))

    def dF1(self, x, y, return_x=True):
        x11, x12 = x
        y11, y12 = y
        y0 = self._crop_det(self.cl_prop.D(y11 * x12 + x11 * y12, self._dist_idx))
        if return_x:
            return self._crop_det(self.cl_prop.D(x11 * x12, self._dist_idx)), y0
        return y0

    def d2F_dF1(self, x, y, z, w):
        x11, x12 = x
        y11, y12 = y
        z11, z12 = z
        w11, w12 = w
        if y12 is z12:              # diagonal form: keep the cheaper product
            y0 = 2 * y11 * y12
        else:
            y0 = y11 * z12 + z11 * y12
        if w11 is not None:
            y0 += w11 * x12
        if w12 is not None:
            y0 += x11 * w12
        return self._crop_det(self.cl_prop.D(y0, self._dist_idx))

    def gF1(self, x, y):
        x11, x12 = self.apply_F_from(x, 2)
        y12 = self.cl_prop.DT(self._pad_det(y), self._dist_idx)
        y11 = cp.sum(y12 * cp.conj(x12), axis=0)       # sum over theta
        y12 *= cp.conj(x11)
        return y11, y12

    # ---- F2: (x21, x22) = (prb, proj)  ->  (prb, exp(i proj)) --------------

    def F2(self, x):
        x21, x22 = x
        return x21, _exp_i(x22)

    def dF2(self, x, y, return_x=True):
        x21, x22 = x
        y21, y22 = y
        x12, y12 = _dexp_i(x22, y22)
        return ([x21, x12], [y21, y12]) if return_x else [y21, y12]

    def d2F_dF2(self, x, y, z, w):
        x21, x22 = x
        y21, y22 = y
        z21, z22 = z
        w21, w22 = w
        return [w21, _d2exp_i(x22, y22, z22, w22)]

    def gF2(self, x, y):
        y11, y12 = y
        x21, x22 = self.apply_F_from(x, 3)
        return [y11, _gexp_i(x22, y12)]


class BHBase:
    """The BH iteration loop and its per-step hooks, shared by Rec and RecNFP.
    The host class provides compute_gradient, compute_step (returning
    alpha, top, bottom), error_debug and vis_debug."""

    def iterate(self, vars, grads, etas, writer=None):
        """Main BH iteration loop. Assumes precalc() has already run."""
        self.time_start = time.time()
        # Positions are frozen while i < pos_start_iter: rho_sq['pos'] = 0 zeroes
        # the position gradient, and etas['pos'] starts at exactly 0, so nothing
        # moves them. At i == pos_start_iter etas['pos'] is still 0, so positions
        # restart on steepest descent whatever beta the other blocks are at.
        rho_sq_pos = self.rho_sq['pos']
        if self.rank == 0 and self.pos_start_iter > self.start_iter:
            logger.info(f'positions frozen until iter {self.pos_start_iter}')
        for i in range(self.start_iter, self.niter):
            self.rho_sq['pos'] = rho_sq_pos if i >= self.pos_start_iter else 0.0
            with nvtx.annotate(f"::BH:{i}"):
                self.compute_gradient(vars, grads)
                alpha, top, bottom = self.compute_step(vars, grads, etas, i)
                if getattr(self, 'check_approx', False):
                    self.check_approximation(vars, etas, top, bottom, alpha,
                                             i, writer)
                self.apply_step(vars, etas, alpha)
                self.log_iter(vars, i, writer)
        self.rho_sq['pos'] = rho_sq_pos   # a run shorter than pos_start_iter

    def apply_step(self, vars, etas, alpha):
        """var <- var + alpha*eta for every variable."""
        for v in vars:
            self.linear_batch(vars[v], etas[v], 1, alpha)

    def log_iter(self, vars, i, writer):
        """Error logging + visualization debug for this iter."""
        with nvtx.annotate(":::BH:calc error", color='gray'):
            self.error_debug(vars, i)
        with nvtx.annotate(":::BH:vis_debug", color='gray'):
            self.vis_debug(vars, i, writer)


def cg_beta(Bge, Qee, first):
    """Conjugate-gradient beta = B(g,e)/B(e,e), floored at 0 (the Powell
    restart: B(g,e) < 0 means beta*e points away from the descent direction,
    so dropping it restarts CG).  Zero on the first iteration, where etas is
    zero, and when B(e,e) is."""
    if first or Qee == 0.0:
        return 0.0
    return max(Bge / Qee, 0.0)


def cg_alpha(top, beta, Qgg, Bge, Qee, i):
    """Step alpha = top / bottom with bottom = B(e_new, e_new)
    = beta^2 Qee - 2 beta Bge + Qgg.  Returns (alpha, bottom).

    If the quadratic is concave or flat along eta, top/bottom would walk
    uphill; top > 0 for any descent direction, so |bottom| keeps the step
    downhill (there is no objective evaluation to backtrack against)."""
    bottom = beta * beta * Qee - 2.0 * beta * Bge + Qgg
    scale = abs(beta * beta * Qee) + abs(2.0 * beta * Bge) + abs(Qgg)
    if not bottom > 1e-6 * scale:
        logger.warning(
            f"iter={i}: non-convex alpha denominator bottom={bottom:.6e} "
            f"from Qgg={Qgg:.6e} Bge={Bge:.6e} Qee={Qee:.6e} beta={beta:.6e}"
            f" -- stepping along |bottom| instead of taking alpha<0")
        bottom = abs(bottom) if bottom != 0.0 else 1e-6 * scale
    return top / bottom, bottom
