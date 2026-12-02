import numpy as np
import cupy as cp
import os
import time
import tifffile
import warnings
import pandas as pd
import nvtx
import cupy.fft

from .propagation import Propagation
from .shift import Shift
from .shift_fft import ShiftFFT
from .chunking import Chunking
from .utils import (make_pinned, mshow, mshow_polar, mshow_pos, redot,
                    reprod, timer, write_tiff, log_params)
from .mpi_functions import MPIClass
from . import rho_search
from .psf import psf_taps, psf_blur
from .logger_config import logger

np.set_printoptions(legacy="1.25")
warnings.filterwarnings("ignore", message=".*peer.*")
cupy.fft.config.get_plan_cache().set_size(0)  # dont waste GPU memory


class RecNFP:
    """Near-field ptychography reconstruction (MPI-parallel over theta).

    Forward model:
        x0 = F1(F2(F3(prb, proj, pos)))
           = D( prb * exp(i * S_pos(proj)) )

    Variables: prb (nz×n, complex), proj (nzobj×nobj, real), pos (ntheta×2)
    Parallelisation: theta distributed across MPI ranks; prb/proj replicated.
    """

    # Variables driven by the BH loop. A subclass with extra variables can
    # override this and inherit BH unchanged.
    _var_names = ("prb", "proj", "pos")

    def __init__(self, args):

        for key, value in vars(args).items():
            setattr(self, key, value)

        self.shift_type = getattr(args, 'shift_type', 'cubic')

        # cascade: F0 ◦ F1 ◦ F2 ◦ F3
        self.F      = [self.F0,      self.F1,      self.F2,      self.F3]
        self.gF     = [self.gF0,     self.gF1,     self.gF2,     self.gF3]
        self.dF     = [self.dF0,     self.dF1,     self.dF2,     self.dF3]
        self.d2F_dF = [self.d2F_dF0, self.d2F_dF1, self.d2F_dF2, self.d2F_dF3]

        multiplier   = 4
        float_item   = np.dtype("float32").itemsize
        complex_item = np.dtype("complex64").itemsize
        # double-buffered data chunks (dominant) + overhead for other proper arrays
        nbytes = int(multiplier * self.nchunk * (self.nz * self.n * float_item + self.nobj * self.nobj * complex_item))

        # MPI: distribute theta; prb/proj replicated on all ranks
        self.cl_mpi       = MPIClass(args.comm, self.nzobj, self.ntheta, self.nobj, 'complex64')
        self.local_ntheta = self.cl_mpi.local_ntheta
        self.rank         = self.cl_mpi.rank
        self.st_theta     = self.cl_mpi.st_theta
        self.end_theta    = self.cl_mpi.end_theta

        if self.rank == 0 and hasattr(self, 'path_out') and self.path_out:
            os.makedirs(os.path.join(self.path_out, 'checkpoints_tiff'), exist_ok=True)
        args.comm.Barrier()

        wavelength    = 1.24e-09 / self.energy
        z1            = self.z1
        z2            = self.focustodetectordistance - z1
        magnification = self.focustodetectordistance / z1
        distance      = z1 * z2 / self.focustodetectordistance
        voxelsize     = self.detector_pixelsize / magnification
        derived = dict(
            wavelength=wavelength, z2=z2, magnification=magnification,
            distance=distance, voxelsize=voxelsize,
            fresnel_number=voxelsize**2 / (wavelength * distance))

        self.rho_sq = {
            'proj': args.rho[0]**2,
            'prb':  args.rho[1]**2,
            'pos':  args.rho[2]**2,
        }

        # args.estimate_rho asks for a coordinate search on rho[prb, pos]
        # before the real loop (rho_search).  Defaults keep every
        # caller that predates the knob on the fixed-rho path.
        if not hasattr(self, 'estimate_rho'):
            self.estimate_rho = False
        if not hasattr(self, 'rho_estimate_niter'):
            self.rho_estimate_niter = 16
        if not hasattr(self, 'rho_trial_error_step'):
            self.rho_trial_error_step = -1

        # One Gaussian on the detector INTENSITY, sigma in detector px of the
        # grid the data is on -- unbinned for NFP, so no bin factor enters.
        # 0 gives psf_w None and _blur the identity, i.e. the pre-PSF path.
        self.psf_sigma, self.psf_w = psf_taps(getattr(args, 'psf_sigma', 0.0))
        if self.psf_w is not None and self.rank == 0:
            logger.info(
                f"PSF: one Gaussian on the detector intensity, "
                f"sigma={self.psf_sigma:g} det.px ({self.psf_w.size} taps)")

        # Data-misfit model, 'intensity' (default) or 'amplitude'; orthogonal to
        # psf_sigma, both blur the model intensity with the same K.  See the F0
        # block here and config._parse_model.  Absent key -> 'intensity', so
        # every existing step0 config is unaffected.
        self.model = getattr(args, 'model', 'intensity')
        if self.model not in ('intensity', 'amplitude'):
            raise ValueError(f"model must be 'intensity' or 'amplitude', "
                             f"got {self.model!r}")
        if self.model != 'intensity' and self.rank == 0:
            logger.info(
                "misfit model: AMPLITUDE, 1/N sum (sqrt(K|psi|^2) - sqrt(d))^2"
                " -- err is ~4x smaller than under the intensity model and the"
                " two are NOT comparable")

        self.cl_chunking = Chunking(nbytes, self.nchunk)
        self.cl_prop     = Propagation(self.n, self.nz, self.nchunk, 1, wavelength, voxelsize,
                                       np.array([distance]))
        # nchunk builds the cuFFT plans up front.  The global plan cache is off
        # (set_size(0) above), so without it ShiftFFT re-plans on every call.
        if self.shift_type == 'fft':
            self.cl_shift = ShiftFFT(self.n, self.nobj, self.nz, self.nzobj, self.nchunk)
        elif self.shift_type == 'cubic':
            self.cl_shift = Shift(self.n, self.nobj, self.nz, self.nzobj, self.nchunk)
        else:
            raise ValueError(f"shift_type must be 'cubic' or 'fft', got {self.shift_type!r}")

        self.alloc_arrays()

        self.table = pd.DataFrame(columns=["iter", "err", "time"])

        self.data_size = self.ntheta * self.nz * self.n
        self.prb_size  = self.nz * self.n

        self.gpu_batch    = self.cl_chunking.gpu_batch
        self.redot_batch  = self.cl_chunking.redot_batch
        self.linear_batch = self.cl_chunking.linear_batch
        self.mulc_batch   = self.cl_chunking.mulc_batch
        self.allreduce    = self.cl_mpi.allreduce
        self.allreduce2   = self.cl_mpi.allreduce2
        self.allreduce_scalars = self.cl_mpi.allreduce_scalars

        if self.rank == 0:
            derived.update(
                mpi_ranks=self.cl_mpi.size, local_ntheta=self.local_ntheta,
                gpu_batch=self.gpu_batch, shift_type=self.shift_type,
                model=self.model, psf_sigma=self.psf_sigma,
                rho_sq=self.rho_sq, estimate_rho=self.estimate_rho,
                rho_estimate_niter=self.rho_estimate_niter,
                rho_trial_error_step=self.rho_trial_error_step)
            log_params("RecNFP parameters", vars(args), derived)

    def alloc_arrays(self):
        self.vars = {
            'prb':  cp.empty([self.nz, self.n],       dtype='complex64'),
            'proj': cp.zeros([self.nzobj, self.nobj],  dtype='complex64'),
            'pos':  cp.zeros([self.local_ntheta, 2],   dtype='float32'),
        }
        self.data = make_pinned([self.local_ntheta, self.nz, self.n], dtype='float32')
        self.grads, self.etas = {}, {}
        for ge in self.grads, self.etas:
            ge['prb']  = cp.zeros([self.nz, self.n],      dtype='complex64')
            ge['proj'] = cp.zeros([self.nzobj, self.nobj], dtype='complex64')
            ge['pos']  = cp.zeros([self.local_ntheta, 2],  dtype='float32')

    def BH(self, writer=None):
        vars  = self.vars
        grads = self.grads
        etas  = self.etas

        if getattr(self, 'inspect_data', True):
            self.report_data()

        self.precalc(vars)
        self.error_debug(vars, -1)

        # rho[prb] = rho[pos] = 0 leaves nothing to search (proj is the reference)
        if self.estimate_rho and (self.rho_sq['prb'] > 0 or self.rho_sq['pos'] > 0):
            rho_search.estimate_rho(
                self, vars, grads, etas, ('proj', 'prb', 'pos'),
                lambda: self.min(vars['prb'], vars['proj'], vars['pos']),
                ["iter", "err", "time"], self.rho_estimate_niter)

        self.iterate(vars, grads, etas, writer)
        return vars

    def report_data(self):
        """Log a data-quality report; returns the flags on rank 0, None elsewhere."""
        from mpi4py import MPI
        import cupyx.scipy.ndimage as ndi

        k_out = getattr(self, 'data_outlier_k', 5.0)
        k_pix = getattr(self, 'data_pixel_k', 8.0)
        nloc = self.local_ntheta
        npix = self.nz * self.n
        st = np.zeros([nloc, 6], dtype='float64')
        sum_img = cp.zeros([self.nz, self.n], dtype='float64')
        cnt_img = cp.zeros([self.nz, self.n], dtype='float64')
        step = max(1, self.nchunk)
        for k in range(0, nloc, step):
            d = cp.asarray(self.data[k:k + step])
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

        comm = self.cl_mpi.comm
        all_st = comm.gather(st, root=0)
        sum_np = np.stack([sum_img.get(), cnt_img.get()])
        tot_img = np.zeros_like(sum_np) if self.rank == 0 else None
        comm.Reduce(sum_np, tot_img, op=MPI.SUM, root=0)
        del sum_img, cnt_img
        if self.rank != 0:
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
            f"data quality ({len(st)} frames, {self.nz}x{self.n} px):",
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

    def iterate(self, vars, grads, etas, writer=None):
        """Main BH iteration loop. Assumes precalc() has already run."""
        self.time_start = time.time()
        for i in range(self.start_iter, self.niter):
            with nvtx.annotate(f"::BH:nfp:{i}"):
                self.compute_gradient(vars, grads)
                alpha = self.compute_step(vars, grads, etas, i)
                self.apply_step(vars, etas, alpha)
                self.log_iter(vars, i, writer)

    def precalc(self, vars):
        """One-time setup at the start of BH: snapshot initial positions."""
        self.pos_init = vars['pos'].copy()

    def compute_gradient(self, vars, grads):
        """Gradients + per-variable rho_sq scaling (NFP variant: scaling lives in BH,
        not inside gF cascade, unlike rec_mpi.py)."""
        with nvtx.annotate("gradients"):
            self.gradients(vars, grads)
        for v in self._var_names:
            self.mulc_batch(grads[v], grads[v], self.rho_sq[v])

    def apply_step(self, vars, etas, alpha):
        """var ← var + alpha·eta for every variable."""
        for v in self._var_names:
            self.linear_batch(vars[v], etas[v], 1, alpha)

    def log_iter(self, vars, i, writer):
        """Error + checkpoint hooks for this iter."""
        with nvtx.annotate(":::BH:calc error", color='gray'):
            self.error_debug(vars, i)
        with nvtx.annotate(":::BH:vis_debug", color='gray'):
            self.vis_debug(vars, i, writer)

    def hessian3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)} from ONE cascade sweep.

        The three bilinear forms the step needs, instead of three separate
        `hessian` calls.  The x-chain -- which streams the data and the three
        proj/prb chunks and is essentially all of the cost -- is advanced once
        and shared.  NFP has no probe-fit or Laplacian term, so this is the
        whole Hessian.
        """
        return self.hessian_cascade3(vars, grads, etas)

    @timer
    def hessian_cascade3(self, vars, grads, etas):
        out = cp.zeros(3, dtype="float32")
        # Chunking treats a non-proper output by its axis-0 length, so 3 must
        # not be the chunk's theta count.
        assert self.local_ntheta != 3, "local_ntheta==3 aliases the accumulator"

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _hessian_cascade3(
            self, out, d,
            x2, g2, e2,   # pos  -- proper (theta-distributed)
            x0, g0, e0,   # prb  -- non-proper gpu
            x1, g1, e1,   # proj -- non-proper gpu
        ):
            self.cl_shift.coeff_cache_reset()
            x = [x0, x1, x2]
            g = [g0, g1, g2]
            e = [e0, e1, e2]
            # Passing the SAME list object on the diagonal forms keeps the
            # `y is z` fast paths in d2F_dF1/d2F_dF3 alive.
            wgg = [None, None, None]
            wge = [None, None, None]
            wee = [None, None, None]
            for id in range(1, len(self.F))[::-1]:
                # all three contractions before dF advances the chains: they
                # must see the pre-update x, g, e
                wgg = self.d2F_dF[id](x, g, g, wgg)
                wge = self.d2F_dF[id](x, g, e, wge)
                wee = self.d2F_dF[id](x, e, e, wee)
                fx, gn = self.dF[id](x, g)
                en = self.dF[id](x, e, return_x=False)
                x, g, e = fx, gn, en
            out[0:1] += self.d2F_dF[0](x, g, g, wgg, d)
            out[1:2] += self.d2F_dF[0](x, g, e, wge, d)
            out[2:3] += self.d2F_dF[0](x, e, e, wee, d)

        _hessian_cascade3(
            self, out, self.data,
            vars["pos"],  grads["pos"],  etas["pos"],
            vars["prb"],  grads["prb"],  etas["prb"],
            vars["proj"], grads["proj"], etas["proj"],
        )
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def compute_step(self, vars, grads, etas, i):
        """One CG step from a single sweep, as Rec.compute_step."""
        Qgg, Bge, Qee = self.allreduce_scalars(*self.hessian3(vars, grads, etas))

        # First iteration is steepest descent: etas is zero, so Bge = Qee = 0
        # and only the ratio needs the special case.  powell_restart floors
        # beta at 0, a valid CG restart -- off by default because beta really
        # is negative on most iterations here, so turning it on changes the
        # ALGORITHM rather than matching the three-sweep path.
        beta = 0.0 if i == self.start_iter or Qee == 0.0 else Bge / Qee
        if getattr(self, 'powell_restart', False):
            beta = max(beta, 0.0)

        # etas <- beta*etas - grads, and the alpha numerator with it.  Must run
        # AFTER the sweep: it overwrites the direction the sweep just read.
        top = 0.0
        for v in self._var_names:
            self.linear_batch(etas[v], grads[v], beta, -1)
            # rho 0 freezes v: its grad and eta are 0, so skip the 0/0
            if self.rho_sq[v] == 0.0:
                continue
            if v == 'pos' or self.rank == 0:      # prb/proj are replicated
                top -= self.redot_batch(grads[v], etas[v]) / self.rho_sq[v]
        top, = self.allreduce_scalars(top)

        bottom = beta * beta * Qee - 2.0 * beta * Bge + Qgg
        scale = abs(beta * beta * Qee) + abs(2.0 * beta * Bge) + abs(Qgg)
        if not bottom > 1e-6 * scale:
            # Concave or flat along eta: top/bottom would be a negative alpha
            # and the update would walk uphill.  top = <-grad, eta> > 0 for any
            # descent direction, so |bottom| keeps the step downhill.
            logger.warning(
                f"iter={i}: non-convex alpha denominator bottom={bottom:.6e} "
                f"from Qgg={Qgg:.6e} Bge={Bge:.6e} Qee={Qee:.6e} beta={beta:.6e}"
                f" -- stepping along |bottom| instead of taking alpha<0")
            bottom = abs(bottom) if bottom != 0.0 else 1e-6 * scale
        return top / bottom

    def gradients(self, vars, grads):
        self.gradients_cascade(vars, grads)
        grads['prb'][:]  = cp.array(self.allreduce(grads['prb'].get()))
        grads['proj'][:] = cp.array(self.allreduce(grads['proj'].get()))

    @timer
    def gradients_cascade(self, vars, grads):
        grads['prb'][:]  = 0
        grads['proj'][:] = 0

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=3)
        def _gradients_cascade(self, gradpos, gradprb, gradproj, d, pos, prb, proj):
            self.cl_shift.coeff_cache_reset()
            x = [prb, proj, pos]
            y = d
            for id in range(len(self.gF)):
                y = self.gF[id](x, y)
            gradprb[:]  += y[0]
            gradproj[:] += y[1]
            gradpos[:]   = y[2]

        _gradients_cascade(
            self, grads['pos'], grads['prb'], grads['proj'],
            self.data, vars['pos'], vars['prb'], vars['proj'],
        )

    ####################### Cascade functions #######################
    # Variables: x = [prb, proj, pos]
    # F3: (prb, proj, pos) → (prb, S_pos(proj))
    # F2: (prb, shifted_proj) → (prb, exp(i·shifted_proj))
    # F1: (prb, exp_proj) → D(prb · exp_proj)
    # F0: ||K|·|² - d||²  (INTENSITY, PSF-blurred; see the F0 block)
    #################################################################

    def apply_F_from(self, x, from_level):
        """Apply F[from_level], F[from_level+1], ..., F[len(F)-1] inside-out, returning
        the partial cascade value at level (from_level-1). Used by gF* methods that need
        to fast-forward x through cascade levels above their own."""
        for k in range(from_level, len(self.F))[::-1]:
            x = self.F[k](x)
        return x

    ####### F0(x0) = 1/n \|g(K|x0|^2, d)\|_2^2
    #
    # The two misfit models of docs/source/pipeline.md, with W = 1: NFP never
    # shifts the object off its own grid, so every detector pixel is in range
    # and there is no detector mask.  d is the measured INTENSITY in both.
    #
    # err is NOT comparable across the two models (amplitude is ~4x smaller
    # with flat-field-normalised data), nor with runs made before intensity.

    # Floor on the model amplitude a = sqrt(K|x|^2) in the amplitude model's two
    # denominators; see the same constant in rec_mpi.Rec.
    _AMP_FLOOR = np.float32(1e-3)

    def _blur(self, x):
        """K x, the one Gaussian on the detector intensity, identity if unset.

        K^T = K (see psf.psf_blur), so this one call serves both directions."""
        return x if self.psf_w is None else psf_blur(x, self.psf_w)

    @staticmethod
    @cp.fuse()
    def _F0_fused(J, d):
        t = J - d
        return t * t

    @staticmethod
    @cp.fuse()
    def _F0_fused_amp(J, d):
        t = cp.sqrt(J) - cp.sqrt(d)
        return t * t

    @staticmethod
    @cp.fuse()
    def _r_fused_amp(J, d, floor):
        a = cp.maximum(cp.sqrt(J), floor)
        return 0.5 * (1.0 - cp.sqrt(d) / a)

    @staticmethod
    @cp.fuse()
    def _c_fused_amp(v, J, d, floor):
        a = cp.maximum(cp.sqrt(J), floor)
        return (0.25 * cp.sqrt(d) / (a * a * a)) * v

    def _pw(self, J, d):
        """g'(J)/2, the pre-blur residual weight: (J - d) for intensity,
        (a - sqrt(d))/(2a) for amplitude."""
        if self.model == 'amplitude':
            return self._r_fused_amp(J, d, self._AMP_FLOOR)
        return J - d

    def _cw(self, v, J, d):
        """g''(J)/2 * v: v itself for intensity, sqrt(d)/(4a^3) * v for
        amplitude."""
        if self.model == 'amplitude':
            return self._c_fused_amp(v, J, d, self._AMP_FLOOR)
        return v

    def _F0_p(self, x, d):
        """p = K[g'(K|x|^2)/2], the pointwise weight both derivatives use."""
        return self._blur(self._pw(self._blur(reprod(x, x)), d))

    def F0(self, x, d):
        J = self._blur(reprod(x, x))
        kern = (self._F0_fused_amp if self.model == 'amplitude'
                else self._F0_fused)
        return 1 / self.data_size * cp.sum(kern(J, d))

    def dF0(self, x, y, d, return_x=False):
        return 4 / self.data_size * redot(self._F0_p(x, d) * x, y)

    @staticmethod
    @cp.fuse()
    def _d2F_dF0_fused(t, p, x, y, z):
        return 2 * t * reprod(x, y) + p * reprod(z, y)

    def d2F_dF0(self, x, y, z, w, d):
        # J is kept live: the amplitude curvature weight needs it as well as p
        J = self._blur(reprod(x, x))
        p = self._blur(self._pw(J, d))
        # the two nested convolutions (K^T = K, so both are the same call)
        t = self._blur(self._cw(self._blur(reprod(x, z)), J, d))
        v = self._d2F_dF0_fused(t, p, x, y, z)
        if w is not None:
            v += p * reprod(x, w)
        return 4 / self.data_size * cp.sum(v)

    @staticmethod
    @cp.fuse()
    def _gF0_fused(x, p, scale):
        return (scale * p) * x

    def gF0(self, x, y):
        """In: x, y = the data d."""
        x = self.apply_F_from(x, 1)
        return self._gF0_fused(x, self._F0_p(x, y),
                               np.float32(4 / self.data_size))

    ####### F1: (prb, exp_proj) → D(prb · exp_proj)
    def F1(self, x):
        x11, x12 = x
        return self.cl_prop.D(x11 * x12, 0)

    def dF1(self, x, y, return_x=True):
        x11, x12 = x
        y11, y12 = y
        y0 = self.cl_prop.D(y11 * x12 + x11 * y12, 0)
        if return_x:
            return self.cl_prop.D(x11 * x12, 0), y0
        return y0

    def d2F_dF1(self, x, y, z, w):
        x11, x12 = x
        y11, y12 = y
        z11, z12 = z
        w11, w12 = w
        if y12 is z12:
            y0 = 2 * y11 * y12
        else:
            y0 = y11 * z12 + z11 * y12
        if w11 is not None:
            y0 = y0 + w11 * x12
        if w12 is not None:
            y0 = y0 + x11 * w12
        return self.cl_prop.D(y0, 0)

    def gF1(self, x, y):
        y0 = y
        x = self.apply_F_from(x, 2)
        x11, x12 = x
        y12 = self.cl_prop.DT(y0, 0)
        y11 = cp.sum(y12 * cp.conj(x12), axis=0)  # sum over theta → (nz, n)
        y12 = y12 * cp.conj(x11)
        return y11, y12

    ####### F2: (prb, shifted_proj) → (prb, exp(i·shifted_proj))
    @staticmethod
    @cp.fuse()
    def _F2_fused(x22):
        return cp.exp(1j * x22)

    def F2(self, x):
        x21, x22 = x
        return x21, self._F2_fused(x22)

    @staticmethod
    @cp.fuse()
    def _dF2_fused(x22, y22):
        e = cp.exp(1j * x22)
        return e, e * 1j * y22

    def dF2(self, x, y, return_x=True):
        x21, x22 = x
        y21, y22 = y
        x12, y12 = self._dF2_fused(x22, y22)
        return ([x21, x12], [y21, y12]) if return_x else [y21, y12]

    @staticmethod
    @cp.fuse()
    def _d2F_dF2_fused(x22, y22, z22, w22):
        e = cp.exp(1j * x22)
        r = e * (-y22 * z22)
        if w22 is not None:
            r = r + e * 1j * w22
        return r

    def d2F_dF2(self, x, y, z, w):
        x21, x22 = x
        y21, y22 = y
        z21, z22 = z
        w21, w22 = w
        return [w21, self._d2F_dF2_fused(x22, y22, z22, w22)]

    @staticmethod
    @cp.fuse()
    def _gF2_fused(x22, y12):
        return (-1j) * y12 * cp.conj(cp.exp(1j * x22))

    def gF2(self, x, y):
        y11, y12 = y
        x = self.apply_F_from(x, 3)
        x21, x22 = x
        y22 = self._gF2_fused(x22, y12)
        return [y11, y22]

    ####### F3: (prb, proj, pos) → (prb, S_pos(proj))
    # coeff(x32) is cached within a chunk, so callers MUST call
    # cl_shift.coeff_cache_reset() at chunk boundaries: id(arr) is reused once
    # an earlier array is GC'd.  m is cl_shift.unit_mag -- NFP never magnifies,
    # and the owned buffer lets ShiftFFT skip its magnification device sync.

    def _tiled_coeff(self, psi, n):
        """Cached coeff(psi) broadcast to [n, ...] for the per-theta shift kernels."""
        return cp.tile(self.cl_shift.coeff_cached(psi)[None], [n, 1, 1])

    def F3(self, x):
        x31, x32, x33 = x
        n = len(x33)
        c = self._tiled_coeff(x32, n)
        m = self.cl_shift.unit_mag(n)
        return x31, self.cl_shift.curlySc(c, x33, m)

    def dF3(self, x, y, return_x=True):
        x31, x32, x33 = x
        y31, y32, y33 = y
        n  = len(x33)
        c  = self._tiled_coeff(x32, n)
        c1 = self._tiled_coeff(y32, n)
        m = self.cl_shift.unit_mag(n)
        y22 = self.cl_shift.dcurlySc(c, x33, m, c1, y33)
        if return_x:
            x22 = self.cl_shift.curlySc(c, x33, m)
            return [x31, x22], [y31, y22]
        return [y31, y22]

    def d2F_dF3(self, x, y, z, w):
        x31, x32, x33 = x
        y31, y32, y33 = y
        z31, z32, z33 = z
        w31, w32, w33 = w
        n  = len(x33)
        c  = self._tiled_coeff(x32, n)
        cy = self._tiled_coeff(y32, n)
        cz = self._tiled_coeff(z32, n)
        m = self.cl_shift.unit_mag(n)
        # Coefficients passed CROSSED -- c_z against dr_y and c_y against
        # dr_z -- because the fused kernel contracts each coefficient with the
        # shift in its own slot.  See the slot-pairing note in
        # Shift.d2curlySc; same as Rec.d2F_dF3 in rec_mpi.py.
        y22 = self.cl_shift.d2curlySc(c, x33, m, cz, y33, cy, z33)
        if w32 is not None:
            cw = self._tiled_coeff(w32, n)
            y22 = y22 + self.cl_shift.dcurlySc(c, x33, m, cw, w33)
        return [w31, y22]

    def gF3(self, x, y):
        y21, y22 = y
        x = self.apply_F_from(x, 4)
        x31, x32, x33 = x
        n = len(x33)
        c = self._tiled_coeff(x32, n)
        m = self.cl_shift.unit_mag(n)
        Deltapsi, y33 = self.cl_shift.dcurlySadjc(c, x33, m, y22)
        y32 = cp.zeros([self.nzobj, self.nobj], dtype='complex64')
        y32[:] = cp.sum(Deltapsi, axis=0)
        y32[:] = self.cl_shift.coeff(y32)
        return [y21, y32, y33]

    @timer
    def min(self, prb, proj, pos):
        out = cp.zeros(1, dtype="float32")

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _min(self, out, pos, data, prb, proj):
            self.cl_shift.coeff_cache_reset()
            x = [prb, proj, pos]
            y = self.apply_F_from(x, 1)
            out[:] += self.F0(y, data)

        _min(self, out, pos, self.data, prb, proj)
        return float(self.allreduce(np.array([out[0].get()], dtype='float32'))[0])

    def vis_debug(self, vars, i, writer=None):
        if not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return
        if writer is not None:
            if i > self.start_iter:
                writer.write_checkpoint(vars, i)
            if self.rank == 0 and hasattr(self, 'path_out') and self.path_out:
                tiff_dir  = os.path.join(self.path_out, 'checkpoints_tiff')
                tiff_path = os.path.join(tiff_dir, f'checkpoint_{i:04}_proj_re.tiff')
                tifffile.imwrite(tiff_path, cp.asnumpy(vars['proj'].real))
                logger.info(f"NFP: proj_re TIFF saved → {tiff_path}")
        elif self.rank == 0:
            if hasattr(self, 'path_out'):
                tiff_dir = os.path.join(self.path_out, 'checkpoints_tiff')
                logger.info(f"Saving iter {i}: proj, prb to {tiff_dir}")
                write_tiff(vars['proj'].real,     f'{tiff_dir}/proj{i:04}')
                write_tiff(cp.angle(vars['prb']), f'{tiff_dir}/prb{i:04}')
                np.save(f'{tiff_dir}/prb{i:04}.npy', vars['prb'].get())
            else:
                mshow(vars['proj'].real, True)
                mshow_polar(vars['prb'], True)
                mshow_pos(vars['pos'] - self.pos_init, True)

    def error_debug(self, vars, i):
        """i=-1 is the initial-state call from BH (before the loop) and is always logged
        regardless of error_step."""
        if i != -1 and not (i % self.error_step == 0 and self.error_step != -1):
            return
        err = self.min(vars['prb'], vars['proj'], vars['pos'])

        # Gather position errors from all ranks to rank 0
        pos_err = (vars['pos'] - self.pos_init).get()   # [local_ntheta, 2]
        all_pos_err = self.cl_mpi.comm.gather(pos_err, root=0)

        if self.rank == 0:
            if i == -1:
                logger.warning(f"Initial {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, 0]
            else:
                ittime = time.time() - self.time_start
                logger.warning(f"iter={i}: {ittime:.4f}sec {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, ittime]
            pos_err_all = np.concatenate(all_pos_err, axis=0)
            logger.warning(f"  pos err y: {np.array2string(pos_err_all[:, 0], precision=4, separator=', ')}")
            logger.warning(f"  pos err x: {np.array2string(pos_err_all[:, 1], precision=4, separator=', ')}")
            self.time_start = time.time()
            if hasattr(self, 'path_out'):
                name = f"{self.path_out}/conv_nfp.csv"
                os.makedirs(os.path.dirname(name), exist_ok=True)
                self.table.to_csv(name, index=False)

    def gen_data(self, vars, out):
        """Generate synthetic data.

        Writes INTENSITY, K|psi|^2 -- the same quantity F0 compares against,
        blur included, so a test against it is not vacuous.  (It wrote the
        amplitude, and was called gen_sqrt_data, while the misfit was on
        amplitudes.)"""
        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _gen_data(self, out, pos, prb, proj):
            self.cl_shift.coeff_cache_reset()
            x = [prb, proj, pos]
            y = self.apply_F_from(x, 1)
            out[:] = self._blur(reprod(y, y))
        _gen_data(self, out, vars['pos'], vars['prb'], vars['proj'])
