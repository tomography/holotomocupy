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
from .utils import (make_pinned, mshow, mshow_polar, mshow_pos,
                    reprod, timer, write_tiff, log_params, apply_args)
from .mpi_functions import MPIClass
from . import rho_search
from . import data_mask
from .extra_terms import PrbfitTerm, Laplacian2DTerm
from .solver_core import CascadeLevels, BHBase, cg_beta, cg_alpha
from .data_check import report_data
from .logger_config import logger
from .conv2d_cufftdx import precompile as cufftdx_precompile

np.set_printoptions(legacy="1.25")
warnings.filterwarnings("ignore", message=".*peer.*")
cupy.fft.config.get_plan_cache().set_size(0)  # dont waste GPU memory


class RecNFP(CascadeLevels, BHBase):
    """Near-field ptychography reconstruction (MPI-parallel over theta).

    Forward model:
        x0 = F1(F2(F3(prb, proj, pos)))
           = D( prb * exp(i * S_pos(proj)) )

    Variables: prb (nz×n, complex), proj (nzobj×nobj, complex), pos (ntheta×2)
    Parallelisation: theta distributed across MPI ranks; prb/proj replicated.
    """

    # Variables driven by the BH loop. A subclass with extra variables can
    # override this and inherit BH unchanged.
    _var_names = ("prb", "proj", "pos")
    _dist_idx = 0       # one propagation distance

    def __init__(self, args):

        apply_args(self, args, shift_type='fft', estimate_rho=False,
                   rho_estimate_niter=16, rho_trial_error_step=-1,
                   mask_oob=True, mask_oob_margin=2.0, detector_mask=None,
                   pos_start_iter=0,
                   lam_prbfit=0.0, nprb=0, lam_laplacian=0.0)

        # Probe window nprb >= n (0 = the original model); the object grid must
        # hold it plus the shifts.
        self._check_nprb(self.nzobj, self.nobj)

        # cascade: F0 ◦ F1 ◦ F2 ◦ F3
        self.F      = [self.F0,      self.F1,      self.F2,      self.F3]
        self.gF     = [self.gF0,     self.gF1,     self.gF2,     self.gF3]
        self.dF     = [self.dF0,     self.dF1,     self.dF2,     self.dF3]
        self.d2F_dF = [self.d2F_dF0, self.d2F_dF1, self.d2F_dF2, self.d2F_dF3]

        multiplier   = 4
        float_item   = np.dtype("float32").itemsize
        complex_item = np.dtype("complex64").itemsize
        # double-buffered data chunks (dominant) + overhead for other proper arrays
        nbytes = int(multiplier * self.nchunk * (self.nz * self.n * float_item + self.nobj * self.nobj * complex_item
                                                 + self.nprb * self.nprb * complex_item))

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

        self._init_misfit(args)

        self.cl_chunking = Chunking(nbytes, self.nchunk)
        # cuFFTDx JIT compile: rank 0 builds the .so, then all ranks proceed
        if self.rank == 0:
            cufftdx_precompile(2 * self.nprb, 2 * self.nprb)
        self.cl_mpi.comm.Barrier()
        self.cl_prop     = Propagation(self.nprb, self.nprb, self.nchunk, 1, wavelength, voxelsize,
                                       np.array([distance]))
        # nchunk builds the cuFFT plans up front.  The global plan cache is off
        # (set_size(0) above), so without it ShiftFFT re-plans on every call.
        if self.shift_type == 'fft':
            self.cl_shift = ShiftFFT(self.nprb, self.nobj, self.nprb, self.nzobj, self.nchunk)
        elif self.shift_type == 'cubic':
            self.cl_shift = Shift(self.nprb, self.nobj, self.nprb, self.nzobj, self.nchunk)
        else:
            raise ValueError(f"shift_type must be 'cubic' or 'fft', got {self.shift_type!r}")

        # Probe-fit to the flat, as in Rec: K|D.prb|^2 -> ref^2.  The caller
        # fills self.ref (an intensity, on the data's scale) before BH.
        if self.lam_prbfit > 0:
            self.cl_prb_term = PrbfitTerm(self.lam_prbfit, self.nz * self.n, 1,
                                          self.nz, self.n, self.cl_prop,
                                          psf_w=self.psf_w, model=self.model,
                                          crop=self._crop_det, pad=self._pad_det)
            self.ref = self.cl_prb_term.ref
            self.ref[:] = 1

        # Laplacian prior on proj: damps the near-Nyquist components the data
        # barely determine (nprb > n leaks them off the detector).
        if self.lam_laplacian > 0:
            self.cl_lap2d = Laplacian2DTerm(self.lam_laplacian, self.nzobj * self.nobj)

        self.alloc_arrays()

        self.table = pd.DataFrame(columns=["iter", "err", "time"])

        self.data_size = self.ntheta * self.nz * self.n
        self.prb_size  = self.nz * self.n       # the detector window, not nprb^2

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
            'prb':  cp.empty([self.nprb, self.nprb],   dtype='complex64'),
            'proj': cp.zeros([self.nzobj, self.nobj],  dtype='complex64'),
            'pos':  cp.zeros([self.local_ntheta, 2],   dtype='float32'),
        }
        self.data = make_pinned([self.local_ntheta, self.nz, self.n], dtype='float32')
        # Out-of-grid detector mask, filled in precalc: [..., :nz]
        # are the row factors, [..., nz:] the column factors, weight = their
        # outer product.  All ones until then.
        self.mask_1d, self.mask_box = data_mask.alloc(
            1, self.local_ntheta, self.nz, self.n)
        self._clear_mask()
        self.grads, self.etas = {}, {}
        for ge in self.grads, self.etas:
            ge['prb']  = cp.zeros([self.nprb, self.nprb],  dtype='complex64')
            ge['proj'] = cp.zeros([self.nzobj, self.nobj], dtype='complex64')
            ge['pos']  = cp.zeros([self.local_ntheta, 2],  dtype='float32')

    def BH(self, writer=None):
        vars  = self.vars
        grads = self.grads
        etas  = self.etas

        if getattr(self, 'inspect_data', True):
            report_data(self.data, self.cl_mpi.comm,
                        getattr(self, 'data_outlier_k', 5.0),
                        getattr(self, 'data_pixel_k', 8.0))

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

    def precalc(self, vars):
        """One-time setup at the start of BH: snapshot the initial positions and
        drop the detector pixels whose shifted footprint leaves the nzobj x nobj
        object grid (see data_mask)."""
        self.pos_init = vars['pos'].copy()
        data_mask.setup(self, np.ones((1, self.local_ntheta, 2)),
                        vars['pos'][None], self.nobj)

    def compute_gradient(self, vars, grads):
        """Gradients + per-variable rho_sq scaling (NFP variant: scaling lives in BH,
        not inside gF cascade, unlike rec_mpi.py)."""
        with nvtx.annotate("gradients"):
            self.gradients(vars, grads)
        for v in self._var_names:
            self.mulc_batch(grads[v], grads[v], self.rho_sq[v])

    def hessian3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)} from ONE cascade sweep.

        The three bilinear forms the step needs, instead of three separate
        `hessian` calls.  The x-chain -- which streams the data and the three
        proj/prb chunks and is essentially all of the cost -- is advanced once
        and shared.  The probe-fit term (lam_prbfit) is added on rank 0.
        """
        hgg, hge, hee = self.hessian_cascade3(vars, grads, etas)
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):   # prb is replicated
            pgg, pge, pee = self.cl_prb_term.hessian3(
                vars['prb'][None], grads['prb'][None], etas['prb'][None])
            hgg, hge, hee = hgg + float(pgg), hge + float(pge), hee + float(pee)
        if self.rank == 0 and hasattr(self, 'cl_lap2d'):      # proj is replicated
            lgg, lge, lee = self.cl_lap2d.hessian3(vars['proj'], grads['proj'], etas['proj'])
            hgg, hge, hee = hgg + lgg, hge + lge, hee + lee
        return hgg, hge, hee

    @timer
    def hessian_cascade3(self, vars, grads, etas):
        out = cp.zeros(3, dtype="float32")
        # Chunking treats a non-proper output by its axis-0 length, so 3 must
        # not be the chunk's theta count.
        assert self.local_ntheta != 3, "local_ntheta==3 aliases the accumulator"

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _hessian_cascade3(
            self, out, d, m,
            x2, g2, e2,   # pos  -- proper (theta-distributed)
            x0, g0, e0,   # prb  -- non-proper gpu
            x1, g1, e1,   # proj -- non-proper gpu
        ):
            self.cl_shift.coeff_cache_reset()
            self._set_mask(m)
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
            self, out, self.data, self.mask_1d[0],
            vars["pos"],  grads["pos"],  etas["pos"],
            vars["prb"],  grads["prb"],  etas["prb"],
            vars["proj"], grads["proj"], etas["proj"],
        )
        self._clear_mask()
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def compute_step(self, vars, grads, etas, i):
        """One CG step from a single sweep, as Rec.compute_step."""
        Qgg, Bge, Qee = self.allreduce_scalars(*self.hessian3(vars, grads, etas))

        beta = cg_beta(Bge, Qee, i == self.start_iter)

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

        alpha, bottom = cg_alpha(top, beta, Qgg, Bge, Qee, i)
        return alpha, top, bottom

    def gradients(self, vars, grads):
        self.gradients_cascade(vars, grads)
        grads['prb'][:]  = cp.array(self.allreduce(grads['prb'].get()))
        grads['proj'][:] = cp.array(self.allreduce(grads['proj'].get()))
        if hasattr(self, 'cl_prb_term'):
            # replicated on every rank, so no allreduce; unscaled, because the
            # caller multiplies by rho_sq afterwards
            self.cl_prb_term.gradient(grads['prb'][None], vars['prb'][None], 1.0)
        if hasattr(self, 'cl_lap2d'):
            self.cl_lap2d.gradient(grads['proj'], vars['proj'])

    @timer
    def gradients_cascade(self, vars, grads):
        grads['prb'][:]  = 0
        grads['proj'][:] = 0

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=3)
        def _gradients_cascade(self, gradpos, gradprb, gradproj, d, m, pos, prb, proj):
            self.cl_shift.coeff_cache_reset()
            self._set_mask(m)
            x = [prb, proj, pos]
            y = d
            for id in range(len(self.gF)):
                y = self.gF[id](x, y)
            gradprb[:]  += y[0]
            gradproj[:] += y[1]
            gradpos[:]   = y[2]

        _gradients_cascade(
            self, grads['pos'], grads['prb'], grads['proj'],
            self.data, self.mask_1d[0], vars['pos'], vars['prb'], vars['proj'],
        )
        self._clear_mask()

    ####################### Cascade functions #######################
    # Variables: x = [prb, proj, pos]
    # F3: (prb, proj, pos) → (prb, S_pos(proj))
    # F2: (prb, shifted_proj) → (prb, exp(i·shifted_proj))
    # F1: (prb, exp_proj) → D(prb · exp_proj)
    # F0: misfit g(K|·|², d), PSF-blurred (CascadeLevels in solver_core)
    #################################################################

    def apply_F_from(self, x, from_level):
        """Apply F[from_level], F[from_level+1], ..., F[len(F)-1] inside-out, returning
        the partial cascade value at level (from_level-1). Used by gF* methods that need
        to fast-forward x through cascade levels above their own."""
        for k in range(from_level, len(self.F))[::-1]:
            x = self.F[k](x)
        return x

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
        def _min(self, out, pos, data, m, prb, proj):
            self.cl_shift.coeff_cache_reset()
            self._set_mask(m)
            x = [prb, proj, pos]
            y = self.apply_F_from(x, 1)
            out[:] += self.F0(y, data)

        _min(self, out, pos, self.data, self.mask_1d[0], prb, proj)
        self._clear_mask()
        e = out[0]
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            e = e + self.cl_prb_term.energy_local(prb[None])
        if self.rank == 0 and hasattr(self, 'cl_lap2d'):
            e = e + self.cl_lap2d.energy(cp.asarray(proj))
        return float(self.allreduce(np.array([e.get()], dtype='float32'))[0])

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
        """Synthetic data: the intensity K|psi|^2 that F0 compares against."""
        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _gen_data(self, out, pos, prb, proj):
            self.cl_shift.coeff_cache_reset()
            x = [prb, proj, pos]
            y = self.apply_F_from(x, 1)
            out[:] = self._blur(reprod(y, y))
        _gen_data(self, out, vars['pos'], vars['prb'], vars['proj'])
