import numpy as np
import cupy as cp
import os
import time
import warnings
import pandas as pd
import nvtx
import cupy.fft

from .tomo import Tomo
from . import data_mask
from . import rho_search
from . import shrink
from .propagation import Propagation
from .shift import Shift
from .shift_fft import ShiftFFT
from .chunking import Chunking
from .extra_terms import LaplacianTerm, PrbfitTerm
from .utils import make_pinned, mshow_approx, redot, reprod, timer, log_params
from .psf import psf_taps as _psf_taps, psf_blur as _psf_blur
from .mpi_functions import MPIClass
from .logger_config import logger
from .conv2d_cufftdx import precompile as cufftdx_precompile

np.set_printoptions(legacy="1.25")
warnings.filterwarnings("ignore", message=".*peer.*")
cupy.fft.config.get_plan_cache().set_size(0) # dont waste GPU memory

class Rec:
    def __init__(self, args):

        # copy args to elements of the class
        for key, value in vars(args).items():
            setattr(self, key, value)

        if len(args.rho) != 4:
            raise ValueError(
                f"rho must have 4 entries [obj, prb, pos, tp]; got {list(args.rho)}. "
                f"Use 0 for tp to freeze shrinkage at its initial fit.")

        # list of functionals, gradients, differentials, and second-order differentials
        self.F = [self.F0, self.F1, self.F2, self.F3, self.F4]
        self.gF = [self.gF0, self.gF1, self.gF2, self.gF3, self.gF4]
        self.dF = [self.dF0, self.dF1, self.dF2, self.dF3, self.dF4]
        self.d2F_dF = [self.d2F_dF0, self.d2F_dF1, self.d2F_dF2, self.d2F_dF3, self.d2F_dF4]

        # `nobj` is always the OBJECT width; `ndobj` is the projection/psi
        # width, what R writes onto and what the cascade below fwd_tomo sees.
        # At tomo_upsample = 1 they are equal and nothing changes; above it
        # the object sits on a coarser x/y grid while the projection plane's
        # FOV, sampling and centre convention are untouched, so pos,
        # rotation_center_shift, eff_demag, the probe and Propagation all keep
        # their meaning.  EVEN is required by Tomo, whose +-1 fftshift arrays
        # and nfreq/2 frequency origin both assume it.
        if self.nobj % 2:
            raise ValueError(f"nobj must be even, got {self.nobj}")
        # dr1 implies detector pitch 1.5; init is pitch 1.
        self.tomo_method = getattr(args, 'tomo_method', 'init')
        self.tomo_upsample = 1.5 if self.tomo_method == 'dr1' else 1.0
        if self.tomo_upsample == 1.5:
            if self.nobj % 4:
                raise ValueError(f"nobj must be a multiple of 4 with tomo_method=dr1 "
                                 f"(ndobj = 1.5*nobj must be even), got {self.nobj}")
            self.ndobj = self.nobj * 3 // 2
        else:
            self.ndobj = self.nobj

        # Distances handled per theta chunk (one proj upload serves them all);
        # config ndistchunk, 0 = all.
        nd = int(getattr(self, 'ndistchunk', 0) or 0)
        self.ndistchunk = min(nd, self.ndist) if nd > 0 else self.ndist
        self.dist_groups = [(k0, min(k0 + self.ndistchunk, self.ndist))
                            for k0 in range(0, self.ndist, self.ndistchunk)]
        nbytes = self._chunking_pool_bytes()

        ### multinode processing
        self.cl_mpi = MPIClass(args.comm, self.nzobj, self.ntheta, self.ndobj, 'complex64')
        self.local_nzobj = self.cl_mpi.local_nzobj
        self.local_ntheta = self.cl_mpi.local_ntheta
        self.rank      = self.cl_mpi.rank
        self.st_obj    = self.cl_mpi.st_obj
        self.end_obj   = self.cl_mpi.end_obj
        self.st_theta  = self.cl_mpi.st_theta
        self.end_theta = self.cl_mpi.end_theta
        # Chunking treats any array with shape[0] == local_ntheta as theta-chunked,
        # so the [nd, nz, n] probe bundle of a distance group must not match it.
        if any(k1 - k0 == self.local_ntheta for k0, k1 in self.dist_groups):
            raise ValueError(f"ndistchunk={self.ndistchunk} gives a distance group of "
                             f"size local_ntheta={self.local_ntheta}; pick another ndistchunk")
        if self.rank == 0:
            logger.warning(
                f"tomo geometry: obj [{self.nzobj}, {self.nobj}, {self.nobj}] "
                f"-> proj [{self.ntheta}, {self.nzobj}, {self.ndobj}]  "
                f"(tomo_upsample={self.tomo_upsample}, voxel z:x = 1:{self.tomo_upsample})")
            if self.tomo_upsample != 1.0 and self.lam_laplacian > 0:
                logger.warning(
                    f"tomo_upsample={self.tomo_upsample} with lam_laplacian="
                    f"{self.lam_laplacian:g}: LaplacianTerm's 3-D stencil "
                    f"assumes isotropic voxels, so it penalises z gradients "
                    f"{self.tomo_upsample**2}x too strongly relative to x/y.")

        # X-ray propagation and magnification parameters for classes
        wavelength = 1.24e-09 / self.energy
        z2 = self.focustodetectordistance - self.z1
        magnifications = self.focustodetectordistance / self.z1
        norm_magnifications = magnifications / magnifications[0]
        distance = (self.z1 * z2) / self.focustodetectordistance * norm_magnifications**2
        voxelsize = self.detector_pixelsize / magnifications[0]
        derived = dict(
            wavelength=wavelength, z2=z2, magnifications=magnifications,
            norm_magnifications=norm_magnifications, distance=distance,
            voxelsize=voxelsize,
            fresnel_number=voxelsize**2 / (wavelength * distance))

        # Variable scalings. args.rho are the initial values, used as-is unless
        # args.estimate_rho asks for a coordinate search first (rho_search).
        # rho[3] == 0 freezes tp, i.e. keeps shrinkage at its initial fit.
        self.rho    = list(args.rho)
        self.rho_sq = {'obj': self.rho[0]**2, 'prb': self.rho[1]**2,
                       'pos': self.rho[2]**2, 'tp':  self.rho[3]**2}
        if not hasattr(self, 'estimate_rho'):
            self.estimate_rho = False
        if not hasattr(self, 'rho_estimate_niter'):
            self.rho_estimate_niter = 16
        # Iteration at which positions start moving; see iterate.
        if not hasattr(self, 'pos_start_iter'):
            self.pos_start_iter = 0


        # cuFFTDx JIT compile: rank 0 builds the .so, then all ranks proceed
        if self.rank == 0:
            cufftdx_precompile(2 * self.nz, 2 * self.n)
        self.cl_mpi.comm.Barrier()

        # sizes for normalization
        self.data_size = self.ntheta * self.ndist * self.nz * self.n
        self.prb_size  = self.ndist * self.nz * self.n
        self.obj_size  = self.nzobj * self.nobj**2
        # normalization constant to address work with normal operators
        self.norm_const = np.float32(np.sqrt(self.nobj / self.ntheta))
        self.norm_magnifications = norm_magnifications

        # create classes (one GPU per MPI rank via CUDA_VISIBLE_DEVICES)
        self.cl_chunking = Chunking(nbytes, self.nchunk)
        self.cl_tomo  = Tomo(self.nobj, self.nchunk, self.theta, self.mask,
                             method=self.tomo_method)
        logger.warning(
            f"tomo operator: method={self.cl_tomo.method}, E={self.cl_tomo.E}, "
            f"nfreq={self.cl_tomo.nfreq}, nd={self.cl_tomo.nd}, "
            f"pitch={self.cl_tomo.nd / self.cl_tomo.n:g}")
        self.cl_prop  = Propagation(self.n, self.nz, self.nchunk, self.ndist, wavelength, voxelsize, distance)
        shift_type = getattr(args, 'shift_type', 'cubic')
        self.shift_type = shift_type
        if shift_type == 'fft':
            self.cl_shift = ShiftFFT(self.n, self.ndobj, self.nz, self.nzobj, self.nchunk)
        elif shift_type == 'cubic':
            self.cl_shift = Shift(self.n, self.ndobj, self.nz, self.nzobj, self.nchunk)
        else:
            raise ValueError(f"shift_type must be 'cubic' or 'fft', got {shift_type!r}")
        if self.lam_laplacian > 0:
            self.cl_lap_term = LaplacianTerm(self.lam_laplacian, self.obj_size,
                                             self.local_nzobj, self.nobj,
                                             self.cl_mpi, self.cl_chunking.gpu_batch,
                                             grad_pad=getattr(self, 'alloc_mode', 'full') != 'gen')
        # Detector PSF: ONE Gaussian on the detector intensity (see the F0
        # block), the same at every distance.  An absent key gives sigma = 0,
        # psf_w is then None and F0 takes its original fast path.
        # MUST come before PrbfitTerm: the probe-fit term takes the same taps.
        self.psf_sigma, self.psf_w = _psf_taps(getattr(args, 'psf_sigma', 0.0))
        if self.psf_w is not None and self.rank == 0:
            logger.info(
                f"PSF: one Gaussian on the detector intensity, "
                f"sigma={self.psf_sigma:g} binned det.px ({self.psf_w.size} "
                f"taps), the same at every distance")

        # Data-misfit model (see the F0 block).  An absent key gives
        # 'intensity', so a caller that predates the knob is unaffected.
        self.model = getattr(args, 'model', 'intensity')
        if self.model not in ('intensity', 'amplitude'):
            raise ValueError(f"model must be 'intensity' or 'amplitude', "
                             f"got {self.model!r}")
        if self.model != 'intensity' and self.rank == 0:
            logger.info(
                "misfit model: AMPLITUDE, 1/N sum W (sqrt(K|psi|^2) - sqrt(d))^2"
                " -- err is ~4x smaller than under the intensity model and the"
                " two are NOT comparable.  lam_laplacian should be ~4x smaller"
                " here for the same relative weight; lam_prbfit should NOT be,"
                " PrbfitTerm follows this knob and rescales with F0.")

        if self.lam_prbfit > 0:
            # Same K as F0.  The measured flat `ref` came off the same detector
            # through the same partially coherent beam as the data, so the model
            # for it is K|D.prb|^2, not |D.prb|^2 -- blurring one side of the
            # misfit and not the other would make the probe absorb the PSF.
            self.cl_prb_term = PrbfitTerm(self.lam_prbfit, self.prb_size,
                                          self.ndist, self.nz, self.n, self.cl_prop,
                                          psf_w=self.psf_w, model=self.model)

        self.alloc_arrays()
       
        # fast refs
        self.gpu_batch = self.cl_chunking.gpu_batch
        self.redot_batch = self.cl_chunking.redot_batch
        self.linear_batch = self.cl_chunking.linear_batch
        self.linear_redot_batch = self.cl_chunking.linear_redot_batch
        self.mulc_batch = self.cl_chunking.mulc_batch
        self.redist = self.cl_mpi.redist
        self.allreduce  = self.cl_mpi.allreduce
        self.allreduce2 = self.cl_mpi.allreduce2
        self.allreduce_scalars = self.cl_mpi.allreduce_scalars
        
        # save convergence results
        self.table = pd.DataFrame(columns=["iter", "err", "time"])

        # apply_F_from memoization (per-chunk scope; reset in every cascade kernel)
        self._apply_F_cache  = {}
        # read-only zero slabs for the d2F_dF3 fallback branches, keyed by shape
        self._zero_buf_cache = {}

        if self.rank == 0:
            derived.update(
                mpi_ranks=self.cl_mpi.size, local_ntheta=self.local_ntheta,
                local_nzobj=self.local_nzobj, ndistchunk=self.ndistchunk,
                gpu_batch=self.gpu_batch,
                shift_type=self.shift_type, model=self.model,
                psf_sigma=self.psf_sigma, rho_sq=self.rho_sq,
                estimate_rho=self.estimate_rho,
                rho_estimate_niter=self.rho_estimate_niter,
                norm_const=self.norm_const)
            log_params("Rec parameters", vars(args), derived)

    def _chunking_pool_bytes(self):
        """Size of the single GPU block Chunking carves its buffers from: the
        largest @gpu_batch call site, double-buffered, plus 10%.  A new call
        site bigger than these must be added here."""
        c64, f32 = 8, 4
        obj_slab = self.nobj * self.nobj * c64                    # one z-slab of obj
        obj  = self.nchunk * obj_slab
        proj = self.nchunk * self.nzobj * self.ndobj * c64
        det  = self.nchunk * self.nz * self.n * f32               # one detector chunk
        # per distance: data + 3 pos [nchunk, 2] + mask [nchunk, nz+n]
        dist = det + 3 * self.nchunk * 2 * f32 + self.nchunk * (self.nz + self.n) * f32
        sizes = [
            # cascade (hessian/gradient kernels): 3 proj, t, the distance group,
            # and F0's 7 detector temporaries (dF0 peak, tests/psf/bench_f0_mem.py)
            3 * proj + self.nchunk * f32 + self.ndistchunk * dist + 7 * det,
            3 * obj,                                              # linear_batch on obj
            # fwd/adj_tomo: proj_tmp is chunked on z, so a chunk holds every angle
            self.nchunk * self.ntheta * self.ndobj * c64 + obj,
        ]
        if self.lam_laplacian > 0:
            sizes += [3 * obj + 4 * obj_slab,                     # gradient_laplacian
                      2 * obj + 8 * obj_slab]                     # laplacian hessian3
        return int(2.1 * max(sizes))

    def alloc_arrays(self):
        """Allocate all pinned CPU and CuPy GPU buffers used during reconstruction.

        args.alloc_mode = 'gen' (gen_data.py) skips the gradient and
        conjugate-direction buffers entirely: generation only ever touches
        vars / data / proj_tmp.  Allocating grads/etas and clearing the dicts
        afterwards still peaks at 3 obj-slabs + 3 proj-slabs of pinned memory,
        two thirds of which is never used -- at bin 1 that peak is 4.2 TiB
        against 1.8 TiB for what generation actually needs.  'full' (default)
        allocates everything, so reconstruction is unaffected.
        """
        gen = getattr(self, 'alloc_mode', 'full') == 'gen'
        prb_shape = [self.ndist, self.nz, self.n]
        obj_shape = [self.local_nzobj, self.nobj, self.nobj]
        # vars/etas/grads['obj'] alias the padded scratch owned by cl_lap_term when
        # the Laplacian term is active; otherwise plain obj-shape buffers. All
        # three carry ghost rows so a single chunked pass can differentiate any
        # of them (LaplacianTerm.hessian3).
        if hasattr(self, 'cl_lap_term'):
            obj_buf   = self.cl_lap_term.obj_view
            etas_obj  = self.cl_lap_term.etas_view
            grads_obj = self.cl_lap_term.grads_view
        else:
            obj_buf  = make_pinned(obj_shape, dtype='complex64'); obj_buf[:]  = 0
            # etas/grads['obj'] are gradient-side buffers: not allocated in gen mode.
            etas_obj  = None if gen else make_pinned(obj_shape, dtype='complex64')
            grads_obj = None if gen else make_pinned(obj_shape, dtype='complex64')
            for b in (etas_obj, grads_obj):
                if b is not None:
                    b[:] = 0

        # prb / pos are pinned CPU (uploaded once per gpu_batch call). grads['prb']
        # stays on GPU: the chunking machinery only accepts cp.ndarray for
        # non-proper outputs.
        self.vars = {
            'obj':  obj_buf,
            'pos':  make_pinned([self.ndist, self.local_ntheta, 2],         dtype='float32'),
            'prb':  make_pinned(prb_shape,                                 dtype='complex64'),
            'proj': make_pinned([self.local_ntheta, self.nzobj, self.ndobj], dtype='complex64'),
            # Linear shrinkage model, shrink(t) = A*t + B with t = theta_idx/(ntheta-1):
            # tp[dist, 0, axis] = A, tp[dist, 1, axis] = B, axis 0 = y, 1 = x.
            # GLOBAL (identical on every rank, like prb) and tiny, so it lives on
            # the GPU and skips the chunking machinery in linear_batch entirely.
            'tp':   cp.zeros([self.ndist, 2, 2], dtype='float32'),
        }
        # measurement data; ref is owned by cl_prb_term — aliased here for back-compat
        # so external code (readers, gen_sqrt_ref out-arg) can keep using cl.ref.
        self.data = make_pinned([self.ndist, self.local_ntheta, self.nz, self.n], dtype='float32')
        if hasattr(self, 'cl_prb_term'):
            self.ref = self.cl_prb_term.ref
        else:
            self.ref = cp.empty([self.ndist, self.nz, self.n], dtype='float32')
        # gradient and conjugate-direction buffers (reconstruction only)
        self.grads, self.etas = {}, {}
        if not gen:
            for ge in self.grads, self.etas:
                ge["pos"]  = make_pinned([self.ndist, self.local_ntheta, 2], dtype='float32')
                ge["proj"] = make_pinned([self.local_ntheta, self.nzobj, self.ndobj], dtype='complex64')
            # vars/grads/etas['prb'] all pinned. gradients_cascade uses a small per-k GPU
            # staging buffer to accumulate y[0]*rho_sq across theta chunks for one dist,
            # then D2H's the slot to grads['prb'][k] after each k's @gpu_batch.
            self.grads["prb"] = make_pinned(prb_shape, dtype='complex64')
            self.etas["prb"]  = make_pinned(prb_shape, dtype='complex64')
            # tp mirrors prb: global, so its gradient is allreduced and only rank 0
            # contributes it to the line-search sums.
            self.grads["tp"]  = cp.zeros([self.ndist, 2, 2], dtype='float32')
            self.etas["tp"]   = cp.zeros([self.ndist, 2, 2], dtype='float32')
            self.etas["obj"]  = etas_obj
            self.grads["obj"] = grads_obj
            # etas must start at exactly zero, not at whatever the pinned pool
            # handed back: the first CG step is eta <- 0*eta - grad, and 0*NaN is NaN.
            for k, v in self.etas.items():
                if k != "obj":      # obj is zeroed at allocation above
                    v[:] = 0
        self.proj_tmp    = make_pinned([self.ntheta, self.local_nzobj, self.ndobj], dtype='complex64')

        # Shrinkage as read from /exchange/shrink (the fit target of
        # setup_shrink) and the demagnification it implies, per axis
        # ([...,0] = y, [...,1] = x). eff_demag is a diagnostic / data-mask input
        # only: inside the cascade F4 produces demag differentiably from vars['tp'].
        self.shrink_nd = cp.zeros((self.ndist, self.local_ntheta, 2), dtype='float32')
        self.eff_demag = cp.zeros((self.ndist, self.local_ntheta, 2), dtype='float32')

        # [local_ntheta, 1]: a theta-chunked cascade input for F4
        self.t_local = cp.asarray(
            shrink.t_grid(self.ntheta)[self.st_theta:self.end_theta].reshape(-1, 1))
        # [ndist, 2] = (y, x), not [ndist]: demag = (1+shrink)/nm.  Per-axis
        # HERE rather than at the five F4/dF4/d2F_dF4/gF4/setup_shrink
        # sites, so the forward operator, both derivatives and the adjoint
        # cannot disagree.
        _nm = np.repeat(np.asarray(self.norm_magnifications,
                                   dtype='float32')[:, None], 2, axis=1)
        self.norm_magnifications_gpu = cp.asarray(_nm, dtype='float32')

        # Out-of-grid detector mask, filled by setup_mask in precalc.
        # Axis-separable per (dist, angle) -- [..., :nz] rows, [..., nz:]
        # columns, weight = their outer product -- because a dense mask would
        # cost ~30 GB.  All-ones here, so skipping precalc leaves it unmasked.
        self.mask_1d = make_pinned([self.ndist, self.local_ntheta, self.nz + self.n],
                                   dtype='float32')
        self.mask_1d[:] = 1
        # The same information in its compact authoritative form: the half-open
        # keep box (y0, y1, x0, x1) per (dist, angle). Diagnostics only.
        self.mask_box = np.empty((self.ndist, self.local_ntheta, 4), dtype='int32')
        self.mask_box[..., 0], self.mask_box[..., 1] = 0, self.nz
        self.mask_box[..., 2], self.mask_box[..., 3] = 0, self.n
        # [chunk, nz, 1] and [chunk, 1, n] factors of one mask_1d chunk, set by
        # the cascade kernels; ones until then, so F0 elsewhere is unmasked
        self._mask_y = self._mask_x = cp.ones(1, dtype='float32')
    
    def BH(self, writer=None):
        vars  = self.vars
        grads = self.grads
        etas  = self.etas

        self.precalc(vars)
        self.error_debug(vars, -1)

        if self.estimate_rho:
            rho_search.estimate_rho(
                self, vars, grads, etas, ('obj', 'prb', 'pos', 'tp'),
                lambda: self.min(vars['prb'], vars['obj'], vars['pos'], vars['proj'], vars['tp']),
                ["iter", "err", "time"], self.rho_estimate_niter)

        self.iterate(vars, grads, etas, writer)
        vars["obj"] *= self.norm_const   # undo precalc's normalization
        return vars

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
                if self.check_approx:
                    self.check_approximation(vars, etas, top, bottom, alpha,
                                             i, writer)
                self.apply_step(vars, etas, alpha)
                self.log_iter(vars, i, writer)
        self.rho_sq['pos'] = rho_sq_pos   # a run shorter than pos_start_iter

    def setup_shrink(self, vars):
        """On the first call, fit tp_init to shrink_nd over all angles (rank 0
        fits, then broadcasts); a fresh run (tp still zero) starts from it, a
        resumed one keeps its checkpoint tp.  Then set eff_demag and log tp."""
        comm = self.cl_mpi.comm
        if not hasattr(self, 'tp_init') and comm.allreduce(int(bool(cp.any(self.shrink_nd)))):
            gathered = comm.gather(
                (self.st_theta, cp.asnumpy(self.shrink_nd).astype('float32')), root=0)
            tp = np.zeros((self.ndist, 2, 2), dtype='float32')
            if self.rank == 0:
                full = np.zeros((self.ndist, self.ntheta, 2), dtype='float32')
                for st, arr in gathered:
                    full[:, st:st + arr.shape[1]] = arr
                tp, rms = shrink.fit(full)
                for d in range(self.ndist):
                    for ax, name in enumerate(('y', 'x')):
                        logger.warning(f'shrink fit: dist={d} axis={name}  '
                                       f'A={tp[d, 0, ax]:+.4e} B={tp[d, 1, ax]:+.4e}  '
                                       f'RMS_fit={rms[d, ax]:.3e}')
            comm.Bcast(tp, root=0)
            self.tp_init = cp.asarray(tp)
            if not bool(cp.any(vars['tp'])):
                vars['tp'][:] = self.tp_init
        self.eff_demag[:] = ((1.0 + shrink.evaluate(vars['tp'], self.t_local))
                             / self.norm_magnifications_gpu[:, None, :])
        if self.rank == 0:
            logger.warning(f"iter=-1: shrink A*t+B  {shrink.describe(vars['tp'])}")

    def setup_mask(self, vars):
        """Fill mask_1d/mask_box once per level from the initial pos and
        eff_demag; mask_oob_margin covers the drift.  See data_mask."""
        margin = float(getattr(self, 'mask_oob_margin', 2.0))
        ndobj = int(getattr(self, 'ndobj', self.nobj))  # test stubs lack ndobj
        if not getattr(self, 'mask_oob', True):
            self.mask_1d[:] = 1
            self.mask_box[..., 0], self.mask_box[..., 1] = 0, self.nz
            self.mask_box[..., 2], self.mask_box[..., 3] = 0, self.n
            if self.rank == 0:
                logger.warning("data mask: disabled (mask_oob=False)")
            return
        geo = (cp.asnumpy(self.eff_demag), vars['pos'],
               self.n, self.nz, ndobj, self.nzobj, margin)
        self.mask_1d[:], self.mask_box[:] = data_mask.build(*geo)
        data_mask.report(self.mask_1d, self.mask_box, *geo, self.cl_mpi.comm)

    def precalc(self, vars):
        """One-time setup at the start of BH: shrinkage, obj normalization,
        pos snapshot, initial proj from fwd_tomo + redist."""
        self.setup_shrink(vars)
        self.setup_mask(vars)
        if not hasattr(self, 'tp_init'):
            self.tp_init = vars['tp'].copy()

        # normalize obj to work with normal operators (restored at BH exit)
        vars["obj"] /= self.norm_const
        if self.start_iter == 0:
            vars["obj"] *= self.cl_tomo.mask

        self.pos_init = vars['pos'].copy()

        self.fwd_tomo(vars["obj"], out=self.proj_tmp)
        self.redist(self.proj_tmp, vars['proj'])

    def compute_gradient(self, vars, grads):
        """gradients_cascade + propagate the obj-side gradient through
        fwd_tomo + redist so grads['proj'] is ready for the hessian calls."""
        with nvtx.annotate("gradients"):
            self.gradients(vars, grads)
        with nvtx.annotate(":::BH:fwd_tomo"):
            self.fwd_tomo(grads["obj"], out=self.proj_tmp)
        with nvtx.annotate(":::BH:redist", color='red'):
            self.redist(self.proj_tmp, grads['proj'])

    def compute_step(self, vars, grads, etas, i):
        """One CG step: beta, the etas update and alpha from a single sweep,
        using B(e_new, e_new) = beta^2 B(e,e) - 2 beta B(g,e) + B(g,g)."""
        with nvtx.annotate(":::BH:calc_step"):

            # Reduce BEFORE expanding `bottom` below: the expansion folds B(g,e)
            # and B(e,g) into one 2*beta*Bge term, and for the regularization those
            # are equal only globally -- per rank they differ by a biharmonic flux
            # across the slab boundary (tests/extra_terms/test_hessian3.py).
            Qgg, Bge, Qee = self.allreduce_scalars(
                *self.hessian3(vars, grads, etas))

            # Steepest descent on the first iteration: etas is zero there, so
            # only the 0/0 ratio needs the special case.  The floor at 0 is the
            # Powell safeguard -- Bge < 0 means beta*e points away from the
            # descent direction, so dropping it restarts CG.
            beta = 0.0 if i == self.start_iter else max(Bge / Qee, 0.0)

            # etas <- beta*etas - grads. Must run *after* the sweep: it
            # overwrites the direction the sweep just read (e_pad views it).
            top, = self.allreduce_scalars(self.update_etas(grads, etas, beta))

            bottom = beta * beta * Qee - 2.0 * beta * Bge + Qgg
            # A Schur complement (Qgg - Bge^2/Qee): positive quantities that nearly
            # cancel when beta is large. float64, but warn on a non-positive result
            # (nonconvex) or on heavy cancellation.
            scale = abs(beta * beta * Qee) + abs(2.0 * beta * Bge) + abs(Qgg)
            nonconvex = not bottom > 1e-6 * scale

            if nonconvex:
                # The quadratic model along eta is concave or flat, so
                # top/bottom would walk uphill.  top > 0 for any descent
                # direction, so |bottom| keeps the step downhill -- there is
                # no objective evaluation here to backtrack against.
                logger.warning(
                    f"iter={i}: non-convex alpha denominator bottom={bottom:.6e} "
                    f"from Qgg={Qgg:.6e} Bge={Bge:.6e} Qee={Qee:.6e} beta={beta:.6e}"
                    f" -- stepping along |bottom| instead of taking alpha<0")
                bottom = abs(bottom) if bottom != 0.0 else 1e-6 * scale

            alpha = top / bottom
        return alpha, top, bottom

    def update_etas(self, grads, etas, beta):
        """etas <- beta*etas - grads for every variable, returning the local
        alpha numerator -<eta_new, grad>/rho^2 summed over obj/pos (+prb and tp
        on rank 0)."""
        top = 0
        for v in ("obj", "pos"):
            if self.rho_sq[v]>0:
                top -= self.linear_redot_batch(etas[v], grads[v], beta, -1) / self.rho_sq[v]
        # probe is shared across ranks; only rank 0 contributes to the rank-0 sum
        dot_prb = self.linear_redot_batch(etas['prb'], grads['prb'], beta, -1)
        # tp is global too -- the direction update must run on every rank, but
        # only rank 0 may add it to the sum that gets allreduced.
        dot_tp  = self.linear_redot_batch(etas['tp'], grads['tp'], beta, -1)
        if self.rank == 0:
            if self.rho_sq['prb']>0:
                top -= dot_prb / self.rho_sq['prb']
            if self.rho_sq['tp']>0:
                top -= dot_tp / self.rho_sq['tp']
        self.linear_batch(etas['proj'], grads['proj'], beta, -1)
        return top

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

    def hessian3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)} — the same three terms hessian() sums, but
        as the three bilinear forms of (g,e) instead of one, each term
        contributing all three from a single pass over its own data. Local (not
        allreduced), like hessian().

        The regularization term ignores its arguments: g and e are the interiors
        of the padded slabs it owns (see LaplacianTerm.hessian3)."""
        with nvtx.annotate("hessian3"):
            hgg, hge, hee = self.hessian_cascade3(vars, grads, etas)
            if self.rank == 0 and hasattr(self, 'cl_prb_term'):
                pgg, pge, pee = self.cl_prb_term.hessian3(
                    vars["prb"], grads["prb"], etas["prb"])
                hgg = hgg + pgg
                hge = hge + pge
                hee = hee + pee
            if hasattr(self, 'cl_lap_term'):
                lgg, lge, lee = self.cl_lap_term.hessian3()
                hgg = hgg + lgg
                hge = hge + lge
                hee = hee + lee
        return hgg, hge, hee

    @timer
    def hessian_cascade3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)} of the main term from one cascade sweep
        (Carlsson, 2025); `out` is a 3-element non-proper accumulator."""

        # ...which relies on 3 != the chunked axis length. Only violated by a
        # degenerate decomposition, but a silent mis-slice would be very hard
        # to spot in the numbers.
        assert self.local_ntheta != 3, "local_ntheta==3 aliases the accumulator shape"

        out = cp.zeros(3, dtype="float32")

        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
            def _hess3_dists(self, out, *a):
                # proper inputs: nd*(d, x_pos, g_pos, e_pos, mask), the t chunk,
                # then the three dist-independent proj chunks; non-proper: the
                # three [nd, nz, n] prb bundles and the three [nd, 2, 2] tp bundles.
                d     = a[0 * nd:1 * nd]
                x_pos = a[1 * nd:2 * nd]
                g_pos = a[2 * nd:3 * nd]
                e_pos = a[3 * nd:4 * nd]
                mask  = a[4 * nd:5 * nd]
                t                      = a[5 * nd]
                x_proj, g_proj, e_proj = a[5 * nd + 1:5 * nd + 4]
                x_prb,  g_prb,  e_prb  = a[5 * nd + 4:5 * nd + 7]
                x_tp,   g_tp,   e_tp   = a[5 * nd + 7:5 * nd + 10]

                # coeff(x_proj/g_proj/e_proj) is distance-independent: three FFT
                # prefilters per chunk instead of three per (chunk, distance).
                self.cl_shift.coeff_cache_reset()
                self._t_chunk = t
                for j in range(nd):
                    self._dist_idx = k0 + j
                    self._mask_y, self._mask_x = mask[j][:, :self.nz, None], mask[j][:, None, self.nz:]
                    self._apply_F_cache = {}   # per dist: cascade states are per-dist
                    x = [x_prb[j], x_proj, x_pos[j], x_tp[j]]
                    g = [g_prb[j], g_proj, g_pos[j], g_tp[j]]
                    e = [e_prb[j], e_proj, e_pos[j], e_tp[j]]
                    # Passing the *same* list object for y and z on the diagonal forms
                    # keeps the `y12 is z12` / cached-coeff fast paths in d2F_dF1 and
                    # d2F_dF3 alive — the y_is_z flag becomes structural.
                    wgg = [None, None, None, None]
                    wge = [None, None, None, None]
                    wee = [None, None, None, None]
                    for id in range(1, len(self.F))[::-1]:
                        # d2F_dF[id] must see the pre-update x, g, e — hence all three
                        # contractions before dF[id] advances the chains.
                        wgg = self.d2F_dF[id](x, g, g, wgg)
                        wge = self.d2F_dF[id](x, g, e, wge)
                        wee = self.d2F_dF[id](x, e, e, wee)
                        fx, gn = self.dF[id](x, g)
                        en = self.dF[id](x, e, return_x=False)
                        x, g, e = fx, gn, en
                    out[0:1] += self.d2F_dF[0](x, g, g, wgg, d[j])
                    out[1:2] += self.d2F_dF[0](x, g, e, wge, d[j])
                    out[2:3] += self.d2F_dF[0](x, e, e, wee, d[j])

            ks = range(k0, k1)
            _hess3_dists(self, out,
                         *[self.data[k]      for k in ks],
                         *[vars['pos'][k]    for k in ks],
                         *[grads['pos'][k]   for k in ks],
                         *[etas['pos'][k]    for k in ks],
                         *[self.mask_1d[k]   for k in ks],
                         self.t_local,
                         vars['proj'], grads['proj'], etas['proj'],
                         vars['prb'][k0:k1], grads['prb'][k0:k1], etas['prb'][k0:k1],
                         vars['tp'][k0:k1],  grads['tp'][k0:k1],  etas['tp'][k0:k1])

        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def gradients(self, vars, grads):
        """Full gradient, consists of 2 terms:
        1. main data fit term calcuated with the cascade rule,
        2. probe fit term,
        """
        self.gradients_cascade(vars, grads)

        with nvtx.annotate(":::BH:redist back", color='red'):
            self.redist(grads['proj'], self.proj_tmp, direction='backward')

        # part2, parallelization over object slices: adjoint Radon
        self.adj_tomo(grads['obj'], self.proj_tmp)
        if hasattr(self, 'cl_lap_term'):
            self.cl_lap_term.gradient(grads['obj'])

        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            self.cl_prb_term.gradient(grads["prb"], vars["prb"], self.rho_sq['prb'])

        grads['prb'][:] = self.allreduce(grads['prb'])
        # tp is global: every rank computed the contribution of its own angles.
        grads['tp'][:] = cp.asarray(self.allreduce(cp.asnumpy(grads['tp'])))

    @timer
    def gradients_cascade(self, vars, grads):
        """Cascade gradient for the main term (Carlsson, 2025).

        Distances run INSIDE the theta-chunk loop, ndistchunk per @gpu_batch
        pass: one upload of the vars['proj'] chunk feeds them all, and their
        Deltapsi contributions are summed on the GPU instead of through a
        per-distance read-modify-write of grads['proj'] across PCIe.

        grads['proj'] is still passed as both proper input and proper output so
        that successive *groups* accumulate; with ndistchunk >= ndist there is
        one group and that costs a single extra read of a zeroed slab. The
        trailing cl_shift.coeff (parent's gF3 returns un-coeff'd Deltapsi) is
        applied by the last group, once the sum over all distances is complete.
        """

        grads['proj'][:] = 0   # zero accumulator before the group loop
        grads['prb'][:]  = 0   # each k writes its own slot
        grads['tp'][:]   = 0   # accumulated over theta chunks AND ranks

        groups = self.dist_groups
        for gi, (k0, k1) in enumerate(groups):
            nd   = k1 - k0
            last = (gi == len(groups) - 1)

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=nd + 3)
            def _grad_dists(self, gradproj_out, *a):
                # outputs: nd*gradpos (proper), gradprb [nd,nz,n] and
                # gradtp [nd,2,2] (both non-proper, so both accumulate across
                # theta chunks in place).
                gradpos     = a[0:nd]
                gradprb     = a[nd]
                gradtp      = a[nd + 1]
                # proper inputs: gradproj_in, nd*(d, pos, mask), t, proj;
                # non-proper: the [nd, nz, n] prb and [nd, 2, 2] tp bundles.
                b           = a[nd + 2:]
                gradproj_in = b[0]
                d    = b[1 + 0 * nd:1 + 1 * nd]
                pos  = b[1 + 1 * nd:1 + 2 * nd]
                mask = b[1 + 2 * nd:1 + 3 * nd]
                t    = b[1 + 3 * nd]
                proj = b[2 + 3 * nd]
                prb  = b[3 + 3 * nd]
                tp   = b[4 + 3 * nd]

                # coeff(proj) is distance-independent -- one prefilter per chunk.
                self.cl_shift.coeff_cache_reset()
                # Accumulate straight into the output chunk buffer. gF3's y[1] is
                # a freshly zeroed [chunk, nzpsi, npsi] from dcurlySadjc, so it can
                # be scaled in place -- no separate accumulator and no `acc * rho`
                # temporary, i.e. two object-plane slabs saved over the naive form.
                gradproj_out[:] = gradproj_in
                self._t_chunk = t
                for j in range(nd):
                    self._dist_idx = k0 + j
                    self._mask_y, self._mask_x = mask[j][:, :self.nz, None], mask[j][:, None, self.nz:]
                    self._apply_F_cache = {}   # per dist: cascade states are per-dist
                    x = [prb[j], proj, pos[j], tp[j]]
                    y = d[j]
                    for id in range(len(self.gF)):
                        y = self.gF[id](x, y)

                    gradprb[j] += y[0] * self.rho_sq['prb']
                    gradpos[j][:] = y[2] * self.rho_sq['pos']
                    gradproj_out += y[1]*self.rho_sq['obj']
                    gradtp[j] += y[3] * self.rho_sq['tp']
                if last:
                    gradproj_out[:] = self.cl_shift.coeff(gradproj_out)

            ks = range(k0, k1)
            _grad_dists(self,
                        grads['proj'],                                  # out
                        *[grads['pos'][k] for k in ks],                 # out
                        grads['prb'][k0:k1],                            # out
                        grads['tp'][k0:k1],                             # out
                        grads['proj'],                                  # inp
                        *[self.data[k]    for k in ks],
                        *[vars['pos'][k]  for k in ks],
                        *[self.mask_1d[k] for k in ks],
                        self.t_local,
                        vars['proj'], vars['prb'][k0:k1], vars['tp'][k0:k1])

    @timer
    def fwd_tomo(self, obj, out):
        """Forward tomography operator"""
        
        @self.gpu_batch(axis_out=1, axis_inp=0,nout=1)
        def _fwd_tomo(self, out, obj):
            out[:] = self.cl_tomo.R(obj)
            
        _fwd_tomo(self, out, obj)
        return out    
    
    @timer
    def adj_tomo(self, gradu, gradproj):
        @self.gpu_batch(axis_out=0, axis_inp=1, nout=1)
        def _adj_tomo(self, gradu, gradproj):
            gradu[:] = self.cl_tomo.RT(gradproj)
        
        _adj_tomo(self, gradu, gradproj)

    ####################### Functions for the cascade (following math notes for variables)
    # F* - functional
    # dF* - differential
    # d2F* - second order term for hessian
    # gF* - gradient
    #######################################################################################

    def apply_F_from(self, x, from_level):
        """Apply F[from_level], F[from_level+1], ..., F[len(F)-1] inside-out, returning the
        partial cascade value at level (from_level-1). Used by gF* methods that need to
        "fast-forward" the input x through cascade levels above their own.

        Memoized recursively by (id(x), from_level): within one cascade pass gF0..gFN
        share the same outer x, so without caching F3 would be re-evaluated N times and
        F2 (N-1) times etc. MUST be reset (self._apply_F_cache = {}) per chunk —
        id() can be reused across distinct objects once an earlier one is GC'd.
        """
        if from_level >= len(self.F):
            return x
        key = (id(x), from_level)
        cached = self._apply_F_cache.get(key)
        if cached is not None:
            return cached
        upstream = self.apply_F_from(x, from_level + 1)
        result = self.F[from_level](upstream)
        self._apply_F_cache[key] = result
        return result

    def zero_like_cached(self, a):
        """Read-only all-zeros buffer shaped like `a`. Cached: d2F_dF3's
        fallback branches would otherwise allocate an object-plane slab on every
        call, three times per (chunk, distance) in hessian_cascade3."""
        key = (a.shape, a.dtype)
        z = self._zero_buf_cache.get(key)
        if z is None:
            z = cp.zeros(a.shape, dtype=a.dtype)
            self._zero_buf_cache[key] = z
        return z



    ####### F0(x0) = 1/n \|m . g(K|x0|^2, d)\|_2^2
    #
    # Two misfit models, selected by self.model.  With I = |x|^2, J = K I,
    # a = sqrt(J), s = sqrt(d) and W = my*mx the detector mask:
    #
    #   intensity   F0 = 1/N sum W (J - d)^2      g'/2 = J - d       g''/2 = 1
    #   amplitude   F0 = 1/N sum W (a - s)^2      g'/2 = (a-s)/(2a)  g''/2 = s/(4a^3)
    #
    # d is the measured INTENSITY in both.  W sits INSIDE the outer K, so the
    # p-weighted terms must not be masked again.  See docs/source/pipeline.md
    # for the derivation and for which model to pick.

    def F0(self, x, d):
        """In: (x0), Out: const.  Dispatch on self.model."""
        return (self.F0_amp if self.model == 'amplitude' else self.F0_int)(x, d)

    def dF0(self, x, y, d, return_x=False):
        """In: (x0,y0), Out: const.  Dispatch on self.model."""
        f = self.dF0_amp if self.model == 'amplitude' else self.dF0_int
        return f(x, y, d)

    def d2F_dF0(self, x, y, z, w, d):
        """In: (x0,y0,z0,w0), Out: const.  Dispatch on self.model."""
        f = self.d2F_dF0_amp if self.model == 'amplitude' else self.d2F_dF0_int
        return f(x, y, z, w, d)

    def gF0(self, x, y):
        """In: x, y = F0(F1(..(x)))), Out: y0.  Dispatch on self.model."""
        return (self.gF0_amp if self.model == 'amplitude' else self.gF0_int)(x, y)

    # ---- intensity model:  F0 = 1/N sum W (J - d)^2,  J = K|x|^2 ----------

    @nvtx.annotate("F0_int", color="green")
    def F0_int(self, x, d):
        """F0 = 1/N sum W (J - d)^2,   J = K|x|^2,  W = my*mx."""
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        t = J - d
        return 1 / self.data_size * cp.sum(W * t * t)

    @nvtx.annotate("dF0_int", color="green")
    def dF0_int(self, x, y, d):
        """dF0[y] = 4/N sum p Re(conj(x) y),   p = K[W (J - d)]."""
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        p = _psf_blur(W * (J - d), self.psf_w)
        return 4 / self.data_size * redot(p * x, y)

    @nvtx.annotate("d2F0_dF0_int", color="purple")
    def d2F_dF0_int(self, x, y, z, w, d):
        """d2F0[y,z] = 4/N sum { 2 t Re(conj(x) y) + p Re(conj(z) y) }
                       + 4/N sum p Re(conj(x) w)        (the w slot, = dF0[w])

            p = K[W (J - d)]
            t = K[W K Re(conj(x) z)]     <- TWO nested blurs, the mask between
                                            them; the curvature weight is 1
        """
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        p = _psf_blur(W * (J - d), self.psf_w)
        t = _psf_blur(W * _psf_blur(reprod(x, z), self.psf_w), self.psf_w)
        v = 2 * t * reprod(x, y) + p * reprod(z, y)
        if w is not None:
            v += p * reprod(x, w)
        return 4 / self.data_size * cp.sum(v)

    @nvtx.annotate("gF0_int", color="green")
    def gF0_int(self, x, y):
        """grad F0 = (4/N) p x,   p = K[W (J - d)].  y is the data d."""
        d = y
        x = self.apply_F_from(x, 1)
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        p = _psf_blur(W * (J - d), self.psf_w)
        return (np.float32(4 / self.data_size) * p) * x

    # ---- amplitude model:  F0 = 1/N sum W (a - sqrt(d))^2,  a = sqrt(K|x|^2)
    # a is floored at 1e-3 wherever it is a DENOMINATOR (the two derivatives),
    # so s/(4a^3) cannot diverge where no signal is predicted; F0 stays exact.

    @nvtx.annotate("F0_amp", color="green")
    def F0_amp(self, x, d):
        """F0 = 1/N sum W (sqrt(J) - sqrt(d))^2,   J = K|x|^2,  W = my*mx."""
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        t = cp.sqrt(J) - cp.sqrt(d)
        return 1 / self.data_size * cp.sum(W * t * t)

    @nvtx.annotate("dF0_amp", color="green")
    def dF0_amp(self, x, y, d):
        """dF0[y] = 4/N sum p Re(conj(x) y),   p = K[W (a - sqrt(d))/(2a)],
        a = max(sqrt(J), floor)."""
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        a = cp.maximum(cp.sqrt(J), np.float32(1e-3))
        p = _psf_blur(W * 0.5 * (1.0 - cp.sqrt(d) / a), self.psf_w)
        return 4 / self.data_size * redot(p * x, y)

    @nvtx.annotate("d2F0_dF0_amp", color="purple")
    def d2F_dF0_amp(self, x, y, z, w, d):
        """d2F0[y,z] = 4/N sum { 2 t Re(conj(x) y) + p Re(conj(z) y) }
                       + 4/N sum p Re(conj(x) w)        (the w slot, = dF0[w])

            p = K[W (a - sqrt(d))/(2a)]
            t = K[W (sqrt(d)/(4 a^3)) K Re(conj(x) z)]   <- TWO nested blurs;
                                                            the curvature weight
                                                            sits BETWEEN them,
                                                            in the mask's slot
        """
        W = self._mask_y * self._mask_x
        # J is built once and kept live: the curvature weight needs it as well
        # as p does.  u is the INNER convolution of the t term.
        J = _psf_blur(reprod(x, x), self.psf_w)
        u = _psf_blur(reprod(x, z), self.psf_w)
        a = cp.maximum(cp.sqrt(J), np.float32(1e-3))
        p = _psf_blur(W * 0.5 * (1.0 - cp.sqrt(d) / a), self.psf_w)
        t = _psf_blur(W * (0.25 * cp.sqrt(d) / (a * a * a)) * u, self.psf_w)
        v = 2 * t * reprod(x, y) + p * reprod(z, y)
        if w is not None:
            v += p * reprod(x, w)
        return 4 / self.data_size * cp.sum(v)

    @nvtx.annotate("gF0_amp", color="green")
    def gF0_amp(self, x, y):
        """grad F0 = (4/N) p x,   p = K[W (a - sqrt(d))/(2a)].  y is the data d."""
        d = y
        x = self.apply_F_from(x, 1)
        W = self._mask_y * self._mask_x
        J = _psf_blur(reprod(x, x), self.psf_w)
        a = cp.maximum(cp.sqrt(J), np.float32(1e-3))
        p = _psf_blur(W * 0.5 * (1.0 - cp.sqrt(d) / a), self.psf_w)
        return (np.float32(4 / self.data_size) * p) * x


    ####### x0 = F1(x11,x12) = D(x11\cdot x12)
    @nvtx.annotate("F1", color="green")
    def F1(self, x):
        """In: (x11,x12), Out: x0. Per-dist: arrays carry singleton dist axis; uses self._dist_idx."""

        x11, x12 = x  # x11: [nz, n], x12: [chunk, nz, n]
        return self.cl_prop.D(x11 * x12, self._dist_idx)

    @nvtx.annotate("dF1", color="green")
    def dF1(self, x, y, return_x=True):
        """In: (x11,x12),(y11,y12) Out: y0. Per-dist."""
        x11, x12 = x
        y11, y12 = y
        y0 = self.cl_prop.D(y11 * x12 + x11 * y12, self._dist_idx)
        if return_x:
            x0 = self.cl_prop.D(x11 * x12, self._dist_idx)
            return x0, y0
        return y0

    @nvtx.annotate("d2F_dF1", color="purple")
    def d2F_dF1(self, x, y, z, w):
        """In: (x11,x12),(y11,y12),(z11,z12) Out: y0. Per-dist."""
        x11, x12 = x
        y11, y12 = y
        z11, z12 = z
        w11, w12 = w

        if y12 is z12:
            y0 = 2 * y11 * y12
        else:
            y0 = y11 * z12 + z11 * y12

        if w11 is not None:
            y0 += w11 * x12
        if w12 is not None:
            y0 += x11 * w12

        return self.cl_prop.D(y0, self._dist_idx)

    @nvtx.annotate("gF1", color="green")
    def gF1(self, x, y):
        """In: x=(x01,x02,x03),(y0) Out: y11,y12. Per-dist."""
        y0 = y  # [chunk, nz, n]
        x = self.apply_F_from(x, 2)
        x11, x12 = x  # x11: [nz, n], x12: [chunk, nz, n]
        y12 = self.cl_prop.DT(y0, self._dist_idx)
        y11 = cp.sum(y12 * np.conj(x12), axis=0)  # [nz, n]
        y12 *= np.conj(x11)
        return y11, y12

    ######## (x11,x12) = F2(x21,x22) = (x21,e^{1j x22})
    @staticmethod
    @cp.fuse()
    def _F2_fused(x22):
        return cp.exp(1j * x22)

    @nvtx.annotate("F2", color="green")
    def F2(self, x):
        """In: (x21,x22) Out: (x11,x12)"""

        x21, x22 = x
        x11 = x21
        x12 = self._F2_fused(x22)
        return x11, x12

    @staticmethod
    @cp.fuse()
    def _dF2_fused(x22, y22):
        x12 = cp.exp(1j * x22)
        y12 = x12 * 1j * y22
        return x12, y12

    @nvtx.annotate("dF2", color="green")
    def dF2(self, x, y, return_x=True):
        """In: (x21,x22),(y21,y22) Out: (x11,x12),(y11,y12)"""

        x21, x22 = x
        y21, y22 = y

        x12, y12 = self._dF2_fused(x22, y22)
        x11 = x21
        y11 = y21

        return ([x11, x12], [y11, y12]) if return_x else [y11, y12]
    
    @staticmethod
    @cp.fuse()
    def _d2F_dF2_fused(x22, y22, z22, w22):
        y12 = cp.exp(1j * x22) * (-y22 * z22)
        if w22 is not None:
            y12 = y12 + cp.exp(1j * x22) * 1j * w22
        return y12

    @nvtx.annotate("d2F_dF2", color="purple")
    def d2F_dF2(self, x, y, z, w):
        """In: (x21,x22),(y21,y22),(z21,z22),(w21,w22) Out: (y11,y12)"""

        x21, x22 = x
        y21, y22 = y
        z21, z22 = z
        w21, w22 = w

        y12 = self._d2F_dF2_fused(x22, y22, z22, w22)
        y11 = w21

        return [y11, y12]
    
    @staticmethod
    @cp.fuse()
    def _gF2_fused(x22, y12):
        return (-1j) * y12 * cp.conj(cp.exp(1j * x22))

    @nvtx.annotate("gF2", color="green")
    def gF2(self, x, y):
        """In: x(x01, x02, x03) ,(y11,y12) Out: (y21,y22)"""

        y11, y12 = y

        x = self.apply_F_from(x, 3)
        x21, x22 = x

        y22 = self._gF2_fused(x22, y12)

        y21 = y11
        return [y21, y22]
    
    ####### (x21,x22) = F3(x31,x32,x33,x34) = (x31,S_{x33,x34}(x32))
    #
    # x34 is the per-(theta, axis) demagnification produced by F4, a
    # *differentiable* input. The identity d/dm_axis = -tau_axis(pixel)*d/dr_axis
    # lets the kernels fold Delta_m into a per-pixel effective Delta_r, so a
    # differentiated shift still costs one launch.
    @nvtx.annotate("F3", color="green")
    def F3(self, x):
        """In: (x31, x32, x33, x34)  Out: (x21,x22). Per-dist; uses self._dist_idx."""
        x31, x32, x33, x34 = x  # x32: [chunk, nzobj, ndobj] dist-agnostic, x33/x34: [chunk, 2]
        c   = self.cl_shift.coeff_cached(x32)
        x22 = self.cl_shift.curlySc(c, x33, x34)
        return [x31, x22]

    @nvtx.annotate("dF3", color="green")
    def dF3(self, x, y, return_x=True):
        """In: (x31..x34),(y31..y34)  Out: (y31, y22). Per-dist."""
        x31, x32, x33, x34 = x
        y31, y32, y33, y34 = y
        c   = self.cl_shift.coeff_cached(x32)
        c1  = self.cl_shift.coeff_cached(y32)
        y22 = self.cl_shift.dcurlySmc(c, x33, x34, c1, y33, y34)
        if return_x:
            x22 = self.cl_shift.curlySc(c, x33, x34)
            return [x31, x22], [y31, y22]
        return [y31, y22]

    @nvtx.annotate("d2F_dF3", color="purple")
    def d2F_dF3(self, x, y, z, w):
        """In: (x31..x34),(y31..y34),(z31..z34),(w31..w34)  Out: (w31, y22). Per-dist.

        S is linear in the coefficient field, so the second differential is
            d2S[(dc_y, dg_y), (dc_z, dg_z)]
              = d2S/dg2 [dg_y, dg_z]  +  dS/dg[dg_z](dc_y)  +  dS/dg[dg_y](dc_z)
        with g = (r, m) the geometry pair. The kernel's c1/c2 slots are each
        contracted with their OWN direction, so the two mixed terms are obtained
        by passing the coefficients CROSSED: c1 = cz against direction y, and
        c2 = cy against direction z. That keeps it to one launch and is what
        makes the off-diagonal form B(g, e) correct as well as B(g, g).
        """
        x31, x32, x33, x34 = x
        y31, y32, y33, y34 = y
        z31, z32, z33, z34 = z
        w31, w32, w33, w34 = w

        c   = self.cl_shift.coeff_cached(x32)
        cy  = self.cl_shift.coeff_cached(y32)
        cz  = self.cl_shift.coeff_cached(z32)
        y22 = self.cl_shift.d2curlySmc(c, x33, x34,
                                       cz, y33, y34,
                                       cy, z33, z34)

        if w32 is not None or w33 is not None or w34 is not None:
            cw   = (self.cl_shift.coeff_cached(w32) if w32 is not None
                    else self.zero_like_cached(c))
            w33u = w33 if w33 is not None else self.zero_like_cached(x33)
            w34u = w34 if w34 is not None else self.zero_like_cached(x34)
            y22 += self.cl_shift.dcurlySmc(c, x33, x34, cw, w33u, w34u)

        return [w31, y22]

    @nvtx.annotate("gF3", color="green")
    def gF3(self, x, y):
        """In: x(x31..x34), y(y21,y22)  Out: (y31, y32, y33, y34). Per-dist.

        Returns un-coeff'd Deltapsi in y32; caller must sum over distances and apply
        cl_shift.coeff() once after the dist loop. y34 is the gradient with
        respect to the effective demagnification, which gF4 turns into a
        gradient with respect to the shrinkage parameters.
        """
        y21, y22 = y  # y22: [chunk, nz, n]
        x = self.apply_F_from(x, 4)
        x31, x32, x33, x34 = x
        c = self.cl_shift.coeff_cached(x32)
        y32, y33, y34 = self.cl_shift.dcurlySadjmc(c, x33, x34, y22)
        return [y21, y32, y33, y34]

    ####### (x31,x32,x33,x34) = F4(x41,x42,x43,x44)
    #
    # x44 is tp = [[A_y, A_x], [B_y, B_x]] for this distance; with
    # t = theta_idx/(ntheta-1), shrink(t) = A*t + B and
    # demag = (1 + shrink)/norm_magnification. Linear in tp, so d2F4 vanishes
    # and d2F_dF4 hands the level below an all-None w.
    @nvtx.annotate("F4", color="green")
    def F4(self, x):
        """In: (x41, x42, x43, x44)  Out: (x31, x32, x33, x34). Per-dist."""
        x41, x42, x43, x44 = x
        A, B  = x44[0, :], x44[1, :]                       # (2,) each: y, x
        demag = (1.0 + (A[None, :] * self._t_chunk + B[None, :])) \
                / self.norm_magnifications_gpu[self._dist_idx]
        return [x41, x42, x43, demag]

    @nvtx.annotate("dF4", color="green")
    def dF4(self, x, y, return_x=True):
        """In: (x41..x44),(y41..y44)  Out: (y41, y42, y43, ddemag). Per-dist."""
        x41, x42, x43, x44 = x
        y41, y42, y43, y44 = y
        t  = self._t_chunk
        nm = self.norm_magnifications_gpu[self._dist_idx]
        dA, dB = y44[0, :], y44[1, :]
        ddemag = (dA[None, :] * t + dB[None, :]) / nm
        if return_x:
            A, B  = x44[0, :], x44[1, :]
            demag = (1.0 + (A[None, :] * t + B[None, :])) / nm
            return [x41, x42, x43, demag], [y41, y42, y43, ddemag]
        return [y41, y42, y43, ddemag]

    @nvtx.annotate("d2F_dF4", color="purple")
    def d2F_dF4(self, x, y, z, w):
        """In: (x41..x44),(y41..y44),(z41..z44),(w41..w44)  Out: (w41..w43, d2demag).

        F4 is affine in tp, so the genuine second-order term is zero; the only
        thing to carry down is the level-above correction w, mapped through dF4.
        In the current cascade F4 is the outermost level and w is always None.
        """
        x41, x42, x43, x44 = x
        w41, w42, w43, w44 = w
        if w44 is None:
            return [w41, w42, w43, None]
        t  = self._t_chunk
        nm = self.norm_magnifications_gpu[self._dist_idx]
        dA, dB = w44[0, :], w44[1, :]
        return [w41, w42, w43, (dA[None, :] * t + dB[None, :]) / nm]

    @nvtx.annotate("gF4", color="green")
    def gF4(self, x, y):
        """In: x(x41..x44), y(y21, y32, y33, y34)  Out: (y21, y32, y33, y44).

        Adjoint of dF4: y34 is d/d(demag) over this chunk's angles, and
        demag = (1 + A*t + B)/nm, so dA picks up the t-weighted sum and dB the
        plain one. Summing over theta here is what makes tp a global variable --
        the remaining sum over chunks and ranks is done by the caller.
        """
        y21, y32, y33, y34 = y
        x  = self.apply_F_from(x, 5)          # no-op: F4 is the outermost level
        nm = self.norm_magnifications_gpu[self._dist_idx]
        g_A = cp.sum(y34 * self._t_chunk, axis=0) / nm
        g_B = cp.sum(y34,                 axis=0) / nm
        return [y21, y32, y33, cp.stack([g_A, g_B], axis=0)]

    @timer
    def min(self, prb, obj, pos, proj, tp=None):
        """Value of the functional. `tp` defaults to the current shrinkage
        parameters, so pre-shrinkage four-argument callers keep working."""
        if tp is None:
            tp = self.vars['tp']
        out = cp.zeros(1, dtype="float32")

        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
            def _min_dists(self, out, c_proj, *a):
                c_pos  = a[0 * nd:1 * nd]
                c_data = a[1 * nd:2 * nd]
                c_mask = a[2 * nd:3 * nd]
                c_t    = a[3 * nd]
                c_prb  = a[3 * nd + 1]
                c_tp   = a[3 * nd + 2]
                self.cl_shift.coeff_cache_reset()
                self._t_chunk = c_t
                for j in range(nd):
                    self._dist_idx = k0 + j
                    self._mask_y, self._mask_x = c_mask[j][:, :self.nz, None], c_mask[j][:, None, self.nz:]
                    self._apply_F_cache = {}
                    x = [c_prb[j], c_proj, c_pos[j], c_tp[j]]
                    y = self.apply_F_from(x, 1)
                    out[:] += self.F0(y, c_data[j])

            ks = range(k0, k1)
            _min_dists(self, out, proj,
                       *[pos[k]          for k in ks],
                       *[self.data[k]    for k in ks],
                       *[self.mask_1d[k] for k in ks],
                       self.t_local,
                       prb[k0:k1], tp[k0:k1])

        out = out[0]
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            out += self.cl_prb_term.energy_local(prb)
        if hasattr(self, 'cl_lap_term'):
            out += self.cl_lap_term.energy_local()
        return self.allreduce(np.array(out.get(),dtype='float32'))

    def vis_debug(self, vars, i, writer=None):
        """Per-iter checkpoint write (pos-error plot bundled in)."""
        if writer is None or not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return
        # On a resumed run, i == start_iter would overwrite the checkpoint we
        # just read from; on a fresh run (start_iter == 0) iter 0 is a genuine
        # new state and is saved as checkpoint_0000.
        if i < self.start_iter or (i == self.start_iter and self.start_iter > 0):
            return
        writer.write_checkpoint(
            vars, i, self.norm_const, pos_init=self.pos_init,
            shrink=shrink.evaluate(vars['tp'], self.t_local).get().transpose(1, 0, 2),
            shrink_init=shrink.evaluate(self.tp_init, self.t_local).get().transpose(1, 0, 2))
        if self.rank == 0:
            logger.warning(f"iter={i}: shrink A*t+B  {shrink.describe(vars['tp'])}")

    def check_approximation(self, vars, etas, top, bottom, alpha, i, writer=None):
        """Compare the real functional along the descent direction with the
        quadratic model used to pick alpha:
            f_real(t)   = self.min(vars + t*etas)
            f_approx(t) = self.min(vars) - top*t + 0.5*bottom*t**2
        Sampled at npp points in [0, 2*alpha]. With a writer, saves a PNG per
        triggered iteration under writer.path_out/check_approximation/; without
        a writer, shows the plot inline (rank 0 only).
        """
        if not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return

        # lazy-allocate scratch buffers (only created on the first triggered iter)
        if not hasattr(self, '_chk_objt'):
            self._chk_objt  = make_pinned(vars['obj'].shape,  'complex64')
            self._chk_projt = make_pinned(vars['proj'].shape, 'complex64')
            self._chk_prbt  = cp.empty_like(vars['prb'])
            self._chk_post  = cp.empty_like(vars['pos'])
            self._chk_tpt   = cp.empty_like(vars['tp'])

        objt, prbt, post, projt = self._chk_objt, self._chk_prbt, self._chk_post, self._chk_projt
        tpt = self._chk_tpt

        npp = 5
        t = np.linspace(0, 2 * alpha, npp).astype('float32')
        err_real = np.zeros(npp, dtype='float32')

        for k in range(npp):
            self.linear_batch(vars['obj'],  etas['obj'],  1, t[k], out=objt)
            self.linear_batch(vars['prb'],  etas['prb'],  1, t[k], out=prbt)
            self.linear_batch(vars['pos'],  etas['pos'],  1, t[k], out=post)
            self.linear_batch(vars['proj'], etas['proj'], 1, t[k], out=projt)
            self.linear_batch(vars['tp'],   etas['tp'],   1, t[k], out=tpt)
            err_real[k] = self.min(prbt, objt, post, projt, tpt)

        f0 = self.min(vars['prb'], vars['obj'], vars['pos'], vars['proj'],
                      vars['tp'])
        err_approx = f0 - top * t + 0.5 * bottom * t * t

        if self.rank != 0:
            return

        if writer is None:
            mshow_approx(t, err_real, err_approx, True)
            return

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(t, err_real,   "o-", label="real")
        ax.plot(t, err_approx, "x-", label="approx")
        ax.set_xlabel("t")
        ax.set_ylabel("functional")
        ax.set_title(f"iter {i}: alpha={alpha:.3e}")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        out_dir  = os.path.join(writer.path_out, "check_approximation")
        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, f"check_approx_{i:04}.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        logger.info(f"check_approximation plot → {png_path}")

    def error_debug(self, vars, i):
        """Error logging and CSV checkpoint export. i=-1 is the initial-state call from
        BH (before the loop) and is always logged regardless of error_step."""
        if i != -1 and (self.error_step == -1 or i % self.error_step):
            return

        t_min = time.time()
        err = self.min(vars["prb"], vars["obj"], vars["pos"], vars["proj"],
                       vars["tp"])
        min_time = time.time() - t_min
        if self.rank==0:
            if i==-1:
                logger.warning(f"Initial {err=:1.5e} ")
                self.table.loc[len(self.table)] = [i, err, 0]
            else:
                ittime = time.time()-self.time_start
                logger.warning(f"iter={i}: {ittime:.4f}sec (-min={ittime - min_time:.4f}sec) {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, ittime]
            self.time_start = time.time()
            if hasattr(self, 'path_out'):
                name = f"{self.path_out}/conv.csv"
                os.makedirs(os.path.dirname(name), exist_ok=True)
                self.table.to_csv(name, index=False)
                # ... and a per-level copy.  The levels of a hierarchical run
                # share path_out, so conv.csv only ever holds the last level
                # that ran; conv_bin{bin}.csv keeps every level's history.
                if hasattr(self, 'bin'):
                    self.table.to_csv(f"{self.path_out}/conv_bin{self.bin}.csv",
                                      index=False)

    def gen_data(self, vars, out):
        """Generate synthetic data. Distances run inside the theta-chunk loop,
        ndistchunk per pass, so the vars['proj'] chunk is uploaded once for all
        of them instead of once per distance.

        Writes INTENSITY, K|psi|^2 -- the same convention reader.py now uses and
        the same quantity F0 compares against, blur included.  (It wrote the
        amplitude, and was called gen_sqrt_data, while the misfit was on
        amplitudes.)"""

        self.setup_shrink(vars)
        vars["obj"] /= self.norm_const
        self.fwd_tomo(vars["obj"], out=self.proj_tmp)
        self.redist(self.proj_tmp, vars['proj'])

        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=nd)
            def _gen_data_dists(self, *a):
                o      = a[0:nd]                        # nd proper outputs
                c_proj = a[nd]
                c_pos  = a[nd + 1 + 0 * nd:nd + 1 + 1 * nd]
                c_t    = a[nd + 1 + 1 * nd]
                c_prb  = a[nd + 2 + 1 * nd]
                c_tp   = a[nd + 3 + 1 * nd]
                self.cl_shift.coeff_cache_reset()
                self._t_chunk = c_t
                for j in range(nd):
                    self._dist_idx = k0 + j
                    self._apply_F_cache = {}
                    x = [c_prb[j], c_proj, c_pos[j], c_tp[j]]
                    y = self.apply_F_from(x, 1)
                    # K|y|^2, not |y|^2: synthetic data has to carry the same
                    # blur the model applies, or every test against it is vacuous
                    o[j][:] = _psf_blur(reprod(y, y), self.psf_w)

            ks = range(k0, k1)
            _gen_data_dists(self,
                            *[out[k] for k in ks],
                            vars['proj'],
                            *[vars['pos'][k] for k in ks],
                            self.t_local,
                            vars['prb'][k0:k1], vars['tp'][k0:k1])

        vars["obj"] *= self.norm_const




