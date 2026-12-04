#!/usr/bin/env python
"""NFP probe retrieval from the ESRF NXtomo of SiemensStar_test_nfp_0001.

Launch (tomo5): ./run.sh.  The .nx is a VIRTUAL dataset onto RAW_DATA/, which
h5py reads as zeros when a source is missing, so frames go through
nx_frames.NxFrames (run `python nx_frames.py <.nx>` to check the sources).
"""

import sys
import os
import numpy as np
import cupy as cp
import h5py
from types import SimpleNamespace
from mpi4py import MPI
from holotomocupy.rec_nfp_mpi import RecNFP
from holotomocupy.config import parse_args_step0_nx
from holotomocupy.reader import read_nxtomo_meta
from holotomocupy.utils import *

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nx_frames import NxFrames

args = parse_args_step0_nx(sys.argv[1])
logger.setLevel(args.log_level)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
n = args.n                                    # detector window, px

# ---- Geometry (small file: read on all ranks) -------------------------------
meta = read_nxtomo_meta(args.nx_file)
energy = args.energy if args.energy is not None else meta['energy']
voxelsize = meta['voxelsize']
data_ids = meta['data_ids']
dark_ids = meta['dark_ids']
flat_ids = meta['flat_ids']
ntheta = len(data_ids)

# Central n x n window of the detector
sty = (meta['ny'] - n) // 2
stx = (meta['nx'] - n) // 2
window = (slice(None), slice(sty, sty + n), slice(stx, stx + n))

# ---- Scan positions, in object-plane pixels ---------------------------------
# x_trans is the y motor, y_trans the z motor; both in mm, centred on the scan.
motor_y = meta['x_trans'] * 1e-3
motor_z = meta['y_trans'] * 1e-3
motor_y -= motor_y.mean()
motor_z -= motor_z.mean()
pos = np.stack([-motor_z / voxelsize, motor_y / voxelsize], axis=-1).astype('float32')

# ---- Object size: probe window plus the scan range, a multiple of 32 --------
nprb = args.nprb or n
pos_range = int(np.ceil(np.abs(pos).max())) + 8
nobj = int(np.ceil((nprb + 2 * pos_range) / 32)) * 32

if rank == 0:
    logger.info(f'{args.nx_file}  entry={meta["entry"]}  energy={energy} keV  '
                f'z1={meta["z1"]*1e3:.4f} mm  z_total={meta["z_total"]*1e3:.2f} mm  '
                f'voxelsize={voxelsize*1e9:.2f} nm')
    logger.info(f'ntheta={ntheta} (dark={len(dark_ids)} flat={len(flat_ids)})  '
                f'n={n} nprb={nprb} nobj={nobj} pos_range=+-{pos_range} pix')

# ---- Solver -----------------------------------------------------------------
cl = RecNFP(SimpleNamespace(
    # geometry
    energy=energy,
    detector_pixelsize=meta['pixel_size'],
    focustodetectordistance=meta['z_total'],
    z1=meta['z1'],
    # sizes
    ntheta=ntheta, nz=n, n=n, nzobj=nobj, nobj=nobj, nprb=nprb, nchunk=args.nchunk,
    # iterations
    niter=args.niter, start_iter=0, rho=args.rho,
    checkpoint_step=args.checkpoint_step, error_step=args.error_step,
    estimate_rho=args.estimate_rho, rho_estimate_niter=args.rho_estimate_niter,
    # model and regularisation
    model=args.model, psf_sigma=args.psf_sigma, shift_type=args.shift_type,
    lam_prbfit=args.lam_prbfit, lam_laplacian=args.lam_laplacian,
    # output
    path_out=args.path_out or None, comm=comm))

# ---- Data: dark-subtracted intensities --------------------------------------
frames = NxFrames(args.nx_file)

dark = 0
if len(dark_ids):
    dark = frames.frames(dark_ids)[window].mean(axis=0)

# This rank's share of the projections
my_ids = data_ids[cl.st_theta:cl.end_theta]
raw = np.maximum(frames.frames(my_ids)[window] - dark, 0)

# The measured flat (probe without sample) feeds the probe-fit term
if args.lam_prbfit > 0:
    if len(flat_ids) == 0:
        raise SystemExit('lam_prbfit > 0 but the .nx has no flat frames')
    flat = np.maximum(frames.frames(flat_ids)[window].mean(axis=0) - dark, 0)
frames.close()

# One global scale puts the data near 1 and keeps the data/flat ratio;
# 1e-5 guards a zero mean.
mean = comm.allreduce(float(raw.sum()), op=MPI.SUM) / (ntheta * n * n)
scale = 1 / (mean + 1e-5)

cl.data[:] = raw * scale
if args.lam_prbfit > 0:
    cl.ref[0] = cp.asarray(flat * scale)

# ---- Start values and reconstruction ----------------------------------------
cl.vars['proj'][:] = 0
cl.vars['prb'][:] = 1
cl.vars['pos'][:] = cp.array(pos[cl.st_theta:cl.end_theta])

cl.BH()

# ---- Results ----------------------------------------------------------------
my_pos_err = cl.vars['pos'].get() - cl.pos_init.get()
all_pos_err = comm.gather(my_pos_err, root=0)

if rank == 0:
    pos_err = np.concatenate(all_pos_err, axis=0)
    for k, axis in enumerate('yx'):
        e = pos_err[:, k]
        logger.info(f'position errors {axis} (pix): max={np.abs(e).max():.4f}  '
                    f'mean={np.abs(e).mean():.4f}  std={e.std():.4f}')

    prb = cl.vars['prb'].get()
    proj = cl.vars['proj'].get()

    os.makedirs(os.path.dirname(args.h5_out) or '.', exist_ok=True)
    with h5py.File(args.h5_out, 'w') as f:
        f.create_dataset('prb_amp',    data=np.abs(prb)[None])
        f.create_dataset('prb_phase',  data=np.angle(prb)[None])
        f.create_dataset('proj_delta', data=proj.real[None])
        f.create_dataset('proj_beta',  data=proj.imag[None])
        f.create_dataset('pos_err',    data=pos_err)
    logger.info(f'Saved to {args.h5_out}')
