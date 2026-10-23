#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=01:30:00
#PBS -q prod
#PBS -N AtS1FT300c12
#PBS -j oe
# ===========================================================================
# Atomium S1, SINGLE-distance FT, +-300 px random displacement, 4.5 nm voxels
# -- ESRF ID16A, proposal blc17322, beamtime 20260825, scan _0001.
# FINISHES the PSF (psf_sigma=1.2) arm at bin 0: 1408 -> 1472.
#
#     qsub polaris_run_cont_psf12.sh
#
# The psf_sigma=0 sibling is polaris_run_cont_psf00.sh.  They write to
# different path_out trees and can be queued at the same time.
#
# ONE STAGE, ONE mpiexec LINE.  Everything upstream -- steps 1-5, the two-pass
# drift loop, the bin2 -> bin1 -> bin0 ladder -- is done and lives in
# polaris_run.sh.  Its bin-0 rung (stage s8d12) asked for 1280 -> 1536 and was
# killed at walltime at 1408; this file carries it on.
#
# 24 NODES IS NOT A SPEED CHOICE, IT IS THE SMALLEST THAT FITS.  obj, proj,
# proj_tmp and data are pinned HOST arrays split over the ranks, so the
# per-node footprint scales as 1/nodes: 346 GiB/node at 24, but 830 GiB/node
# at 10 -- a Polaris node has 512 GB.  48 nodes would fit (176 GiB/node) and
# halve the wall time, but routes to prod/medium instead of prod/small.
#
# 1.5 h, 64 ITERATIONS.  The measured 24-node cost is ~1350 s per 32
# iterations (jobs 7739872/7739873, 2026-10-13), but the FIRST block after a
# resume is slower -- 2420 s in the RD000 job -- so budget ~7 min to load +
# 2420 + 1350 = ~70 min.  Going on to 1536 instead would need 3 h.
#
# TARGET 1472, NOT 1473.  niter=1473 means the last iteration EXECUTED is
# 1472, and vis_debug only writes when i %% checkpoint_step == 0 -- there is no
# flush after the loop.  1472 = 46 x 32, so the final state does get saved.
#
# IF THIS JOB IS ALSO CUT SHORT, set start_iter in config_step6_psf12_bin0_cont.conf
# to the highest checkpoint_NNNN on disk: find_latest_checkpoint globs
# checkpoint_*{start_iter:04}.h5, so it finds the checkpoint you NAME, not the
# newest one.
# ===========================================================================

# --- user configuration ---
HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../polaris_env.sh"}
# HEALTHCHECK=0  skips the ~30 s GPU probe;  RUN_NODES=N  uses N healthy nodes.
# --------------------------

NNODES=$(wc -l < $PBS_NODEFILE)
NRANKS=4          # one rank per Polaris A100
NTHREADS=4
NDEPTH=8
export NTOTRANKS=$(( NNODES * NRANKS ))

# Directory the job was submitted from (PBS_O_WORKDIR when submitted via qsub;
# falls back to the script's own directory for local ./polaris_run.sh testing).
# Plain $(pwd) does NOT work: PBS starts the job in $HOME, not where you qsub'd.
SCRIPT_DIR="${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
rec_dir="$(dirname "${SCRIPT_DIR}")"

cd "${rec_dir}"
exec > >(tee "${SCRIPT_DIR}/slurm-${PBS_JOBID}.out") 2>&1

echo "Sample dir:  ${SCRIPT_DIR}"
echo "Rec dir:     ${rec_dir}"
echo "Jobid: $PBS_JOBID"
echo "Running on host: $(hostname)"
echo "Running on nodes: $(cat $PBS_NODEFILE)"
echo "NUM_OF_NODES=${NNODES}  TOTAL_NUM_RANKS=${NTOTRANKS}  RANKS_PER_NODE=${NRANKS}"

# Modules + conda env.  Must be sourced inside the job, not just at install
# time, or the cray-mpich-linked mpi4py and h5py will not find their libraries.
[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
source "${HTC_ENV}"
echo "python: $(which python)"

# Drop nodes whose GPUs cannot take a CUDA context.  PBS has no Slurm-style
# --exclude -- `-l select=` can pin a host but cannot negate one -- so a node
# that comes up with cudaErrorDevicesUnavailable can only be filtered from
# inside the job.  Must run AFTER env.sh: the probe needs cupy.
HOSTOPT=""
if [ "${HEALTHCHECK:-1}" = "1" ]; then
    GOOD="${SCRIPT_DIR}/nodes.good.${PBS_JOBID}"
    bash "${rec_dir}/gpu_healthcheck.sh" "${GOOD}" "${NRANKS}" "${RUN_NODES:-1}" || { echo "ERROR: too few healthy nodes in this allocation; aborting."; exit 1; }
    head -n "${RUN_NODES:-$(wc -l < "${GOOD}")}" "${GOOD}" > "${GOOD}.run"
    NNODES=$(wc -l < "${GOOD}.run")
    export NTOTRANKS=$(( NNODES * NRANKS ))
    HOSTOPT="--hostfile ${GOOD}.run"
    echo "Running on ${NNODES} healthy nodes  TOTAL_NUM_RANKS=${NTOTRANKS}"
fi

# --- the pipeline -----------------------------------------------------------

# bin 0: 1x1  n=4096   psf_sigma=1.2   resumes from the checkpoint start_iter names
echo "=== cont psf12 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0_cont.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
