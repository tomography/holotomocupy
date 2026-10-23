#!/bin/bash
#PBS -A 17445
#PBS -l select=48:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=03:00:00
#PBS -q prod
#PBS -N AtS1HT300c12
#PBS -j oe
# ===========================================================================
# Atomium S1, 4-distance HT, +-300 px random displacement, 4.5 nm voxels.
# LONG CONTINUATION of the PSF arm (psf_sigma=1.2), bin 0, 1536 -> 5000.
#
#     qsub polaris_run_cont_psf12.sh
#
# The baseline sibling is polaris_run_cont_psf00.sh.  They write to
# different path_out trees and can be queued at the same time.
#
# ONE STAGE, ONE mpiexec LINE.  Everything upstream -- steps 1-5, the two-pass
# drift loop, the bin2 -> bin1 -> bin0 ladder up to iteration 1536 -- is done
# and lives in polaris_run.sh.  This file only carries bin 0 further.
#
# IT TAKES ABOUT SIX SUBMISSIONS.  At 24 nodes a bin-0 iteration cost ~31 s
# (conv_bin0.csv: ~1000 s per 32 iterations); 48 nodes should be ~16 s, so a
# 3 h job does roughly 600 iterations and 1536 -> 5000 is ~3464 of them.
# BETWEEN SUBMISSIONS, EDIT start_iter in config_step6_psf12_bin0_cont.conf
# to the highest checkpoint_NNNN in the checkpoints directory.  Resume is by
# hand on purpose: find_latest_checkpoint globs checkpoint_*{start_iter:04}.h5,
# so it finds the checkpoint you name, not the newest on disk.
#
# 48 NODES ROUTES TO medium, NOT small.  prod's small route caps at 24 nodes
# and 3 h; medium is 25-99 nodes and allows up to 6 h, so the walltime here
# could be doubled to halve the number of submissions.  max_queued is 10 per
# project per route queue, counted separately from the small-route jobs.
#
# DISK.  A bin-0 checkpoint is 550 GB and nothing prunes them, so
# checkpoint_step is 250 rather than 32: ~2-3 writes per job, 1.1-1.65 TB per
# job.  Delete the superseded ones between submissions -- only the checkpoint
# named by the next start_iter has to survive.  Eagle had 53 TB free on
# 2026-10-12.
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

# bin 0: 1x1  n=4096   psf_sigma=1.2 resumes from the checkpoint start_iter names
echo "=== cont psf12 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0_cont.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
