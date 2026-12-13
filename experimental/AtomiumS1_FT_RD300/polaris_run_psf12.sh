#!/bin/bash
#PBS -A 17445
#PBS -l select=64:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=01:00:00
#PBS -q prod
#PBS -N AtS1FT300p12
#PBS -j oe
# ===========================================================================
# Atomium S1, SINGLE-distance FT, +-300 px, 4.5 nm voxels.  PSF arm (psf_sigma=1.2),
# bin 0, RESTARTED at 1280 and running to 2048.
#
#     qsub polaris_run_psf12.sh
#
# This replaces the 1280 -> ~1500 stretch already in path_out, which ran the
# wrong pos step; the config now carries the corrected one.  The 1280
# checkpoint is a SYMLINK into the baseline tree and is never written through
# -- rec_mpi.py refuses to checkpoint at start_iter on a resumed run.
#
# SEVERAL SUBMISSIONS.  At 64 nodes a 1 h job does ~200 iterations, so
# 1280 -> 2048 takes three or four.  BETWEEN SUBMISSIONS, EDIT start_iter in
# config_step6_psf12_bin0.conf to the highest checkpoint_NNNN on disk: resume
# is by hand on purpose, since find_latest_checkpoint globs the iteration you
# name rather than taking the newest.
#
# 64 NODES ROUTES TO medium (25-99 nodes), where max_queued is 10 per project.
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
# --exclude, so a node that comes up with cudaErrorDevicesUnavailable can only
# be filtered from inside the job.  Must run AFTER env.sh: the probe needs cupy.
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
echo "=== psf12 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
