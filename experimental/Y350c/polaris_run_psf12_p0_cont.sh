#!/bin/bash
#PBS -A 17445
#PBS -l select=64:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=1:00:00
#PBS -q prod
#PBS -N Y350cps12p0c
#PBS -j oe

# Software environment (modules + conda env). See the Polaris setup notes.
HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../polaris_env.sh"}
# --------------------------

NNODES=$(wc -l < $PBS_NODEFILE)
NRANKS=4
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

# Modules + conda env. env.sh loads PrgEnv-gnu, cray-mpich, cudatoolkit,
# cray-hdf5-parallel and activates the holotomocupy env; it must be sourced
# inside the job, not just at install time, or the cray-mpich-linked mpi4py
# and h5py will not find their libraries.
[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
source "${HTC_ENV}"
echo "python: $(which python)"

# PBS can pin a host but cannot negate one, so a node that comes up with
# cudaErrorDevicesUnavailable can only be filtered from inside the job.
# Must run AFTER the env is sourced: the probe needs cupy.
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

# CONTINUATION of the psf12 p0 half-set, bin 0 only: 1536 -> 1792.
#
# The ladder (bin2 0->1024, bin1 1024->1280, bin0 1280->1536) already ran as
# job 7715221; this picks up its checkpoint_1536.h5 and writes into the same
# path_out, so the arm just grows.  Nothing before bin 0 is re-run.
#
#     qsub polaris_run_psf12_p0_cont.sh
#
# WALLTIME.  Bin 0 measured 204 s / 32 iters on 16 nodes, so 257 iters is
# ~28 min there and ~8 min on 64, plus ~90 s of launch, load and healthcheck.
# 1:00 is generous -- eagle is at 98%, which slows the 125 GiB resume read --
# and costs nothing: job_sort_formula clamps walltime at 6 h, so any request
# below that scores identically.
#
# 64 NODES, NOT 24.  Score accrual is 119 pts/h per node and nothing else is
# under our control (APS_IRI runs at project_priority 2 against 20-25 for the
# INCITE projects ahead of us), so nodes are the only queue lever.  64 is the
# sweet spot rather than the maximum: MPIClass block-distributes both ntheta
# and nzobj, and 256 ranks divides nzobj=2560 exactly (10 each) with ntheta
# 1500 only 2.4% ragged.  99 nodes would accrue more but run 8% imbalanced.

# bin 0: 1x1  n=2048  nobj=2560  iters 1536 -> 1792
echo "=== psf12 p0 bin0 cont START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_p0_bin0_cont.conf" || exit $?

echo "=== psf12 p0 cont DONE $(date) ==="
