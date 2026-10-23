#!/bin/bash
#PBS -A 17445
#PBS -l select=2:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=1:00:00
#PBS -q debug
#PBS -N Y350cNs4
#PBS -j oe

# s4.  Fit the per-angle drift from pass 1's bin-1 volume at iteration 1536.
#
# --nslice 512: the bin-1 checkpoint is 1280 in z, --bin 1 halves the search
# grid to 640, and read_slab takes a CENTRED slab while the sample need not be
# centred (the FT arm read the flank at 256 of 1024).  512 of 640 covers 80%.
#
# `debug` at 2 nodes, not debug-scaling at 8: debug-scaling allows one queued
# job per user and the psf00 export is holding that slot (5 h 46 min eligible
# and still waiting).  Dropping to 8 ranks is safe -- --zchunk caps the GPU
# chunk at 32 slices whatever the rank count, so this costs wall time, not
# memory, and step 7 is minutes.  NNODES comes from PBS_NODEFILE, so nothing
# below needs editing to follow the smaller allocation.
#
# The job dry-runs itself first and checks the units line, because a wrong
# scale here produces a plausible drift file that silently corrupts pass 2.
#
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

# Units gate.  nobj0 = 1280*2 = 2560 bin-0 object px, search grid n = 1280/2 =
# 640, so 1 search px must be 2560/640 = 4 file px at correct3d_bin=1.  %g
# drops the trailing zero, hence "= 4 raw", not "= 4.0 raw".
echo "=== s4 units dry-run $(date) ==="
UNITS=$(mpiexec ${HOSTOPT} -n 1 --ppn 1 --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_pre.conf" \
    --iter 1536 --bin 1 --nslice 512 --support 0.8 --dry-run \
    --out "${SCRIPT_DIR}/drift_round1") || exit $?
echo "${UNITS}"
echo "${UNITS}" | grep -q 'units .* = 4 raw detector px = 4 file px at correct3d_bin=1' || {
    echo "ERROR: step7 units line is not 4 raw / 4 file px; the binning is wrong."
    echo "       Refusing to write a drift file that would corrupt pass 2."
    exit 1
}
echo "units ok: 1 search px = 4 file px at correct3d_bin=1"

# -n cannot exceed --nslice (hard SystemExit in step7.py).
STEP7RANKS=$(( NTOTRANKS < 512 ? NTOTRANKS : 512 ))
echo "=== s4 step7 START $(date) ==="
mpiexec ${HOSTOPT} -n ${STEP7RANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_pre.conf" \
    --iter 1536 --bin 1 --nslice 512 --support 0.8 \
    --out "${SCRIPT_DIR}/drift_round1" || exit $?
echo "=== s4 DONE $(date) ==="
