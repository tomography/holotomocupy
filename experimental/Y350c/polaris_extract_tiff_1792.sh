#!/bin/bash
#PBS -A 17445
#PBS -l select=2:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=0:30:00
#PBS -q debug
#PBS -N Y350ctiff1792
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


# Re(obj) at iteration 1792 -> cropped TIFF stacks, for FSC.
#
# The psf12 arm only: it is the one the p0/p1 continuation carried past 1536,
# to 1792 (jobs 7758360/7758361).  psf00 is paused at 1536 and is not re-run.
#
#   /eagle/APS_IRI/vnikitin/20240515/Y350c_rec6_psf12_results_1792/{even,odd}
#
# A SEPARATE out dir from the 1536 export on purpose: extract_tiff.py skips a
# slice whose TIFF already exists with the right shape, so writing 1792 into
# Y350c_rec6_psf12_results would silently keep the 1536 data.
#
# 2560^3 cropped by 30 px a side to 2500^3: 23.8 MiB a slice, 58 GiB a set,
# 117 GiB for the pair.  Uncompressed -- these feed FSC, and zlib costs more
# on read than the disk.  Ran in ~4 min an arm at 1536.
#
# No GPU is used, so set_affinity_gpu_polaris.sh is NOT in the mpiexec line.
# Restartable: just qsub it again if it hits the walltime.
#
#     qsub polaris_extract_tiff_1792.sh

echo "=== psf12 iter 1792  $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} python "${SCRIPT_DIR}/extract_tiff.py" \
    --iter 1792 --crop 30 --zcrop 30 \
    --dir even=rec6_psf12_p0 --dir odd=rec6_psf12_p1 \
    --out /eagle/APS_IRI/vnikitin/20240515/Y350c_rec6_psf12_results_1792 || exit $?
echo "=== DONE $(date) ==="
