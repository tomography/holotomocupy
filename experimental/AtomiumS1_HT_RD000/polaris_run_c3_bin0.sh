#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=03:00:00
#PBS -q prod
#PBS -N AtS1HT000c3
#PBS -j oe
# ===========================================================================
# CONTINUATION 3 of 3 for AtomiumS1 HT RD000.  PASS 2, BIN 0.
#
#     qsub -W depend=afterok:<c2 jobid> polaris_run_c3_bin0.sh
#
# SUBMIT IT HELD ON c2, not bare.  The seed guard below would catch an
# out-of-order start, but only by burning the slot and needing a resubmit.
# The cost of the dependency is real: a held job accrues no eligible_time, so
# this one starts its queue wait from zero when c2 finishes.  qalter cannot
# add the dependency afterwards -- ALCF's account_check hook rejects it -- so
# it has to go on the qsub line.
#
# bin 0: 1x1  n=4096   iter 1280 -> 1536, lam_laplacian=0.  Its own job
# because 256 iterations at 96 ranks is 2h14 (31.3 s/iter, measured on RD300
# job 7743103, iter 1312->1344 in 16m43s) and c2's three stages are another
# 2h11 -- neither leaves room for the other inside the 3 h `small` cap.
#
# If this hits the wall, raise start_iter in config_step6_bin0.conf to the
# highest checkpoint on disk and resubmit this same script; checkpoint_step
# in that config means nothing before the wall is lost.
# ===========================================================================

# --- user configuration ---
# Software environment (modules + conda env). See the Polaris setup notes.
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

# Modules + conda env. env.sh loads PrgEnv-gnu, cray-mpich, cudatoolkit,
# cray-hdf5-parallel and activates the holotomocupy env; it must be sourced
# inside the job, not just at install time, or the cray-mpich-linked mpi4py
# and h5py will not find their libraries.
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

# PBS gives no ordering, so this can start before c2.  With no seed,
# find_latest_checkpoint returns None and step 6 silently restarts bin 0 from
# the Paganin volume -- hours of wrong reconstruction that exits 0.  The seed
# must also be newer than step 7's drift file, or it is a pre-drift leftover.
SEED="/eagle/APS_IRI/vnikitin/20260829/AtomiumS1/Atomium_S1_HT_4K_RD000_004p5nm_0001_rec6_paper/checkpoints/checkpoint_1280.h5"
DRIFT="${SCRIPT_DIR}/drift_round1/correct_correct3D_extra.txt"
SZ=$(stat -Lc %s "${SEED}" 2>/dev/null || echo 0)
if [ "${SZ}" -lt 60000000000 ]; then
    echo "ERROR: pass-2 bin-1 seed missing or short: ${SEED} is ${SZ} bytes (want ~68.9 GB)."
    echo "       run polaris_run_c2_pass2.sh first."
    exit 1
fi
if [ ! "${SEED}" -nt "${DRIFT}" ]; then
    echo "ERROR: seed is STALE: ${SEED} is not newer than ${DRIFT}"
    echo "       it predates the drift correction; refusing to seed bin 0 from it."
    exit 1
fi
echo "pass-2 seed ok: ${SEED} (${SZ} bytes)"

echo "=== pass2 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin0.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
