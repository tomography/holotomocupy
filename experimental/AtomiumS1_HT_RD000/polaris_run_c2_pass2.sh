#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=03:00:00
#PBS -q prod
#PBS -N AtS1HT000c2
#PBS -j oe
# ===========================================================================
# CONTINUATION 2 of 3 for AtomiumS1 HT RD000.  steps15 +round1, bin2, bin1.
#
# Runs the middle of polaris_run_ladder.sh: fold step 7's drift into
# cshifts_final, then pass 2's bin2 and bin1 with positions free.  Pass 1 and
# step 7 are NOT here -- c1 (job 7760342) did step 7, 7755712 did pass 1 --
# and bin 0 is in c3, because the two do not fit one 3 h slot.
#
# steps15 HERE IS start_step=3, NOT 1.  Job 7749297 already did the 2.75 TiB
# EDF->HDF5 conversion; config_steps15_extra1.conf starts at step 3 so steps
# 1 and 2 are not redone.  Never point this stage at config_steps15.conf.
#
# 24 NODES, AND WHY THE SPLIT.  At 96 ranks bin 0 measures 31.3 s/iter on the
# sibling HT arms (RD300 job 7743103, iter 1312->1344 in 16m43s), so its 256
# iterations are 2h14 -- and this job's three stages are ~2h11 (steps15 ~40
# min, bin2 1024 iters at ~2.5 s, bin1 256 at ~11 s).  Either fits the 3 h
# `small` cap alone; together they do not.  24 nodes also keeps both out of
# `medium`, where the seven psf12 jobs are already queued.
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

# PBS gives no ordering, so this can start before c1's step 7 has run.  Losing
# the drift file loses the WHOLE correction, not a refinement of it, and
# steps15 would carry on with a zero extra term and exit 0 -- hence a hard
# stop.  4001 rows is what HT_RD025/100/300 each wrote on 2026-10-10.
DRIFT="${SCRIPT_DIR}/drift_round1/correct_correct3D_extra.txt"
ROWS=$(wc -l < "${DRIFT}" 2>/dev/null || echo 0)
if [ "${ROWS}" -lt 4000 ]; then
    echo "ERROR: step 7's drift file is missing or short: ${DRIFT} has ${ROWS} rows (want >= 4000)."
    echo "       run polaris_run_c1_step7.sh first."
    exit 1
fi
echo "drift ok: ${DRIFT} (${ROWS} rows)"

# Fold step 7's drift into cshifts_final and rebuild steps 3, 4, 4b, 5.
# start_step=3, so the conversion is not redone -- ~14 min, not 28.
echo "=== steps15 +round1 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15_extra1.conf" || exit $?

# --- PASS 2: the ladder again on drift-corrected data, positions free -------
# bin 2 re-seeds from the step-5 Paganin+FBP volume -- start_iter=0 makes
# find_latest_checkpoint return None -- now on drift-corrected data.

echo "=== pass2 bin2 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2.conf" || exit $?

echo "=== pass2 bin1 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1.conf" || exit $?

echo "=== c2 DONE $(date) -- now qsub polaris_run_c3_bin0.sh ==="
