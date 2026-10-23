#!/bin/bash
#PBS -A 17445
#PBS -l select=2:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=01:00:00
#PBS -q debug
#PBS -N AtS1HT000s7
#PBS -j oe
# ===========================================================================
# CONTINUATION 1 of 2 for AtomiumS1 HT RD000.  STEP 7 ALONE.
#
#     qsub polaris_run_c1_step7.sh      # this
#     qsub polaris_run_c2_pass2.sh      # steps15 + pass 2, guards on this one
#
# Job 7755712 did pass 1 correctly (bin2 16:16-16:32, bin1 16:32-16:50 on
# 2026-10-18) and then died in step 7 on a float slab index, from the
# detector-pitch knob that has since been removed.  step7.py bins the slab by
# an int now and cannot hit it again.
# Pass 1's checkpoints survive, so only step 7 onward has to be redone.
#
# TWO NODES ON debug, NOT 64 ON prod.  step7.py is capped at 8 ranks
# (STEP7RANKS below), which is exactly 2 Polaris nodes, and the stage takes
# minutes.  debug cycles in well under an hour; medium has 25 jobs queued.
# Asking for 64 nodes here would buy nothing and wait days.
#
# The invocation is byte-identical to the one HT_RD025/100/300 ran on
# 2026-10-10 -- same config, --iter 1280, --bin 1, default --nslice -- so this
# arm stays comparable with the other three.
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

# Pass 1's bin-1 checkpoint is the only input.  Without this the run would
# restart the fit from whatever older checkpoint is lying around and exit 0.
SEED="/eagle/APS_IRI/vnikitin/20260829/AtomiumS1/Atomium_S1_HT_4K_RD000_004p5nm_0001_rec6_paper_nopos/checkpoints/checkpoint_1280.h5"
SZ=$(stat -Lc %s "${SEED}" 2>/dev/null || echo 0)
if [ "${SZ}" -lt 60000000000 ]; then
    echo "ERROR: pass-1 seed missing or short: ${SEED} is ${SZ} bytes (want ~68.9 GB)."
    exit 1
fi
echo "pass-1 seed ok: ${SEED} (${SZ} bytes)"

# Fits the per-angle drift into drift_round1/correct_correct3D_extra.txt.
echo "=== step7 START $(date) ==="
STEP7RANKS=$(( NTOTRANKS < 8 ? NTOTRANKS : 8 ))
mpiexec ${HOSTOPT} -n ${STEP7RANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_nopos.conf" --iter 1280 --bin 1 --out "${SCRIPT_DIR}/drift_round1" || exit $?

echo "=== c1 DONE $(date) ==="
wc -l "${SCRIPT_DIR}/drift_round1/correct_correct3D_extra.txt"
