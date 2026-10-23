#!/bin/bash
#PBS -A 17445
#PBS -l select=48:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=02:00:00
#PBS -q prod
#PBS -N AtS1HT025R
#PBS -j oe

# ===========================================================================
# Atomium S1 -- THE RHO ARM.  One stage, one submission:
#
#     qsub polaris_rho.sh
#
# The rho search is DONE and its pos is being deliberately HALVED.  This runs
# the whole 1280 -> 1536 stretch again with
#
#   rho=1.0,0.025,0.04,0   half the pos the bin-0 search found (0.08, jobs
#                       7743101-103, started from 1.0,0.05,0.01,0).  At 0.08
#                       RD100's positions ran away to 211 px past iter 1440
#                       and RD300 grew outliers, so 0.08 is marginal at bin 0
#                       however well it scored over 16-iteration trials.  prb
#                       is the search's answer and is shared by all three arms
#                       -- RD300 picked 0.0125, but 0.025 scored 2.5968e-04
#                       against its 2.5957e-04, 0.04% -- which keeps rho from
#                       being a confound between RD levels.
#
# From 1280, not 1376: the halved rho has to act over the whole stretch rather
# than be grafted onto 96 iterations taken at 0.08.  So the seed is the
# baseline symlink again and the start_iter=1280 hand-off guard below is live.
#
# THIS OVERWRITES the 1280-1536 run of 2026-10-13/14 in the same path_out.  Its
# convergence record is kept in AtomiumS1_results/data/conv_all.csv and the two
# conv_new_*.png figures; the volumes are not kept.
#
# WALLTIME.  48 nodes, measured: 18.1 s an iteration over leg 2's whole main
# loop (jobs 7743648-50) against 31.3 s on 24 nodes -- a 1.7x speedup,
# super-linear, because the per-rank arrays halve and the node leaves memory
# pressure.  256 iterations is then 77 min, plus ~5 min to load and ~3 min for
# the closing writes: ~85 of the 120 asked for, 29% headroom.  25-99 nodes
# routes to `medium` (6 h cap) rather than `small` (3 h).  If it does hit the
# wall, checkpoint_step=32 makes it recoverable: move start_iter to the last
# checkpoint written.
#
# DISK.  A bin-0 checkpoint is 550 GB and checkpoint_step=32 writes 8 of them
# over 256 iterations, so this arm costs 4.4 TB and the three HT arms 13.2 TB;
# the four FT arms add 17.6 TB.  They overwrite what the last round wrote in
# the same path_out, so the net cost is only the extra checkpoints, against
# the 60 TB free on APS_IRI on 2026-10-14 (440 of 500 TB used).  DO NOT put the output under
# BrainImagingML: it holds 1 PB but its quota is 1M and ENFORCED, and every
# write there fails with EDQUOT, including a 747-byte file.
#
# Every checkpoint between 1280 and 1536 is dead weight once the run lands --
# 3.8 TB an arm.  Prune all but 1536 when it finishes.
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



# The seed is a symlink into the baseline run, so every test follows it (-L).
# With no seed find_latest_checkpoint returns None and step 6 restarts from
# the Paganin volume SILENTLY, exit 0, three hours of wrong reconstruction.
CFG="${SCRIPT_DIR}/config_step6_bin0_new.conf"
OUT="$(sed -n 's/^path_out=\([^ #]*\).*/\1/p' "${CFG}")"
IT="$(sed -n 's/^start_iter=\([0-9]*\).*/\1/p' "${CFG}")"
SEED="$(printf '%s/checkpoints/checkpoint_%04d.h5' "${OUT}" "${IT}")"
SZ=$(stat -Lc %s "${SEED}" 2>/dev/null || echo 0)
if [ "${SZ}" -lt 60000000000 ]; then
    echo "ERROR: bin-0 seed missing or short: ${SEED} is ${SZ} bytes (want ~68.7 GB)."
    echo "       refusing to restart from the Paganin volume."
    exit 1
fi
# A real file here means the symlink was replaced by a run of this arm -- fine
# on a resume (start_iter has moved), wrong if start_iter is still 1280.
if [ "${IT}" = "1280" ] && [ ! -L "${SEED}" ]; then
    echo "ERROR: ${SEED} is not a symlink to the baseline run."
    echo "       start_iter=1280 expects the hand-off, not a file this arm wrote."
    exit 1
fi
echo "seed: ${SEED} -> $(readlink -f "${SEED}")  (${SZ} bytes)"

echo "=== s8rho bin0 estimate_rho START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${CFG}" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
