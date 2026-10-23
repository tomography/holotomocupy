#!/bin/bash
#PBS -A 17445
#PBS -l select=48:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=02:30:00
#PBS -q prod
#PBS -N AtS1FT300R
#PBS -j oe

# ===========================================================================
# Atomium S1 -- THE RHO ARM.  One stage, one submission:
#
#     qsub polaris_rho.sh
#
# The same bin-0 rung as polaris_run.sh's s8d, with one change:
#
#   rho=1.0,0.00625,0.01,0  half the pos RD100's bin-0 search found (0.02,
#                       job 7743646, started from 1.0,0.05,0.01,0).  The
#                       search's own 0.02 ran the whole sweep once and left
#                       two arms with moved positions -- RD025 took a
#                       non-convex step at iter 1529 and jumped to 10 px,
#                       RD300 carried 2.7-9.6 px outliers from 1440 -- so
#                       this round halves it.  prb is the search's answer
#                       unchanged, and the same as bin 2's.  HT runs
#                       1.0,0.025,0.04,0, likewise halved, so the FT/HT
#                       asymmetry in rho is real, not an inheritance artefact.
#
# THIS OVERWRITES the 1280-1536 run of 2026-10-14 in the same path_out.  Its
# convergence record is kept in AtomiumS1_results/data/conv_all.csv and the
# two conv_new_*.png figures; the volumes are not kept.
#
# Output goes to _rec6_paper_new, seeded by a SYMLINK to the baseline
# checkpoint_1280.h5.  Step 6 never rewrites iter == start_iter on a resumed
# run, so nothing here writes the baseline.  bin 0 only, psf00 only.
#
# WHY estimate_rho IS OFF HERE.  RD100 has already answered it, and the
# answer is being deliberately overridden -- a search would just put 0.02
# back.  Besides which, the first attempt (7743097-100) left it on at 24 nodes and all four arms
# died at the 3 h wall having logged the search header and nothing else --
# not one trial, no checkpoint.  estimate_rho_coord opens with
#
#     snap_vars = {k: v.copy() for k, v in vars.items()}
#
# and that single line took 2 h 17 (FT000) to 2 h 28 (FT300); on HT it takes
# 4 s.  vars is PINNED host memory, which the kernel cannot reclaim, and FT's
# arrays are three times HT's: per node (4 ranks) 373 GB pinned against
# Polaris's 512 GB, so the +91 GB snapshot puts the node in permanent direct
# reclaim.  HT sits at 211 GB and never notices.  With estimate_rho=False no
# snapshot is taken at all, so this cannot recur.
#
# 48 NODES ANYWAY, for speed: it halves every per-rank array (-> 190 GB/node,
# i.e. HT's footprint) and 25-99 nodes routes to `medium`, whose walltime cap
# is 6 h, where 10-24 nodes routes to `small` and is capped at 3 h.
#
# WALLTIME.  Now measured on FT at 48 nodes rather than extrapolated from
# HT: 24.3 s an iteration in the main loop (jobs 7744124-26), against 43.3 s
# on 24 nodes -- a 1.8x speedup, super-linear because the per-rank arrays
# halve and the node leaves memory pressure.
#
#     load + Initial err                                   ~5 min
#     main loop, 1280 -> 1536, 256 iters                   ~104 min
#     closing writes                                        ~3 min
#                                                       ~112 of 150 min
#
# FT000 went wall-to-done in 109 min last round, so 2 h 30 leaves ~25%.  The
# earlier 4 h ask covered a rho search that no longer runs here.
#
# If it still hits the wall, checkpoint_step=32 makes it recoverable (which
# the 24-node attempt was not -- it wrote nothing): move start_iter in
# config_step6_bin0_new.conf to the last checkpoint written.
#
# DISK.  A bin-0 checkpoint is 550 GB and checkpoint_step=32 writes 8 of them
# over 256 iterations, so this arm costs 4.4 TB and the four FT arms 17.6 TB.
# The three HT arms add 5 x 550 GB x 3 = 8.3 TB, 25.9 TB in all, against the
# 84 TB free on APS_IRI on 2026-10-14 (416 of 500 TB used).  DO NOT put the
# output under BrainImagingML: it holds 1 PB but its quota is 1M and
# ENFORCED, and every write there fails with EDQUOT, including a 747-byte
# file.  Measured 2026-10-13, not inferred.
#
# Watch the log: every rho trial prints at WARNING ("prb=0.05  err=..."), and
# the search ends with "estimate_rho_coord: final rho = [...]".  If the gap
# between "Initial err" and "estimate_rho_coord: start from" is more than a
# minute or two, the snapshot is thrashing again -- kill it rather than pay
# for the wall.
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

# step7 splits z over the ranks and allreduces the 256-bin histogram, so the
# answer does not depend on -n (checked bit-for-bit, 1 rank against 4).  What
# does not scale is the shift: a vertical one mixes z, so every rank repeats
# it, 4% of an evaluation.  -n cannot exceed --nslice (hard SystemExit).
STEP7RANKS_256=$(( NTOTRANKS < 256 ? NTOTRANKS : 256 ))
STEP7RANKS_512=$(( NTOTRANKS < 512 ? NTOTRANKS : 512 ))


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
