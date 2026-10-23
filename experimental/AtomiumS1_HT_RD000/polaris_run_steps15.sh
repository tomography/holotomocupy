#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=02:40:00
#PBS -q prod
#PBS -N AtS1HT000c
#PBS -j oe
# ===========================================================================
# STAGE 1 OF THE RD000 PIPELINE: the conversion, on production hardware.
#
#     qsub polaris_run_steps15.sh
#
# config_steps15.conf has start_step=1, so this runs 1 (NXtomo -> HDF5),
# 2 (preprocess), 3 (shifts + rhapp), 4 (resample), 4b (axis) and 5 (Paganin
# + FBP), and stops.  The iterative ladder is polaris_run.sh's job.
#
# WHY THIS EXISTS ALONGSIDE polaris_run_debug.sh.  That script runs the same
# six steps but on debug-scaling: 10 nodes and a 59 min hard cap.  This scan
# has never been converted, and stage 1 reads every frame of all four planes
# -- 4 x 4063 x 4096^2 uint16, about 508 GB off Lustre -- before step 5 does
# Paganin + FBP at three bin levels.  An hour is not a safe budget for that,
# and a cut-off mid-step-4 leaves a half-written resample tree.  24 nodes in
# `small` (10-24 nodes, 3 h cap) is the same work with 2.4x the ranks and
# 2 h 40 of clock.  Use the debug script to exercise the path, this one to
# produce the data the ladder consumes.
#
# WHY NOT THE WHOLE PIPELINE IN ONE JOB.  polaris_run.sh has all eight stages
# uncommented but is also sized at 2 h 40, which only covers one of them --
# the three sibling HT directories each run it with a single mpiexec line
# live.  Stage 1 has no measured timing on this scan, so it goes first and on
# its own; the ladder is sized from what it reports.
#
# SAFE TO RE-SUBMIT.  Steps 1-2 are the only ones whose output does not
# change, so a re-run that raises start_step skips just those.  Nothing here
# writes into a _rec6_* tree.
#
# WHAT IT IS CHECKING, none of it previously run on this scan:
#
#   the nxvds frame path   the one AtomiumS1 scan read through the NXtomos
#                 rather than the EDFs.  Only <pfile>_1_/ was staged, so
#                 Layout takes ndist=4 from the four plane NXtomos and every
#                 frame -- and now every count -- comes from them.  A virtual
#                 source that does not resolve reads as zeros rather than
#                 erroring, silently.
#   random        ZERO here, and no file: +-0 px was commanded, so ESRF wrote
#                 no projections/*.txt and step 3 substitutes zeros with a
#                 warning.  Expect four of those warnings and no error.
#   rhapp         inter-plane residual, estimate_rhapp.py -- real, ndist=4.
#                 RD000 has no rhapp.mat, so nothing cross-checks it here.
#   the axis      step 4b, from opposed (theta, theta+180) pairs of bin-0
#                 Paganin projections.  Never measured for RD000.
#
# motion_src=none, so there is no retake drift term: step 7 owns the whole
# drift, and this job stops well short of it.
# ===========================================================================

HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../polaris_env.sh"}

NNODES=$(wc -l < $PBS_NODEFILE)
NRANKS=4          # one rank per Polaris A100
NTHREADS=4
NDEPTH=8
export NTOTRANKS=$(( NNODES * NRANKS ))

SCRIPT_DIR="${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
rec_dir="$(dirname "${SCRIPT_DIR}")"

cd "${rec_dir}"
exec > >(tee "${SCRIPT_DIR}/slurm-${PBS_JOBID}.out") 2>&1

echo "Sample dir:  ${SCRIPT_DIR}"
echo "Jobid: $PBS_JOBID"
echo "Running on nodes: $(cat $PBS_NODEFILE)"
echo "NUM_OF_NODES=${NNODES}  TOTAL_NUM_RANKS=${NTOTRANKS}  RANKS_PER_NODE=${NRANKS}"

[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
source "${HTC_ENV}"
echo "python: $(which python)"

# Drop nodes whose GPUs cannot take a CUDA context; PBS cannot negate a host.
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

# The estimators run inside step 3 and cache to <path_out>/measured/.  Delete
# the cache to force a re-measure; the name carries motion_src, so switching
# that setting cannot pick up a rhapp measured against the other one.
echo "=== steps15 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15.conf" || exit $?

echo "=== STAGE 1 DONE $(date) ==="
echo "Read back: the four 'no commanded displacement ... using zeros' warnings,"
echo "the 'rhapp per-plane mean' line, the 'Step 4b: axis verify -- residual'"
echo "line, and ${SCRIPT_DIR}/shifts.png"
echo "Then size the ladder from the per-step timings above and qsub polaris_run.sh."
