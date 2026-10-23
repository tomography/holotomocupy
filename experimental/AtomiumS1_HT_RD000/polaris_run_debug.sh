#!/bin/bash
#PBS -A 17445
#PBS -l select=10:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=00:59:00
#PBS -q debug-scaling
#PBS -N AtS1HT000d
#PBS -j oe
# ===========================================================================
# FIRST END-TO-END EXERCISE of the RD000 data path -- NOT a reconstruction.
#
#     qsub polaris_run_debug.sh
#
# config_steps15.conf has start_step=1, so this runs 1 (NXtomo -> HDF5),
# 2 (preprocess), 3 (shifts), 4 (resample), 4b (axis) and 5 (Paganin + FBP).
# It stops there: the iterative ladder is polaris_run.sh's job, and bin 2
# would not finish inside the hour this queue allows.  If the conversion runs
# out of clock, re-submit with start_step raised -- steps 1-2 are the only
# ones whose output does not change.
#
# WHAT IT IS CHECKING, and none of it has been run on this scan before:
#
#   the nxvds frame path   this is the one AtomiumS1 scan read through the
#                 NXtomos rather than the EDFs.  Only <pfile>_1_/ was staged,
#                 so Layout takes ndist=4 from the four plane NXtomos and
#                 every frame comes from the virtual dataset over the raw
#                 balor files.  A virtual source that does not resolve reads
#                 as zeros rather than erroring -- check the frames.
#   random        ZERO here, and no file: +-0 px was commanded, so ESRF wrote
#                 no projections/*.txt and step 3 substitutes zeros with a
#                 warning.  Expect four of those warnings and no error.
#   rhapp         inter-plane residual, estimate_rhapp.py -- real, ndist=4.
#                 RD000 has no rhapp.mat, so nothing cross-checks it here;
#                 RD025 is where the estimator was validated.
#   the axis      step 4b, from opposed (theta, theta+180) pairs of bin-0
#                 Paganin projections.  Never measured for RD000 and not
#                 inherited; RD300 is the scan with an ESRF number to check.
#
# motion_src=none, so there is no retake drift term: step 7 owns the whole
# drift, and this job stops well short of it.
#
# Run the estimators HERE, not on a login node: a handful of 4096^2 FFTs per
# plane, and the login nodes sit at load ~70 where one of them costs 69 s.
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

echo "=== DEBUG RUN DONE $(date) ==="
echo "Read back: the four 'no commanded displacement ... using zeros' warnings,"
echo "the 'rhapp per-plane mean' line, the 'Step 4b: axis verify -- residual'"
echo "line, and ${SCRIPT_DIR}/shifts.png"
