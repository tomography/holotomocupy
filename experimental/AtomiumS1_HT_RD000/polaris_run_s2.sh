#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=01:45:00
#PBS -q prod
#PBS -N AtS1HT000s2
#PBS -j oe
# ===========================================================================
# Atomium S1, 4-distance HT, +-0 px random displacement, 4.5 nm voxels
# -- ESRF ID16A, visit blc17322, beamtime 20260825, collected 2026-09-07.
# THE WHOLE PIPELINE IN ONE JOB:
#
#     qsub polaris_run.sh
#
# TWO PASSES WITH STEP 7 AND A steps15 RE-RUN BETWEEN THEM.  Pass 1 runs the
# bin2->bin1 ladder with the positions frozen, step 7 fits the per-angle drift
# out of the bin-1 volume into drift_round1/, steps15 re-runs from
# start_step=3 to fold that into cshifts_final, and pass 2 then runs the whole
# ladder on drift-corrected data with the positions free.
#
# THE DRIFT GOES IN AT STEP 3, NOT STEP 6.  It used to be handed to step 6,
# which added it to the positions in its forward model -- but step 4's binned
# data, step 4b's measured rotation axis and step 5's Paganin+FBP seed volume
# were all still built from drift-blurred projections.  steps15 fixes every
# consumer at once.  Reader.read_correct3d_extra and the correct3d_extra
# config key are gone; nothing can apply the file behind steps15's back.
#
# RE-SUBMITTING IS SAFE NOW.  step 7 writes into drift_round1/ and steps15
# SUMS whatever correct3d_extra_files names, so a re-run cannot overwrite a
# correction with its own residual the way the old single-file scheme could.
# Pass 1 reads cshifts_final as it stands, so re-running the whole script
# after a finished run refits on top of the correction already in the data --
# a second round.  To make that deliberate, give it its own drift_round2/ and
# name BOTH files; see ../AtomiumS1_FT_RD000/polaris_run.sh, which runs two
# rounds by design.
#
# The FT directories run the full eight-stage two-round loop.  These HT ones
# are the one-round version: same mechanism, one pass of refinement.
#
# To run only part of it, COMMENT OUT the mpiexec lines you do not want.
# Each line ends in `|| exit $?` so a failed stage stops the job instead of
# letting the next level seed itself from a checkpoint that was never written.
#
# What each stage does, how to resume, walltime and disk: see README.md.
#
# THE ROTATION AXIS IS MEASURED BY STEP 4b, not typed in.  center_src=measured
# in config_steps15.conf, so after step 4 and before step 5 steps15 correlates
# opposed (theta, theta+180) pairs of bin-0 PAGANIN projections -- phase, not
# frames -- and folds the answer into cshifts_final.  rotation_center_shift
# must stay 0 in config_steps15.conf AND in all five config_step6_*.conf:
# reader.py adds whatever is there on top, and steps15 cannot see those files.
#
# PER-ANGLE DRIFT COMES ONLY FROM STEP 7.  Nothing in step 3 carries it: the
# ESRF correct_motion.txt / correct_correct3D.txt terms and the step-3 drift
# correlator are all gone.  Pass 1 below reconstructs with the positions
# frozen, step 7 fits the drift from that volume, pass 2 applies it.  So
# losing correct_correct3D_extra.txt loses the whole drift correction, not
# just a refinement of it -- see the re-submission warning above.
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


# --- SPLIT LADDER, LEG 2 of 3: pass 2, bins 2 and 1 -------------------------
# Chained afterok on leg 1 (polaris_run_s1.sh), which leaves cshifts_final
# carrying step 7's drift.  See that script's header for why the ladder is
# split at all.  Measured 36m + 33m at 24 nodes on the HT_RD025 sibling.
#
# bin 2 re-seeds from the step-5 Paganin+FBP volume -- start_iter=0 makes
# find_latest_checkpoint return None -- now on drift-corrected data, and
# positions are free again here (these are the non-_nopos configs).

echo "=== pass2 bin2 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2.conf" || exit $?

echo "=== pass2 bin1 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1.conf" || exit $?

echo "=== LEG 2 DONE $(date) ==="
