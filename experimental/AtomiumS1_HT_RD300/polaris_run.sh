#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=02:40:00
#PBS -q prod
#PBS -N AtS1HT300
#PBS -j oe
# ===========================================================================
# Atomium S1, 4-distance HT, +-300 px random displacement, 4.5 nm voxels
# -- ESRF ID16A, visit blc17322, collected 2026-09-07.
# THE WHOLE PIPELINE IN ONE JOB:
#
#     qsub polaris_run.sh
#
# To run only part of it -- steps 1-5 already done, or resuming after a
# preemption -- COMMENT OUT the mpiexec lines at the bottom that you do not
# want.  Each line ends in `|| exit $?` so a failed stage stops the job
# instead of letting the next level seed itself from a checkpoint that was
# never written.
#
# What each stage does, the rotation-centre sweep to run before the ladder,
# how to resume, walltime and disk: see README.md, "Running it on Polaris".
#
# AS OF 2026-09-07 step 3 has no <pfile>/projections/<pfile>_000k.txt on eagle
# -- the commanded random displacement -- because nxtomomill has not run on
# this scan yet.  Steps 1-2 can be run meanwhile (start_step=1, and comment
# out the step6 lines below).  See README.md, "What is still missing".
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
# just a refinement of it.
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

# --- the pipeline; comment out a line to skip that stage ---------------------

# PASS 1 ---------------------------------------------------------------------
# EDF->HDF5, preprocess, shifts, binned data, Paganin+FBP for bins 2,1,0
# [full] echo "=== steps15 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15.conf" || exit $?

# Pass 1 runs the *_nopos.conf variants: rho[2]=0, so the positions stay at the
# cshifts_final step 3 computed and step7 below measures the sample's drift
# rather than a residue of a refinement that already happened (step7.py's own
# docstring warns about exactly that bias).  They also write to a separate
# path_out, _rec6_paper_nopos, so pass 2 cannot overwrite the volume step7 was
# derived from and step7 can be re-run or re-tuned without redoing pass 1.

# bin 2: 4x4  n=1024   iter 0 -> 1024    positions frozen
# [full] echo "=== pass1 bin2 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2_nopos.conf" || exit $?

# bin 1: 2x2  n=2048   iter 1024 -> 1280, resumes from the bin-2 checkpoint
# [full] echo "=== pass1 bin1 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1_nopos.conf" || exit $?

# STEP 7 ---------------------------------------------------------------------
# Fits the per-angle drift into drift_round1/correct_correct3D_extra.txt.
# STEPS15 APPLIES IT, NOT STEP 6: the steps15 re-run below names the file in
# correct3d_extra_files and folds it into cshifts_final as a step-3 term, so
# step 4's binned data, step 4b's measured axis and step 5's Paganin+FBP seed
# volume all see it -- not just step 6's forward model, which is where it used
# to go and which left the seed volume drift-blurred.  Under mpiexec it splits its z
# slices over the ranks and allreduces the 256-bin histogram, so the answer
# does not depend on -n -- checked bit-for-bit, 1 rank against 4.
#   -n 8         ~6x one GPU, so ~2 min at --bin 1.  What does not scale is
#                the shift: a vertical shift mixes z, so every rank repeats it,
#                and that is 4% of an evaluation.  -n cannot exceed --nslice.
#   bin1_nopos   read the PASS-1 (frozen) volume out of _rec6_paper_nopos, not the
#                refined pass-2 one.  This is the whole point of the split.
#   --iter 1280  the pass-1 bin-1 hand-off.  The default (0) means "highest
#                checkpoint present", and path_out is shared by both rungs.
#   --bin 1      search on the 1024 grid while reading the better-converged
#                bin-1 volume.  Unit-safe: the written file is in correct3d_bin
#                px whatever grid the search ran on.
#   --ntheta     unset: the default searches a quarter of the scan's angles,
#                on an even stride.  The fit is a low-order polynomial and is
#                written back onto every angle, so the output is unchanged.
# [full] echo "=== step7 START $(date) ==="
# the healthcheck may have left fewer nodes than the 2 this wants
STEP7RANKS=$(( NTOTRANKS < 8 ? NTOTRANKS : 8 ))
# [full] mpiexec ${HOSTOPT} -n ${STEP7RANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_nopos.conf" --iter 1280 --bin 1 --out "${SCRIPT_DIR}/drift_round1" || exit $?

# Fold step 7's drift into cshifts_final and rebuild everything downstream of
# it: steps 3, 4, 4b and 5.  start_step=3 skips the EDF conversion, which has
# not changed.  Nothing is cached, so step 4b re-measures the rotation axis
# against the new shifts -- which is what you want, it measures a residual.
# [full] echo "=== steps15 +round1 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15_extra1.conf" || exit $?

# PASS 2 ---------------------------------------------------------------------
# bin 2 re-seeds from the step-5 Paganin+FBP volume (start_iter=0 makes
# find_latest_checkpoint return None), now on drift-corrected data.
# Step 7's drift is only read at bin 2, the one rung with start_iter=0, where
# Reader.read_pos adds it to cshifts_final; bin 1 and bin 0 inherit it through
# the checkpoint, and re-adding would double count.
# [full] echo "=== pass2 bin2 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2.conf" || exit $?

# bin 1: 2x2  n=2048   resumes from the checkpoint the bin-2 run left
# [full] echo "=== pass2 bin1 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1.conf" || exit $?

# bin 0: 1x1  n=4096   resumes from the checkpoint the bin-1 run left
# [full] echo "=== pass2 bin0 START $(date) ==="
# [full] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin0.conf" || exit $?

# PSF ARM psf12 ---------------------------------------------------------------
# bin 0 only, psf_sigma=1.2.  Everything above is the baseline pipeline and is
# already done for this scan, so it is commented out.  This arm has no bin-2 or
# bin-1 rung: it resumes from the baseline's checkpoint_1280.h5, symlinked into
# its own path_out (_rec6_paper_psf12) so the baseline volume is not touched.
echo "=== psf12 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
