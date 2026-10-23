#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=03:00:00
#PBS -q prod
#PBS -N AtS1FT100
#PBS -j oe
# ===========================================================================
# Atomium S1, SINGLE-distance FT, +-100 px random displacement, 4.5 nm voxels
# -- ESRF ID16A, proposal blc17322, beamtime 20260825, scan _0001.
# THE WHOLE PIPELINE:
#
#     qsub polaris_run.sh
#
# EIGHT STAGES: A TWO-ROUND DRIFT LOOP, THEN THE PRODUCTION LADDER.
#
#   s1  steps15        config_steps15.conf          start_step=1, no drift term
#   s2  step6  bin2    *_bin2_nopos1.conf           iter 0 -> 512, positions frozen
#   s3  step7          --iter 512  --out drift_round1/
#   s4  steps15        config_steps15_extra1.conf   start_step=3, + round 1
#   s5  step6  bin2    *_bin2_nopos2.conf           iter 0 -> 1024, frozen
#       step6  bin1    *_bin1_nopos2.conf           iter 1024 -> 1280, frozen
#   s6  step7          --iter 1280 --out drift_round2/
#   s7  steps15        config_steps15_extra2.conf   start_step=3, + rounds 1 AND 2
#   s8  step6  bin2/1/0  the unsuffixed configs     POSITIONS FREE
#
# WHY THE DRIFT GOES IN AT STEP 3, NOT STEP 6.  Step 7 fits the per-angle
# drift out of a finished volume.  It used to be handed to step 6, which added
# it to the positions in its forward model -- but step 4's binned data, step
# 4b's measured rotation axis and step 5's Paganin+FBP seed volume were all
# still built from drift-blurred projections.  Folding it into cshifts_final
# in step 3 instead fixes every consumer at once, which is why stages 4 and 7
# re-run steps15 from start_step=3 rather than editing a step-6 config.
#
# THE ROUNDS ACCUMULATE, THEY DO NOT REPLACE.  Once round 1's correction is in
# the data, round 2's step 7 measures only what is LEFT.  So
# config_steps15_extra2.conf names BOTH files and steps15 sums them; dropping
# round 1 there would silently undo it.  This is also why each round has its
# own path_out (_nopos1, _nopos2) and its own drift_roundN/ directory: nothing
# overwrites the volume an earlier fit was derived from, and re-running a
# round is cheap and safe.
#
# ROUND 1 IS DELIBERATELY CHEAP.  513 bin-2 iterations and a coarse step-7
# search.  Its job is to get the bulk of the drift out of the way before the
# expensive round, not to be accurate.
#
# To run only part of it, COMMENT OUT the mpiexec lines you do not want.
# Each line ends in `|| exit $?` so a failed stage stops the job instead of
# letting the next level seed itself from a checkpoint that was never written.
#
# ---------------------------------------------------------------------------
# IT DOES NOT FIT IN ONE JOB.  Four submissions of this file; the `# [sN]`
# prefixes say which stage a line belongs to, so switching submission means
# commenting one group out and uncommenting the next.  As it stands,
# SUBMISSION A is live.
#
#   A   s1 s2 s3 s4      ~1 h 40
#   B   s5 s6 s7         ~1 h 45
#   C   s8 bin2 + bin1   ~1 h
#   D   s8 bin0          ~2 h 05
#
# Only bin 0 is measured: 257 iters at 28.8 s on 24 nodes, job 7728911 in
# ../AtomiumS1_HT_RD025.  The rest are scaled from it and from "step 7 + bin 2
# + bin 1 ~ 2 h" on the old two-pass script, so treat them as estimates and
# watch the first run.  C and D are separate because together they are 3 h 05
# against the 3 h `small` cap -- which is what killed jobs 7728920/22/25/42
# on 2026-10-10.
#
# DISK.  checkpoint_step=32 and checkpoints are never pruned: round 1 ~146 GB,
# round 2 ~834 GB, and the final ladder ~834 GB plus ~4.9 TB of bin-0
# checkpoints (9 x 550 GB).  See README.md.
# ---------------------------------------------------------------------------
#
# THE ROTATION AXIS IS MEASURED BY STEP 4b, not typed in.  center_src=measured
# in config_steps15.conf, so after step 4 and before step 5 steps15 correlates
# opposed (theta, theta+180) pairs of bin-0 PAGANIN projections -- phase, not
# frames -- and folds the answer into cshifts_final.  rotation_center_shift
# must stay 0 in every config here: reader.py adds whatever is there on top,
# and steps15 cannot see the step-6 files.  Nothing is cached, so stages 4 and
# 7 re-measure the axis from scratch against the new shifts.
#
# PER-ANGLE DRIFT COMES ONLY FROM STEP 7.  motion_src=none, and the ESRF
# correct_motion.txt / correct_correct3D.txt terms are gone.  So losing a
# drift_roundN/ directory loses the whole correction for that round, not just
# a refinement of it -- they are small, keep them.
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

# --- the pipeline; comment out a line to skip that stage ---------------------

# SUBMISSION A ================================================================

# s1  EDF->HDF5, preprocess, shifts, binned data, Paganin+FBP.  No drift term:
#     correct3d_extra_files is empty, so this is the unrefined baseline.
#     Commented out 2026-10-11: already run for this scan, and nothing
#     upstream of it changes.  Uncomment for a fresh sample.
# [s1] echo "=== s1 steps15 START $(date) ==="
# [s1] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15.conf" || exit $?

# s2  Round 1's short bin-2 probe: 513 iterations, positions frozen.
#     Done 2026-10-11 (job 7737029/30/31, reached iter 512); off so the
#     continuation starts at s4, which those jobs hit the walltime in.
# [s2] echo "=== s2 round1 bin2 START $(date) ==="
# [s2] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2_nopos1.conf" || exit $?

# s3  Round 1's step 7, on the bin-2 checkpoint (1024^3).
#   --iter 512     the s2 hand-off.  The default (0) means "highest checkpoint
#                  present", which is not what we want once s5 has run.
#   --bin 1        search on the 512 grid: half of the checkpoint's 1024.  A
#                  coarse grid is the point of round 1, and it is 4x cheaper
#                  per FBP.  The written file is in correct3d_bin px whatever
#                  grid the search ran on, so this is unit-safe.
#   --nslice 256   with --bin 1 the z axis halves too, so 256 of 512 is the
#                  same physical half-volume as --nslice 512 at bin 1 below.
#                  read_slab takes a CENTRED slab and the sample is NOT
#                  centred in z: per-slice std in the 0.8 R cylinder peaks at
#                  z 576/640/664/608 for RD000/025/100/300 (bin-0 px, four
#                  pass-1 volumes, 2026-10-10), so a narrower window misses
#                  RD025's and RD100's cores.
#   --ntheta 1500  an eighth of the scan's 12000 angles, against the default
#                  quarter.  The fit is a low-order polynomial written back
#                  onto every angle, and round 1 only needs the bulk.
#   --support 0.8  score a centred cylinder of 0.8 of the radius.  The dish
#                  wall sits near 0.93 R and is the brightest thing in the
#                  volume, so it was setting the 0.05/99.95 percentiles that
#                  grey_range quantises with and suppressing the vertical
#                  drift.  Dropping it raised agreement between the four
#                  scans' drift curves from r 0.934 to 0.972.
# [s3] echo "=== s3 round1 step7 START $(date) ==="
# [s2] mpiexec ${HOSTOPT} -n ${STEP7RANKS_256} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin2_nopos1.conf" --iter 512 --bin 1 --support 0.8 --nslice 256 --ntheta 1500 --out "${SCRIPT_DIR}/drift_round1" || exit $?

# s4  Fold round 1 into cshifts_final and rebuild everything downstream of it:
#     steps 3, 4, 4b and 5.  Steps 1-2 are skipped (start_step=3) -- the raw
#     conversion does not change.
# [s4] echo "=== s4 steps15 +round1 START $(date) ==="
# [s4] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15_extra1.conf" || exit $?

# SUBMISSION B ================================================================

# s5  Round 2: the full bin2 -> bin1 ladder, still with the positions frozen.
# [s5] echo "=== s5 round2 bin2 START $(date) ==="
# [s5] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2_nopos2.conf" || exit $?
# [s5] echo "=== s5 round2 bin1 START $(date) ==="
# [s5] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1_nopos2.conf" || exit $?

# s6  Round 2's step 7, on the bin-1 checkpoint (2048^3): --bin 1 gives the
#     1024 grid, --nslice 512 the same physical window as s3.  Full quarter of
#     the angles this time (the --ntheta default).
# [s6] echo "=== s6 round2 step7 START $(date) ==="
# [s6] mpiexec ${HOSTOPT} -n ${STEP7RANKS_512} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_nopos2.conf" --iter 1280 --bin 1 --support 0.8 --nslice 512 --out "${SCRIPT_DIR}/drift_round2" || exit $?

# s7  Fold BOTH rounds in -- config_steps15_extra2.conf names the two files
#     and steps15 sums them, because s6 measured only what s4 left behind.
# [s7] echo "=== s7 steps15 +round1+round2 START $(date) ==="
# [s7] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/steps15.py" "${SCRIPT_DIR}/config_steps15_extra2.conf" || exit $?

# SUBMISSION C ================================================================

# s8  The production ladder, POSITIONS FREE (the original rho[2]), on data
#     that now has both drift rounds folded into cshifts_final.  bin 2
#     re-seeds from the step-5 Paganin+FBP volume: start_iter=0 makes
#     find_latest_checkpoint return None.
# Guard -- block C can be queued while block B is still running; PBS gives no
# ordering between them.  Its bin-2 seeds from what block B's s7 writes, so
# starting early would reconstruct from round-1 data, and nothing would error.
S15CFG="${SCRIPT_DIR}/config_step6_bin2.conf"
S15DIR="$(sed -n 's/^path=\([^ #]*\).*/\1/p' "${S15CFG}")"
S15IN="$(sed -n 's/^in_file=\([^ #]*\).*/\1/p' "${S15CFG}")"
S15OUT="${S15DIR}/${S15IN}"
R2="${SCRIPT_DIR}/drift_round2/correct_correct3D_extra.txt"
if [ ! -f "${R2}" ] || [ ! "${S15OUT}" -nt "${R2}" ]; then
    echo "ERROR: block B s7 has not folded round 2 in yet; refusing stale input."
    echo "       steps15 out : ${S15OUT}"
    echo "       round2 drift: ${R2}"
    exit 1
fi
# An mtime check alone is not enough: s7 can die on walltime after writing the
# data file but part-way through the step-5 Paganin volume, which is what bin2
# actually seeds from.  RD100 did exactly that on 2026-10-12 -- a complete .h5
# next to a 6944-byte _proj.h5 and no _obj.h5 -- and passed the mtime test.
for f in "${S15DIR}/${S15IN%.h5}_obj.h5" "${S15DIR}/${S15IN%.h5}_proj.h5"; do
    sz=$(stat -c %s "${f}" 2>/dev/null || echo 0)
    if [ "${sz}" -lt 1000000000 ]; then
        echo "ERROR: s7 step-5 product incomplete: ${f} is ${sz} bytes (want > 1 GB)."
        echo "       block B's s7 did not finish; re-run s7 before block C."
        exit 1
    fi
done


# [s8c] echo "=== s8 bin2 START $(date) ==="
# [s8c] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2.conf" || exit $?
# [s8c] echo "=== s8 bin1 START $(date) ==="
# [s8c] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1.conf" || exit $?

# SUBMISSION D ================================================================

# Guard for both D arms -- D seeds from the checkpoint that block C's bin-1
# writes, and D can be queued while C still runs; PBS gives no ordering.  With
# no seed find_latest_checkpoint returns None and step 6 restarts from the
# Paganin volume SILENTLY, exit 0, three hours of wrong reconstruction.  Also
# covers the resume round, when start_iter moves to the last checkpoint.
check_seed() {
    _o=$(sed -n 's/^path_out=\([^ #]*\).*/\1/p' "$1")
    _i=$(sed -n 's/^start_iter=\([0-9]*\).*/\1/p' "$1")
    _f=$(printf '%s/checkpoints/checkpoint_%04d.h5' "${_o}" "${_i}")
    _s=$(stat -Lc %s "${_f}" 2>/dev/null || echo 0)
    if [ "${_s}" -lt 60000000000 ]; then
        echo "ERROR: bin-0 seed missing or short: ${_f} is ${_s} bytes (want ~68.7 GB)."
        echo "       block C's bin-1 has not written it; refusing to restart from Paganin."
        exit 1
    fi
    # Size is not enough -- a full-size seed can be left over from an earlier
    # attempt.  RD100 carried a 2026-10-11 checkpoint_1280.h5 from the run that
    # died on a hung rank, and a size-only test passed it.  Require the seed to
    # be newer than the steps15 volume block C reconstructs from.
    _b="${SCRIPT_DIR}/config_step6_bin2.conf"
    _a="$(sed -n 's/^path=\([^ #]*\).*/\1/p' "${_b}")/$(sed -n 's/^in_file=\([^ #]*\).*/\1/p' "${_b}")"
    _a="${_a%.h5}_obj.h5"
    if [ ! -f "${_a}" ] || [ ! "${_f}" -nt "${_a}" ]; then
        echo "ERROR: bin-0 seed is STALE: ${_f}"
        echo "       is not newer than ${_a}"
        echo "       block C's bin-1 has not rewritten it; refusing to seed from an old run."
        exit 1
    fi
}

# bin 0: 1x1  n=4096   iter 1280 -> 1536, lam_laplacian=0
# [s8d] echo "=== s8 bin0 START $(date) ===" && check_seed "${SCRIPT_DIR}/config_step6_bin0.conf"
# [s8d] mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin0.conf" || exit $?

# PSF ARM psf12 ---------------------------------------------------------------
# The same bin-0 rung as s8d, but psf_sigma=1.2 and its own path_out
# (_rec6_paper_psf12), seeded by a symlink to the baseline checkpoint_1280.h5
# that s8c's bin-1 writes.  Independent of s8d: submit the two as separate
# jobs so the psf and no-psf arms run simultaneously.
echo "=== s8d12 psf12 bin0 START $(date) ===" && check_seed "${SCRIPT_DIR}/config_step6_psf12_bin0.conf"
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
