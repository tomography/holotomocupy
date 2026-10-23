#!/bin/bash
#PBS -A 17445
#PBS -l select=24:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=03:00:00
#PBS -q prod
#PBS -N AtS1HT000p12
#PBS -j oe
# ===========================================================================
# Atomium S1, 4-distance HT, +-0 px, 4.5 nm voxels.  PSF arm (psf_sigma=1.2),
# bin 0, seeded at 1280 from the baseline ladder.  The last of the four HT
# psf12 arms -- RD025/100/300 have been running theirs since 2026-10-11.
#
#     qsub -W depend=afterok:<c2 jobid> polaris_run_psf12.sh
#
# HELD ON c2, NOT c3.  The seed is checkpoint_1280.h5 in the BASELINE tree,
# which c2's bin-1 stage writes; c3 only reads it and goes on to bin 0 in a
# different directory.  So this arm and c3 are siblings, not a chain, and
# holding on c3 would cost an extra queue wait for nothing.  A held job
# accrues no eligible_time either way, and qalter cannot add the dependency
# afterwards -- ALCF's account_check hook rejects it -- so it goes on the
# qsub line.
#
# THE 1280 SEED IS A SYMLINK into the baseline tree, made below rather than by
# hand, because at submission time the baseline run has not written it yet.
# Linking is safe: rec_mpi.py's vis_debug refuses to checkpoint when
# i == start_iter and start_iter > 0, so the baseline file is read-only here.
#
# SEVERAL SUBMISSIONS, 256 ITERATIONS EACH.  At 24 nodes bin-0 HT measures
# 31.3 s/iter (RD300 job 7743103), so 1280 -> 1536 is ~2h15 and exits cleanly
# inside the 3 h `small` cap.  Letting it run at the siblings' 2048 target
# instead would be wall-killed at ~1620 and rewound to checkpoint_1536, which
# is the same progress and a dirty exit.  BETWEEN SUBMISSIONS edit
# config_step6_psf12_bin0.conf: start_iter 1280 -> 1536 -> 1792, niter
# 1537 -> 1793 -> 2049.  Resume is by hand on purpose, since
# find_latest_checkpoint globs the iteration you name rather than the newest.
# ===========================================================================

# --- user configuration ---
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

# Modules + conda env.  Must be sourced inside the job, not just at install
# time, or the cray-mpich-linked mpi4py and h5py will not find their libraries.
[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
source "${HTC_ENV}"
echo "python: $(which python)"

# Drop nodes whose GPUs cannot take a CUDA context.  PBS has no Slurm-style
# --exclude, so a node that comes up with cudaErrorDevicesUnavailable can only
# be filtered from inside the job.  Must run AFTER env.sh: the probe needs cupy.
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

# --- seed the arm from the baseline bin-1 checkpoint ------------------------
# Without a readable seed, find_latest_checkpoint returns None and step 6
# silently restarts from the step-5 Paganin volume and exits 0 -- hours of
# wrong reconstruction that looks exactly like a run that worked.
BASE=/eagle/APS_IRI/vnikitin/20260829/AtomiumS1
SRC="${BASE}/Atomium_S1_HT_4K_RD000_004p5nm_0001_rec6_paper/checkpoints/checkpoint_1280.h5"
DST="${BASE}/Atomium_S1_HT_4K_RD000_004p5nm_0001_rec6_paper_psf12/checkpoints/checkpoint_1280.h5"
SZ=$(stat -Lc %s "${SRC}" 2>/dev/null || echo 0)
if [ "${SZ}" -lt 60000000000 ]; then
    echo "ERROR: baseline bin-1 seed missing or short: ${SRC} is ${SZ} bytes (want ~68.9 GB)."
    echo "       polaris_run_c2_pass2.sh writes it; run that first."
    exit 1
fi
mkdir -p "$(dirname "${DST}")"
[ -e "${DST}" ] || ln -s "${SRC}" "${DST}"
echo "seed ok: ${DST} -> ${SRC} (${SZ} bytes)"

# bin 0: 1x1  n=4096   psf_sigma=1.2 resumes from the checkpoint start_iter names
echo "=== psf12 bin0 START $(date) ==="
mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${SCRIPT_DIR}/set_affinity_gpu_polaris.sh" python "${SCRIPT_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_psf12_bin0.conf" || exit $?

echo "=== ALL STAGES DONE $(date) ==="
