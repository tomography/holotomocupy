#!/bin/bash
# One-line status per dr1_p15 arm, for the monitoring loop.
#
#     bash polaris_arm_status.sh
#
# Prints, per sample dir: PBS state, the newest checkpoint on disk and its age,
# the configured niter, and the last line of the newest job log.  Everything a
# resume decision needs -- a job that hit the wall is "not queued" with a
# checkpoint below niter, and that checkpoint IS the new start_iter.

rec_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${rec_dir}"

qs=$(qstat -u vvnikitin -w 2>/dev/null)

printf '%-18s %-13s %-7s %-7s %-9s %s\n' DIR STATE CKPT NITER CKPT_AGE LAST_LOG_LINE
for d in AtomiumS1_FT_RD000 AtomiumS1_FT_RD025 AtomiumS1_FT_RD100 \
         AtomiumS1_FT_RD300 AtomiumS1_HT_RD025 AtomiumS1_HT_RD100 \
         AtomiumS1_HT_RD300; do
    cfg="${d}/config_step6_bin0_dr1_p15.conf"
    [ -r "${cfg}" ] || continue
    out=$(sed -n 's/^path_out=\([^ #]*\).*/\1/p' "${cfg}")
    niter=$(sed -n 's/^niter=\([0-9]*\).*/\1/p' "${cfg}")
    name=$(sed -n 's/^#PBS -N \([^ ]*\).*/\1/p' "${d}/polaris_run_dr1_p15.sh")

    # qstat -w columns end: ... Time S Elap -- so state is $(NF-1), elapsed $NF.
    state=$(echo "${qs}" | awk -v n="${name}" '$4==n {print $(NF-1)" "$NF}' | head -1)
    [ -n "${state}" ] || state="-"

    ck=$(ls "${out}/checkpoints/" 2>/dev/null | sed -n 's/^checkpoint_\([0-9]*\)\.h5$/\1/p' \
         | sort -n | tail -1)
    [ -n "${ck}" ] || ck="-"
    age="-"
    [ "${ck}" != "-" ] && age=$(date -r "${out}/checkpoints/checkpoint_${ck}.h5" '+%m-%d_%H:%M' 2>/dev/null)

    # The arm's OWN log: PBS names it <jobname>.o<jobid>, so it cannot be
    # confused with the baseline arm's slurm-*.out sitting in the same dir.
    log=$(ls -t "${d}/${name}.o"* 2>/dev/null | head -1)
    last="(no log)"
    [ -n "${log}" ] && last="${log##*.o}: $(grep -vE '^\s*$' "${log}" | tail -1 | cut -c1-64)"

    printf '%-18s %-13s %-7s %-7s %-9s %s\n' "${d#AtomiumS1_}" "${state}" "${ck}" "${niter}" "${age}" "${last}"
done

echo
echo "--- other tracked jobs ---"
echo "${qs}" | awk '$4=="export_rho1408" || $4=="AtS1HT000c" || $4 ~ /d1$/ || $4 ~ /^Y350cps/ || $4 ~ /^AtS1HT000s/ {
    split($1, j, "."); printf "%-10s %-16s %s %s\n", j[1], $4, $(NF-1), $NF}'
echo
df -h /eagle/APS_IRI 2>/dev/null | tail -1
