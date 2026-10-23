# check_seed <step6 config> <min bytes>
#
# With no seed, find_latest_checkpoint returns None and step 6 restarts from
# the Paganin volume SILENTLY, exit 0 -- hours of wrong reconstruction that
# looks exactly like a run that worked.  Size alone is not enough: a full-size
# checkpoint can be left over from an earlier attempt, so the seed must also be
# newer than the steps15 volume this arm reconstructs from.
check_seed() {
    _o=$(sed -n 's/^path_out=\([^ #]*\).*/\1/p' "$1")
    _i=$(sed -n 's/^start_iter=\([0-9]*\).*/\1/p' "$1")
    _f=$(printf '%s/checkpoints/checkpoint_%04d.h5' "${_o}" "${_i}")
    _s=$(stat -Lc %s "${_f}" 2>/dev/null || echo 0)
    # The seed is the PREVIOUS, coarser level's checkpoint -- bin2 2.1 GB, bin1
    # 16.8 GB -- so a caller that passes a bin-0-sized floor would reject a
    # perfectly good one.  Cap it; the failure this has to catch is a missing
    # file or a stub, and the staleness test below does the rest.
    _m=$2; [ "${_m}" -gt 1000000000 ] && _m=1000000000
    if [ "${_s}" -lt "${_m}" ]; then
        echo "ERROR: seed missing or short: ${_f} is ${_s} bytes (want > ${_m})."
        echo "       the previous level has not written it; refusing to restart from Paganin."
        exit 1
    fi
    _a="$(sed -n 's/^path=\([^ #]*\).*/\1/p' "$1")/$(sed -n 's/^in_file=\([^ #]*\).*/\1/p' "$1")"
    _a="${_a%.h5}_obj.h5"
    if [ ! -f "${_a}" ] || [ ! "${_f}" -nt "${_a}" ]; then
        echo "ERROR: seed is STALE: ${_f}"
        echo "       is not newer than ${_a}"
        echo "       refusing to seed from a run that predates the current steps15 output."
        exit 1
    fi
    echo "seed ok: ${_f} (${_s} bytes)"
}
# check_steps15_fresh <step6 config> <drift file>
#
# Pass 2 can be queued while s5 is still running; PBS gives no ordering, and
# reconstructing from pass-1 data would error nowhere.  Require the steps15
# output to be newer than the drift file s5 folded in.
#
# An mtime check alone is not enough: s5 can die on walltime after writing the
# data file but part-way through the step-5 Paganin volume, which is what bin 2
# actually seeds from.  An AtomiumS1 run did exactly that on 2026-10-12 -- a
# complete .h5 next to a 6944-byte _proj.h5 -- and passed the mtime test.
#
# The floor is 100 MB, not the 1 GB an AtomiumS1-sized arm would want: s1
# (job 7759590) wrote Y350c's full _proj.h5 at 491 MB, so a 1 GB floor would
# reject a complete run.  The failure it has to catch is kilobytes.
check_steps15_fresh() {
    _d="$(sed -n 's/^path=\([^ #]*\).*/\1/p' "$1")"
    _i="$(sed -n 's/^in_file=\([^ #]*\).*/\1/p' "$1")"
    _h="${_d}/${_i}"
    if [ ! -f "$2" ] || [ ! "${_h}" -nt "$2" ]; then
        echo "ERROR: s5 has not folded the drift in yet; refusing stale input."
        echo "       steps15 out : ${_h}"
        echo "       drift       : $2"
        exit 1
    fi
    for f in "${_d}/${_i%.h5}_obj.h5" "${_d}/${_i%.h5}_proj.h5"; do
        sz=$(stat -Lc %s "${f}" 2>/dev/null || echo 0)
        if [ "${sz}" -lt 100000000 ]; then
            echo "ERROR: s5 step-5 product incomplete: ${f} is ${sz} bytes (want > 100 MB)."
            echo "       re-run s5 before pass 2."
            exit 1
        fi
    done
    echo "steps15 output fresh: ${_h}"
}

# check_fft <step6 config>
#
# Nothing in the logs says which shift operator ran -- rec_mpi.py dispatches on
# shift_type silently -- so a config that lost the key would produce a cubic
# run under this arm's name and exit 0.  This arm exists to be the fft one.
check_fft() {
    grep -q '^shift_type=fft' "$1" || {
        echo "ERROR: $1 does not set shift_type=fft; this arm would be mislabelled."
        exit 1
    }
    grep -q '^correct3d_extra=' "$1" && {
        echo "ERROR: $1 sets the retired correct3d_extra; the drift comes in via steps15."
        exit 1
    }
    echo "config ok (fft, no correct3d_extra): $1"
}

# check_pos_checkpoint <step6 config> <min bytes>
#
# read_pos_checkpoint opens the file on rank 0 alone, so a missing one raises
# there while every other rank waits at the following Bcast -- an MPI hang that
# burns the whole allocation to walltime instead of failing in seconds.
check_pos_checkpoint() {
    _p=$(sed -n 's/^pos_checkpoint=\([^ #]*\).*/\1/p' "$1")
    [ -n "${_p}" ] || { echo "pos_checkpoint: not set in $1 (full run, nothing to check)"; return 0; }
    _s=$(stat -Lc %s "${_p}" 2>/dev/null || echo 0)
    if [ "${_s}" -lt "$2" ]; then
        echo "ERROR: pos_checkpoint missing or short: ${_p} is ${_s} bytes (want > $2)."
        echo "       the full pass-2 run has not reached that iteration yet."
        exit 1
    fi
    echo "pos_checkpoint ok: ${_p} (${_s} bytes)"
}
