# Y350c_new — FFT shifts, with a step-7 drift round folded back in

A second reconstruction of the same Y350c HT dataset as `experimental/Y350c/`,
differing in three knobs:

1. **`shift_type=fft`** at every level, instead of the cubic B-spline shifts
   the shipped arm uses.
2. **`upsample_type=cubic`** (added 2026-10-19, before s7 ran). Every ladder
   so far has stretched the coarse checkpoint onto the finer grid with
   `np.repeat`, so each bin change hands the solver a staircase to undo.
   Here that handoff is a 4-tap Catmull-Rom on all three axes. It is a no-op
   at bin 2 (`start_iter=0`, nothing to upsample), so it first bites at
   s7 (640 → 1280) and again at s8 (1280 → 2560).
3. **A step-7 drift round that is actually fed back.** The shipped arm's
   `steps15.py` predates `correct3d_extra_files`, so the only per-angle
   correction it ever carried is ESRF's own `correct_correct3D.txt`. Here a
   first pass is reconstructed, step 7 measures the residual per-angle drift
   from it, and a second pass runs on positions that include it.

Because the two arms differ in *three* knobs, a difference between them cannot
be attributed to any one alone. That is deliberate — the question being
asked is "is this combination better", not "which knob did it".

Nothing here reads or writes anything under `Y350c_rec*`. The data tree is its
own (`/eagle/APS_IRI/vnikitin/20240515/Y350c_new`), the reconstructions are
their own (`Y350c_new_rec6*`), and `experimental/Y350c/` is untouched.

## The ladder

```
s1  steps15   start_step=1, full reconversion              -> Y350c_new/
s2  bin2 x1024  reg on,  positions FROZEN                  -> Y350c_new_rec6_pre/
s3  bin1 x 512  reg on,  positions FROZEN                  -> Y350c_new_rec6_pre/
s4  step7     measures per-angle drift from s3's volume    -> drift_round1/
s5  steps15   start_step=3, folds drift into cshifts_final -> Y350c_new/   (in place)
s6  bin2 x1024  reg on,  positions free                    -> Y350c_new_rec6/
s7  bin1 x 512  reg on,  positions free                    -> Y350c_new_rec6/
s8  bin0 x 512  reg OFF, positions free                    -> Y350c_new_rec6/
p0  bin2/bin1/bin0, even angles, positions frozen from s8  -> Y350c_new_rec6_p0/
p1  bin2/bin1/bin0, odd  angles, positions frozen from s8  -> Y350c_new_rec6_p1/
```

**Why pass 1 freezes the positions.** If the position variable is free, it
absorbs part of the drift itself, and step 7 then measures only what is left.
Freezing it (`rho[pos]=0`) makes step 7 see the whole thing, which is what a
drift *measurement* wants. Pass 2 runs free, so the positions refine around
the already-corrected geometry. This is the `_nopos1`/`_nopos2` convention
from `AtomiumS1_FT_RD000`.

**Why regularisation is off at bin 0.** It is off at bin 0 in every config in
this repo: at full resolution the Laplacian suppresses exactly the detail the
bin-0 level exists to recover. `lam_laplacian=3e-5` at bin2/bin1 keeps the
coarse volume smooth enough for the next level to seed from.

**Why the half-sets are a separate pass and not a split of the full run.** FSC
needs two reconstructions of independent data that share a geometry. The
geometry comes from `pos_checkpoint` pointing at the full pass-2 checkpoint —
`read_pos_checkpoint` indexes it with each half's own angle ids and rescales
by `n / prb_abs.shape[-1]`, so the half-sets inherit the full run's positions
rather than re-solving them. `rho[pos]=0` is what keeps them there; the
checkpoint only *initialises*.

## FFT shifts: cost and safety, measured

`tests/performance/bench_shift.py` on tomo5 at Y350c's real magnifications
(`m = 1, 1.0429, 1.2145, 1.5708`). `ref_dist=0`, so one of four planes is at
`m=1` and takes a cheap phase ramp; the other three take the Bluestein chirp-z
path and are roughly 3x more expensive again.

| shift block, `nchunk=4` | n=1024 | n=2048 (bin 0) |
|---|---|---|
| cubic (`Shift`) | 7.9 ms | 3.10 s |
| fft (`ShiftFFT`) | 77.1 ms | 32.3 s |
| ratio | 9.7x | **10.4x** |

Per-op ratios run 1.2-29x at n=2048. The shift block is not the whole
iteration: against Y350c's measured 6.38 s/iter at bin 0 on 16 nodes this
works out to roughly **3-4x per iteration**, which is why bin 0 here is
budgeted at 48 nodes / 3 h rather than the 16 nodes the shipped arm used.

**Scratch is not a constraint.** The worst operator is 1387 MiB/angle and
scratch is linear in `nchunk`, so 5.4 GB at `nchunk=4` on a 40 GB A100. The
existing `nchunk` ladder (16 / 8 / 4) is unchanged.

### Periodic boundary: `nobj > n` is NOT the test

The obvious argument — "`nobj` is 640 against `n` 512, so there is a 64 px
margin a side and the wrap has room" — is **wrong**, and it was in an earlier
draft of this file. The magnification moves the sampling window: the output
tile reaches `m * n / 2` px from the centre, so what matters is

```
reach = m_max * n / nobj = 1.5708 * 0.8 = 1.26
```

and `n/nobj = 0.8` at *every* level here, so **every level reaches 26% past
the object array** on the furthest plane. `tests/shift/test_square_mag.py`
already flags this at its own 1.5 ratio (reach 1.05), and it trims an 8 px
margin before printing, which is exactly where the damage sits.

Measured instead of argued — both operators scored against a zero-padded
chirp-z ground truth (input embedded in 2048², where nothing wraps and nothing
clamps), as % of the truth's ptp:

| object | m | reach | cubic interior | cubic ring | fft interior | fft ring |
|---|---|---|---|---|---|---|
| air at the border | 1.5708 | 1.26x | 0.063% | 0.001% | **0.002%** | **0.002%** |
| structure to the border | 1.2145 | 0.97x | 0.145% | 0.858% | 0.153% | 0.940% |
| structure to the border | 1.5708 | 1.26x | 0.380% | **59.8%** | 0.438% | **54.1%** |

**Which row applies is a property of the data, so it was measured too** — on a
mid-z slice of the shipped bin-0 object
(`Y350c_rec6_psf12/checkpoints/checkpoint_1728.h5`, `obj_im`):

| region | mean abs | std |
|---|---|---|
| outermost 16 px ring | 0.229 | 0.174 |
| outermost 128 px ring | 0.230 | 0.175 |
| central 512 px | 0.261 | 0.197 |

The border carries **85% of the central structure**. Y350c is local
tomography — the sample fills and overflows the array. So the **bottom row of
the table above is the operating point**, not the "air at the border" one.

Two conclusions:

1. **The deficit is geometry, not the operator, and it is pre-existing.** The
   far plane at `m=1.5708` needs object out to +-1608 px from centre; the
   array supplies +-1280. **328 px per side are missing**, and past reach 1
   *both* operators are ~55-60% wrong in the outer ring of that plane's tile —
   cubic's clamp slightly worse than fft's wrap. The shipped cubic arm has the
   identical deficit (same `n`, `nobj`, magnifications) and has produced the
   FSC results in use today. Switching to fft neither introduces this nor
   worsens it.
2. **fft is never worse than the cubic it replaces** in anything measured
   here: better by ~30x when the border is quiet, marginally better (54.1% vs
   59.8%) when it is not.

So this arm is safe to run as specified. But the measurement raises a question
that is **bigger than this arm and belongs to both**: fully supporting the
furthest plane needs `nobj >= m_max * n = 3217`, say 3328. That is 2.2x the
object volume at bin 0 (a 134 GB checkpoint becomes ~295 GB), and it would
break comparability with every existing Y350c result. **Not changed here** —
flagged for Viktor, since it is a science call affecting the shipped arm too.

On AtomiumS1 bin 0 the same knob would be worse still: `n == nobj == 4096`,
so reach is `m_max` outright.

**Nothing in the logs says which shift operator ran.** `rec_mpi.py:231-238`
dispatches on `shift_type` silently, and both classes take the same
constructor arguments. A config that lost the key would produce a cubic arm
labelled as an fft arm and exit 0. That is why `guards.sh:check_fft` greps
every config immediately before its `step6.py` line.

## Units: why `correct3d_bin=1` and no `2**bin` factor

`nobj=2560` against `n=2048` is a **padding margin, not a resampling** — the
object and the detector share a pixel pitch, the object field is just larger.
So `cshifts_final` (encoder px divided by `norm_magnifications`, built in
`steps15.py` step 3) and step 7's output are in the same unit, and the round
trip closes exactly:

```
step7    raw_per_px = nobj0 * up / n = 2560 * 1 / 640 = 4.0   bin-0 object px per search px
         scale      = raw_per_px / correct3d_bin   = 4.0      written to the file
steps15  _e = raw[:ntheta, ::-1] * correct3d_bin   = x1.0     read back, bin-0 object px
```

**s4 checks this itself.** It cannot be checked before the first submission —
`step7.py --dry-run` reads the bin-1 checkpoint to get the search grid, and
that checkpoint does not exist until s3 finishes. So `polaris_run_s4_step7.sh`
runs the dry-run on one rank, greps the units line for
`= 4 raw detector px = 4 file px at correct3d_bin=1`, and exits non-zero
rather than writing a drift file if it reads anything else. (`%g` drops the
trailing zero, so the line says `4`, not `4.0`.)

In `steps15.py` the drift term is **mean-removed per column** before it is
added. A constant horizontal shift *is* the rotation axis, which step 4b
measures for itself and writes to a running attribute; a constant vertical
shift is a rigid object translation no tomogram can see. Leaving either in
would corrupt step 4b.

The term is also **a list that is summed, not replaced**: once a correction is
in the data, the next step 7 measures only the residual, so a second round
accumulates on top of the first rather than overwriting it.

`correct3d_extra` (the retired step-6 key) is **not set in any config here**.
`config.py:276-287` turns it into a hard `SystemExit` as soon as a
`correct_correct3D_extra.txt` appears beside the config — which this arm
deliberately creates. `guards.sh:check_fft` also greps for it.

## Submission

One script per stage, each with its own node count.

A `-W depend=afterok:` chain is convenient but not free: a held job accrues
**no** eligible_time on Polaris, so each leg starts its queue wait from zero
only once the one before it finishes. Measured 2026-10-20: p0a and p0b both
read `eligible_time = 00:00:00` after 15 h in `H`. Submitting each stage live
queues better; the chain is worth it only when nobody is watching for the
previous stage to land.

| script | nodes | wall | queue | runs |
|---|---|---|---|---|
| `polaris_run_s1_steps15.sh` | 10 | 1:00 | debug-scaling | steps15 `start_step=1` |
| `polaris_run_s2_bin2_pre.sh` | 16 | 2:00 | prod | bin2 0->1024, frozen |
| `polaris_run_s3_bin1_pre.sh` | 24 | 2:00 | prod | bin1 1024->1536, frozen |
| `polaris_run_s4_step7.sh` | 8 | 1:00 | debug-scaling | step7 on iter 1536 |
| `polaris_run_s5_steps15_extra1.sh` | 10 | 0:30 | debug-scaling | steps15 `start_step=3` |
| `polaris_run_s6_bin2.sh` | 16 | 2:00 | prod | bin2 0->1024 |
| `polaris_run_s7_bin1.sh` | 24 | 2:00 | prod | bin1 1024->1536 |
| `polaris_run_s8_bin0.sh` | 24 | 3:00 | prod | bin0 1536->1792 |
| `polaris_run_p0_bin21.sh` / `_p1_bin21.sh` | 16 | 2:00 | prod | half-set bin2 then bin1 |
| `polaris_run_p0_bin0.sh` / `_p1_bin0.sh` | 24 | 2:00 | prod | half-set bin0 |

Strictly in order s1 -> s8; `p0` and `p1` are independent of each other and
both need s8 finished. `s2`+`s3` could share one job and `s6`+`s7` likewise,
but splitting them keeps each submission inside a queue slot that backfills.

**Every bin-0 job runs at 24 nodes**, not the 48 first planned. 24 routes to
`small` instead of `medium` and backfills sooner, and a half-set at 24 carries
the same work per node as the full set does — it is half the angles.

**bin 0 runs 1536 -> 1792, 256 iterations, not 512.** The p0/p1 pair therefore
compares at 1792, and every `pos_checkpoint=` points at `checkpoint_1792.h5`.

### Where the walltimes come from

Two measurements fix the whole table. Old job 7715221 (16 nodes, half-set,
**cubic**) ran all three levels in one log and gives the shape of the ladder —
bin2 0.45, bin1 1.81, bin0 6.66 s/iter, i.e. **bin0 = 3.67 x bin1** and
**bin1 = 4.03 x bin2**. s7 (job 7761451) then measured this **fft** arm at
**8.0 s/iter, bin 1, 24 nodes, full set**. Scaling the ratios off that one
anchor, with rank load going as angles/nodes:

| job | nodes | s/iter | compute | request |
|---|---|---|---|---|
| s8 | 24 | 29.4 @ bin0 | 2 h 05 | 3:00 |
| p0a / p1a | 16 | 1.49 @ bin2, 6.0 @ bin1 | 25 min + 51 min | 2:00 |
| p0b / p1b | 24 | 14.7 @ bin0 | 1 h 03 | 2:00 |

An earlier draft put bin 0 at 51 min to 2.2 h *at 48 nodes* by extrapolating
from the bin-1 number alone; the measured 3.67 ratio lands near the bottom of
that, which is why 24 nodes is enough.

**The 2:00 requests are deliberate.** s7 asked 2:00 at 24 nodes and started
after 14 h eligible, while two 24-node jobs asking 3:00 sat at 31 h and were
still queued — a 2 h job backfills into a hole a 3 h job cannot use. Only s8
is close enough to its wall to need 3:00.

If a `_bin0` job walls, bump `start_iter` in the config to the last checkpoint
written and resubmit the same script — `checkpoint_step=64` keeps that cheap,
the `check_seed` guard verifies that checkpoint exists before any GPU time
burns, and `check_pos_checkpoint` does the same for the half-sets' position
source, which would otherwise hang the allocation at an MPI `Bcast` until
walltime. **In a dependency chain a wall is not local:** the job never
satisfies `afterok`, so PBS drops everything behind it and the whole tail has
to be resubmitted against the new job ids.

`--nslice 512` in s4: the bin-1 checkpoint is 1280 in z, `--bin 1` halves the
usable extent to 640, and **the slab step 7 reads is centred while the sample
need not be**. 512 of 640 covers 80% of z and sidesteps the question. (On
AtomiumS1_FT, `--nslice 256` of 1024 read the flank and measured nothing.)

## Guards

`guards.sh` is sourced by every run script. Each function exists because of a
failure that exited 0:

- **`check_seed <config> <min bytes>`** — resolves `path_out` + `start_iter` to
  `checkpoints/checkpoint_%04d.h5`, and requires it to exist, exceed a size
  floor, and be newer than the steps15 `_obj.h5`. Without a seed,
  `find_latest_checkpoint` returns `None` and step 6 silently restarts from
  Paganin, burning the slot and producing a plausible-looking but wrong volume.
- **`check_steps15_fresh <config> <drift file>`** — before s6, requires the
  steps15 `.h5` to be newer than `drift_round1/correct_correct3D_extra.txt`,
  and both `_obj.h5` and `_proj.h5` to exceed 1 GB. The size floor is there
  because an mtime check alone passed a truncated AtomiumS1 run once.
- **`check_fft <config>`** — see above.

## Verification

Done before the first submission, all passing as of 2026-10-17:

1. `grep -L 'shift_type=fft' config_step6_*.conf` prints nothing.
2. `grep -l 'correct3d_extra=' *.conf` prints nothing.
2b. `grep -L 'upsample_type=cubic' config_step6_*.conf` prints nothing, and
   `grep -c upsample_type step6.py` is 1 — the knob is inert unless step6.py
   forwards it to `Reader`.
3. `rho=1,0.1,0.1,0` on the three pass-2 full-set levels and `1,0.1,0,0` on
   the pass-1 and half-set levels; the first matches the shipped Y350c arm, so
   this arm introduces no new step-size change.
4. The units arithmetic above, checked by hand (the object grid and the
   projection plane share one pitch, so one voxel is one projection pixel).
5. `bash -n` on all twelve run scripts and `guards.sh`.
6. The `ShiftFFT` operator suites on a local GPU — `tests/shift/test_shift_fft.py`,
   `tests/shift/test_square_mag.py`, `tests/unit/test_shift_derivatives.py`,
   `tests/unit/test_operators.py`: **all pass** (60/60 and 24/24 on the two
   unit files). These cover the magnification-aware family
   (`dcurlySmc` / `dcurlySadjmc` / `d2curlySmc`) that `rec_mpi.Rec` calls and
   `RecNFP` does not — which is exactly this arm's path, since `ndist=4` with
   `ref_dist=0` puts three planes at `m != 1`.
7. The reach measurement above, run once against a zero-padded chirp-z
   reference; the scripts were one-off and are not kept.

Checked automatically at run time:

8. s4 dry-runs itself and gates on the units line (see above).
9. Every `step6.py` line is preceded by `check_fft`, every resumed level by
   `check_seed`, and s6 by `check_steps15_fresh`.

Still to check, in the log, the first time each runs:

10. **s5 must print a non-zero y/x ptp** for `drift_round1/correct_correct3D_extra.txt`.
    The line `Step 3: no correct3d_extra_files` appearing there means the key
    did not parse, and pass 2 would silently repeat pass 1.
11. **s2's first iterations must show `err` falling** with no `mask_oob`
    warning. The operator is tested (6 above) and the geometry is measured
    (7), but s2 is the first time `ShiftFFT` sees *real* `ndist=4` data inside
    a full `Rec` loop, and it is the cheapest place that is visible. The usual
    tomo5 single-GPU smoke could not stand in for it: tomo5 has no eagle mount
    and this arm's data tree does not exist until s1 has run.

## Comparisons this arm is for

- `conv.csv` at iteration 1536, `Y350c_new_rec6_pre` vs `Y350c_new_rec6`.
  Pass 2 should be at or below pass 1, since it starts from drift-corrected
  positions. A *worse* pass 2 says the drift went in with the wrong sign, and
  the `[:, ::-1]` / mean-subtract block in `steps15.py` is where to look.
- `Y350c_new_rec6` bin 0 against the shipped `Y350c_rec6_psf12` bin 0.
- FSC from the `p0`/`p1` pair against the existing
  `Y350c_rec6_psf12_results_1792` FSC. This is the number the arm exists for.
