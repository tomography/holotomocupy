# AtomiumS1_FT_RD000 — single-distance FT, no random displacement, 4.5 nm voxels

`Atomium_S1_FT_4K_RD000_004p5nm_0002`, ESRF ID16A visit **blc17322**, beamtime
20260825, collected 2026-08-29. On eagle at

```
/eagle/APS_IRI/vnikitin/20260829/AtomiumS1/
```

12000 projections over 180°, **one** propagation distance, 4096² frames at a
4.5 nm voxel. Same sample, optic and energy as every other AtomiumS1 scan —
**the only difference is the commanded random-displacement amplitude, which
here is zero.** This is the baseline of the RD sweep: RD000 / RD025 / RD100 /
RD300 are ±0, ±25, ±100 and ±300 detector px.

**[`../AtomiumS1_FT_RD300/README.md`](../AtomiumS1_FT_RD300/README.md) is the
reference for how the pipeline works and why each shift term exists.** This
README records only what is different here.

## What arrived

```
<pfile>_1_/           12064 files: 12003 EDF + 40 ref + 21 dark + sidecars
<pfile>/projections/  <pfile>_0001.{nx,json}      -- and NO .txt shift table
```

12003 projection frames, not 12000: the scan writes the 12000 scan frames plus
three post-scan retakes at ω = 180 / 90 / 0.

There is no master `<pfile>.nx`, so the link-table branch in
[`esrf_layout.py`](esrf_layout.py) finds nothing and the plain `_000k` naming is
used. All 124 NXtomo virtual sources fail to resolve — our eagle copies flatten
the ESRF `<sample>` level — so `Layout` falls back from `nxvds` to **`ewoks`**:
geometry from the NXtomo, frames from the EDFs. Both are expected, and
`Layout` logs them rather than letting them pass silently. Frames were
spot-checked non-zero with
[`../AtomiumS1_HT_RD300/check_frames_nonzero.py`](../AtomiumS1_HT_RD300/check_frames_nonzero.py).

**There is no shift table**, and that is correct rather than a missing file:
zero displacement was commanded, so the piezo never moved and ESRF wrote
nothing. Step 3 warns and substitutes zeros:

```
WARNING: plane 1: no shift table at .../..._0001.txt
         -- RD000, so zero displacement was commanded and step 3 will use zeros
```

### Geometry, from the `.info` sidecar

| plane | SourceDistance (mm) | Distance (mm) | PixelSize (µm) | norm_mag |
|---|---|---|---|---|
| 1 | −3.69806 | 1209.28 | 0.0045000 | 1.000000 |

Energy 17.1 keV, detector pixel 1.476015 µm, voxel 4.5000 nm, `Dim` 4096,
`TOMO_N` 12000, `ScanRange` −180.

## There is no ESRF processing for this scan

Only three of the seven AtomiumS1 scans have an ESRF processing drop — the
`<pfile>_` directory with no trailing digit. They are FT_RD300, HT_RD025 and
HT_RD300. **This scan has none**: no `rhapp.mat`, no `quali.mat`, no
`reference_motion.mat`, no `naburec/`, no `correct_motion.txt`.

So nothing here is inherited from ESRF and nothing can be validated against
them. Every number this pipeline uses it measures itself. That is the point of
the sweep — these are the scans the self-contained estimators exist for — but
it also means a mistake has no external witness, so read the step-3 and step-4b
log lines rather than assuming.

## The shift model, as configured

```python
shifts_final = random_shifts + motion_shifts + rhapp_shifts
# + the step-4b rotation axis, added into shifts_final[..., 1]
```

**On this scan three of those four terms are identically zero**, which makes it
the simplest configuration in the sweep:

| term | value here | why |
|---|---|---|
| `random_shifts` | **0** | no displacement commanded, no shift table |
| `motion_shifts` | **0** | `motion_src=none` — see below |
| `rhapp_shifts` | **0** | `ndist=1`, and rhapp is a *plane-to-plane* difference, so there is nothing to difference (`steps15.py:732-734` logs `ndist=1, rhapp is zero by construction`) |
| step-4b axis | measured | the only non-zero term |

So `shifts.png` is flat apart from the axis, and that is the correct result —
not a sign the figure failed.

**`motion_src=none`.** Sample drift is *not* estimated from the retakes; step
7 fits it out of a finished volume instead and writes
`drift_round{1,2}/correct_correct3D_extra.txt`, which `steps15` folds back into
`cshifts_final` as a **step-3** term on a `start_step=3` re-run. The retake-based estimator in
[`estimate_quali_motion.py`](estimate_quali_motion.py) is still present and
`motion_src=quali` switches it on, but **it does not work and must be left
off** — on raw ID16A frames the correlation is pinned to zero lag out to
roughly ±50 px, so it cannot measure even a *known* shift. See ["What the
retake estimator actually does" in the HT_RD300
README](../AtomiumS1_HT_RD300/README.md#what-the-retake-estimator-actually-does--why-motion_srcnone).
On this scan it could not be validated anyway: there is no `quali.mat`.

**`rotation_center_shift=0` with `center_src=measured`** — this pairing is
required, not a gap. Step 4b measures the axis on bin-0 Paganin phase and folds
it into `cshifts_final`; steps 4, 5 and 6 would then add any configured value
*on top*. `steps15.py:79` hard-aborts on the inconsistent combination, and all
five `config_step6_*.conf` here carry `rotation_center_shift=0` to match, which
nothing checks automatically.

## Running it

```bash
qsub polaris_run.sh           # 24 nodes, 3 h -- ONE of four submissions, see below
```

Check the scan is fully copied before submitting: `Layout` infers `ndist` by
globbing `{pfile}_[0-9]_/`, so a scan caught mid-copy reconstructs at the wrong
number of planes with no error anywhere. Read back the `ndist` and frame counts
`Layout` logs at the top of the job.

### The eight stages — a two-round drift loop, then the production ladder

```
s1  steps15  config_steps15.conf           start_step=1, no drift term
s2  step6    *_bin2_nopos1.conf            iter    0 ->  512   positions frozen
s3  step7    *_bin2_nopos1.conf   --iter 512  --bin 1 --nslice 256 --ntheta 1500
             -> drift_round1/correct_correct3D_extra.txt
s4  steps15  config_steps15_extra1.conf    start_step=3, + round 1
s5  step6    *_bin2_nopos2.conf            iter    0 -> 1024   positions frozen
    step6    *_bin1_nopos2.conf            iter 1024 -> 1280   positions frozen
s6  step7    *_bin1_nopos2.conf   --iter 1280 --bin 1 --nslice 512
             -> drift_round2/correct_correct3D_extra.txt
s7  steps15  config_steps15_extra2.conf    start_step=3, + rounds 1 AND 2
s8  step6    config_step6_bin2.conf        iter    0 -> 1024   POSITIONS FREE
    step6    config_step6_bin1.conf        iter 1024 -> 1280
    step6    config_step6_bin0.conf        iter 1280 -> 1536   lam_laplacian 0
```

#### Why the drift goes in at step 3

Step 7 fits the per-angle drift out of a finished volume. It used to hand the
file to **step 6**, which added it to the positions in its forward model — but
step 4's binned data, step 4b's measured rotation axis and step 5's Paganin+FBP
**seed volume** were all still built from drift-blurred projections. The
positions were corrected and the volume they were fitted against was not.

Folding it into `cshifts_final` in **step 3** fixes every consumer at once,
which is why stages 4 and 7 re-run `steps15.py` with `start_step=3` rather than
editing a step-6 config. `start_step=3` re-runs steps 3, 4, 4b and 5 and skips
the EDF conversion, which has not changed. Nothing is cached: step 4b
re-measures the axis against the new shifts each time, which is what you want —
it measures a *residual*.

The step-6 side of this is **gone**, not switched off:
`Reader.read_correct3d_extra` and the `correct3d_extra` config key were deleted.
A config that still sets `correct3d_extra=1` next to a real file is a hard
`SystemExit`, so nothing can quietly drop a correction.

#### The rounds accumulate — they do not replace

Once round 1's correction is in the data, round 2's step 7 measures only what is
**left**. So `config_steps15_extra2.conf` names *both* files and `steps15` sums
them; dropping round 1 there would silently undo it. That is also why each round
has its own `path_out` (`_rec6_paper_nopos1`, `_rec6_paper_nopos2`) and its own
`drift_roundN/`: nothing overwrites the volume an earlier fit came from, and
re-running one round is cheap and safe. `conv_bin*.csv` is written with
`to_csv(index=False)` — overwrite, not append — so a shared tree would lose the
earlier round's convergence history too.

Round 1 is deliberately cheap: 513 bin-2 iterations and a coarse step-7 search.
Its job is to get the bulk of the drift out of the way, not to be accurate.

#### Why the positions are frozen in both rounds

`rho=1.0,0.00625,0,0.0` — the third component is the position direction, so
`gradpos` is identically zero and nothing moves. `step7.py`'s own docstring
warns that a volume "was reconstructed with the shifts already in place, so on
a converged reconstruction part of what comes out is the metric's own bias". A
position-frozen volume removes that confound. Only stage 8 lets the positions
go, with the original `rho[2]`.

#### Step 7's flags

`--bin` downsamples **relative to the checkpoint**, not absolutely. At s3 the
checkpoint is bin 2 (1024³) so `--bin 1` searches on a 512 grid; at s6 it is
bin 1 (2048³) so the same `--bin 1` gives 1024. The z axis halves with it,
which is why `--nslice` is 256 at s3 and 512 at s6: both are the same physical
half-volume. That matters because `read_slab` takes a **centred** slab and the
sample is not centred in z — per-slice std in the 0.8 R cylinder peaks at z
576/640/664/608 for RD000/025/100/300, so a narrower window misses RD025's and
RD100's cores. The written file is in `correct3d_bin` px whatever grid the
search ran on, so none of this changes the units.

### It does not fit in one job

Four submissions of `polaris_run.sh`; the `# [sN]` prefixes mark which stage a
line belongs to, so switching submission means commenting one group out and
uncommenting the next.

| submission | stages | estimate |
|---|---|---|
| A | s1 s2 s3 s4 | ~1 h 40 |
| B | s5 s6 s7 | ~1 h 45 |
| C | s8 bin 2 + bin 1 | ~1 h |
| D | s8 bin 0 | **~3 h 15 — does not fit, by ~15 min** |

**Bin 0 costs 42–44 s/iter at 24 nodes, plus ~13 min of startup.** Measured
from consecutive checkpoint mtimes across a full 3 h job, 2026-10-13: six
successive 32-iteration windows of 1346–1369 s on RD000's baseline (42.1–42.8
s/iter) and 1387–1403 s on RD025's psf12 arm (43.3–43.8). So D's 257
iterations are **~3 h 04 of compute**, which overruns the 2:59 `small` cap
only just. In practice each arm reached **iter 1472–1504 of 1536** before the
wall. **Expect D to be killed with exit −29 and resume it** by setting
`start_iter` to the highest checkpoint on disk; the second job needs under an
hour. A checkpoint carries obj + probe + pos + tp, so only CG's history is
lost.

> Two earlier numbers here were wrong, in the same way, and both are worth
> knowing about because the trap is easy to fall into twice.
>
> - "~2 h 05 — 257 iters at 28.8 s, job 7728911" was wrong twice over:
>   7728911 is an **`AtomiumS1_HT_RD025`** job (ntheta 4000, not FT's 12000),
>   and its `28.8sec` is the one-off line printed right after loading the
>   checkpoint, not a per-iteration cost. The two errors nearly cancelled.
> - "~71 s/iter, so ~5 h 20" was wrong by 1.65x. It divided the **first** 32
>   iterations of jobs 7735768 / 7734402 / 7734476 / 7735453 (2174–2401 s) by
>   32 — but that window also contains job startup and data loading. Subtract
>   the steady-state 1357 s and what is left, ~817 s, is exactly the ~13 min
>   of startup.
>
> Both are the same mistake: **timing a window without checking what else is
> inside it.** Measure the rate from the *interval between consecutive
> checkpoints* in mid-run, never from the first window or from a single line.

A and B are still scaled, not measured — from "step 7 + bin 2 + bin 1 ≈ 2 h" on
the old two-pass script, so watch the first run. C and D are separate because
together they overrun the 3 h cap, which is what killed jobs 7728920/22/25/42
on 2026-10-10.

D has two arms sharing one `# [s8d]` / `# [s8d12]` split: the baseline
(`config_step6_bin0.conf`, `psf_sigma=0`) and the PSF arm
(`config_step6_psf12_bin0.conf`, `psf_sigma=1.2`), seeded from the same
`checkpoint_1280.h5`. Submit one, flip the tags, submit the other — PBS
snapshots the script at `qsub` time, so editing it afterwards does not disturb
a job already queued.

Resume within a stage is manual: `find_latest_checkpoint` globs
`checkpoint_*{start_iter:04}.h5`, so set `start_iter` to the highest checkpoint
on disk by hand.

### Disk

`checkpoint_step=32` and checkpoints are **never pruned**. Round 1 ≈ 146 GB
(17 × 8.6 GB), round 2 ≈ 834 GB (33 × 8.6 + 8 × 68.7), and the production
ladder ≈ 834 GB plus ~4.9 TB of bin-0 checkpoints (9 × 550 GB).

## Differences from the FT_RD300 configs

`config_steps15.conf` differs in **`path_out` and `pfile` only**. Everything
else — `ntheta`, `ndist`, `paganin=35`, `ref_dist=0`, the `nz/n/nobj` ladder,
`niter`/`start_iter`, `nchunk`, `mask*`, `psf_sigma`, `rho`, `lam_*` — is
copied verbatim, because the geometry and the BH ladder are identical and the
whole point is that only the displacement amplitude varies.

| key | value |
|---|---|
| `pfile` | `Atomium_S1_FT_4K_RD000_004p5nm_0002` |
| `start_step` | `1` (convert from EDF; this scan has never been converted) |
| `ref_dist` | `0` — forced, `ndist=1` |
| `rho` | `1.0, 0.00625, 0.32, 0.0` (the FT ladder; HT uses different values) |
| rhapp | zero by construction at `ndist=1` |
| motion | **none** — `motion_src=none`; step 7 owns the whole drift |
| axis | measured at step 4b; `rotation_center_shift=0` everywhere |
| correct3d | a **step-3** term: step 7 writes `drift_round{1,2}/correct_correct3D_extra.txt` and `steps15` folds it into `cshifts_final` (`correct3d_extra_files`) |
