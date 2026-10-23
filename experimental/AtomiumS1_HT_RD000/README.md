# AtomiumS1_HT_RD000 — 4-distance HT, ±0 px random displacement, 4.5 nm voxels

`Atomium_S1_HT_4K_RD000_004p5nm_0001`, ESRF ID16A visit **blc17322**, beamtime
20260825, collected 2026-09-07. On eagle at

```
/eagle/APS_IRI/vnikitin/20260829/AtomiumS1/
```

4000 projections over 180°, four propagation distances, 4096² frames at a 4.5 nm
voxel. Same sample, optic and energy as
[`../AtomiumS1_HT_RD025`](../AtomiumS1_HT_RD025) and
[`../AtomiumS1_HT_RD300`](../AtomiumS1_HT_RD300) — **the only difference is the
commanded random-displacement amplitude, which here is zero.** This is the HT
baseline of the RD sweep, and it closes the 4×2 grid (FT/HT × RD000/025/100/300).

**[`../AtomiumS1_HT_RD300/README.md`](../AtomiumS1_HT_RD300/README.md) is the
reference for how the pipeline works and why each shift term exists.** This
README records only what is different here, what is inherited and unverified,
and what is missing.

## What arrived

```
<pfile>_1_/                4068 files: 4003 EDF + 40 ref + 21 dark + sidecars
<pfile>/projections/       <pfile>.nx, <pfile>_0001..0004.{nx,json},
                           <pfile>_NFP_before_0001..0004.{nx,json}
RAW_DATA/Atomium_S1/<pfile>/scan0004 .. scan0037    517 GB of raw balor .h5
```

4003 projection frames, not 4000: the scan writes the 4000 scan frames plus
three post-scan retakes at ω=180 / 90 / 0. The master `<pfile>.nx` is present
and its link table is canonical — `_0001` … `_0004`, no re-takes, unlike RD300
where planes 3 and 4 point at scan 0006.

### Planes 2–4 have no EDFs, and that is the interesting part

**Only `<pfile>_1_/` was staged.** The other three planes are reached entirely
through their NXtomos, whose `instrument/detector/data` is an HDF5 **virtual
dataset** over the raw balor files — 44 sources per plane, 4063 frames each
(4000 projections + 3 retakes + 40 flats + 20 darks). This is the first
AtomiumS1 scan to run in the `nxvds` flavour; everywhere else `Layout` falls
back to `ewoks` and reads the EDFs.

Three consequences, all handled in [`esrf_layout.py`](esrf_layout.py):

- **`ndist` comes from the NXtomo set, not the plane directories.** Globbing
  `{pfile}_[0-9]_/` alone would give `ndist=1` and silently reconstruct a
  4-distance HT scan as if it were FT. `Layout` now takes
  `max(len(dirs), len(nxplanes))` and records the gap in `dirs_missing`;
  the 4-digit `.nx` glob does not match the `_NFP_before_000k.nx` companions.
- **The `nxvds → ewoks` demotion is disabled when a plane has no EDFs.** That
  fallback exists for copies whose virtual sources do not resolve, and it is
  only safe if every plane has EDFs to fall back on. Here it would read zeros.
- **`ntheta`, `nref`, `ndark` and `exposure` come from the NXtomo too, not
  from plane 1's EDFs.** The shared `esrf_layout.py` prefers the `.info`
  sidecar and the `ref*`/`dark*` globs because they are free and, where both
  exist, agree. Here only plane 1 has them, so one plane's sidecar would be
  setting the counts for all four — and nothing would notice if it stopped
  matching. This copy reads the counts where it reads the frames. On this
  scan the two do agree (4000 / 20 / 20 either way), so the change is
  behaviour-preserving today; it is about which plane is authoritative. It
  also opens plane 1's NXtomo during `Layout.__init__`, so unresolved virtual
  sources fail at construction instead of thousands of frames into step 1.

  This is the one AtomiumS1 directory whose `esrf_layout.py` differs from the
  other seven, which remain byte-identical to each other. Do not sync it over
  them: in `ewoks` flavour the EDF-first order is still correct.

**The copy must keep the `<sample>` level.** Every virtual source is recorded
as `./../../../../RAW_DATA/Atomium_S1/<pfile>/scanNNNN/balor_*.h5`, relative to
the `.nx`. Our eagle copies normally flatten that `Atomium_S1` level away, and
when they do, HDF5 serves the dataset's **fill value — zeros — with no error at
all**. The directory was moved into place once:

```sh
cd /eagle/APS_IRI/vnikitin/20260829/AtomiumS1/RAW_DATA
mkdir -p Atomium_S1 && mv Atomium_S1_HT_4K_RD000_004p5nm_0001 Atomium_S1/
```

After that all 44 sources resolve in each of the four planes, and in the four
`NFP_before` companions too. `Layout` opens plane 0 eagerly and refuses to
start on an unresolved source, so this cannot pass silently — read back the
`flavour=nxvds ndist=4` line it logs.

`RAW_DATA/projections/projections/` holds a second copy of the NXtomos. The
pipeline never looks there; `Layout` reads `<path>/<pfile>/projections/`.

### Geometry, from the plane NXtomos

| plane | z1 (mm) | z2 (mm) | voxel (nm) | norm_mag |
|---|---|---|---|---|
| 1 | 3.69806 | 1209.28 | 4.5000 | 1.000000 |
| 2 | 3.85670 | 1209.12 | 4.6930 | 0.958865 |
| 3 | 4.49129 | 1208.48 | 5.4652 | 0.823385 |
| 4 | 5.80891 | 1207.17 | 7.0686 | 0.636619 |

Energy 17.1 keV, detector pixel 1.476015 µm, focus-to-detector 1212.976 mm,
voxel 4.5000 nm, `Dim` 4096. Identical to RD025 and RD300 to five decimals,
which is the point. Plane 1's `.info` sidecar cross-checks its `PixelSize`
against the derived voxel and agrees; the other three have no sidecar, so
`Layout.info()` returns `{}` for them and the check skips them.

## What is missing

**There is no `projections/*.txt` at all** — no commanded displacement table
for any plane. That is correct rather than a half-copied directory: ±0 px was
commanded, so ESRF wrote no file. Step 3 substitutes zeros and warns, four
times, which is the physical truth here. The same thing happens on
[`../AtomiumS1_FT_RD000`](../AtomiumS1_FT_RD000); RD000 is the only RD level
where it does.

RD000 is the first scan with `ndist > 1` *and* no table, so step 3 reaches
[`estimate_rhapp.py`](estimate_rhapp.py), which used to make the missing file a
hard error. It now fills zeros under the same condition `steps15.py` does, and
keeps the error for the case that actually matters — no table *and* no NXtomo.

**There is no ESRF nabu drop** (`<pfile>_/`), no `rhapp.mat` and no
`quali.mat`. Nothing here cross-checks either measured term: RD300 is the scan
that validates the rotation axis against ESRF's −29.48, and RD025 the one that
validates the rhapp estimator against an `rhapp.mat`. Expect no
`rotation axis: nabu ...` line in the step-3 log.

**`correct_motion.txt` does not exist for this scan**, at any plane — and it is
not wanted. **Step 3 carries no drift term at all: `motion_src=none`**, so
`shifts_final = rhapp + axis` and step 7 fits the whole drift out of a finished
volume. [`estimate_quali_motion.py`](estimate_quali_motion.py) is still here
and `motion_src=quali` switches it on, but **it is not validated and should be
left off** — and on an RD000 scan it is worse than unvalidated: the method
separates the sample peak from the detector-fixed illumination peak by
predicting where the illumination will correlate, at `r_retake − r_scan`, and
with zero commanded displacement that prediction *is* zero lag. The code
detects the collision, skips the mask and flags every point unverifiable. See
["What the retake estimator actually does" in the HT_RD300
README](../AtomiumS1_HT_RD300/README.md#what-the-retake-estimator-actually-does--why-motion_srcnone).

## What is inherited and unverified

**The rotation axis is measured, not inherited.** `center_src=measured` and
**`rotation_center_shift=0`** — step 4b measures the axis on bin-0 Paganin
phase and folds it into `cshifts_final`. The pairing is required rather than a
gap: steps 4, 5 and 6 would each add a configured value *on top* of the
measured one, so `steps15.py:79` hard-aborts if `center_src=measured` is
combined with a non-zero `rotation_center_shift`, and all seven
`config_step6_*.conf` here carry `0` to match — which nothing checks
automatically. No number was inherited from a sibling: same sample, different
mounting.

**`rho` is taken from the sweep, not searched here.** The bin-0 search was run
on the other scans and its `pos` answer, 0.08, turned out to be marginal — on
RD100 the positions ran away past iter 1440. The arm that all seven scans
actually ran halves it: `rho=1.0,0.025,0.04,0` in
[`config_step6_bin0_new.conf`](config_step6_bin0_new.conf), submitted with
[`polaris_rho.sh`](polaris_rho.sh). Keeping it fixed across RD levels is what
stops `rho` being a confound in the comparison.

**`ref_dist = 2`**, kept so RD000, RD025 and RD300 stay comparable. Harmless as
configured — step 3 re-differences rhapp against `ref_dist` itself, and what is
left is a per-angle global shift that step 7 fits.

## Running it

```bash
qsub polaris_run_debug.sh     # 10 nodes, 1 h, debug-scaling: steps15
qsub polaris_run.sh           # 24 nodes, 2 h 40, prod: the full two-pass ladder
```

Read back what `Layout` logs at the top of the job — on this scan it is the
only thing standing between an unresolved virtual source and three hours of
reconstructing zeros:

```
Atomium_S1_HT_4K_RD000_004p5nm_0001  flavour=nxvds  ndist=4  ntheta=4000  nref=20  ndark=20
note: planes [2, 3, 4] have no EDF directory; ndist comes from the plane NXtomos ...
energy 17.100 keV  det_px 1.476015 um  voxel 4.5000 nm
norm_magnifications [1.         0.95886515 0.82338482 0.63661857]
```

Then the four "no commanded displacement ... using zeros" warnings from step 3
— the absent shift tables, expected on RD000. Any **error** is a stop.

### The two-pass ladder, with a steps15 re-run in the middle

```
PASS 1   steps15
         step6  config_step6_bin2_nopos.conf   iter    0 -> 1024   lam_laplacian 5e-5
         step6  config_step6_bin1_nopos.conf   iter 1024 -> 1280   lam_laplacian 1.25e-5
STEP 7   step7  config_step6_bin1_nopos.conf   --iter 1280 --bin 1
         -> drift_round1/correct_correct3D_extra.txt
         steps15 config_steps15_extra1.conf    start_step=3
         -> the drift is now IN cshifts_final, and so in steps 4, 4b and 5
PASS 2   step6  config_step6_bin2.conf         iter    0 -> 1024   <- drift-corrected data
         step6  config_step6_bin1.conf         iter 1024 -> 1280
         step6  config_step6_bin0.conf         iter 1280 -> 1536   lam_laplacian 0
```

`_nopos` is pass 1's own set of configs, differing from pass 2's in exactly two
keys: the third `rho` component — the position direction — is **0, so positions
are frozen**; and `path_out` is `*_rec6_paper_nopos` rather than
`*_rec6_paper`. Pass 1 therefore produces a volume whose drift has *not* been
refined away, which is what step 7 needs in order to measure it; the two trees
do not collide.

**The drift goes in at step 3, not step 6.** It used to be handed to step 6,
which added it to the positions in its forward model — but step 4's binned
data, step 4b's measured rotation axis and step 5's Paganin+FBP seed volume
were all still built from drift-blurred projections, so pass 2 started from a
smeared seed and had to work the correction back out of it. The steps15 re-run
in the middle of the ladder fixes every consumer at once: it names the file in
`correct3d_extra_files`, step 3 adds it to `cshifts_final` as a shift term, and
steps 4, 4b and 5 are rebuilt on top of that. `start_step=3` skips only the
conversion, which has not changed. Nothing is cached, so step 4b re-measures
the axis against the new shifts — which is what you want, it measures a
residual.

`Reader.read_correct3d_extra` and the `correct3d_extra` config key are gone
with the old path, so nothing can apply the file behind steps15's back. Pass 2
then runs the whole ladder — bin 2, 1, 0 — on drift-corrected data with the
positions free; `find_latest_checkpoint` returns `None` whenever
`start_iter=0`, so pass 2's bin 2 ignores what pass 1 left and re-seeds from
the new step-5 volume.

### Re-submitting, and what a second round would mean

Step 7 writes into `drift_round1/` and step 3 **sums** whatever
`correct3d_extra_files` names, so a re-run can no longer overwrite a correction
with its own residual the way the old single-file scheme could.

What a straight re-submission *does* do is refit on top of the correction
already in the data, because pass 1 reads `cshifts_final` as it stands. That is
a second round, and it is only worth anything if it is deliberate: point step 7
at `drift_round2/` and name **both** files in `correct3d_extra_files` — which
is what [`config_steps15_extra2.conf`](config_steps15_extra2.conf) is for. Step
7 only ever measures what is left over, so the rounds accumulate; naming round
2 alone would throw round 1 away. The FT directories run two rounds by design —
see
[`../AtomiumS1_FT_RD000/polaris_run.sh`](../AtomiumS1_FT_RD000/polaris_run.sh).

### The psf12 arm

[`config_step6_psf12_bin0.conf`](config_step6_psf12_bin0.conf) is bin 0 only at
`psf_sigma=1.2`, resuming from the baseline's `checkpoint_1280.h5` symlinked
into its own `path_out`. It is commented out in `polaris_run.sh` because the
baseline ladder has to finish first; the other three HT directories are in the
opposite state, baseline done and the psf arm live.

## Differences from the RD025 configs

Only the identity keys, the amplitude-dependent prose, and the frame path.
Everything else — `ntheta`, `ndist`, `correct3d_bin`, the `nz/n/nobj` ladder,
`niter`/`start_iter`, `nchunk`, `mask*`, `psf_sigma`, `rho`, `lam_*`,
`paganin`, `ref_dist` — is copied verbatim, because the geometry and the BH
ladder are identical.

| key | value |
|---|---|
| `pfile` | `Atomium_S1_HT_4K_RD000_004p5nm_0001` |
| `start_step` | `1` (convert; this scan has never been converted) |
| frames | from the plane NXtomos (`nxvds`), not the EDFs — planes 2–4 have none |
| counts | `ntheta`/`nref`/`ndark`/`exposure` from the NXtomos too, not plane 1's `.info` |
| random | **zero, and no table** — ESRF wrote none; step 3 fills zeros and warns |
| rhapp | measured by `estimate_rhapp.py`; nothing to validate it against here |
| motion | **none** — `motion_src=none`; step 7 owns the whole drift |
| axis | measured in step 4b; no ESRF nabu number for this scan |
| correct3d | step 7 writes `drift_round1/correct_correct3D_extra.txt`; step 3 folds it into `cshifts_final` on the `_extra1` re-run |
