"""Config-file parsing for the pipeline scripts.

Every step reads one flat key = value file. The parsers below differ only
in *which* keys they read; the mechanics (implicit [DEFAULT] section, relative
path resolution, missing-field reporting) live in _Cfg.
"""

import os
import configparser
from types import SimpleNamespace

_MISSING = object()


class _Cfg:
    """Thin wrapper over a configparser section with clear error reporting.

    SectionProxy.get()/getint()/... return None for an absent key instead of
    raising NoOptionError, so a missing required field used to surface far from
    its cause (an AttributeError on None inside os.path.join or .rstrip). Here,
    an accessor called without an explicit ``fallback`` is required and raises
    ValueError naming both the config file and the key.
    """

    def __init__(self, cfg, source, here):
        self._c = cfg
        self._source = source
        self._here = here

    @property
    def here(self):
        """Directory holding the config file."""
        return self._here

    def _conv(self, fn, key, fallback):
        if key not in self._c:
            if fallback is _MISSING:
                raise ValueError(f"Missing required field in {self._source}: {key}")
            return fallback
        try:
            return fn(key)
        except ValueError as e:
            raise ValueError(f"Bad value for '{key}' in {self._source}: {e}") from e

    def str(self, key, fallback=_MISSING):
        return self._conv(self._c.get, key, fallback)

    def int(self, key, fallback=_MISSING):
        return self._conv(self._c.getint, key, fallback)

    def float(self, key, fallback=_MISSING):
        return self._conv(self._c.getfloat, key, fallback)

    def bool(self, key, fallback=_MISSING):
        return self._conv(self._c.getboolean, key, fallback)

    def path(self, key, fallback=_MISSING):
        """A string field with any trailing '/' stripped."""
        v = self.str(key, fallback)
        return v.rstrip('/') if isinstance(v, str) else v

    def opt_str(self, key):
        """Optional string: absent, empty, or whitespace-only all give None."""
        v = self._c.get(key, fallback=None)
        return v.strip() if v and v.strip() else None

    # cast=None, not cast=str: inside this class body `str` is the method
    # above, not the builtin, so the obvious default silently built a list of
    # bound-method calls.  Every caller so far passed int or float explicitly.
    def list(self, key, cast=None, fallback=_MISSING, sep=","):
        s = self.str(key, "" if fallback is _MISSING else fallback)
        cast = cast or (lambda x: x)
        return [cast(x.strip()) for x in s.split(sep) if x.strip()]

    def rel(self, p):
        """Resolve a path given relative to the config file's directory."""
        return p if os.path.isabs(p) else os.path.join(self._here, p)


def _load(config_file, interpolation=configparser.BasicInterpolation()):
    """Read a flat key = value file as if every key were in [DEFAULT]."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#",),
                                       interpolation=interpolation)
    with open(config_file, "r", encoding="utf-8") as f:
        parser.read_string("[DEFAULT]\n" + f.read())
    here = os.path.dirname(os.path.abspath(config_file))
    return _Cfg(parser["DEFAULT"], config_file, here)


def get_list(c, key, cast=str, sep=","):
    """Back-compatible helper for callers holding a raw configparser section."""
    s = c.get(key, fallback="")
    return [cast(x.strip()) for x in s.split(sep) if x.strip()]


_MODELS = ('intensity', 'amplitude')


def _parse_model(cfg):
    """The data-misfit model: 'amplitude' (default) or 'intensity'.

    See docs/source/pipeline.md for the derivation.  Switching to amplitude
    wants lam_laplacian divided by ~4 (lam_prbfit and rho carry over) and makes
    err ~4x smaller, so a config's runs either side of the switch are not
    comparable.  The default changed on 2026-10-03: amplitude needs ~2.4x fewer
    iterations purely from conditioning, so a config that does not pin model=
    silently changed behaviour on that date.
    """
    model = cfg.str("model", fallback="amplitude").strip().lower()
    if model not in _MODELS:
        raise ValueError(f"{cfg._source}: model must be one of {_MODELS}, "
                         f"got {model!r}")
    return model


def _tomo(cfg, args, config_file):
    """Radon operator, 'init' (default) or 'dr1' (two rays half a detector pixel
    apart).  dr1 fixes the detector pitch at 1.5: the projection plane is
    1.5*nobj wide, the object's x/y voxel 1.5 z voxels."""
    args.tomo_method = cfg.str("tomo_method", fallback="init")
    if args.tomo_method not in ("init", "dr1"):
        raise SystemExit(f"tomo_method in {config_file} must be 'init' or 'dr1', "
                         f"got {args.tomo_method!r}")
    args.tomo_upsample = 1.5 if args.tomo_method == "dr1" else 1.0


def parse_args(config_file):
    """Config for the main reconstruction (step6.py)."""
    cfg = _load(config_file)
    args = SimpleNamespace()

    args.pfile    = cfg.opt_str("pfile")
    args.path_out = cfg.path("path_out")
    _path         = cfg.path("path", fallback=args.path_out)
    if args.pfile:
        args.in_file = f"{args.path_out}/{args.pfile}.h5"
    else:
        args.in_file = os.path.join(_path, cfg.str("in_file"))

    args.ntheta      = cfg.int("ntheta")
    args.start_theta = cfg.int("start_theta")
    args.nz          = cfg.int("nz")
    args.n           = cfg.int("n")
    args.nzobj       = cfg.int("nzobj")
    args.nobj        = cfg.int("nobj")
    _tomo(cfg, args, config_file)
    args.ndist       = cfg.int("ndist")
    args.paganin     = cfg.int("paganin")
    args.mask        = cfg.float("mask")

    # Detector PSF: one Gaussian on the detector intensity, sigma in BINNED
    # detector px.  Per-bin, so halve it at each step of the ladder.
    args.psf_sigma = cfg.float("psf_sigma", fallback=0.0)  # binned detector px

    args.model = _parse_model(cfg)

    args.lam_prbfit    = cfg.float("lam_prbfit")
    args.lam_laplacian = cfg.float("lam_laplacian", fallback=0.0)

    args.rho = cfg.list("rho", float)
    # Optional rho tuning: False (default) -> args.rho used as-is; True ->
    # BH first coordinate-searches rho[prb, pos] around args.rho with short
    # trials of rho_estimate_niter iterations. See rho_search.
    args.estimate_rho       = cfg.bool("estimate_rho",       fallback=False)
    args.rho_estimate_niter = cfg.int ("rho_estimate_niter", fallback=16)
    # -1 (default) keeps rho_search's trials silent; N > 0 logs the
    # error every N iterations inside each trial.
    args.rho_trial_error_step = cfg.int("rho_trial_error_step", fallback=-1)

    # Detector pixels that map back outside the object grid carry only the
    # shift kernel's boundary condition, so Rec.setup_mask drops them.
    # The margin is slack on top of the worst-case position shift, in det px.
    args.mask_oob        = cfg.bool ("mask_oob",        fallback=True)
    args.mask_oob_margin = cfg.float("mask_oob_margin", fallback=2.0)

    # Plot the real functional against the quadratic model that picked alpha
    # (Rec.check_approximation), every checkpoint_step iterations.  Not named
    # check_approximation: args are copied onto Rec and would shadow it.
    args.check_approx = cfg.bool("check_approx", fallback=False)

    args.niter  = cfg.int("niter")
    args.nchunk = cfg.int("nchunk")
    # How many distances share one upload of a theta chunk of proj inside
    # the cascade kernels. 0 = all of them (the default), 1 = the old
    # outer-distance loop. See Rec.__init__.
    args.ndistchunk      = cfg.int("ndistchunk", fallback=0)
    args.checkpoint_step = cfg.int("checkpoint_step")
    args.error_step      = cfg.int("error_step")
    args.start_iter = cfg.int("start_iter")
    # Hold positions at what read_pos set (step 7's drift, folded into
    # cshifts_final by steps15 step 3, included) for the first pos_start_iter
    # iterations: the object is still garbage there, so the position gradient
    # only drags them off it. Absolute iteration, like start_iter.
    args.pos_start_iter = cfg.int("pos_start_iter", fallback=0)

    args.rotation_center_shift = cfg.float("rotation_center_shift")
    args.bin           = cfg.int("bin")

    # The binning step 7's correct_correct3D_extra.txt is WRITTEN in -- a
    # FACTOR (1, 2, 4 = bin-0 px per file px), not a level like `bin`.  Step 6
    # no longer reads that file, but step7.py shares this parser and needs the
    # unit to write it; steps15 reads the same key to fold it back in.
    args.correct3d_bin = cfg.int("correct3d_bin", fallback=1)

    # correct3d_extra is RETIRED here -- steps15 step 3 folds step 7's drift
    # into cshifts_final.  Stop rather than ignore it: an unknown key is
    # dropped silently, and a run that lost a 40 px correction looks fine.
    if cfg.int("correct3d_extra", fallback=0):
        _stale = cfg.rel(cfg.str("correct3d_extra_file",
                                 fallback="correct_correct3D_extra.txt"))
        if os.path.exists(_stale):
            raise SystemExit(
                f"correct3d_extra=1 in {config_file}, but step 6 no longer "
                f"applies it: {_stale} must be named in correct3d_extra_files "
                f"in the steps15 config and folded in by a start_step=3 rerun. "
                f"Delete the key once that is done.")
        print(f"WARNING: correct3d_extra in {config_file} is retired and "
              f"ignored; step 3 applies the drift now. No file at {_stale}, "
              f"so this run is unaffected.")
    # 'cubic' (B-spline) or 'fft'.  cubic by default here, unlike step 0: with
    # magnification != 1 'fft' takes the chirp-z on nearly every call, 7-30x
    # slower and 8-16x the scratch (tests/performance/bench_shift.py).
    args.shift_type    = cfg.str("shift_type", fallback="cubic")
    # Interpolation when a checkpoint is resumed at a finer binning (start_iter
    # > 0): 'nearest' (np.repeat, historical) or 'cubic' (Catmull-Rom).
    args.upsample_type = cfg.str("upsample_type", fallback="nearest")
    args.log_level     = cfg.str("log_level", fallback="WARNING")
    args.energy        = cfg.float("energy", fallback=None)
    args.method        = cfg.int("method",        fallback=0)
    args.start_method  = cfg.int("start_method",  fallback=1)

    _pos_chk            = cfg.opt_str("pos_checkpoint")
    args.pos_checkpoint = os.path.join(_path, _pos_chk) if _pos_chk else None
    _prb                = cfg.opt_str("prb_file")
    args.prb_file       = os.path.join(args.path_out, _prb) if _prb else None
    args.init_vol       = cfg.opt_str("init_vol")
    args.init_vol_scale = cfg.float("init_vol_scale", fallback=1.0)

    # Mosaic: one .h5 per tile, {path_out}/{pfile}_{tile}.h5; empty tiles= is
    # single-tile mode.  mosaic_file is a NAME, not a file that must exist --
    # MosaicReader only uses it to find the shared {pfile}_obj.h5.
    args.tiles = cfg.list("tiles", str)
    if args.tiles:
        if not args.pfile:
            raise ValueError("tiles= requires pfile=")
        args.tile_files  = [f"{args.path_out}/{args.pfile}_{t}.h5" for t in args.tiles]
        args.mosaic_file = args.in_file
    else:
        args.tile_files  = None
        args.mosaic_file = None

    return args


def parse_args_step0(config_file):
    """Config for step0.py reading ESRF scan + metadata files."""
    cfg = _load(config_file, interpolation=None)
    args = SimpleNamespace()

    path             = cfg.path("path")
    args.path_out    = cfg.path("path_out")
    args.scan_file   = os.path.join(path, cfg.str("scan_file"))
    args.meta_file   = os.path.join(path, cfg.str("meta_file"))
    args.h5_out      = os.path.join(args.path_out, cfg.str("h5_out"))
    args.dataset_ids = cfg.list("dataset_ids", int)
    args.n               = cfg.int("n",               fallback=2048)
    args.niter           = cfg.int("niter",           fallback=129)
    args.nchunk          = cfg.int("nchunk",          fallback=4)
    args.checkpoint_step = cfg.int("checkpoint_step", fallback=32)
    args.error_step      = cfg.int("error_step",      fallback=32)
    args.rho             = cfg.list("rho", float)
    args.log_level       = cfg.str("log_level", fallback="INFO")

    # Detector PSF: one Gaussian on the detector intensity, sigma in detector
    # px of the grid the data is on -- unbinned for NFP, no bin factor.
    args.psf_sigma = cfg.float("psf_sigma", fallback=0.0)   # detector px
    # Data-misfit model, 'amplitude' (default) or 'intensity'; see _parse_model.
    # Orthogonal to psf_sigma -- both models blur the model intensity with K.
    args.model = _parse_model(cfg)
    # Photon energy in keV.  Optional: unset (default) means take it from the
    # scan metadata, which is what every step0.py did before this knob.  Set it
    # to override -- the recorded value is the monochromator setpoint and is
    # worth sweeping when the probe comes out with the wrong fringe spacing.
    args.energy = cfg.float("energy", fallback=None)
    # Shift interpolation: 'fft' (Fourier shift theorem, the default -- the
    # B-spline stencil error biases the position gradient) or 'cubic'.  'fft'
    # is PERIODIC, so the object grid must clear n + 2*max|pos|, which
    # step0.py's nobj already rounds up to a multiple of 32.
    args.shift_type = cfg.str("shift_type", fallback="fft")

    return args


def parse_args_step0_nx(config_file):
    """Config for step0.py reading ESRF NXtomo (.nx) files."""
    cfg = _load(config_file, interpolation=None)
    args = SimpleNamespace()

    path          = cfg.path("path")
    args.path_out = cfg.path("path_out")
    args.nx_file  = os.path.join(path, cfg.str("nx_file"))
    args.h5_out   = os.path.join(args.path_out, cfg.str("h5_out"))
    args.n               = cfg.int("n",               fallback=2048)
    args.niter           = cfg.int("niter",           fallback=129)
    args.nchunk          = cfg.int("nchunk",          fallback=4)
    args.checkpoint_step = cfg.int("checkpoint_step", fallback=-1)
    args.error_step      = cfg.int("error_step",      fallback=32)
    args.rho             = cfg.list("rho", float)
    # As in parse_args: True coordinate-searches rho[prb] then rho[pos] with
    # short trials.  rho[proj] is the reference scale and is left alone, as
    # rho[obj] is in the 3-D search.  See rho_search.
    args.estimate_rho       = cfg.bool("estimate_rho",       fallback=False)
    args.rho_estimate_niter = cfg.int ("rho_estimate_niter", fallback=16)
    # -1 (default) keeps the trials silent; N > 0 logs the error every N
    # iterations inside each trial, the only way to tell a slow descent from a
    # first-step blow-up.
    args.rho_trial_error_step = cfg.int("rho_trial_error_step", fallback=-1)
    args.inspect_data    = cfg.bool ("inspect_data",    fallback=True)
    args.data_outlier_k  = cfg.float("data_outlier_k",  fallback=5.0)
    args.data_pixel_k    = cfg.float("data_pixel_k",    fallback=8.0)
    args.log_level       = cfg.str("log_level", fallback="INFO")

    # Detector PSF: one Gaussian on the detector intensity, sigma in detector
    # px of the grid the data is on -- unbinned for NFP, no bin factor.
    args.psf_sigma = cfg.float("psf_sigma", fallback=0.0)   # detector px
    # Data-misfit model, 'amplitude' (default) or 'intensity'; see _parse_model.
    # Orthogonal to psf_sigma -- both models blur the model intensity with K.
    args.model = _parse_model(cfg)
    # Photon energy in keV.  Optional: unset (default) means take it from the
    # scan metadata, which is what every step0.py did before this knob.  Set it
    # to override -- the recorded value is the monochromator setpoint and is
    # worth sweeping when the probe comes out with the wrong fringe spacing.
    args.energy = cfg.float("energy", fallback=None)
    # Shift interpolation: 'fft' (Fourier shift theorem, the default -- the
    # B-spline stencil error biases the position gradient) or 'cubic'.  'fft'
    # is PERIODIC, so the object grid must clear n + 2*max|pos|, which
    # step0.py's nobj already rounds up to a multiple of 32.
    args.shift_type = cfg.str("shift_type", fallback="fft")

    return args


def parse_args_steps15(config_file):
    """Config for steps15.py (EDF->HDF5, preprocessing, shift combination)."""
    cfg = _load(config_file)
    args = SimpleNamespace()

    args.path     = cfg.path("path")
    args.pfile    = cfg.str("pfile")
    args.path_out = cfg.opt_str("path_out")

    args.start_step            = cfg.int  ("start_step",            fallback=1)
    # exit after this step (2|3|4); 99 = run to the end
    args.stop_step             = cfg.int  ("stop_step",             fallback=99)
    args.start_level_rec       = cfg.int  ("start_level_rec",       fallback=0)
    args.rotation_center_shift = cfg.float("rotation_center_shift", fallback=0.0)
    args.nlevels   = cfg.int  ("nlevels",   fallback=4)
    args.paganin   = cfg.float("paganin",   fallback=120.0)
    args.nchunk    = cfg.int  ("nchunk",    fallback=16)
    args.ref_dist  = cfg.int  ("ref_dist",  fallback=0)

    def _src(key, allowed, fallback="esrf"):
        v = cfg.str(key, fallback=fallback).strip().lower()
        if v not in allowed:
            raise SystemExit(f"{key}={v!r} in {config_file}: expected one of "
                             + " / ".join(allowed))
        return v

    # 'config' adds rotation_center_shift at steps 4, 5 and 6 independently;
    # 'measured' folds a step-3 estimate into cshifts_final once.  Mutually
    # exclusive: with 'measured' a non-zero shift would be counted twice, and
    # steps15 refuses that pair rather than doubling the axis offset.
    args.center_src = _src("center_src", ("config", "measured"),
                           fallback="config")

    # Sample drift: 'none' leaves all of it to step 7, 'quali' measures it at
    # step 3 from the post-scan retakes and step 7 then refines the residual.
    # Only pick 'quali' where the estimator was validated against quali.mat.
    args.motion_src = _src("motion_src", ("none", "quali"), fallback="none")

    # Step 7's per-angle drift, folded into cshifts_final at step 3 so steps 4,
    # 4b and 5 see it too.  A LIST because step 7 measures the RESIDUAL, so
    # successive rounds must be summed, not replaced; paths resolve against the
    # config's directory.  correct3d_bin is a FACTOR (bin-0 px per file px),
    # not a level like `bin`.
    args.correct3d_extra_files = [cfg.rel(p) for p in
                                  cfg.list("correct3d_extra_files", fallback="")]
    args.correct3d_bin = cfg.int("correct3d_bin", fallback=1)

    # Binning of the detector grid rhapp.mat was measured on -- Peter's
    # bin_factor.  0 (the default) auto-detects it from the pixel size.
    args.rhapp_bin = cfg.int("rhapp_bin", fallback=0)

    _n             = cfg.int  ("n",    fallback=0)
    _nobj          = cfg.int  ("nobj", fallback=0)
    args.n         = _n    if _n    > 0 else None
    args.nobj      = _nobj if _nobj > 0 else None
    # Step 5's FBP grid, so the init volume lands on the same grid step 6 will
    # reconstruct on; the defaults are the historical unit-pitch behaviour.
    _tomo(cfg, args, config_file)
    args.log_level = cfg.str  ("log_level", fallback="INFO")

    # --- synthetic mosaic (tests/mosaic_brain/steps15.py) ------------------
    # All optional: the experimental single-tile steps15 scripts do not set
    # them and keep working off the fallbacks above.
    args.tiles       = cfg.list ("tiles", str)
    args.nzobj       = cfg.int  ("nzobj",       fallback=0)
    args.bin         = cfg.int  ("bin",         fallback=0)
    args.ntheta_rec  = cfg.int  ("ntheta_rec",  fallback=0)
    args.nobj_tile   = cfg.int  ("nobj_tile",   fallback=0)
    args.mask        = cfg.float("mask",        fallback=0.9)
    args.ntile_h     = cfg.int  ("ntile_h",     fallback=1)
    args.ntile_v     = cfg.int  ("ntile_v",     fallback=1)
    args.tile_step_h = cfg.float("tile_step_h", fallback=0.0)
    args.tile_step_v = cfg.float("tile_step_v", fallback=0.0)
    _sd              = cfg.opt_str("shift_dir")
    args.shift_dir   = cfg.rel(_sd) if _sd else None
    args.tile_file   = (os.path.join(args.shift_dir, "tile_offsets.txt")
                        if args.shift_dir else None)

    return args


def parse_args_gen(config_file):
    """Config for the synthetic mosaic generator (gen_data.py / make_geometry.py).

    Paths given relative to the config file are resolved against its directory,
    so the scripts can be launched from anywhere.
    """
    cfg = _load(config_file, interpolation=None)
    args = SimpleNamespace()

    args.path_out = cfg.path("path_out")
    args.pfile    = cfg.str("pfile")
    args.out_file = os.path.join(args.path_out, f"{args.pfile}.h5")

    args.energy                  = cfg.float("energy")
    args.focustodetectordistance = cfg.float("focustodetectordistance")
    args.z1                      = cfg.list ("z1", float)
    args.detector_pixelsize      = cfg.float("detector_pixelsize")
    args.ndet                    = cfg.int  ("ndet")

    args.ntheta      = cfg.int  ("ntheta")
    args.theta_range = cfg.float("theta_range", fallback=180.0)
    args.bin         = cfg.int  ("bin")

    args.ntile_h     = cfg.int  ("ntile_h")
    args.ntile_v     = cfg.int  ("ntile_v")
    args.tile_step_h = cfg.float("tile_step_h")
    args.tile_step_v = cfg.float("tile_step_v")
    args.shift_dir   = cfg.rel(cfg.str("shift_dir"))
    args.tile_file   = os.path.join(args.shift_dir, "tile_offsets.txt")
    args.nobj        = cfg.int  ("nobj")
    args.nzobj       = cfg.int  ("nzobj")

    args.shift_rand_px = cfg.float("shift_rand_px", fallback=0.0)

    args.prb_abs   = cfg.rel(cfg.str("prb_abs"))
    args.prb_phase = cfg.rel(cfg.str("prb_phase"))

    _vol             = cfg.opt_str("obj_vol")
    args.obj_vol     = cfg.rel(_vol) if _vol else None
    args.delta_beta  = cfg.float("delta_beta",  fallback=100.0)
    args.obj_span_px = cfg.float("obj_span_px", fallback=0.0)
    # Multiplies the loaded volume: the sample file has arbitrary grey
    # levels, so this is what sets the projected phase excursion.
    args.obj_scale   = cfg.float("obj_scale",   fallback=1.0)

    args.nchunk    = cfg.int("nchunk", fallback=4)
    args.log_level = cfg.str("log_level", fallback="INFO")

    return args
