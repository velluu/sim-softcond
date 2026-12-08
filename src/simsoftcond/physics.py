"""Physics side of sim-softcond: normalisation, the noisy-calibrated Wiener SIM image and its
2x2 box reduction to the raw grid.

Every step here reproduces the training pipeline of the published checkpoints exactly
(softcond bundle: paired_dataset.py, a7fix/build_wiener_a7.py, vendored src/dataset.py):

  raw    percentile 0.1 / 99.9 min-max over the whole 9-frame stack, clipped to [0, 1]
  wiener ConvSimProcessor(3 angles, 3 phases) calibrated on that normalised stack itself
         (no ground truth, no separate calibration acquisition), reconstructed with
         reconstruct_rfftw, then percentile-normalised the same way
  ch10   the Wiener image reduced to the raw grid by a 2x2 mean
"""
import contextlib
import io
import numbers
import sys
import warnings

import numpy as np

# Acquisition constants the published BioSR checkpoints were trained with.
RAW_PX_UM = 0.0626          # BioSR raw camera pixel at the sample, um
TRAIN_NA = 1.40
TRAIN_N = 1.515
TRAIN_LAM_UM = 0.525
TRAIN_ANGLES = 3
TRAIN_PHASES = 3
# Smallest raw frame accepted. Measured on simulated noise-free acquisitions (5 seeds each): the calibrated
# carrier is off by up to 2.5 % at 32 px, 1.8 % at 48 px and 0.46 % at 64 px. A 2 % carrier error already
# costs the published networks their gain in 2 of 4 BioSR structures.
MIN_FRAME_PX = 64
# Plausibility of a calibration (calibration_warnings). Measured 2026-11-29 on BioTISR CCPs Cell_006 (9 raw stacks)
# and one BioSR ER stack, full frames and 64 to 384 px crops, 130 calibrations: the 8 that found the illumination
# pattern (within 1 deg and 2 % of a good full frame) had evenly spaced angles (full frames within 0.2 deg) and none
# was flagged. All 122 that locked onto the sample's own spectrum instead were flagged, 118 by the angle check,
# which v0.4.0 lacked (its 15 % spread and modulation checks left most crops silent).
ANGLE_SPACING_TOL_DEG = 5.0
CARRIER_SPREAD_TOL = 0.05
# Phase steps of each angle: 360 / phases (120 deg) apart. Measured on the right BioTISR calibrations: at most 24.6 deg
# off. A 3 angles x 5 phases stack read as 9-frame acquisitions gave 49 deg off and no other warning (audit A8).
PHASE_STEP_TOL_DEG = 35.0
# Ranges a raw SIM acquisition's optics can have. A value outside is almost always a unit slip (nm for um).
OPTICS_RANGES = dict(pixel_size_um=(0.01, 1.0), wavelength_um=(0.3, 1.0), na=(0.2, 1.7))


def check_optics(physics):
    """Raise a ValueError a user can act on if a pixel size, wavelength or NA is outside the range of real optics."""
    hint = dict(pixel_size_um="the raw camera pixel at the sample, in um (BioSR: 0.0626)",
                wavelength_um="the emission wavelength, in um (green: 0.525)",
                na="the objective's numerical aperture (oil: about 1.4)")
    for k, (lo, hi) in OPTICS_RANGES.items():
        v = physics.get(k)
        if v is None:
            continue
        if not (isinstance(v, numbers.Real) and np.isfinite(v) and lo <= v <= hi):
            label = dict(pixel_size_um="pixel size", wavelength_um="wavelength", na="NA")[k]
            msg = f"{label} {v} is outside {lo} to {hi}: give {hint[k]}"
            if k != "na" and isinstance(v, numbers.Real) and np.isfinite(v) and lo <= v / 1000 <= hi:
                msg += f". Did you mean {v / 1000:g}?"
            raise ValueError(msg)
    px, na, lam = (physics.get(k) for k in ("pixel_size_um", "na", "wavelength_um"))
    if px and na and lam and px > lam / (3 * na):
        # The vendored carrier search looks above 0.71 x 2NA/lambda, and a raw grid of pixel px holds frequencies up to
        # 1/(2 px): above px = lambda/(2.85 NA) no pattern can be found at all (measured: the vendored refinement then
        # steps off its frequency grid). lambda/(3 NA) keeps a margin.
        raise ValueError(f"pixel size {px} um is too coarse for these optics: the illumination pattern cannot be "
                         f"sampled above wavelength / (3 NA) = {lam / (3 * na):.3f} um. Check the pixel size (at the "
                         "sample, in um), NA and wavelength")


DEFAULT_PHYSICS = dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N, wavelength_um=TRAIN_LAM_UM,
                       angles=TRAIN_ANGLES, phases=TRAIN_PHASES)


def merge_physics(base, override=None):
    """The weights file's physics with the non-None values of `override` on top."""
    out = dict(base)
    out.update({k: v for k, v in (override or {}).items() if v is not None})
    check_optics(out)
    return out


def check_frame_shape(shape, frames):
    """Raise a ValueError a user can act on if an acquisition of this shape cannot be reconstructed."""
    if len(shape) != 3 or shape[0] != frames:
        raise ValueError(f"expected one acquisition of {frames} raw frames, got an array of shape {tuple(shape)}")
    h, w = shape[1:]
    if min(h, w) < MIN_FRAME_PX:
        raise ValueError(f"frames are {h} x {w} px, the Wiener calibration needs at least "
                         f"{MIN_FRAME_PX} x {MIN_FRAME_PX} px (crop a larger region)")


def check_stack(stack, frames):
    """Raise a ValueError a user can act on if `stack` cannot be one raw SIM acquisition."""
    check_frame_shape(stack.shape, frames)
    if not np.isfinite(stack).all():
        raise ValueError("the raw frames contain NaN or infinite values")
    if float(stack.max()) == float(stack.min()):
        raise ValueError("the acquisition is blank (every pixel has the same value)")


def norm_scale(x, p_low=0.1, p_high=99.9):
    """(lo, hi) of the percentile normalisation. Two separate percentile calls, as in
    training (the list form returns float64 and would upcast)."""
    lo = np.percentile(x, p_low)
    hi = np.percentile(x, p_high)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def normalize(x, p_low=0.1, p_high=99.9):
    """Percentile min-max normalisation to [0, 1], clipped (the training transform)."""
    lo, hi = norm_scale(x, p_low, p_high)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def box_down(w):
    """(2N, 2M) -> (N, M) by 2x2 mean pooling (the frozen 'box' rule of training)."""
    n, m = w.shape[0] // 2, w.shape[1] // 2
    return w[:2 * n, :2 * m].reshape(n, 2, m, 2).mean((1, 3)).astype(np.float32)


def _processor_class():
    # the vendored module prints 'pytorch found' at import: keep the CLI output clean
    with contextlib.redirect_stdout(io.StringIO()):
        from ._vendor.napari_sim_processor.processors import baseSimProcessor as B
        from ._vendor.napari_sim_processor.processors.convSimProcessor import ConvSimProcessor
    # Its import also switches on whatever it finds: torch (it then allocates arrays on the GPU even for --device cpu),
    # pyfftw (a different FFT), OpenCV and CuPy. sim-softcond uses only its numpy path, the one the networks were
    # trained and evaluated with, so pin that: no GPU memory for a CPU run and the same FFT on every machine.
    B.pytorch = B.cupy = B.opencv = False
    B.fft = np.fft
    return ConvSimProcessor


CAL_FORMAT = "sim-softcond-calibration-v1"


def _new_processor(pixel_size_um, na, n_immersion, wavelength_um, angles, phases):
    ConvSimProcessor = _processor_class()
    p = ConvSimProcessor(angleSteps=angles, phaseSteps=phases)
    p.pixelsize, p.magnification = pixel_size_um, 1.0
    p.NA, p.n, p.wavelength = na, n_immersion, wavelength_um
    p.usePhases, p.debug = True, 0
    return p


def calibrated_processor(stack, pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n_immersion=TRAIN_N,
                         wavelength_um=TRAIN_LAM_UM, angles=TRAIN_ANGLES, phases=TRAIN_PHASES, state=None,
                         refit_phases=False, pattern_period_um=None):
    """A calibrated Wiener processor for `stack` (normalised, (angles*phases, H, W)).

    state None: carrier, phases and modulation are estimated from `stack` (what wiener_sim does).
    state = calibration_state(...) of an earlier acquisition: those values are reused. The vendored
    calibration code still runs and builds every filter itself, with its three estimators replaced by
    the saved values, so a reused calibration gives the same Wiener filters as the acquisition it came from.
    refit_phases (with a state): the carrier vectors and modulation are reused, the phases (each frame's and the
    pattern's) are measured on `stack` (a pattern whose phase drifts between acquisitions, audit 2026-12-08).
    pattern_period_um: search the pattern within 15 % of this period instead of above 0.71 x 2 NA / wavelength, for
    patterns the default search cannot reach (chip-based SIM, coarse fringes: audits of 2026-12-08)."""
    stack = np.ascontiguousarray(stack, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] != angles * phases:
        raise ValueError(f"expected ({angles * phases}, H, W), got {stack.shape}")
    p = _new_processor(pixel_size_um, na, n_immersion, wavelength_um, angles, phases)
    if pattern_period_um and state is None:
        if pattern_period_um < 2 * pixel_size_um:
            raise ValueError(f"pattern period {pattern_period_um} um is finer than twice the pixel size "
                             f"({2 * pixel_size_um:g} um): the camera cannot sample it")
        k_exp = (1.0 / pattern_period_um) * wavelength_um / na  # the vendored frequency unit is NA / wavelength
        real_coarse = p._coarseFindCarrier

        def coarse_near(band0, band1, mask, *_a, **_k):
            return real_coarse(band0, band1, np.abs(p._kr - k_exp) < 0.15 * k_exp)
        p._coarseFindCarrier = coarse_near
    n = None
    if state is not None:
        if state.get("format") != CAL_FORMAT:
            raise ValueError(f"not a {CAL_FORMAT} calibration")
        nb = p._nbands
        kx, ky, ph0, am = (np.asarray(state[k], dtype=np.float32).reshape(nb) for k in ("kx", "ky", "p", "ampl"))
        phi = np.asarray(state["phi"], dtype=np.float32).reshape(nb, -1)
        n = {"c": 0, "r": 0, "f": 0}

        def coarse(*_a, **_k):
            i = n["c"] % nb
            n["c"] += 1
            return kx[i], ky[i]

        real_refine = p._refineCarrier

        def refine(*_a, **_k):
            i = n["r"] % nb
            n["r"] += 1
            if refit_phases:                       # this acquisition's pattern phase at the saved carrier
                return kx[i], ky[i], real_refine(*_a, **_k)[2], am[i]
            return kx[i], ky[i], ph0[i], am[i]

        def find_phase(*_a, **_k):
            i = n["f"] % nb
            n["f"] += 1
            return phi[i].copy(), None
        p._coarseFindCarrier, p._refineCarrier = coarse, refine
        if not refit_phases:
            p.find_phase = find_phase
    # the vendored code warns (divide by zero, invalid sqrt) on frames it cannot calibrate: the result is checked
    # (calibration_warnings, the finite Wiener check), so the console keeps one line per problem
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            p.calibrate(stack)
        except IndexError as e:                    # the vendored refinement stepped off its frequency grid
            raise ValueError("the Wiener calibration found no illumination pattern inside the sampled frequencies "
                             "(check the pixel size, NA, wavelength and frame order)") from e
    if n is not None and n != {"c": nb, "r": 2 * nb, "f": 0 if refit_phases else nb}:
        # The saved values are handed out by call order. The vendored _calibrate (usePhases) asks for the coarse
        # carrier and the phases once per band and refines twice per band. Any other count means they went to
        # the wrong bands, so stop instead of returning wrong filters.
        raise RuntimeError(f"calibration reuse: the vendored calibration called the estimators {n} times, expected "
                           f"{dict(c=nb, r=2 * nb, f=nb)}")
    return p


# A reused calibration is applied to acquisitions it was not estimated on. Each one is checked for its own pattern:
# the modulation of every calibrated carrier in its frames (the vendored find_phase amplitude) relative to the
# calibration acquisition's. Measured on BioTISR CCPs Cell_006 (calibration from level 2 at t01): level 1 0.41 at t01,
# 0.26 at t10 and 0.13 at t20 (bleached, warned), level 2 0.67 at t10 and 0.44 at t20, level 3 0.96, a dark frame 0.15,
# the field without a pattern 0.00, frames blurred by 1.5 px (defocus) 0.09.
WEAK_PATTERN_RATIO = 0.25


def _strength_filters(p):
    """find_phase's high-pass filter and the per-angle carrier shifts of a calibrated processor (cached on it)."""
    c = getattr(p, "_softcond_strength_filters", None)
    if c is None:
        kr = np.asarray(p._kr, dtype=np.float64)
        m = kr < p.eta * 2
        otf = np.ones_like(kr)
        otf[m] = p._tf(kr[m])
        hpf = np.fft.fftshift(np.where(m, (kr > p.eta / 2) / otf, 0.0))
        s = 2 * np.pi * p.NA / p.wavelength
        xx = np.arange(-p.Nx / 2, p.Nx / 2) * p._dx
        yy = np.arange(-p.Ny / 2, p.Ny / 2) * p._dy
        kx, ky = np.ravel(p.kx).astype(np.float64), np.ravel(p.ky).astype(np.float64)
        sh = np.stack([np.outer(np.exp(1j * s * ky[b] * yy), np.exp(1j * s * kx[b] * xx)) for b in range(p._nbands)])
        c = p._softcond_strength_filters = dict(hpf=hpf, sh=sh)
    return c


def pattern_strength(p, stack):
    """Modulation of each calibrated illumination pattern in this acquisition's own frames: per angle, the vendored
    find_phase amplitude averaged over that angle's frames. `stack` is the normalised acquisition, a numpy array or a
    torch tensor (then computed on its device). Near the calibration acquisition's values for a usable acquisition,
    near 0 for a dark, defocused or pattern-free one."""
    f = _strength_filters(p)
    nb, k = p._nbands, p._nsteps // p._nbands
    torch = sys.modules.get("torch")               # numpy 2 arrays have a .device too: test the type
    if torch is not None and isinstance(stack, torch.Tensor):
        dev = stack.device
        cache = f.setdefault("torch", {})
        if str(dev) not in cache:
            cache[str(dev)] = (torch.as_tensor(f["hpf"], dtype=torch.float32, device=dev),
                               torch.as_tensor(f["sh"], dtype=torch.complex64, device=dev))
        hpf, sh = cache[str(dev)]
        x = stack.float()
        mean = x.mean(0)
        p0 = torch.fft.ifft2(torch.fft.fft2(mean) * hpf)
        pk = torch.fft.ifft2(torch.fft.fft2(x - mean) * hpf)
        scale = 1.0 / (p0.abs() ** 2).sum()
        return [float((2 * ((pk[b * k:(b + 1) * k] * (p0 * sh[b])).sum((1, 2)) * scale).abs()).mean()) for b in range(nb)]
    x = np.asarray(stack, dtype=np.float64)
    mean = x.mean(0)
    p0 = np.fft.ifft2(np.fft.fft2(mean) * f["hpf"])
    pk = np.fft.ifft2(np.fft.fft2(x - mean) * f["hpf"])
    scale = 1.0 / float((np.abs(p0) ** 2).sum())
    return [float(np.mean(2 * np.abs((pk[b * k:(b + 1) * k] * (p0 * f["sh"][b])).sum((1, 2)) * scale))) for b in range(nb)]


def weak_pattern_warning(p, stack):
    """(ratio, [warning]) for an acquisition reconstructed with the reused calibration p: the smallest per-angle
    pattern strength relative to the calibration acquisition's, and a warning below WEAK_PATTERN_RATIO. (None, [])
    when p carries no reference (a calibration file saved before 0.4.3)."""
    ref = getattr(p, "_softcond_strength_ref", None)
    if not ref:
        return None, []
    s = pattern_strength(p, stack)
    ratio = min(si / ri for si, ri in zip(s, ref))
    if ratio < WEAK_PATTERN_RATIO:
        return ratio, [f"illumination pattern too weak to use the reused calibration ({ratio:.2f} of the calibration "
                       f"acquisition's, below {WEAK_PATTERN_RATIO}): a dim or bleached, dark, defocused or pattern-free "
                       "acquisition, the reconstruction holds little SIM information"]
    return ratio, []


def wiener_from_processor(p, stack):
    """Wiener image (2H, 2W) in [0, 1] from a calibrated processor (reconstruct_rfftw, then the training normalisation).
    Returns (image, method name). The method is always reconstruct_rfftw since v0.4, the pair is kept for the
    calibration report and for callers written against v0.3."""
    stack = np.ascontiguousarray(stack, dtype=np.float32)
    used = "reconstruct_rfftw"                     # the method the published networks were trained with, no fallback
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rec = np.asarray(p.reconstruct_rfftw(stack), dtype=np.float32)
    rec = normalize(rec).astype(np.float32)
    h, w = stack.shape[1:]
    if rec.shape != (2 * h, 2 * w) or not np.isfinite(rec).all():
        # a property of this acquisition (for example a near-empty frame), so a ValueError: a series skips it
        raise ValueError(f"the Wiener image of this acquisition is not finite or not {2 * h} x {2 * w} (check the "
                         "pixel size, NA, wavelength and frame order)")
    return rec, used


def calibration_state(p, physics, source=""):
    """JSON-ready record of a calibration: what calibrated_processor(state=...) needs, plus the physics and a report."""
    nb = p._nbands
    return dict(format=CAL_FORMAT, source=source, physics=dict(physics), shape=[int(p.Ny), int(p.Nx)],
                kx=np.asarray(p.kx, dtype=np.float64).reshape(nb).tolist(),
                ky=np.asarray(p.ky, dtype=np.float64).reshape(nb).tolist(),
                p=np.asarray(p.p, dtype=np.float64).reshape(nb).tolist(),
                ampl=np.asarray(p.ampl, dtype=np.float64).reshape(nb).tolist(),
                phi=np.asarray(p.phi, dtype=np.float64).reshape(nb, -1).tolist(),
                report=calibration_report(p, "reconstruct_rfftw", physics["pixel_size_um"], physics["na"],
                                          physics["wavelength_um"]))


def _usable(acq):
    """check_stack's verdict on one acquisition (the single definition of a usable acquisition)."""
    try:
        acq = np.asarray(acq, dtype=np.float32)                       # judged as it will be used
        check_stack(acq, acq.shape[0])
        return True
    except ValueError:
        return False


def first_usable(acqs):
    """Index of the first acquisition check_stack accepts (any one serves to rebuild a saved calibration)."""
    for i, acq in enumerate(acqs):
        if _usable(acq):
            return i
    raise ValueError("every acquisition is blank or contains NaN")


def brightest_acquisition(acqs):
    """Index of the acquisition with the most signal above background (mean minus the 1st percentile of its frames),
    among those check_stack accepts. A calibration estimated there is the most reliable one to reuse across a
    time-lapse."""
    sig = [float(np.mean(x) - np.percentile(x, 1)) if _usable(x) else -np.inf for x in acqs]
    if not np.isfinite(max(sig)):
        raise ValueError("every acquisition is blank or contains NaN")
    return int(np.argmax(sig))


def processor_kwargs(physics):
    """The physics record of a weights file (keys pixel_size_um, na, n, wavelength_um, angles, phases) as the
    keyword arguments of calibrated_processor, wiener_sim and GpuCalibrator. A pattern period hint
    (pattern_period_um, from --pattern-period) is passed on when set: the GPU calibrator does not take it, the
    reconstruction then calibrates on the CPU."""
    kw = dict(pixel_size_um=physics["pixel_size_um"], na=physics["na"], n_immersion=physics["n"],
              wavelength_um=physics["wavelength_um"], angles=physics["angles"], phases=physics["phases"])
    if physics.get("pattern_period_um"):
        kw["pattern_period_um"] = physics["pattern_period_um"]
    return kw


def calibrate_series(acqs, physics, on="brightest", source=""):
    """Calibrate the Wiener step once for a time-lapse (T, angles*phases, H, W) of raw acquisitions (a single
    (angles*phases, H, W) acquisition is accepted too).

    on: 'brightest' (default) or an acquisition index. Returns (processor, state, index): pass the processor to
    reconstruct(..., calibration=processor) for every acquisition, save `state` as JSON to reuse it later.
    physics: a weights file's record (meta["physics"]) or any part of it, on top of the training defaults."""
    physics = merge_physics(DEFAULT_PHYSICS, physics)              # the same checks as the CLI (unit slips)
    acqs = np.asarray(acqs)
    if acqs.ndim == 3:
        acqs = acqs[None]
    if acqs.ndim != 4:
        raise ValueError(f"expected acquisitions of shape (T, frames, H, W), got {acqs.shape}")
    check_frame_shape(acqs.shape[1:], physics["angles"] * physics["phases"])
    if on == "brightest":
        k = brightest_acquisition(acqs)
    else:
        k = int(on)
        if not 0 <= k < len(acqs):
            raise ValueError(f"calibration acquisition index {k} does not exist (the series has {len(acqs)}, "
                             f"indices 0 to {len(acqs) - 1})")
    check_stack(acqs[k], physics["angles"] * physics["phases"])
    ref_stack = normalize(acqs[k]).astype(np.float32)
    p = calibrated_processor(ref_stack, **processor_kwargs(physics))
    state = calibration_state(p, physics, source=f"{source} acquisition {k + 1} of {len(acqs)}".strip())
    state["pattern_strength"] = p._softcond_strength_ref = pattern_strength(p, ref_stack)
    p._softcond_report = state["report"]
    return p, state, k


_STATE_KEYS = ("format", "shape", "physics", "kx", "ky", "p", "ampl", "phi", "report")


def _check_state(state, physics):
    """Raise a ValueError unless `state` has the structure calibration_state writes."""
    if not isinstance(state, dict) or any(k not in state for k in _STATE_KEYS):
        missing = [k for k in _STATE_KEYS if not isinstance(state, dict) or k not in state]
        raise ValueError(f"not a sim-softcond calibration file (missing {', '.join(missing)})")
    if state["format"] != CAL_FORMAT:
        raise ValueError(f"not a {CAL_FORMAT} calibration file (format {state['format']!r})")
    nb, ns = physics["angles"], physics["angles"] * physics["phases"]
    try:
        ok = (isinstance(state["physics"], dict) and isinstance(state["report"], dict)
              and all(isinstance(state["physics"].get(k), numbers.Real) and not isinstance(state["physics"][k], bool)
                      and np.isfinite(state["physics"][k]) and state["physics"][k] > 0
                      for k in ("pixel_size_um", "na", "wavelength_um"))
              and bool(np.all(np.abs(np.asarray(state["ampl"], dtype=np.float64)) > 0))
              and isinstance(state["report"].get("warnings", []), list)
              and np.asarray(state["shape"], dtype=np.int64).shape == (2,)
              and all(np.asarray(state[k], dtype=np.float64).size == nb for k in ("kx", "ky", "p", "ampl"))
              and np.asarray(state["phi"], dtype=np.float64).size in (nb * ns, nb * physics["phases"])
              and all(np.isfinite(np.asarray(state[k], dtype=np.float64)).all() for k in ("kx", "ky", "p", "ampl", "phi"))
              and ("pattern_strength" not in state
                   or (np.asarray(state["pattern_strength"], dtype=np.float64).shape == (nb,)
                       and bool(np.all(np.asarray(state["pattern_strength"], dtype=np.float64) > 0)))))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError("not a valid sim-softcond calibration file (a field has the wrong type or size)")


def processor_from_state(state, acqs, physics):
    """A processor that reuses a saved calibration (calibration_state) for acquisitions of the frame size of `acqs`
    (one (frames, H, W) acquisition or a (T, frames, H, W) series). Only the frame size matters: the filters are
    rebuilt from the saved values on the first usable acquisition, so blank or NaN acquisitions do no harm."""
    physics = merge_physics(DEFAULT_PHYSICS, physics)
    _check_state(state, physics)
    frames = physics["angles"] * physics["phases"]
    if not hasattr(acqs, "ndim"):                  # nested lists. Arrays, h5py and zarr data are indexed lazily
        acqs = np.asarray(acqs)
    if acqs.ndim == 4:
        check_frame_shape(acqs.shape[1:], frames)                     # the real reason before "no usable acquisition"
        acqs = acqs[first_usable(acqs)]
    acq = np.asarray(acqs, dtype=np.float32)                          # converts one acquisition, not the series
    check_stack(acq, frames)
    shape = [int(acq.shape[-2]), int(acq.shape[-1])]
    if list(state["shape"]) != shape:
        raise ValueError(f"the calibration is for frames {state['shape']}, these are {shape[0]} x {shape[1]}")
    p = calibrated_processor(normalize(acq).astype(np.float32), state=state, **processor_kwargs(physics))
    p._softcond_strength_ref = state.get("pattern_strength")      # None in files saved before 0.4.3
    # the warnings are judged again with this version's checks (a file saved by an earlier version lacks some)
    try:
        warns = calibration_warnings(state["report"])
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        raise ValueError("not a valid sim-softcond calibration file (its report has no per-angle values)") from None
    p._softcond_report = dict(state["report"], warnings=warns)
    return p


def wiener_sim(stack, pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n_immersion=TRAIN_N,
               wavelength_um=TRAIN_LAM_UM, angles=TRAIN_ANGLES, phases=TRAIN_PHASES, pattern_period_um=None):
    """Noisy-data-calibrated generalised Wiener SIM reconstruction.

    stack : (angles*phases, H, W) float32, already normalised with normalize().
    Returns (wiener (2H, 2W) float32 in [0, 1], calibration dict).
    The carrier, phases and modulation are estimated from `stack` itself."""
    p = calibrated_processor(stack, pixel_size_um, na, n_immersion, wavelength_um, angles, phases,
                             pattern_period_um=pattern_period_um)
    rec, used = wiener_from_processor(p, stack)
    return rec, calibration_report(p, used, pixel_size_um, na, wavelength_um)


def wiener_rfftw_torch(raw_norm_t, pre, rf, post):
    """The vendored reconstruct_rfftw on a GPU, then the training normalisation.

    raw_norm_t (n, Ny, Nx) normalised frames, pre (Ny, Nx // 2 + 1) prefilter, rf (n, 2Ny, 2Nx) reconstruction
    factors, post (2Ny, Nx + 1) Wiener postfilter (the rfft halves of the processor's filters). Returns (2Ny, 2Nx)."""
    import torch
    n, Ny, Nx = raw_norm_t.shape
    imf = torch.fft.rfft2(raw_norm_t) * pre
    c = torch.zeros((n, 2 * Ny, Nx + 1), dtype=torch.complex64, device=raw_norm_t.device)
    c[:, :Ny // 2, :Nx // 2 + 1] = imf[:, :Ny // 2, :Nx // 2 + 1]
    c[:, 3 * Ny // 2:, :Nx // 2 + 1] = imf[:, Ny // 2:, :Nx // 2 + 1]
    img2 = (torch.fft.irfft2(c, s=(2 * Ny, 2 * Nx)) * rf).sum(0)
    return torch_normalize(torch.fft.irfft2(torch.fft.rfft2(img2) * post, s=(2 * Ny, 2 * Nx)))


class TorchWiener:
    """The Wiener step of a calibrated CPU processor, run on a GPU (a reused calibration in a time-lapse)."""

    def __init__(self, p, device):
        import torch
        self.pre = torch.as_tensor(np.ascontiguousarray(p._prefilter[:, :p.Nx // 2 + 1]), device=device)
        self.post = torch.as_tensor(np.ascontiguousarray(p._postfilter[:, :p.Nx + 1]), device=device)
        self.rf = torch.as_tensor(p._reconfactor, device=device)

    def __call__(self, raw_norm_t):
        return wiener_rfftw_torch(raw_norm_t, self.pre, self.rf, self.post)


def _percentile_pair_torch(x, q_low, q_high):
    """np.percentile(x, q) (method 'linear') for two q on a torch tensor of any size, in numpy's arithmetic:
    virtual index q / 100 * (n - 1) in float64 and numpy's two-sided lerp. torch.quantile is not used because it
    refuses tensors above 2**24 elements (a 9 x 1366 x 1366 stack)."""
    import torch
    f = x.flatten().float()
    n = f.numel()
    out = []
    for q in (q_low, q_high):
        pos = q / 100.0 * (n - 1)
        i = int(np.floor(pos))
        j = min(i + 1, n - 1)
        t = pos - i
        # the i-th and j-th smallest values from the near tail only (topk: measured 8 ms and no extra memory on
        # 9 x 2048 x 2048, a full sort 21 ms and 1.3 GB)
        if i < n // 2:
            s = torch.topk(f, j + 1, largest=False, sorted=True).values
            a, b = s[i].double(), s[j].double()
        else:
            s = torch.topk(f, n - i, largest=True, sorted=True).values          # s[k] is the (n-1-k)-th smallest
            a, b = s[n - 1 - i].double(), s[n - 1 - j].double()
        out.append((b - (b - a) * (1 - t)) if t >= 0.5 else (a + (b - a) * t))
    return out[0].float(), out[1].float()


def torch_normalize(x, p_low=0.1, p_high=99.9):
    """normalize() on a torch tensor (same percentiles, linear interpolation, any size)."""
    import torch
    lo, hi = _percentile_pair_torch(x, p_low, p_high)
    hi = torch.where(hi <= lo, lo + 1, hi)
    return ((x - lo) / (hi - lo)).clamp(0, 1)


def calibration_report(p, method, pixel_size_um, na, wavelength_um):
    """Human-readable calibration read-out of the processor (per illumination angle)."""
    kx = np.asarray(p.kx, dtype=np.float64).ravel()
    ky = np.asarray(p.ky, dtype=np.float64).ravel()
    ampl = np.abs(np.asarray(p.ampl, dtype=np.float64).ravel())
    f = np.hypot(kx, ky) * na / wavelength_um                  # cycles per um at the sample
    phi = getattr(p, "phi", None)
    rep = dict(method=method, pixel_size_um=pixel_size_um, na=na, wavelength_um=wavelength_um,
               angles=[])
    nb = len(kx)
    for a in range(nb):
        row = dict(angle_deg=float(np.degrees(np.arctan2(ky[a], kx[a]))),
                   carrier_cyc_per_um=float(f[a]),
                   pattern_period_nm=float(1000.0 / f[a]) if f[a] > 0 else None,
                   modulation=float(ampl[a]))
        if phi is not None:
            ph = np.degrees(np.asarray(phi, dtype=np.float64)[a]).ravel()
            if ph.size > nb and ph.size % nb == 0:
                # the vendored code measures each angle's carrier phase in every frame of the acquisition. Only
                # that angle's own frames carry its pattern (angle-major: frames a*P to a*P+P-1), the rest is noise
                k = ph.size // nb
                ph = ph[a * k:(a + 1) * k]
            row["phases_deg"] = [float(v) for v in ph]
        rep["angles"].append(row)
    rep["warnings"] = calibration_warnings(rep)
    return rep


def angle_spacing_error(angles_deg):
    """Largest deviation (deg) of the pattern angles from an even spacing of 180 / n deg (angles modulo 180)."""
    a = sorted(float(x) % 180.0 for x in angles_deg)
    n = len(a)
    if n < 2:
        return 0.0
    gaps = [a[i + 1] - a[i] for i in range(n - 1)] + [180.0 - a[-1] + a[0]]
    return max(abs(g - 180.0 / n) for g in gaps)


def calibration_warnings(rep):
    w = []
    mods = [a["modulation"] for a in rep["angles"]]
    if min(mods) < 0.1:
        w.append(f"low pattern modulation (min {min(mods):.3f} < 0.1): the Wiener channel is "
                 "mostly noise for that angle, expect a weaker physics prior")
    angs = [a["angle_deg"] for a in rep["angles"]]
    err = angle_spacing_error(angs)
    if len(angs) > 1 and err > ANGLE_SPACING_TOL_DEG:
        w.append(f"pattern angles {', '.join(f'{x % 180:.1f}' for x in sorted(angs, key=lambda x: x % 180))} deg "
                 f"are not evenly spaced ({180 / len(angs):.0f} deg apart, off by {err:.1f} deg): the calibration "
                 "probably found the sample's own structure instead of the illumination pattern, so the Wiener "
                 "image is wrong. Use a calibration from a field where the pattern is found: in a time-lapse "
                 "--reuse-calibration (the brightest acquisition), for a crop reconstruct the full frame and crop "
                 "the result. Ignore this if your pattern angles are not evenly spaced")
    steps = []
    for row in rep["angles"]:
        ph = row.get("phases_deg") or []
        if len(ph) > 1:
            want = 360.0 / len(ph)
            steps += [abs(abs((b - a + 180.0) % 360.0 - 180.0) - want) for a, b in zip(ph[:-1], ph[1:])]
    if steps and max(steps) > PHASE_STEP_TOL_DEG:
        w.append(f"phase steps up to {max(steps):.0f} deg off the expected {360.0 / len(rep['angles'][0]['phases_deg']):.0f} "
                 "deg: check the frame order (--order), and that the stack has 3 angles x 3 phases per acquisition")
    fs = [a["carrier_cyc_per_um"] for a in rep["angles"]]
    # a pattern finer than about lambda / (2 NA) cannot be projected through the objective: the pixel size (or NA or
    # wavelength) is wrong. 0.85 keeps BioSR's TIRF-SIM pattern (173 nm against 188 nm) clear of it (audit 2026-12-08:
    # an 80 nm stack read as 62.6 nm gave a 148 nm pattern and no warning)
    wl, na = rep.get("wavelength_um"), rep.get("na")
    limit_nm = 0.85 * 1000.0 * wl / (2.0 * na) if wl and na else 0.0
    if max(fs) > 0 and 1000.0 / max(fs) < limit_nm:
        w.append(f"pattern period {1000.0 / max(fs):.0f} nm is finer than the objective can project (about "
                 f"{limit_nm:.0f} nm for NA {na:g} at {1000 * wl:.0f} nm): the pixel size is "
                 "probably wrong. Check it (--pixel-size, or Image > Properties in FIJI). Ignore this if the pattern "
                 "does not come through the objective (chip-based SIM)")
    if max(fs) > 0 and (max(fs) - min(fs)) / max(fs) > CARRIER_SPREAD_TOL:
        w.append(f"carrier magnitudes differ by more than {100 * CARRIER_SPREAD_TOL:.0f} % across angles "
                 f"({min(fs):.3f} to {max(fs):.3f} cyc/um): check the calibration or the frame order")
    return w


def fourier_resize(a, shape):
    """Fourier-resample the last two axes of a to shape (H2, W2): the spectrum is cropped or zero-padded around
    its centre, the mean intensity is kept. Used to bring frames from another camera sampling to the sampling the
    network was trained on (audit 2026-12-08: on BioSR resampled to 80 nm, running the network at its own sampling
    recovered 1.2 to 4.2 dB)."""
    from scipy import fft as sfft
    a = np.asarray(a, dtype=np.float32)
    H, W = a.shape[-2:]
    H2, W2 = int(shape[0]), int(shape[1])
    if (H2, W2) == (H, W):
        return a.copy()
    F = sfft.fftshift(sfft.fft2(a, axes=(-2, -1)), axes=(-2, -1))
    G = np.zeros(a.shape[:-2] + (H2, W2), dtype=F.dtype)
    h, w = min(H, H2), min(W, W2)
    sy, sx, dy, dx = H // 2 - h // 2, W // 2 - w // 2, H2 // 2 - h // 2, W2 // 2 - w // 2
    G[..., dy:dy + h, dx:dx + w] = F[..., sy:sy + h, sx:sx + w]
    out = sfft.ifft2(sfft.ifftshift(G, axes=(-2, -1)), axes=(-2, -1)).real * (H2 * W2) / (H * W)
    return out.astype(np.float32)


def phase_drift_deg(p, stack):
    """How far the pattern phases of this acquisition (normalised, (frames, H, W)) moved from those of the reused
    calibration p, in degrees: for each angle, the mean circular difference over that angle's own frames; the largest
    angle is returned. None when p has no phases."""
    phi = getattr(p, "phi", None)
    if phi is None:
        return None
    phi = np.asarray(phi, dtype=np.float64)
    nb = phi.shape[0]
    stack = np.ascontiguousarray(stack, dtype=np.float32)
    worst = 0.0
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(nb):
            ph, _ = type(p).find_phase(p, p.kx[i], p.ky[i], stack)   # the real estimator, not a reused value
            ph = np.asarray(ph, dtype=np.float64).ravel()
            k = ph.size // nb if ph.size > nb and ph.size % nb == 0 else ph.size
            own = slice(i * k, (i + 1) * k) if ph.size > nb else slice(None)
            d = np.angle(np.exp(1j * (ph[own] - phi[i].ravel()[own])))
            worst = max(worst, float(np.degrees(np.abs(np.angle(np.mean(np.exp(1j * d)))))))
    return worst
