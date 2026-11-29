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

import numpy as np

# Acquisition constants the published BioSR checkpoints were trained with.
RAW_PX_UM = 0.0626          # BioSR raw camera pixel at the sample, um
TRAIN_NA = 1.40
TRAIN_N = 1.515
TRAIN_LAM_UM = 0.525
TRAIN_ANGLES = 3
TRAIN_PHASES = 3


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
        from ._vendor.napari_sim_processor.processors.convSimProcessor import ConvSimProcessor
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
                         wavelength_um=TRAIN_LAM_UM, angles=TRAIN_ANGLES, phases=TRAIN_PHASES, state=None):
    """A calibrated Wiener processor for `stack` (normalised, (angles*phases, H, W)).

    state None: carrier, phases and modulation are estimated from `stack` (what wiener_sim does).
    state = calibration_state(...) of an earlier acquisition: those values are reused. The vendored
    calibration code still runs and builds every filter itself, with its three estimators replaced by
    the saved values, so a reused calibration gives the same Wiener filters as the acquisition it came from."""
    stack = np.ascontiguousarray(stack, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] != angles * phases:
        raise ValueError(f"expected ({angles * phases}, H, W), got {stack.shape}")
    p = _new_processor(pixel_size_um, na, n_immersion, wavelength_um, angles, phases)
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

        def refine(*_a, **_k):
            i = n["r"] % nb
            n["r"] += 1
            return kx[i], ky[i], ph0[i], am[i]

        def find_phase(*_a, **_k):
            i = n["f"] % nb
            n["f"] += 1
            return phi[i].copy(), None
        p._coarseFindCarrier, p._refineCarrier, p.find_phase = coarse, refine, find_phase
    with contextlib.redirect_stdout(io.StringIO()):
        p.calibrate(stack)
    return p


def wiener_from_processor(p, stack):
    """Wiener image (2H, 2W) in [0, 1] from a calibrated processor (reconstruct_rfftw, then the training normalisation)."""
    stack = np.ascontiguousarray(stack, dtype=np.float32)
    rec, used = None, None
    with contextlib.redirect_stdout(io.StringIO()):
        for meth in ("reconstruct_rfftw", "reconstruct_ocv", "reconstruct_pytorch"):
            try:
                rec = np.asarray(getattr(p, meth)(stack), dtype=np.float32)
                used = meth
                break
            except Exception:
                continue
    if rec is None:
        raise RuntimeError("every Wiener reconstruction method failed")
    rec = normalize(rec).astype(np.float32)
    h, w = stack.shape[1:]
    if rec.shape != (2 * h, 2 * w) or not np.isfinite(rec).all():
        raise RuntimeError(f"Wiener output {rec.shape} not finite or not (2H, 2W)")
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


def wiener_sim(stack, pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n_immersion=TRAIN_N,
               wavelength_um=TRAIN_LAM_UM, angles=TRAIN_ANGLES, phases=TRAIN_PHASES):
    """Noisy-data-calibrated generalised Wiener SIM reconstruction.

    stack : (angles*phases, H, W) float32, already normalised with normalize().
    Returns (wiener (2H, 2W) float32 in [0, 1], calibration dict).
    The carrier, phases and modulation are estimated from `stack` itself."""
    p = calibrated_processor(stack, pixel_size_um, na, n_immersion, wavelength_um, angles, phases)
    rec, used = wiener_from_processor(p, stack)
    return rec, calibration_report(p, used, pixel_size_um, na, wavelength_um)


class TorchWiener:
    """The cached-calibration Wiener step on a GPU: reconstruct_rfftw with the processor's filters in torch,
    then the training normalisation (torch.quantile). Equal to the CPU path within about 1e-6."""

    def __init__(self, p, device):
        import torch
        self.torch = torch
        self.Ny, self.Nx = p.Ny, p.Nx
        self.pre = torch.as_tensor(np.ascontiguousarray(p._prefilter[:, :p.Nx // 2 + 1]), device=device)
        self.post = torch.as_tensor(np.ascontiguousarray(p._postfilter[:, :p.Nx + 1]), device=device)
        self.rf = torch.as_tensor(p._reconfactor, device=device)
        self.c1 = torch.zeros((p._nsteps, 2 * p.Ny, p.Nx + 1), dtype=torch.complex64, device=device)

    def __call__(self, raw_norm_t):
        torch, Ny, Nx = self.torch, self.Ny, self.Nx
        imf = torch.fft.rfft2(raw_norm_t) * self.pre
        c = self.c1.zero_()
        c[:, :Ny // 2, :Nx // 2 + 1] = imf[:, :Ny // 2, :Nx // 2 + 1]
        c[:, 3 * Ny // 2:, :Nx // 2 + 1] = imf[:, Ny // 2:, :Nx // 2 + 1]
        img2 = (torch.fft.irfft2(c, s=(2 * Ny, 2 * Nx)) * self.rf).sum(0)
        return torch_normalize(torch.fft.irfft2(torch.fft.rfft2(img2) * self.post, s=(2 * Ny, 2 * Nx)))


def torch_normalize(x, p_low=0.1, p_high=99.9):
    """normalize() on a torch tensor (same percentiles, linear interpolation)."""
    import torch
    f = x.flatten().float()
    lo, hi = torch.quantile(f, p_low / 100), torch.quantile(f, p_high / 100)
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
    for a in range(len(kx)):
        row = dict(angle_deg=float(np.degrees(np.arctan2(ky[a], kx[a]))),
                   carrier_cyc_per_um=float(f[a]),
                   pattern_period_nm=float(1000.0 / f[a]) if f[a] > 0 else None,
                   modulation=float(ampl[a]))
        if phi is not None:
            row["phases_deg"] = [float(v) for v in np.degrees(np.asarray(phi)[a])]
        rep["angles"].append(row)
    rep["warnings"] = calibration_warnings(rep)
    return rep


def calibration_warnings(rep):
    w = []
    mods = [a["modulation"] for a in rep["angles"]]
    if min(mods) < 0.1:
        w.append(f"low pattern modulation (min {min(mods):.3f} < 0.1): the Wiener channel is "
                 "mostly noise for that angle, expect a weaker physics prior")
    fs = [a["carrier_cyc_per_um"] for a in rep["angles"]]
    if max(fs) > 0 and (max(fs) - min(fs)) / max(fs) > 0.15:
        w.append(f"carrier magnitudes differ by more than 15 % across angles ({min(fs):.3f} to "
                 f"{max(fs):.3f} cyc/um): check the calibration or the frame order")
    return w
