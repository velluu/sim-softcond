"""Reconstruction: raw 9-frame SIM stack -> super-resolved image plus diagnostics."""
import numbers
from collections import OrderedDict

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from .physics import (TorchWiener, box_down, calibration_report, check_stack, merge_physics, normalize,
                      processor_kwargs, torch_normalize, weak_pattern_warning, wiener_from_processor, wiener_sim)

D4 = [(k, f) for k in range(4) for f in (False, True)]     # the training evaluator's TTA order


def pad_to_multiple(x, m=32):
    h, w = x.shape[-2], x.shape[-1]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def forward_full(model, x, scale=2):
    xp, h, w = pad_to_multiple(x, 32)
    return model(xp)[..., :scale * h, :scale * w]


def tta_predictions(model, x, n=8, scale=2):
    """The n D4-transformed predictions mapped back to the input frame, shape (n, 2H, 2W)."""
    outs = []
    for k, flip in D4[:max(1, min(n, 8))]:
        z = torch.rot90(x, k, dims=(-2, -1))
        if flip:
            z = torch.flip(z, dims=(-1,))
        y = forward_full(model, z, scale)
        if flip:
            y = torch.flip(y, dims=(-1,))
        y = torch.rot90(y, -k, dims=(-2, -1))
        outs.append(y.float().cpu().numpy()[0, 0])
    return np.stack(outs)


def build_input(raw_norm, wiener):
    """(10, H, W): nine normalised frames and the Wiener image reduced to the raw grid."""
    return np.concatenate([raw_norm, box_down(wiener)[None]], 0).astype(np.float32)


def departure_map(sr, wiener, sigma=3.0):
    """Where the network output departs from the physics (Wiener) image at the scale the
    Wiener image resolves. The Wiener image is first matched to the output by one global
    least-squares gain and offset, both are low-passed (Gaussian, sigma in output pixels),
    and the absolute difference is returned. A heuristic map for where to look, not an
    error map: denoising and genuine detail also depart from a noisy Wiener image. The low-pass
    limits it to about 300 nm and coarser (measured response to a grating added to the output:
    84 % at a 1000 nm period, 21 % at 333 nm, 6 % at 250 nm, 0.8 % at 188 nm, 0.2 % at 167 to 100 nm), so it
    cannot show detail the network adds or removes below the diffraction limit."""
    wv, sv = wiener.astype(np.float64).ravel(), sr.astype(np.float64).ravel()
    wm, sm = wv.mean(), sv.mean()
    var = float(((wv - wm) ** 2).sum())
    gain = float(((wv - wm) * (sv - sm)).sum()) / var if var > 0 else 0.0     # least squares, closed form
    w = (gain * wiener + (sm - gain * wm)).astype(np.float32)
    return np.abs(gaussian_filter(sr, sigma) - gaussian_filter(w, sigma)).astype(np.float32)


_GPU_CALIBRATORS = OrderedDict()   # (device, frame shape, physics) -> GpuCalibrator, least recently used dropped
_GPU_CALIBRATORS_MAX = 4


def _gpu_calibrator(device, shape, gphys):
    from .gpucal import GpuCalibrator
    key = (str(device), tuple(shape), tuple(sorted(gphys.items())))
    if key in _GPU_CALIBRATORS:
        _GPU_CALIBRATORS.move_to_end(key)
    else:
        _GPU_CALIBRATORS[key] = GpuCalibrator(shape, gphys, device=device)
        while len(_GPU_CALIBRATORS) > _GPU_CALIBRATORS_MAX:
            _GPU_CALIBRATORS.popitem(last=False)
    return _GPU_CALIBRATORS[key]


def reconstruct(stack, model, meta, tta=8, device="cpu", channels_last=None, physics=None, calibration=None,
                gpu_wiener="auto", diagnostics=True, gpu_calibration="auto"):
    """stack: one raw acquisition (9, H, W), any real dtype, BioSR frame order (angle-major).

    calibration: None calibrates the Wiener step on this acquisition (the published evaluation). A processor from
    physics.calibrated_processor() reuses that calibration (time-lapse: calibrate once, reconstruct every frame).
    gpu_wiener: with a reused calibration on a CUDA device ("auto"), the Wiener step and the normalisation run on
    the GPU (equal to the CPU path within about 1e-6).
    gpu_calibration: without a reused calibration on a CUDA device ("auto", the default, or "on"), the calibration itself
    runs on the GPU (simsoftcond.gpucal, a port of the CPU calibration, same estimates within float rounding), then the
    Wiener step. "off" keeps the CPU calibration.

    Returns dict(sr, wiener, tta_std, departure, calibration, input) where sr is the
    clipped mean of the TTA predictions, exactly as the published evaluation computes it."""
    if isinstance(tta, bool) or not isinstance(tta, numbers.Integral) or not 1 <= tta <= 8:
        raise ValueError(f"tta must be 1 to 8 (flips and rotations averaged), got {tta!r}")
    phys = merge_physics(meta["physics"], physics)
    stack = np.asarray(stack, dtype=np.float32)
    check_stack(stack, phys["angles"] * phys["phases"])
    if channels_last is None:
        channels_last = str(device).startswith("cuda")
    on_cuda = str(device).startswith("cuda")
    # the GPU calibrator has no pattern period hint: with one, the calibration runs on the CPU
    gpu_cal = calibration is None and on_cuda and gpu_calibration in ("auto", True, "on") \
        and not phys.get("pattern_period_um")
    gpu_reuse = calibration is not None and on_cuda and gpu_wiener in ("auto", True, "on")
    if gpu_cal or gpu_reuse:
        raw_t = torch_normalize(torch.as_tensor(stack, device=device))
        if gpu_cal:
            try:
                g = _gpu_calibrator(device, stack.shape[1:], processor_kwargs(phys))(raw_t)
            except IndexError as e:                # as calibrated_processor on the CPU path
                raise ValueError("the Wiener calibration found no illumination pattern inside the sampled "
                                 "frequencies (check the pixel size, NA, wavelength and frame order)") from e
            w_t = g.wiener(raw_t)
            calib = calibration_report(g.processor(), "calibrated on the GPU (gpucal), reconstruct_rfftw on the GPU",
                                       phys["pixel_size_um"], phys["na"], phys["wavelength_um"])
        else:
            if getattr(calibration, "_softcond_torch", None) is None or calibration._softcond_torch[0] != str(device):
                calibration._softcond_torch = (str(device), TorchWiener(calibration, device))
            w_t = calibration._softcond_torch[1](raw_t)
            calib = getattr(calibration, "_softcond_report", None) or calibration_report(
                calibration, "reconstruct_rfftw (cached, GPU)", phys["pixel_size_um"], phys["na"], phys["wavelength_um"])
            ratio, acq_warn = weak_pattern_warning(calibration, raw_t)
            calib = dict(calib, pattern_strength_ratio=ratio, acquisition_warnings=acq_warn)
        if not bool(torch.isfinite(w_t).all()):            # as wiener_from_processor on the CPU path
            raise ValueError("the Wiener image of this acquisition is not finite (check the pixel size, NA, "
                             "wavelength and frame order)")
        # the same layout as build_input: nine frames, then the Wiener image 2x2-mean-reduced to the raw grid
        xt = torch.cat([raw_t, torch.nn.functional.avg_pool2d(w_t[None, None], 2)[0]], 0)[None]
        wiener = w_t.cpu().numpy()
        x = None
    else:
        raw = normalize(stack).astype(np.float32)
        if calibration is None:
            wiener, calib = wiener_sim(raw, **processor_kwargs(phys))
        else:
            wiener, used = wiener_from_processor(calibration, raw)
            calib = getattr(calibration, "_softcond_report", None) or calibration_report(
                calibration, used, phys["pixel_size_um"], phys["na"], phys["wavelength_um"])
            ratio, acq_warn = weak_pattern_warning(calibration, raw)
            # a copy: the shared report of the reused calibration stays as it was
            calib = dict(calib, pattern_strength_ratio=ratio, acquisition_warnings=acq_warn)
        x = build_input(raw, wiener)
        xt = torch.from_numpy(x)[None].to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        xt = xt.contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        preds = tta_predictions(model, xt, n=tta, scale=meta["scale"])
    sr = np.clip(preds.mean(0), 0.0, 1.0).astype(np.float32)
    if x is None:                                  # the GPU path built the input on the device
        x = xt.float().cpu().numpy()[0]
    if not diagnostics:
        return dict(sr=sr, wiener=wiener, tta_std=None, departure=None, calibration=calib, input=x)
    tta_std = preds.std(0).astype(np.float32) if len(preds) > 1 else np.zeros_like(sr)
    return dict(sr=sr, wiener=wiener, tta_std=tta_std, departure=departure_map(sr, wiener),
                calibration=calib, input=x)
