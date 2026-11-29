"""The label-free forward model: calibrated from raw frames only, it must re-render the true object
into frames that match the measurement, and it must score the true object above a blurred one."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from simsoftcond.forward import ForwardSIM, calibrate, gauge_residual, params_tensor
from simsoftcond.physics import RAW_PX_UM, normalize
from simsoftcond.simulate import make_object, simulate_sim

N = 128


def _setup(photons=2e5):
    obj = make_object(2 * N, seed=3)
    raw, truth = simulate_sim(obj, photons=photons, background=0.0, seed=5)
    rn = normalize(raw).astype(np.float32)
    _, prm = calibrate(rn)
    return obj, rn, prm, truth


def _render(obj, prm):
    A = ForwardSIM(N, RAW_PX_UM, prm["f_cut"] or 2 * 1.40 / 0.525)
    fx, fy, mod, ph = params_tensor([prm], "cpu")
    with torch.no_grad():
        return A(torch.from_numpy(obj.astype(np.float32))[None], fx, fy, mod, ph)


def test_carrier_and_cutoff_recovered():
    _, _, prm, truth = _setup()
    f = np.hypot(prm["fx"], prm["fy"])
    assert np.allclose(f, truth["carrier_cyc_per_um"], rtol=0.02)
    assert prm["f_cut"] is not None and abs(prm["f_cut"] - 2 * 1.40 / 0.525) / (2 * 1.40 / 0.525) < 0.08


def test_true_object_rerenders_the_frames():
    obj, rn, prm, _ = _setup()
    pred = _render(obj, prm)[0].numpy()
    c = [np.corrcoef(pred[j, 8:-8, 8:-8].ravel(), rn[j, 8:-8, 8:-8].ravel())[0, 1] for j in range(9)]
    assert min(c) > 0.98, c


def test_residual_prefers_truth_over_blur():
    obj, rn, prm, _ = _setup(photons=400.0)
    y = torch.from_numpy(rn)[None]
    r_true = gauge_residual(_render(obj, prm), y, border=8).item()
    r_blur = gauge_residual(_render(gaussian_filter(obj, 2.0), prm), y, border=8).item()
    assert r_true < r_blur, (r_true, r_blur)


def test_shift_hr_equals_shifting_the_object():
    from scipy.ndimage import fourier_shift
    obj, rn, prm, _ = _setup()
    A0 = ForwardSIM(N, RAW_PX_UM, prm["f_cut"])
    A5 = ForwardSIM(N, RAW_PX_UM, prm["f_cut"], shift_hr=0.5)
    sh = np.fft.ifft2(fourier_shift(np.fft.fft2(obj), (0.5, 0.5))).real.astype(np.float32)
    fx, fy, mod, ph = params_tensor([prm], "cpu")
    with torch.no_grad():
        a = A5(torch.from_numpy(obj.astype(np.float32))[None], fx, fy, mod, ph).numpy()
        b = A0(torch.from_numpy(sh)[None], fx, fy, mod, ph).numpy()
    assert np.abs(a - b).max() < 1e-4 * np.abs(b).max()
