"""v0.3: the GPU calibration (gpucal) gives the CPU calibration's estimates and Wiener image. Skipped without CUDA."""
import numpy as np
import pytest
import torch

from simsoftcond.physics import calibrated_processor, normalize, wiener_from_processor
from simsoftcond.simulate import make_object, simulate_sim

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_gpu_calibration_matches_cpu():
    from simsoftcond.gpucal import GpuCalibrator
    raw, truth = simulate_sim(make_object(256, seed=5), seed=5)
    rn = normalize(np.asarray(raw, dtype=np.float32)).astype(np.float32)
    p = calibrated_processor(rn)
    w_cpu, _ = wiener_from_processor(p, rn)
    x = torch.as_tensor(rn, device="cuda")
    g = GpuCalibrator(rn.shape[1:], device="cuda")(x)
    assert np.allclose(g.kx, p.kx, rtol=0, atol=1e-6) and np.allclose(g.ky, p.ky, rtol=0, atol=1e-6)
    assert np.max(np.abs(np.angle(np.exp(1j * (g.phi - p.phi))))) < 1e-3
    assert np.max(np.abs(g.wiener(x).cpu().numpy() - w_cpu)) < 1e-4


@cuda
def test_reconstruct_gpu_calibration_equals_cpu(tmp_path):
    from simsoftcond.infer import reconstruct
    from simsoftcond.model import UNetSR
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval().cuda()
    meta = dict(scale=2, physics=dict(pixel_size_um=0.0626, na=1.4, n=1.515, wavelength_um=0.525, angles=3, phases=3))
    raw, _ = simulate_sim(make_object(256, seed=6), seed=6)
    cpu = reconstruct(raw, m, meta, tta=2, device="cuda", diagnostics=False, gpu_calibration="off")
    gpu = reconstruct(raw, m, meta, tta=2, device="cuda", diagnostics=False, gpu_calibration="on")
    dflt = reconstruct(raw, m, meta, tta=2, device="cuda", diagnostics=False)
    assert not cpu["calibration"]["method"].startswith("calibrated on the GPU")
    assert gpu["calibration"]["method"].startswith("calibrated on the GPU")
    assert dflt["calibration"]["method"] == gpu["calibration"]["method"]
    assert np.max(np.abs(cpu["sr"] - gpu["sr"])) < 1e-4
    assert np.max(np.abs(cpu["wiener"] - gpu["wiener"])) < 1e-4
