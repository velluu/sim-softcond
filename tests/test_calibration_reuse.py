"""v0.2: a calibration saved once and reused (time-lapse) gives the same Wiener filters and the same reconstruction."""
import json
import os

import numpy as np
import tifffile
import torch

from simsoftcond import cli
from simsoftcond.physics import brightest_acquisition
from simsoftcond.infer import reconstruct
from simsoftcond.model import WEIGHTS_FORMAT, UNetSR, tensor_sha256
from simsoftcond.physics import (RAW_PX_UM, TRAIN_LAM_UM, TRAIN_N, TRAIN_NA, calibrated_processor,
                                 calibration_state, normalize, wiener_from_processor, wiener_sim)
from simsoftcond.simulate import make_object, simulate_sim

PHYS = dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N, wavelength_um=TRAIN_LAM_UM, angles=3, phases=3)


def _stack(seed=1, n=128, pattern_seed=None):
    """pattern_seed fixes the illumination phase offsets (simulate_sim draws them from its seed), seed the object."""
    raw, truth = simulate_sim(make_object(2 * n, seed=seed), seed=seed if pattern_seed is None else pattern_seed)
    return np.asarray(raw, dtype=np.float32), truth


def _weights(tmp_path):
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    meta = dict(format=WEIGHTS_FORMAT, name="test-b16", structure="none", arch="unet", in_ch=10, base=16, scale=2,
                tensor_sha256=tensor_sha256(sd), physics=dict(PHYS, frame_order="angle-major"))
    fp = os.path.join(tmp_path, "w.pt")
    torch.save(dict(meta, state_dict=sd), fp)
    return m, meta, fp


def test_state_roundtrip_rebuilds_identical_filters():
    raw, _ = _stack()
    rn = normalize(raw).astype(np.float32)
    p = calibrated_processor(rn)
    state = json.loads(json.dumps(calibration_state(p, PHYS, source="test")))
    p2 = calibrated_processor(rn, state=state)
    for name in ("_reconfactor", "_prefilter", "_postfilter"):
        assert np.array_equal(getattr(p, name), getattr(p2, name)), name
    assert np.array_equal(wiener_from_processor(p, rn)[0], wiener_sim(rn)[0])


def test_reused_calibration_equals_own_calibration_on_the_same_stack(tmp_path):
    raw, _ = _stack()
    m, meta, _ = _weights(str(tmp_path))
    p = calibrated_processor(normalize(raw).astype(np.float32))
    a = reconstruct(raw, m, meta, tta=2, device="cpu")
    b = reconstruct(raw, m, meta, tta=2, device="cpu", calibration=p)
    assert np.array_equal(a["sr"], b["sr"]) and np.array_equal(a["wiener"], b["wiener"])


def test_reused_calibration_on_another_timepoint_recovers_the_carrier():
    raw1, truth = _stack(seed=1)
    raw2, t2 = _stack(seed=2, pattern_seed=1)     # another object, same illumination pattern (phase offsets)
    assert t2["phases"] == truth["phases"]
    p = calibrated_processor(normalize(raw1).astype(np.float32))
    rep = calibration_state(p, PHYS)["report"]
    f = sorted(x["carrier_cyc_per_um"] for x in rep["angles"])
    assert max(abs(x - truth["carrier_cyc_per_um"]) / truth["carrier_cyc_per_um"] for x in f) < 0.02
    w_reused, _ = wiener_from_processor(p, normalize(raw2).astype(np.float32))
    w_own, _ = wiener_sim(normalize(raw2).astype(np.float32))
    assert np.corrcoef(w_reused.ravel(), w_own.ravel())[0, 1] > 0.99


def test_reused_calibration_does_not_fit_a_shifted_pattern():
    """A phase drift between acquisitions breaks a reused calibration: the reason --reuse-calibration needs a stable pattern."""
    raw1, _ = _stack(seed=1)
    raw2, _ = _stack(seed=2)                      # another object and new phase offsets
    p = calibrated_processor(normalize(raw1).astype(np.float32))
    w_reused, _ = wiener_from_processor(p, normalize(raw2).astype(np.float32))
    w_own, _ = wiener_sim(normalize(raw2).astype(np.float32))
    assert np.corrcoef(w_reused.ravel(), w_own.ravel())[0, 1] < 0.99


def test_cli_save_load_and_reuse(tmp_path):
    _, _, wfile = _weights(str(tmp_path))
    r1, _ = _stack(seed=1)
    r2, _ = _stack(seed=2)
    src = os.path.join(tmp_path, "tl.tif")
    tifffile.imwrite(src, np.concatenate([r1, r2], 0))
    cal = os.path.join(tmp_path, "cal.json")
    o1, o2 = os.path.join(tmp_path, "a"), os.path.join(tmp_path, "b")
    assert cli.main(["recon", src, "-w", wfile, "-o", o1, "--tta", "2", "--device", "cpu",
                     "--reuse-calibration", "--save-calibration", cal]) == 0
    assert cli.main(["recon", src, "-w", wfile, "-o", o2, "--tta", "2", "--device", "cpu", "--load-calibration", cal]) == 0
    a, b = tifffile.imread(o1 + "_sr.tif"), tifffile.imread(o2 + "_sr.tif")
    assert a.shape == (2, 256, 256) and np.array_equal(a, b)
    rep = json.load(open(o1 + "_calibration.json"))
    assert rep["calibration_mode"].startswith("calibrated once") and os.path.exists(o1 + "_warnings.txt")
    assert json.load(open(cal))["format"] == "sim-softcond-calibration-v1"


def test_brightest_acquisition_is_the_default_calibration_source(tmp_path):
    """--calibrate-on brightest (default) takes the calibration from the acquisition with the most signal."""
    _, _, wfile = _weights(str(tmp_path))
    obj = make_object(256, seed=3)
    dim, _ = simulate_sim(obj, photons=40.0, seed=1)
    bright, _ = simulate_sim(obj, photons=800.0, seed=1)
    assert brightest_acquisition(np.stack([dim, bright, dim]).astype(np.float32)) == 1
    src = os.path.join(tmp_path, "tl.tif")
    tifffile.imwrite(src, np.concatenate([dim, bright], 0).astype(np.float32))
    o = os.path.join(tmp_path, "c")
    assert cli.main(["recon", src, "-w", wfile, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration"]) == 0
    assert "acquisition 2" in json.load(open(o + "_calibration.json"))["calibration_mode"]   # numbered from 1


def test_short_weight_names_resolve(tmp_path, monkeypatch):
    """The README's short names: 'CCPs', 'CCPs-b16', 'F-actin-b16-robust'."""
    for f in ("biosr-CCPs-unet-w2.pt", "biosr-CCPs-unet-w2-b16.pt", "biosr-F-actin-unet-w2-b16-robust.pt"):
        open(os.path.join(tmp_path, f), "wb").close()
    monkeypatch.setenv("SIMSOFTCOND_WEIGHTS", str(tmp_path))
    assert cli._resolve_weights("CCPs").endswith("biosr-CCPs-unet-w2.pt")
    assert cli._resolve_weights("CCPs-b16").endswith("biosr-CCPs-unet-w2-b16.pt")
    assert cli._resolve_weights("F-actin-b16-robust").endswith("biosr-F-actin-unet-w2-b16-robust.pt")
