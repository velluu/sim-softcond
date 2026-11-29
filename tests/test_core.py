"""Unit and physics tests that need no data and no weights download."""
import numpy as np
import pytest
import torch

from simsoftcond.infer import D4, departure_map, reconstruct, tta_predictions
from simsoftcond.io import split_acquisitions, write_tiff, read_any
from simsoftcond.model import UNetSR, WEIGHTS_FORMAT, load_weights, tensor_sha256
from simsoftcond.physics import (RAW_PX_UM, TRAIN_LAM_UM, TRAIN_N, TRAIN_NA, box_down, normalize,
                                 wiener_sim)
from simsoftcond.simulate import make_object, otf2d, simulate_sim


def _meta(model, base=16):
    return dict(format=WEIGHTS_FORMAT, name="test", structure="none", arch="unet", in_ch=10,
                base=base, scale=2, tensor_sha256=tensor_sha256(model.state_dict()),
                physics=dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N,
                             wavelength_um=TRAIN_LAM_UM, angles=3, phases=3))


def test_normalize_is_the_training_rule():
    x = np.random.default_rng(0).gamma(2.0, 100.0, (9, 40, 40)).astype(np.float32)
    lo, hi = np.percentile(x, 0.1), np.percentile(x, 99.9)
    ref = np.clip((x - lo) / (hi - lo), 0, 1)
    assert np.array_equal(normalize(x), ref)
    assert normalize(x).min() == 0.0 and normalize(x).max() == 1.0


def test_box_down_means_2x2():
    w = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert np.allclose(box_down(w), [[2.5, 4.5], [10.5, 12.5]])


def test_split_acquisitions_shapes_and_phase_major_reorder():
    a = np.arange(18)[:, None, None] * np.ones((18, 4, 4))
    s = split_acquisitions(a)
    assert s.shape == (2, 9, 4, 4)
    pm = split_acquisitions(np.arange(9)[:, None, None] * np.ones((9, 2, 2)), order="phase-major")
    # phase-major frame index = phase*3 + angle; angle-major wants angle 0 phases 0,1,2 first
    assert [int(v) for v in pm[0, :, 0, 0]] == [0, 3, 6, 1, 4, 7, 2, 5, 8]
    with pytest.raises(ValueError):
        split_acquisitions(np.zeros((8, 4, 4)))
    with pytest.raises(ValueError):
        split_acquisitions(np.zeros((4, 4)))


def test_tiff_roundtrip(tmp_path):
    x = np.random.default_rng(1).random((9, 16, 16)).astype(np.float32)
    write_tiff(str(tmp_path / "a.tif"), x, pixel_size_um=0.0313)
    assert np.array_equal(read_any(str(tmp_path / "a.tif")), x)


def test_unet_state_dict_names_match_training_layout():
    sd = UNetSR(in_ch=10, base=8).state_dict()
    for k in ("e1.net.0.weight", "e1.net.1.running_mean", "bottleneck.net.3.weight", "up3.weight",
              "d1.net.4.bias", "sr.net.0.weight", "sr.net.3.weight"):
        assert k in sd, k


def test_weights_roundtrip_and_tamper_detection(tmp_path):
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=8).eval()
    meta = _meta(m, base=8)
    p = tmp_path / "w.pt"
    torch.save(dict(meta, state_dict=m.state_dict()), p)
    m2, meta2 = load_weights(str(p))
    x = torch.rand(1, 10, 32, 32)
    with torch.no_grad():
        assert torch.equal(m(x), m2(x))
    sd = m.state_dict()
    sd["e1.net.0.weight"] = sd["e1.net.0.weight"] + 1e-3
    torch.save(dict(meta, state_dict=sd), p)
    with pytest.raises(ValueError):
        load_weights(str(p))


def test_tta_order_and_inverse_mapping():
    """With an identity-like equivariant 'model' every TTA branch must map back exactly."""
    class Up(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x[:, :1], scale_factor=2, mode="nearest")
    x = torch.rand(1, 10, 40, 56)
    preds = tta_predictions(Up(), x, n=8)
    assert preds.shape == (8, 80, 112)
    assert np.allclose(preds, preds[0][None], atol=0)
    assert len(D4) == 8 and D4[0] == (0, False)


def test_otf_cutoff_and_dc():
    cut = 2 * TRAIN_NA / TRAIN_LAM_UM
    assert otf2d(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(1.0)
    assert otf2d(np.array([cut * 1.001]), np.array([0.0]))[0] == 0.0


@pytest.fixture(scope="module")
def sim():
    obj = make_object(256, seed=3)
    raw, truth = simulate_sim(obj, seed=3)
    return obj, raw, truth


def test_wiener_calibration_recovers_known_carrier(sim):
    _, raw, truth = sim
    w, cal = wiener_sim(normalize(raw).astype(np.float32))
    assert w.shape == (256, 256) and np.isfinite(w).all()
    for a in cal["angles"]:
        assert abs(a["carrier_cyc_per_um"] - truth["carrier_cyc_per_um"]) / truth["carrier_cyc_per_um"] < 0.02
    got = sorted(a["angle_deg"] % 180 for a in cal["angles"])
    want = sorted(t % 180 for t in truth["angles_deg"])
    assert max(abs(g - t) for g, t in zip(got, want)) < 1.0


def test_wiener_adds_resolution_beyond_widefield(sim):
    """Band-pass agreement with the true object above the widefield cutoff: the Wiener
    image must carry real object structure there, the upsampled widefield cannot."""
    obj, raw, _ = sim
    w, _ = wiener_sim(normalize(raw).astype(np.float32))
    wf = raw.mean(0)
    wf_up = np.kron(wf, np.ones((2, 2)))
    f = np.fft.fftfreq(256, d=RAW_PX_UM / 2)
    FR = np.hypot(*np.meshgrid(f, f))
    band = (FR > 1.05 * 2 * TRAIN_NA / TRAIN_LAM_UM) & (FR < 1.6 * 2 * TRAIN_NA / TRAIN_LAM_UM)

    def bcorr(img):
        A, B = np.fft.fft2(img - img.mean())[band], np.fft.fft2(obj - obj.mean())[band]
        return float(np.abs(np.vdot(A, B)) / (np.linalg.norm(A) * np.linalg.norm(B)))
    assert bcorr(w) > 0.3 > bcorr(wf_up) + 0.1, (bcorr(w), bcorr(wf_up))


def test_reconstruct_end_to_end_random_weights(sim):
    _, raw, _ = sim
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=8).eval()
    r = reconstruct(raw, m, _meta(m, base=8), tta=2)
    assert r["sr"].shape == (256, 256) and r["sr"].min() >= 0 and r["sr"].max() <= 1
    assert r["input"].shape == (10, 128, 128)
    assert r["departure"].shape == r["sr"].shape and np.isfinite(r["departure"]).all()


def test_departure_zero_when_output_is_affine_wiener():
    w = np.random.default_rng(2).random((64, 64)).astype(np.float32)
    d = departure_map(0.5 * w + 0.1, w)
    assert d.max() < 1e-5
