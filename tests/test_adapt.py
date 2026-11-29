"""Few-shot instrument calibration: it learns, it saves a valid weights file, the CLI runs end to end."""
import os

import numpy as np
import torch

from simsoftcond.adapt import calibrated_meta, finetune, prepare_pair, save_weights, training_loss
from simsoftcond.model import UNetSR, WEIGHTS_FORMAT, load_weights, tensor_sha256
from simsoftcond.physics import RAW_PX_UM, TRAIN_LAM_UM, TRAIN_N, TRAIN_NA
from simsoftcond.simulate import make_object, simulate_sim

N = 64


def _base(pairs_for_bn=None):
    """A small random network. A trained network carries real BatchNorm statistics, so a random one gets
    its statistics from the data first, otherwise frozen BN (mean 0, var 1) saturates the output."""
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=8, scale=2).eval()
    if pairs_for_bn:
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.reset_running_stats()
                mod.momentum = None
        m.train()
        with torch.no_grad():
            for x, _ in pairs_for_bn:
                m(torch.from_numpy(x)[None])
        m.eval()
    meta = dict(format=WEIGHTS_FORMAT, name="test-base8", structure="none", arch="unet", in_ch=10, base=8, scale=2,
                tensor_sha256=tensor_sha256(m.state_dict()),
                physics=dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N, wavelength_um=TRAIN_LAM_UM,
                             angles=3, phases=3, frame_order="angle-major"))
    return m, meta


def _pair(seed, meta):
    obj = make_object(2 * N, seed=seed)
    raw, _ = simulate_sim(obj, seed=seed)
    return raw, obj, prepare_pair(raw, obj, meta)


def test_loss_is_zero_at_target():
    y = torch.rand(2, 1, 32, 32)
    assert training_loss(y, y).item() < 1e-6 < training_loss(y * 0.5, y).item()


def _full_loss(model, pairs):
    with torch.no_grad():
        return float(np.mean([training_loss(model(torch.from_numpy(x)[None]), torch.from_numpy(y)[None]).item()
                              for x, y in pairs]))


def test_finetune_learns_and_saves(tmp_path):
    _, meta = _base()
    pairs = [_pair(s, meta)[2] for s in (1, 2)]
    m, meta = _base(pairs)
    meta["tensor_sha256"] = tensor_sha256(m.state_dict())
    before = _full_loss(m, pairs)
    net, hist, snaps = finetune(m, pairs, steps=80, lr=1e-3, batch=4, patch=32, device="cpu", snapshots=(40,))
    after = _full_loss(net, pairs)
    assert after < 0.95 * before, (before, after)          # measured 2.02 -> 1.74 (seeded)
    assert 40 in snaps
    assert tensor_sha256(m.state_dict()) == meta["tensor_sha256"]          # base model untouched
    m2 = calibrated_meta(meta, net, "test-cal", 2, 2, steps=40, lr=1e-3)
    p = tmp_path / "cal.pt"
    save_weights(p, net, m2)
    net2, meta2 = load_weights(p)
    assert meta2["calibration"]["base_tensor_sha256"] == meta["tensor_sha256"]
    assert meta2["tensor_sha256"] != meta["tensor_sha256"]


def test_cli_calibrate(tmp_path):
    import tifffile
    from simsoftcond.cli import main
    m, meta = _base()
    save_weights(tmp_path / "base.pt", m, meta)
    d = tmp_path / "pairs"
    d.mkdir()
    for s in (3, 4):
        raw, obj, _ = _pair(s, meta)
        tifffile.imwrite(d / f"f{s}_raw.tif", raw)
        tifffile.imwrite(d / f"f{s}_ref.tif", obj.astype(np.float32))
    out = tmp_path / "cal.pt"
    assert main(["calibrate", str(d), "-w", str(tmp_path / "base.pt"), "-o", str(out), "--steps", "3",
                 "--device", "cpu"]) == 0
    _, meta2 = load_weights(out)
    assert meta2["calibration"]["n_fields"] == 2 and meta2["calibration"]["n_stacks"] == 2
