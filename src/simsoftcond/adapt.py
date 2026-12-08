"""Calibrate a sim-softcond network to a new microscope from a few fields with a high-SNR reference.

A lab images a few fixed fields twice: once at its working signal (the raw 9-frame stacks the network will
see in use) and once at high signal, reconstructed with its usual SIM software (the reference). The network
is fine-tuned on those pairs with the loss it was trained with, and saved in the same weights format, so
`sim-softcond recon` uses it unchanged.

Loss, as in training (softcond bundle vendor/src/losses.py, recipe 'wl1a5+logffl', ffl weight 5):
foreground-weighted L1 (weight 1 + 5 * target) plus 5 x log focal frequency loss (alpha 1, DC zeroed).
BatchNorm statistics stay frozen at their trained values.
"""
import copy
import datetime
import math

import numpy as np
import torch
import torch.nn as nn

from .infer import build_input
from .model import WEIGHTS_FORMAT, tensor_sha256
from .physics import check_stack, merge_physics, normalize, processor_kwargs, wiener_sim


class WeightedL1(nn.Module):
    def __init__(self, alpha=5.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        return ((1.0 + self.alpha * target) * (pred - target).abs()).mean()


class LogFocalFrequencyLoss(nn.Module):
    def __init__(self, alpha=1.0, eps=1e-8):
        super().__init__()
        self.alpha, self.eps = alpha, eps

    def forward(self, pred, target):
        fp = torch.fft.fftshift(torch.fft.fft2(pred.float(), norm="ortho"), dim=(-2, -1))
        ft = torch.fft.fftshift(torch.fft.fft2(target.float(), norm="ortho"), dim=(-2, -1))
        d_re = torch.log(fp.real.abs() + self.eps) - torch.log(ft.real.abs() + self.eps)
        d_im = torch.log(fp.imag.abs() + self.eps) - torch.log(ft.imag.abs() + self.eps)
        w = (d_re ** 2 + d_im ** 2).sqrt() ** self.alpha
        mask = torch.ones_like(w)
        mask[..., w.shape[-2] // 2, w.shape[-1] // 2] = 0.0
        w = (w * mask).detach()
        return (w * torch.log((fp - ft).abs() + 1.0)).mean()


def training_loss(pred, target, _l1=WeightedL1(5.0), _ffl=LogFocalFrequencyLoss(1.0)):
    return _l1(pred, target) + 5.0 * _ffl(pred, target)


def prepare_pair(stack, reference, meta, physics=None, with_report=False):
    """One raw acquisition (9, H, W) and its high-SNR reference (2H, 2W) -> (x (10, H, W), y (1, 2H, 2W)), and the
    Wiener calibration report of the stack as a third item when with_report."""
    phys = merge_physics(meta["physics"], physics)
    stack = np.asarray(stack, dtype=np.float32)
    check_stack(stack, phys["angles"] * phys["phases"])
    ref = np.asarray(reference, dtype=np.float32)
    if ref.shape != (2 * stack.shape[1], 2 * stack.shape[2]):
        raise ValueError(f"reference {ref.shape} must be twice the raw frame size {stack.shape[1:]}")
    raw = normalize(stack).astype(np.float32)
    w, rep = wiener_sim(raw, **processor_kwargs(phys))
    x, y = build_input(raw, w), normalize(ref).astype(np.float32)[None]
    return (x, y, rep) if with_report else (x, y)


def _ncc_map(a, b):
    """Circular normalised cross-correlation of two same-size images (Hann-windowed, zero mean, unit norm):
    the value at (dy, dx) is the correlation coefficient of a with b moved by (dy, dx)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float64)
    out = []
    for im in (a, b):
        im = np.asarray(im, dtype=np.float64)
        im = (im - im.mean()) * win
        im = im - im.mean()
        out.append(im / (np.linalg.norm(im) + 1e-12))
    return np.fft.ifft2(np.fft.fft2(out[0]) * np.conj(np.fft.fft2(out[1]))).real


def _subpixel_peak(c):
    """(dy, dx, value) of the maximum of a circular correlation map, parabolic sub-pixel fit, shifts wrapped."""
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    def frac(m, p, n):
        den = m - 2 * c[iy, ix] + p
        return 0.0 if abs(den) < 1e-12 else 0.5 * (m - p) / den
    fy = frac(c[(iy - 1) % c.shape[0], ix], c[(iy + 1) % c.shape[0], ix], c.shape[0])
    fx = frac(c[iy, (ix - 1) % c.shape[1]], c[iy, (ix + 1) % c.shape[1]], c.shape[1])
    dy = (iy + fy + c.shape[0] / 2) % c.shape[0] - c.shape[0] / 2
    dx = (ix + fx + c.shape[1] / 2) % c.shape[1] - c.shape[1] / 2
    return float(dy), float(dx), float(c[iy, ix])


def reference_registration(stack, reference):
    """How the reference (2H, 2W) sits on the raw frames (9, H, W): the shift (dy, dx) in output pixels of the
    reference against the widefield (mean of the frames, Fourier-upsampled 2x), the correlation at that shift, and
    the best flip ('none', 'top-bottom', 'left-right', 'both') with its correlation. The reference is blurred to the
    widefield's bandwidth by the comparison itself (Hann window, plain cross-correlation, no whitening)."""
    from .physics import fourier_resize
    ref = np.asarray(reference, dtype=np.float32)
    wf = fourier_resize(np.asarray(stack, dtype=np.float32).mean(0), ref.shape)
    res = {}
    for name, r in (("none", ref), ("top-bottom", ref[::-1]), ("left-right", ref[:, ::-1]), ("both", ref[::-1, ::-1])):
        res[name] = _subpixel_peak(_ncc_map(r, wf))
    dy, dx, corr = res["none"]
    best = max(res, key=lambda k: res[k][2])
    return dict(dy=dy, dx=dx, corr=corr, best_flip=best, best_flip_corr=res[best][2])


def shift_image(img, dy, dx):
    """img moved by (dy, dx) pixels (sub-pixel, Fourier shift theorem, circular)."""
    img = np.asarray(img, dtype=np.float64)
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real.astype(np.float32)


# measured on 48 BioSR reference / raw pairs (4 structures, 6 cells, 2 signal levels, 2026-12-08, r125): shifts within
# 0.32 output pixels, correlation 0.70 to 0.95, never a better flip. A reference of another field: 0.25, flipped 0.12
REGISTRATION_MIN_CORR = 0.4
REGISTRATION_MAX_SHIFT = 0.5


def _d4(t, k, flip):
    t = torch.rot90(t, k, dims=(-2, -1))
    return torch.flip(t, dims=(-1,)) if flip else t


def finetune(model, pairs, steps=1000, lr=5e-5, batch=12, patch=128, device="cpu", seed=0, log=None,
             snapshots=()):
    """pairs: list of (x (10, H, W), y (1, 2H, 2W)) float32 from prepare_pair. Returns (model, history,
    {step: state_dict} for the requested snapshot steps). The input model is not modified.

    The training patch is the same size for every pair: `patch`, or the smallest field if that is smaller, rounded
    down to a multiple of 8 (the U-Net pools three times)."""
    if not pairs:
        raise ValueError("no training pairs: every reference field needs at least one raw stack")
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    p = min([patch] + [min(x.shape[-2:]) for x, _ in pairs]) // 8 * 8
    if p < 8:
        raise ValueError("fields are too small to train on")
    m = copy.deepcopy(model).to(device).float()
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator().manual_seed(seed)
    ri = lambda k: int(torch.randint(k, (1,), generator=g).item())
    xs = [torch.from_numpy(x) for x, _ in pairs]
    ys = [torch.from_numpy(y) for _, y in pairs]
    hist, snaps = [], {}
    use_amp = str(device).startswith("cuda")
    for step in range(1, steps + 1):
        xb, yb = [], []
        for _ in range(batch):
            i = ri(len(xs))
            h, w = xs[i].shape[-2:]
            r0, c0 = ri(h - p + 1), ri(w - p + 1)
            k, fl = ri(4), bool(ri(2))
            xb.append(_d4(xs[i][:, r0:r0 + p, c0:c0 + p], k, fl))
            yb.append(_d4(ys[i][:, 2 * r0:2 * r0 + 2 * p, 2 * c0:2 * c0 + 2 * p], k, fl))
        xb = torch.stack(xb).to(device)
        yb = torch.stack(yb).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = m(xb)
        loss = training_loss(out.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append((step, float(loss.item())))
            if log:
                log(f"calibrate step {step}/{steps} loss {loss.item():.5f}")
        if step in snapshots:
            snaps[step] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.eval()
    return m, hist, snaps


def fit_loss(model, pairs, device="cpu", size=256):
    """The training loss of `model` on a fixed centre crop (up to `size` raw px, a multiple of 8) of every pair, in
    eval mode without augmentation: the same number before and after a fine-tune, unlike the per-step loss on
    random patches."""
    m = copy.deepcopy(model).to(device).float().eval()
    total = 0.0
    with torch.no_grad():
        for x, y in pairs:
            h, w = x.shape[-2:]
            p = min(size, h, w) // 8 * 8
            r0, c0 = (h - p) // 2, (w - p) // 2
            xb = torch.from_numpy(np.ascontiguousarray(x[:, r0:r0 + p, c0:c0 + p]))[None].to(device)
            yb = torch.from_numpy(np.ascontiguousarray(y[:, 2 * r0:2 * r0 + 2 * p, 2 * c0:2 * c0 + 2 * p]))[None]
            total += float(training_loss(m(xb).float().cpu(), yb))
    return total / len(pairs)


def heldout_psnr(model, pairs, device="cpu"):
    """Mean PSNR (dB, data range 1) of the model's full-frame prediction against the reference over pairs that were
    not trained on: the check that the fit is not a test (as N2V's FIJI trainer keeps a validation image)."""
    from .infer import forward_full
    m = copy.deepcopy(model).to(device).float().eval()
    vals = []
    with torch.no_grad():
        for x, y in pairs:
            pred = forward_full(m, torch.from_numpy(x)[None].to(device)).float().cpu().numpy()[0, 0]
            mse = float(np.mean((np.clip(pred, 0, 1) - y[0]) ** 2))
            vals.append(10 * math.log10(1.0 / max(mse, 1e-12)))
    return float(np.mean(vals))


def calibrated_meta(meta, model, name, n_fields, n_stacks, physics=None, **settings):
    """Metadata for the calibrated weights: the base model's, plus the calibration record and a new hash."""
    out = {k: copy.deepcopy(v) for k, v in meta.items() if k != "state_dict"}
    out["physics"] = merge_physics(out["physics"], physics)
    out["calibration"] = dict(base_name=meta["name"], base_tensor_sha256=meta["tensor_sha256"],
                              n_fields=int(n_fields), n_stacks=int(n_stacks),
                              date=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                              recipe="wl1a5+logffl, BatchNorm frozen, D4 augmentation", **settings)
    out["name"] = name
    out["tensor_sha256"] = tensor_sha256(model.state_dict())
    out.pop("heldout_eval", None)
    out["format"] = WEIGHTS_FORMAT
    return out


def save_weights(path, model, meta):
    torch.save(dict(meta, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}), path)
