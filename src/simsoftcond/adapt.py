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
