"""Differentiable 2D-SIM forward model, calibrated from the noisy raw stack itself (no ground truth).

    frame_j = boxmean2( OTF * ( x * (1 + m_a cos(2 pi (fx_a X + fy_a Y) + phi_j)) ) ),  a = j // phases

x lives on the output grid (half the raw pixel). The output pixel j sits at (j - N) * px / 2, so the
raw pixel i, the 2x2 mean of output pixels {2i, 2i+1}, is centred at (i - N / 2) * px + px / 4.
Phases are estimated on that box-centre grid, which keeps them consistent with the operator.

Calibration uses only the normalised raw stack: carrier and modulation from the same
ConvSimProcessor calibration that builds the Wiener channel, per-frame phase by a DFT at the carrier,
and the detection OTF cutoff fitted from the carrier peak (|F(p)| / |F(0)| = (m / 2) OTF(p) B(p)).
"""
import numpy as np
import torch
from scipy.optimize import brentq

from .physics import RAW_PX_UM, TRAIN_ANGLES, TRAIN_LAM_UM, TRAIN_N, TRAIN_NA, TRAIN_PHASES, wiener_sim


def otf_analytic(f, f_cut):
    """Incoherent circular-pupil OTF at spatial frequency f (cyc/um) for cutoff f_cut (cyc/um)."""
    k = np.clip(2.0 * np.asarray(f, dtype=np.float64) / f_cut, 0.0, 2.0)
    return (2 / np.pi) * (np.arccos(k / 2) - (k / 2) * np.sqrt(np.maximum(1 - k ** 2 / 4, 0.0)))


def box_centre_grid(n, px):
    return (np.arange(n) - n / 2) * px + px / 4


def estimate_phases(raw, fx, fy, px, phases=TRAIN_PHASES):
    """Per-frame pattern phase by a DFT at the carrier on the raw box-centre grid."""
    n = raw.shape[-1]
    g = box_centre_grid(n, px)
    X, Y = np.meshgrid(g, g)
    out = []
    for j in range(raw.shape[0]):
        a = j // phases
        r = raw[j].astype(np.float64)
        out.append(np.angle(np.sum((r - r.mean()) * np.exp(-2j * np.pi * (fx[a] * X + fy[a] * Y)))))
    return np.array(out)


def fit_cutoff(raw, fx, fy, mod, px, phases=TRAIN_PHASES):
    """Detection OTF cutoff (cyc/um) from the carrier peak ratio, mean over angles. None if unsolvable."""
    n = raw.shape[-1]
    fq = np.fft.fftfreq(n, d=px)
    FX, FY = np.meshgrid(fq, fq)
    cuts = []
    for a in range(len(fx)):
        pm = float(np.hypot(fx[a], fy[a]))
        iy, ix = np.unravel_index(np.argmin((FX - fx[a]) ** 2 + (FY - fy[a]) ** 2), FX.shape)
        pk, dc = [], []
        for j in range(a * phases, (a + 1) * phases):
            F = np.fft.fft2(raw[j].astype(np.float64))
            blk = F[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2]
            pk.append(np.sqrt((np.abs(blk) ** 2).sum()))
            dc.append(abs(F[0, 0]))
        B = abs(np.cos(np.pi * fx[a] * px / 2) * np.cos(np.pi * fy[a] * px / 2))
        otf_p = 2.0 * (np.mean(pk) / np.mean(dc)) / (max(float(mod[a]), 1e-3) * B)
        try:
            cuts.append(brentq(lambda c: otf_analytic(pm, c) - otf_p, pm * (1 + 1e-9), 40.0))
        except ValueError:
            continue
    return float(np.mean(cuts)) if cuts else None


def calibrate(raw_norm, pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n_immersion=TRAIN_N, wavelength_um=TRAIN_LAM_UM,
              angles=TRAIN_ANGLES, phases=TRAIN_PHASES):
    """raw_norm: (angles*phases, H, W) normalised with physics.normalize. Returns (wiener, params)."""
    wiener, rep = wiener_sim(raw_norm, pixel_size_um=pixel_size_um, na=na, n_immersion=n_immersion,
                             wavelength_um=wavelength_um, angles=angles, phases=phases)
    th = np.radians([r["angle_deg"] for r in rep["angles"]])
    f = np.array([r["carrier_cyc_per_um"] for r in rep["angles"]])
    fx, fy = f * np.cos(th), f * np.sin(th)
    mod = np.clip(np.array([r["modulation"] for r in rep["angles"]]), 0.05, 1.0)
    prm = dict(fx=fx, fy=fy, mod=mod, phase=estimate_phases(raw_norm, fx, fy, pixel_size_um, phases),
               f_cut=fit_cutoff(raw_norm, fx, fy, mod, pixel_size_um, phases), px=pixel_size_um,
               angles=angles, phases=phases, report=rep)
    return wiener, prm


class ForwardSIM(torch.nn.Module):
    """Batched operator: x (B, 2n, 2n) or (B, 1, 2n, 2n) -> raw frames (B, angles*phases, n, n).
    One OTF per instrument (f_cut); pattern parameters per sample."""

    def __init__(self, n, px, f_cut, angles=TRAIN_ANGLES, phases=TRAIN_PHASES, shift_hr=0.0):
        """shift_hr: content shift (output pixels, both axes) applied to x before illumination. The tool's
        output grid (napari Wiener, BioSR/BioTISR SIM_gt, the network) sits +0.5 output pixel from the box
        model, measured on BioTISR train cells 2026-11-28 and the same offset phasecompiler corrects."""
        super().__init__()
        nh = 2 * n
        g = (np.arange(nh) - n) * (px / 2)
        X, Y = np.meshgrid(g, g)
        fq = np.fft.fftfreq(nh, d=px / 2)
        FX, FY = np.meshgrid(fq, fq)
        self.n, self.angles, self.phases = n, angles, phases
        self.register_buffer("X", torch.from_numpy(X), persistent=False)          # float64
        self.register_buffer("Y", torch.from_numpy(Y), persistent=False)
        self.register_buffer("otf", torch.from_numpy(otf_analytic(np.hypot(FX, FY), f_cut).astype(np.float32)),
                             persistent=False)
        self.register_buffer("aidx", torch.arange(angles * phases) // phases, persistent=False)
        k = np.fft.fftfreq(nh)
        KX, KY = np.meshgrid(k, k)
        self.shift_hr = float(shift_hr)
        self.register_buffer("ramp", torch.from_numpy(np.exp(-2j * np.pi * (KX + KY) * self.shift_hr).astype(np.complex64)),
                             persistent=False)

    @torch.no_grad()
    def illumination(self, fx, fy, mod, phase):
        """fx, fy, mod: (B, angles); phase: (B, angles*phases). Built in float64, returned float32."""
        a = self.aidx
        arg = 2 * np.pi * (fx[:, a, None, None].double() * self.X + fy[:, a, None, None].double() * self.Y) \
            + phase[:, :, None, None].double()
        return (1.0 + mod[:, a, None, None].double() * torch.cos(arg)).float()

    def forward(self, x, fx, fy, mod, phase):
        if x.dim() == 4:
            x = x[:, 0]
        x = x.float()
        if self.shift_hr:
            x = torch.fft.ifft2(torch.fft.fft2(x) * self.ramp).real
        emit = x[:, None] * self.illumination(fx, fy, mod, phase)
        blur = torch.fft.ifft2(torch.fft.fft2(emit) * self.otf).real
        b, f, h, w = blur.shape
        return blur.reshape(b, f, h // 2, 2, w // 2, 2).mean(dim=(3, 5))


def gauge_residual(pred, y, border=32):
    """Per-sample mean over frames of the MSE after a per-frame least-squares gain (positive, detached)
    and offset. pred, y: (B, F, n, n). Returns (B,)."""
    if border:
        pred = pred[..., border:-border, border:-border]
        y = y[..., border:-border, border:-border]
    b, f = pred.shape[:2]
    p = pred.reshape(b, f, -1)
    t = y.reshape(b, f, -1).float()
    pm, tm = p.mean(-1, keepdim=True), t.mean(-1, keepdim=True)
    g = ((p - pm) * (t - tm)).sum(-1, keepdim=True) / (((p - pm) ** 2).sum(-1, keepdim=True) + 1e-12)
    g = g.detach().clamp(min=1e-3)
    off = (tm - g * pm).detach()
    return ((g * p + off - t) ** 2).mean(-1).mean(-1)


def share_pattern(group):
    """group: {level: (raw_norm, params)} for repeat acquisitions of ONE field. The pattern is a property of
    the instrument, so carrier, angle and modulation come from the acquisition with the highest estimated
    modulation, and each acquisition keeps its own phases re-estimated at that carrier. Label-free."""
    best = max(group, key=lambda k: float(np.mean(group[k][1]["mod"])))
    b = group[best][1]
    out = {}
    for k, (rn, prm) in group.items():
        q = dict(prm, fx=b["fx"].copy(), fy=b["fy"].copy(), mod=b["mod"].copy(), pattern_from=best)
        q["phase"] = estimate_phases(rn, b["fx"], b["fy"], prm["px"], prm["phases"])
        out[k] = q
    return out


def params_tensor(prms, device):
    """Stack a list of calibrate() params into tensors on device."""
    st = lambda k: torch.tensor(np.stack([p[k] for p in prms]), dtype=torch.float64, device=device)
    return st("fx"), st("fy"), st("mod"), st("phase")
