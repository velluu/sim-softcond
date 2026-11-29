"""A small 2D-SIM simulator with a known answer, used by the self-test and the unit tests.

The object lives on a grid at half the raw pixel. Each frame is the object times a
sinusoidal pattern (3 angles x 3 phases, angle-major), blurred by the incoherent 2D OTF of
the objective, integrated over 2x2 object pixels (one camera pixel), scaled to a photon
count and given Poisson noise."""
import numpy as np

from .physics import RAW_PX_UM, TRAIN_LAM_UM, TRAIN_NA


def otf2d(fx, fy, na=TRAIN_NA, lam=TRAIN_LAM_UM):
    kr = np.hypot(fx, fy) * lam / na                  # in units of NA/lam; cutoff at 2
    out = np.zeros_like(kr)
    m = kr < 2.0
    k = kr[m] / 2.0
    out[m] = (2 / np.pi) * (np.arccos(k) - k * np.sqrt(1 - k ** 2))
    return out


def make_object(n_hr, seed=0, n_points=150, n_fibres=12):
    """Puncta and thin curved fibres on a dark background, values in [0, 1]."""
    rng = np.random.default_rng(seed)
    obj = np.zeros((n_hr, n_hr))
    yy, xx = np.mgrid[0:n_hr, 0:n_hr]
    for _ in range(n_points):
        cy, cx = rng.uniform(8, n_hr - 8, 2)
        obj += rng.uniform(0.3, 1.0) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 0.8 ** 2))
    for _ in range(n_fibres):
        t = np.linspace(0, 1, 4 * n_hr)
        p0 = rng.uniform(0, n_hr, 2)
        ang = rng.uniform(0, np.pi)
        curv = rng.uniform(-1.5, 1.5)
        ys = p0[0] + n_hr * 0.8 * t * np.sin(ang + curv * t)
        xs = p0[1] + n_hr * 0.8 * t * np.cos(ang + curv * t)
        ok = (ys >= 0) & (ys < n_hr) & (xs >= 0) & (xs < n_hr)
        np.add.at(obj, (ys[ok].astype(int), xs[ok].astype(int)), 0.25)
    return obj / obj.max()


def simulate_sim(obj_hr, carrier_cyc_per_um=4.53, angles_deg=(10.0, 70.0, 130.0), modulation=0.8,
                 photons=400.0, background=10.0, seed=0, na=TRAIN_NA, lam=TRAIN_LAM_UM):
    """Returns (raw (9, N, N) float32 counts, truth dict). obj_hr is (2N, 2N)."""
    rng = np.random.default_rng(seed)
    n_hr = obj_hr.shape[0]
    dx = RAW_PX_UM / 2
    yy, xx = np.mgrid[0:n_hr, 0:n_hr] * dx
    f = np.fft.fftfreq(n_hr, d=dx)
    FX, FY = np.meshgrid(f, f, indexing="xy")
    H = otf2d(FX, FY, na, lam)
    frames, phases_true = [], []
    for a in angles_deg:
        th = np.radians(a)
        kx, ky = carrier_cyc_per_um * np.cos(th), carrier_cyc_per_um * np.sin(th)
        ph0 = rng.uniform(0, 2 * np.pi)
        for p in range(3):
            ph = ph0 + 2 * np.pi * p / 3
            illum = 1 + modulation * np.cos(2 * np.pi * (kx * xx + ky * yy) + ph)
            img = np.fft.ifft2(np.fft.fft2(obj_hr * illum) * H).real
            img = img.reshape(n_hr // 2, 2, n_hr // 2, 2).mean((1, 3))
            frames.append(img)
            phases_true.append(ph)
    raw = np.stack(frames)
    raw = np.clip(raw, 0, None) / raw.max() * photons + background
    raw = rng.poisson(raw).astype(np.float32)
    truth = dict(carrier_cyc_per_um=carrier_cyc_per_um, angles_deg=list(angles_deg),
                 modulation=modulation, phases=phases_true)
    return raw, truth
