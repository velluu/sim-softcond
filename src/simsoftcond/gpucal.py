"""Wiener calibration on a CUDA GPU (v0.3).

A torch port of the vendored calibration (napari-sim-processor ConvSimProcessor._calibrate, numpy branch, with
usePhases=True): coarse carrier search, carrier refinement with the chirp-z zoom, per-frame phase estimation, a second
refinement with the measured phases, then the reconstruction, pre- and post-filters. The steps, their order and the
precision of every array follow the numpy code (numpy 2: float32 inputs give complex64 FFTs, the chirp-z input is cast
to complex64, the band separation is complex64 and the estimators promote to complex128, the filters are float32). Small 1D and scalar quantities are computed
with numpy exactly as the CPU path does, the image-sized FFTs and filters on the GPU.

    cal = GpuCalibrator((H, W), physics, device="cuda")
    res = cal(raw_t)                    # raw_t: (9, H, W) float32 tensor, normalised like normalize()
    w = res.wiener(raw_t)               # (2H, 2W) Wiener image, normalised, on the GPU
    p = res.processor()                 # a vendored processor carrying kx, ky, p, ampl, phi (for reports and saving)
"""
from math import pi

import numpy as np

from . import physics as P


class GpuCalibration:
    """One acquisition's calibration on the GPU: estimates (numpy, small) and filters (torch tensors)."""

    def __init__(self, cal, kx, ky, p, ampl, phi, M, rf, pre, post):
        self.cal, self.kx, self.ky, self.p, self.ampl, self.phi, self.M = cal, kx, ky, p, ampl, phi, M
        self.rf, self.pre, self.post = rf, pre, post

    def wiener(self, raw_t):
        """reconstruct_rfftw with these filters, then the training normalisation (as physics.TorchWiener)."""
        torch, Ny, Nx = self.cal.torch, self.cal.Ny, self.cal.Nx
        imf = torch.fft.rfft2(raw_t) * self.pre[:, :Nx // 2 + 1]
        c = torch.zeros((raw_t.shape[0], 2 * Ny, Nx + 1), dtype=torch.complex64, device=raw_t.device)
        c[:, :Ny // 2, :Nx // 2 + 1] = imf[:, :Ny // 2, :Nx // 2 + 1]
        c[:, 3 * Ny // 2:, :Nx // 2 + 1] = imf[:, Ny // 2:, :Nx // 2 + 1]
        img2 = (torch.fft.irfft2(c, s=(2 * Ny, 2 * Nx)) * self.rf).sum(0)
        rec = torch.fft.irfft2(torch.fft.rfft2(img2) * self.post[:, :Nx + 1], s=(2 * Ny, 2 * Nx))
        return P.torch_normalize(rec)

    def processor(self):
        """A vendored processor with these estimates (calibration_report, calibration_state, saving).
        Its numpy filters are not built: call physics.calibrated_processor(stack, state=...) for a CPU copy."""
        c = self.cal
        p = P._new_processor(c.phys["pixel_size_um"], c.phys["na"], c.phys["n_immersion"], c.phys["wavelength_um"],
                             c.angles, c.phases)
        p.Ny, p.Nx = c.Ny, c.Nx
        p.kx, p.ky = self.kx.copy(), self.ky.copy()
        p.p, p.ampl, p.phi, p._M = self.p.copy(), self.ampl.copy(), self.phi.copy(), self.M.copy()
        return p


class GpuCalibrator:
    """Geometry-only arrays for one frame size and physics, cached on the device. Call it on each acquisition."""

    def __init__(self, shape, physics=None, device="cuda"):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        ph = dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n_immersion=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM,
                  angles=P.TRAIN_ANGLES, phases=P.TRAIN_PHASES)
        ph.update({k: v for k, v in (physics or {}).items() if v is not None})
        self.phys, self.angles, self.phases = ph, int(ph["angles"]), int(ph["phases"])
        p = P._new_processor(ph["pixel_size_um"], ph["na"], ph["n_immersion"], ph["wavelength_um"], self.angles, self.phases)
        self.proc = p
        Ny, Nx = (int(s) for s in shape)
        self.Ny, self.Nx, self.nb, self.ns = Ny, Nx, p._nbands, p._nsteps
        T = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), device=self.dev, dtype=dt)
        # k grids, exactly as _calibrate
        dx = p.pixelsize / p.magnification
        dy = dx
        res = p.wavelength / (2 * p.NA)
        oversampling = res / dx
        self.dkx = oversampling / (Nx / 2)
        self.dky = oversampling / (Ny / 2)
        kxv = np.arange(-Nx / 2, Nx / 2, dtype=np.double) * self.dkx
        kyv = np.arange(-Ny / 2, Ny / 2, dtype=np.double) * self.dky
        self.kxv, self.kyv = kxv, kyv
        dx2 = dx / 2
        dy2 = dx2
        kr = np.sqrt(kxv ** 2 + kyv[:, np.newaxis] ** 2, dtype=np.single)
        kxbig = np.arange(-Nx, Nx, dtype=np.single) * self.dkx
        kybig = (np.arange(-Ny, Ny, dtype=np.single) * self.dky)[:, np.newaxis]
        eta = p.eta
        self.M0 = np.linalg.pinv(p._get_band_construction_matrix())
        # coarse search
        maskbpf = (kr > eta / 2) & (kr < eta * 2)
        self.motf = T(np.fft.fftshift(maskbpf / (p._tfm(kr, maskbpf) + (1 - maskbpf) * 0.0001)))
        self.mask1 = T(kr > 1.9 * eta)
        # refinement
        m = kr < 2
        self.otf_r = T(np.fft.fftshift(p._tfm(kr, m) + (1 - m) * 0.0001))
        self.otf_mask = T((kr > eta / 2) & (kr < eta * 2))
        self.xx_r = np.arange(-Nx / 2, Nx / 2, dtype=np.double) * dx
        self.yy_r = np.arange(-Ny / 2, Ny / 2, dtype=np.double) * dy
        self.xx_rt, self.yy_rt = T(self.xx_r), T(self.yy_r)
        self.mag = (25 * Ny / 256, 25 * Nx / 256)
        self._czt_cache = {}
        # phases
        otf = np.ones((Ny, Nx), dtype=np.float32)
        hpf = 1.0 * (kr > eta / 2)
        mm = kr < eta * 2
        otf[mm] = p._tf(kr[mm])
        hpf[mm] = hpf[mm] / otf[mm]
        hpf[~mm] = 0
        self.hpf = T(np.fft.fftshift(hpf))
        xx_p = np.arange(-Nx / 2 * dx, Nx / 2 * dx, dx, dtype=np.double)
        yy_p = np.arange(-Ny / 2 * dy, Ny / 2 * dy, dy, dtype=np.double)
        assert xx_p.shape == (Nx,) and yy_p.shape == (Ny,), "find_phase grid length differs from the frame size"
        self.k2 = 2 * pi * p.NA / p.wavelength
        self.xx_p, self.yy_p = T(xx_p), T(yy_p)
        # filters
        self.ph = np.single(2 * pi * p.NA / p.wavelength)
        self.xx_f = T(np.arange(-Nx, Nx, dtype=np.single) * dx2)
        self.yy_f = T(np.arange(-Ny, Ny, dtype=np.single) * dy2)
        mask2 = kr < 2
        self.pre = T(np.fft.fftshift(np.single(p._tfm(kr, mask2) * p._attm(kr, mask2))))
        self.kxbig, self.kybig = T(kxbig), T(kybig)
        krbig0 = np.sqrt(kxbig ** 2 + kybig ** 2)
        mask0 = krbig0 < 2
        self.krbig0, self.mask0 = T(krbig0), T(mask0)
        self.center = T((p._tf(krbig0[mask0]) ** 2 * p._att(krbig0[mask0])))
        self.th = np.linspace(-pi, pi, 361, dtype=np.single)
        self.theta_mod = T(np.arctan2(kybig, kxbig).astype(np.float64) % (2 * pi))     # np.interp's period wrap of x
        self.w2, self.beta, self.alpha = p.w ** 2, p.beta, p.alpha

    # numpy-equivalent helpers on torch float32 tensors (a_type 'none', as configured)
    def _tf(self, kr):
        torch = self.torch
        out = torch.zeros_like(kr)
        m = kr < 2.0
        k = kr[m]
        out[m] = (2 / pi * (torch.arccos(k / 2) - k / 2 * torch.sqrt(1 - k ** 2 / 4)))
        assert self.proc.a_type == "none"
        return out

    def _att(self, kr):
        return 1 - self.beta * self.torch.exp(-kr ** 2 / (2 * self.alpha ** 2))

    def _peak(self, a):
        i = int(self.torch.argmax(a))
        return i // a.shape[1], i % a.shape[1]

    def _coarse(self, b0, b1):
        fft = self.torch.fft
        b0c = fft.ifft2(fft.fft2(b0) * self.motf)
        b1c = fft.ifft2(fft.fft2(self.torch.conj(b1)) * self.motf)
        ixf = self.torch.abs(fft.fftshift(fft.fft2(fft.fftshift(b0c * b1c))))
        pyc0, pxc0 = self._peak(ixf * self.mask1)
        return np.single(self.dkx * (pxc0 - self.Nx / 2)), np.single(self.dky * (pyc0 - self.Ny / 2))

    def _czt(self, x, k, w, a):
        """vendored _pyczt along axis 0 of a 2D complex tensor; w, a are numpy scalars of the CPU path's dtypes.
        The chirp (ww) and its FFT depend on the geometry only and are cached per (m, k, w)."""
        torch = self.torch
        m = x.shape[0]
        key = (m, k, complex(w))
        if key not in self._czt_cache:
            nfft = int(2 ** np.ceil(np.log2(abs(m + k - 1))))
            kk = np.arange(-m + 1, max(k, m))[:, np.newaxis]
            ww = w ** ((kk ** 2) / 2)
            nn = np.arange(0, m)[:, np.newaxis]
            fv = np.fft.fft(1 / ww[0:k - 1 + m], nfft, axis=0)
            T = lambda v: torch.as_tensor(v, device=self.dev)
            self._czt_cache[key] = (nfft, nn, ww[m + nn - 1, 0], T(fv), T(ww[m - 1:m + k - 1]))
        nfft, nn, wwa, fv_t, wwo_t = self._czt_cache[key]
        aa = (a ** (-nn)) * wwa
        y = (x * torch.as_tensor(aa, device=self.dev)).to(torch.complex64)
        fy = torch.fft.fft(y, n=nfft, dim=0)
        g = torch.fft.ifft(fy.to(torch.complex128) * fv_t, dim=0)
        return g[m - 1:m + k - 1, :] * wwo_t

    def _zoomf(self, in_arr, M, kx, ky, mag, kmax):
        exp = np.exp
        resy = self._czt(in_arr, M[0], exp(-1j * 2 * pi / (mag[0] * M[0])), exp(-1j * pi * (1 / mag[0] - 2 * ky / kmax)))
        res = self._czt(resy.T, M[1], exp(-1j * 2 * pi / (mag[1] * M[1])), exp(-1j * pi * (1 / mag[1] - 2 * kx / kmax))).T
        kyarr = -kmax * (1 / mag[0] - 2 * ky / kmax) / 2 + (kmax / (mag[0] * M[0])) * np.arange(0, M[0])
        kxarr = -kmax * (1 / mag[1] - 2 * kx / kmax) / 2 + (kmax / (mag[1] * M[1])) * np.arange(0, M[1])
        dim = in_arr.shape
        T = lambda v: self.torch.as_tensor(v, device=self.dev)
        res = res * T(exp(1j * kyarr * dim[0] * pi / kmax)[:, np.newaxis])
        res = res * T(exp(1j * kxarr * dim[1] * pi / kmax)[np.newaxis, :])
        return res, kxarr, kyarr

    def _refine(self, b0, b1, kx_in, ky_in):
        torch, fft = self.torch, self.torch.fft
        Ny, Nx = self.Ny, self.Nx
        pxc0 = int(np.int32(np.round(kx_in / self.dkx) + Nx // 2).item())
        pyc0 = int(np.int32(np.round(ky_in / self.dky) + Ny // 2).item())
        sy, sx = pyc0 - Ny // 2, pxc0 - Nx // 2
        sh = torch.zeros_like(self.otf_mask)                              # scipy.ndimage.shift(order=0), zero fill
        sh[max(sy, 0):Ny + min(sy, 0), max(sx, 0):Nx + min(sx, 0)] = \
            self.otf_mask[max(-sy, 0):Ny - max(sy, 0), max(-sx, 0):Nx - max(sx, 0)]
        common = fft.fftshift(self.otf_mask & sh)
        b0c = fft.ifft2(fft.fft2(b0) / self.otf_r * common)
        b1c = fft.ifft2(fft.fft2(torch.conj(b1)) / self.otf_r * common)
        band = b0c * b1c
        ixfz, Kx, Ky = self._zoomf(band, (Nx, Ny), np.single(self.kxv[[pxc0]]), np.single(self.kyv[[pyc0]]), self.mag,
                                   self.dkx * Nx)
        pyc, pxc = self._peak(torch.abs(ixfz))
        kx, ky = Kx[pxc], Ky[pyc]
        NA, lam = self.proc.NA, self.proc.wavelength
        psx = torch.exp(-1j * float(kx) * self.xx_rt * 2 * pi * NA / lam)
        psy = torch.exp(-1j * float(ky) * self.yy_rt * 2 * pi * NA / lam)
        scaling = 1 / torch.sum(b0c * torch.conj(b0c))
        ccr = (torch.sum(b0c * b1c * torch.outer(psy, psx)) * scaling).item()
        return np.single(kx), np.single(ky), np.single(np.angle(ccr)), np.single(np.abs(ccr) * 2)

    def _find_phase(self, kx, ky, img):
        torch, fft = self.torch, self.torch.fft
        n, ns = img.shape[0], self.ns
        nimages = (n // ns) * ns
        imgsum = torch.sum(img[:nimages], 0) / nimages
        imgnsum = torch.stack([torch.sum(img[i:nimages:ns], 0) * ns / nimages for i in range(ns)])
        pp = fft.ifft2(fft.fft2(imgnsum - imgsum) * self.hpf)
        p0 = fft.ifft2(fft.fft2(imgsum) * self.hpf)
        NA, lam = self.proc.NA, self.proc.wavelength
        psx = torch.exp(1j * float(np.asarray(kx).ravel()[0]) * self.xx_p * 2 * pi * NA / lam)
        psy = torch.exp(1j * float(np.asarray(ky).ravel()[0]) * self.yy_p * 2 * pi * NA / lam)
        scaling = 1 / torch.sum(p0 * p0.conj())
        ccr = torch.sum(pp * p0 * torch.outer(psy, psx), dim=(1, 2)) * scaling
        return torch.angle(ccr).cpu().numpy()

    def __call__(self, raw_t):
        torch = self.torch
        img = raw_t.to(device=self.dev, dtype=torch.float32)
        assert img.shape == (self.ns, self.Ny, self.Nx), f"expected ({self.ns}, {self.Ny}, {self.Nx}), got {tuple(img.shape)}"
        nb = self.nb
        imgc = img.to(torch.complex64)                         # the band matrix is complex64, so are the bands
        spc = torch.einsum("ij,jkl->ikl", torch.as_tensor(self.M0[:nb + 1], device=self.dev), imgc)
        kx = np.zeros((nb, 1), dtype=np.single)
        ky = np.zeros((nb, 1), dtype=np.single)
        for i in range(nb):
            kx[i], ky[i] = self._coarse(spc[0], spc[i + 1])
        ckx, cky = np.zeros((nb, 1), np.single), np.zeros((nb, 1), np.single)
        pp, ampl = np.zeros((nb, 1), np.single), np.zeros((nb, 1), np.single)
        for i in range(nb):
            ckx[i], cky[i], pp[i], ampl[i] = self._refine(spc[0], spc[i + 1], kx[i], ky[i])
        kx, ky = ckx, cky
        phi = np.zeros((nb, self.ns), dtype=np.single)
        for i in range(nb):
            phi[i, :] = self._find_phase(kx[i], ky[i], img)
        M = np.linalg.pinv(self.proc._get_band_construction_matrix(phi))
        spc = torch.einsum("ij,jkl->ikl", torch.as_tensor(M[:nb + 1], device=self.dev), imgc)
        ckx, cky = np.zeros((nb, 1), np.single), np.zeros((nb, 1), np.single)
        pp, ampl = np.zeros((nb, 1), np.single), np.zeros((nb, 1), np.single)
        for i in range(nb):
            ckx[i], cky[i], pp[i], ampl[i] = self._refine(spc[0], spc[i + 1], kx[i], ky[i])
        rf, post = self._filters(ckx, cky, pp, ampl, M)
        return GpuCalibration(self, ckx, cky, pp, ampl, phi, M, rf, self.pre, post)

    def _filters(self, ckx, cky, pp, ampl, M):
        torch, nb = self.torch, self.nb
        ph = self.ph
        # reconstruction factors: M[0, i].real + sum_j Re(outer(exp(1j (ph cky yy + p)) M[j+1, i] 4 / ampl, exp(1j ph ckx xx)))
        vy = [torch.exp(1j * (np.single(ph * cky[j]).item() * self.yy_f + np.single(pp[j]).item()).to(torch.float32))
              for j in range(nb)]
        vx = [torch.exp(1j * (np.single(ph * ckx[j]).item() * self.xx_f).to(torch.float32)) for j in range(nb)]
        rf = []
        for i in range(self.ns):
            acc = torch.zeros((2 * self.Ny, 2 * self.Nx), dtype=torch.float64, device=self.dev)
            for j in range(nb):
                cyj = vy[j].to(torch.complex128) * complex(M[j + 1, i] * 4 / np.float64(ampl[j, 0]))
                cxj = vx[j].to(torch.complex128)
                acc += torch.outer(cyj.real, cxj.real) - torch.outer(cyj.imag, cxj.imag)
            rf.append((M[0, i].real + acc).to(torch.float32))
        rf = torch.stack(rf)
        # Wiener filter
        wf = torch.zeros((2 * self.Ny, 2 * self.Nx), dtype=torch.float32, device=self.dev)
        mtot = torch.zeros_like(wf, dtype=torch.bool)
        th = self.th
        inv = np.geterr()["invalid"]
        kmaxth = 2
        for i in range(nb):
            for sgn in (-1, 1):
                krbig = torch.sqrt((self.kxbig + sgn * float(ckx[i, 0])) ** 2 + (self.kybig + sgn * float(cky[i, 0])) ** 2)
                mask = krbig < 2
                mtot |= mask
                k = krbig[mask]
                wf[mask] = wf[mask] + (self._tf(k) ** 2) * self._att(k)
            np.seterr(invalid="ignore")
            a, b = ckx[i], cky[i]
            kmaxth = np.fmax(kmaxth, np.fmax(a * np.cos(th) + b * np.sin(th) +
                                              np.sqrt(4 - (a * np.sin(th)) ** 2 - (b * np.cos(th)) ** 2 + a * b * np.sin(2 * th)),
                                              - a * np.cos(th) - b * np.sin(th) +
                                              np.sqrt(4 - (a * np.sin(th)) ** 2 - (b * np.cos(th)) ** 2 + a * b * np.sin(2 * th))))
            np.seterr(invalid=inv)
        mtot |= self.mask0
        wf[self.mask0] = wf[self.mask0] + self.center
        # np.interp(arctan2(kybig, kxbig), th, kmaxth, period=2 pi).astype(single)
        xp = np.asarray(th, dtype=np.float64) % (2 * pi)
        fp = np.asarray(kmaxth, dtype=np.float64)
        asort = np.argsort(xp)
        xp, fp = xp[asort], fp[asort]
        xp = np.concatenate((xp[-1:] - 2 * pi, xp, xp[0:1] + 2 * pi))
        fp = np.concatenate((fp[-1:], fp, fp[0:1]))
        xpt, fpt = torch.as_tensor(xp, device=self.dev), torch.as_tensor(fp, device=self.dev)
        x = self.theta_mod
        j = (torch.searchsorted(xpt, x, right=True) - 1).clamp(0, len(xp) - 2)
        x0, x1, f0, f1 = xpt[j], xpt[j + 1], fpt[j], fpt[j + 1]
        slope = (f1 - f0) / (x1 - x0)
        kmax = torch.where(x1 == x0, f0, slope * (x - x0) + f0).to(torch.float32)
        mt = mtot.to(torch.float32)
        wfin = mt * self._tf(1.99 * self.krbig0 * mt / kmax) / (wf * mt + np.float32(self.w2))
        return rf, torch.fft.fftshift(wfin)
