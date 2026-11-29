"""Anchor and diagnosis for crossscope_biotisr.py (12 dB gap, BioSR networks on BioTISR).

A1 the in-domain BioTISR wiener checkpoint, run through the SAME sim-softcond code path, must
   reproduce its banked evaluation records (else the apparatus, not the networks, made the gap).
A2 every method also scored by fit-PSNR (per-image least-squares gain and offset onto the
   target), to separate a global intensity mapping from structural failure.
A3 a contact sheet (GT, in-domain, BioSR zero-shot, Wiener, widefield) for eyes.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from simsoftcond.infer import reconstruct
from simsoftcond.model import UNetSR, load_weights
from simsoftcond.physics import normalize

PX = 0.061176471


def fit_psnr(p, t):
    a = np.vstack([p.ravel(), np.ones(p.size)]).T
    c, *_ = np.linalg.lstsq(a, t.ravel(), rcond=None)
    q = c[0] * p + c[1]
    return float(-10 * np.log10(np.mean((q - t) ** 2))), float(c[0]), float(c[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ds2", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.bundle)
    import metrics as M
    import mrcfile
    os.makedirs(a.out, exist_ok=True)

    def rd(p):
        with mrcfile.open(p, permissive=True) as m:
            return np.array(m.data, dtype=np.float32)

    dev = "cuda"
    bnet, bmeta = load_weights(a.weights, device=dev)
    inet = UNetSR(in_ch=10, base=128, scale=2)
    inet.load_state_dict(torch.load(os.path.join(a.ds2, "kit", "bundle", "checkpoints",
                                                 "final_BioTISR-CCPs_wiener_a-unet_w2.pt"), map_location="cpu"))
    inet = inet.eval().to(dev)
    imeta = dict(bmeta, name="biotisr-indomain")
    ev = json.load(open(os.path.join(a.ds2, "kit", "bundle", "results", "BioTISR-CCPs_wiener_a-unet_w2.eval.json")))
    banked = {(r["cell"], r["level"]): r["psnr"] for r in ev["records"]}
    split = json.load(open(os.path.join(a.ds2, "kit", "split.json")))
    data = os.path.join(a.ds2, "data", "BioTISR-CCPs")
    rows, sheet = [], None
    for c in split["test_cells"]:
        pc = f"{c}_t01"
        gt = normalize(rd(os.path.join(data, pc, "SIM_gt.mrc"))).astype(np.float32)
        for lv in (1, 2, 3):
            raw = rd(os.path.join(data, pc, f"RawSIMData_level_{lv:02d}.mrc"))
            ri = reconstruct(raw, inet, imeta, tta=8, device=dev, physics=dict(pixel_size_um=PX))
            rb = reconstruct(raw, bnet, bmeta, tta=8, device=dev, physics=dict(pixel_size_um=PX))
            wf = np.kron(normalize(raw).mean(0), np.ones((2, 2))).astype(np.float32)
            row = dict(cell=pc, level=lv, indomain_psnr=M.panel(ri["sr"], gt)["psnr"], banked=banked[(pc, lv)])
            for k, img in (("indomain", ri["sr"]), ("biosr", rb["sr"]), ("wiener", rb["wiener"]), ("widefield", wf)):
                fp, g, o = fit_psnr(img, gt)
                row[f"{k}_raw"] = float(M.psnr(img.astype(np.float64), gt.astype(np.float64)))
                row[f"{k}_fit"], row[f"{k}_gain"], row[f"{k}_offset"] = fp, g, o
                row[f"{k}_mean"] = float(img.mean())
            row["gt_mean"] = float(gt.mean())
            rows.append(row)
            if sheet is None and lv == 3:
                h, w = gt.shape
                s = np.s_[h // 2 - 128:h // 2 + 128, w // 2 - 128:w // 2 + 128]
                sheet = np.concatenate([gt[s], ri["sr"][s], rb["sr"][s], rb["wiener"][s], wf[s]], 1)
                np.save(os.path.join(a.out, "sheet.npy"), sheet)
            print(f"{pc} L{lv}: in-domain {row['indomain_psnr']:.3f} (banked {row['banked']:.3f}) | raw/fit PSNR "
                  f"BioSR {row['biosr_raw']:.2f}/{row['biosr_fit']:.2f} wiener {row['wiener_raw']:.2f}/{row['wiener_fit']:.2f} "
                  f"widefield {row['widefield_raw']:.2f}/{row['widefield_fit']:.2f} in-domain fit {row['indomain_fit']:.2f} | "
                  f"means gt {row['gt_mean']:.3f} biosr {row['biosr_mean']:.3f} indomain {row['indomain_mean']:.3f}", flush=True)
    d = np.array([r["indomain_psnr"] - r["banked"] for r in rows])
    print(f"A1 anchor: in-domain via sim-softcond minus banked, max |d| {np.abs(d).max():.4f} dB over {len(rows)} -> "
          f"{'PASS' if np.abs(d).max() < 0.01 else 'FAIL'}")
    for k in ("indomain", "biosr", "wiener", "widefield"):
        print(f"A2 {k:<10} raw {np.mean([r[k + '_raw'] for r in rows]):.3f}  fit {np.mean([r[k + '_fit'] for r in rows]):.3f} dB")
    json.dump(rows, open(os.path.join(a.out, "anchor.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
