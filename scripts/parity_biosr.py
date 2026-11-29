"""Parity of sim-softcond with the published evaluation, on held-out BioSR cells.

For each structure: read the raw MRC of held-out cells, convert to a uint16-free float TIFF
the way a user would hand it over, run the sim-softcond CLI on the TIFF, and compare
  (1) the Wiener channel against the banked training cache (same calibration code),
  (2) the per-(cell, level) PSNR and masked PSNR of the output against the banked
      evaluation record of the same checkpoint, scored with the bundle's own metrics.
Run on a GPU node with the sim-softcond venv:
    python parity_biosr.py --bundle B --data D --weights W --cells 2 --out OUT"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True, help="banked wiener_netinput cache dir")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cells", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--structures", default="CCPs,ER,F-actin,Microtubules")
    ap.add_argument("--cli-args", default="", help="extra recon arguments, e.g. '--gpu-calibration on'")
    a = ap.parse_args()
    sys.path.insert(0, a.bundle)
    import metrics as M                     # the bundle's own metric code
    import mrcfile
    import tifffile
    os.makedirs(a.out, exist_ok=True)

    def rd(p):
        with mrcfile.open(p, permissive=True) as m:
            return np.array(m.data, dtype=np.float32)

    def nrm(x):
        lo, hi = np.percentile(x, 0.1), np.percentile(x, 99.9)
        hi = hi if hi > lo else lo + 1.0
        return np.clip((x - lo) / (hi - lo), 0, 1)

    summary = {}
    for s in a.structures.split(","):
        ev = json.load(open(os.path.join(a.bundle, "results", f"{s}_wiener_a-unet_w2.eval.json")))
        rec = {(r["cell"], r["level"]): r for r in ev["records"]}
        cells = ev["test_cells"][:a.cells]
        rows = []
        for c in cells:
            gt = nrm(rd(os.path.join(a.data, s, c, "SIM_gt.mrc"))).astype(np.float32)
            for lv in ev["levels"]:
                raw = rd(os.path.join(a.data, s, c, f"RawSIMData_level_{lv:02d}.mrc"))
                tif = os.path.join(a.out, f"{s}_{c}_L{lv:02d}.tif")
                tifffile.imwrite(tif, raw)
                pre = os.path.join(a.out, f"{s}_{c}_L{lv:02d}")
                t0 = time.time()
                subprocess.run([sys.executable, "-m", "simsoftcond.cli", "recon", tif, "-w",
                                os.path.join(a.weights, f"biosr-{s}-unet-w2.pt"), "-o", pre, "--tta", "8"] + a.cli_args.split(),
                               check=True, capture_output=True)
                dt = time.time() - t0
                sr = tifffile.imread(pre + "_sr.tif")
                wi = tifffile.imread(pre + "_wiener.tif")
                banked = np.load(os.path.join(a.cache, f"{s}_{c}_L{lv:02d}.npy"))
                p = M.panel(sr, gt)
                b = rec[(c, lv)]
                rows.append(dict(cell=c, level=lv, seconds=dt,
                                 wiener_bitwise=bool(np.array_equal(wi, banked)),
                                 wiener_maxabs=float(np.abs(wi.astype(np.float64) - banked).max()),
                                 psnr=p["psnr"], psnr_banked=b["psnr"], d_psnr=p["psnr"] - b["psnr"],
                                 mpsnr=p["masked_psnr"], d_mpsnr=p["masked_psnr"] - b["masked_psnr"]))
                for f in (tif, pre + "_wiener.tif", pre + "_tta_std.tif", pre + "_departure.tif"):
                    os.remove(f)
                r = rows[-1]
                print(f"{s} {c} L{lv}: dPSNR {r['d_psnr']:+.5f} dmPSNR {r['d_mpsnr']:+.5f} wiener bitwise "
                      f"{r['wiener_bitwise']} maxabs {r['wiener_maxabs']:.2e} {dt:.1f} s", flush=True)
        d = np.array([r["d_psnr"] for r in rows])
        summary[s] = dict(n=len(rows), max_abs_dpsnr=float(np.abs(d).max()), mean_dpsnr=float(d.mean()),
                          wiener_bitwise=int(sum(r["wiener_bitwise"] for r in rows)),
                          wiener_maxabs=float(max(r["wiener_maxabs"] for r in rows)),
                          mean_seconds=float(np.mean([r["seconds"] for r in rows])), rows=rows)
        print(f"== {s}: n {len(rows)} max|dPSNR| {summary[s]['max_abs_dpsnr']:.5f} dB, wiener bitwise "
              f"{summary[s]['wiener_bitwise']}/{len(rows)} (max abs {summary[s]['wiener_maxabs']:.2e}), "
              f"{summary[s]['mean_seconds']:.1f} s per acquisition", flush=True)
    summary["_cli_args"] = a.cli_args
    json.dump(summary, open(os.path.join(a.out, "parity.json"), "w"), indent=1)
    worst = max(v["max_abs_dpsnr"] for k, v in summary.items() if not k.startswith("_"))
    print(f"PARITY {'PASS' if worst < 0.01 else 'FAIL'}: worst |dPSNR| {worst:.5f} dB (tolerance 0.01)")


if __name__ == "__main__":
    main()
