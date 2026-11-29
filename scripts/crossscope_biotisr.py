"""Cross-microscope check of sim-softcond: BioSR-trained CCPs networks applied, untouched, to the
held-out BioTISR CCPs cells (TIRF-SIM, another instrument, 61.18 nm raw pixel, 3 x 3 frames).

Prediction recorded before the run (2026-11-28, exploratory tier, I23):
  P1  the BioSR wiener network beats the BioSR sham network on BioTISR by >= +0.5 dB PSNR
      (mean over the 10 real held-out cells, paired), i.e. the physics channel computed on the new
      instrument's own frames carries the network across instruments better than frames alone.
  P2  the BioSR wiener network stays below the in-domain BioTISR wiener network (27.01 dB) by
      1 to 3 dB, and above the in-domain BioTISR sham network (25.83 dB) is NOT expected.
Scoring is the bundle's own metrics.panel PSNR against normalize(SIM_gt), the evaluator of the
in-domain BioTISR pair, averaged inside each real cell over 3 timepoints x 3 levels.

    python crossscope_biotisr.py --bundle B --ds2 DS2ROOT --sham-ckpt P --weights W --out OUT
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

from simsoftcond.infer import tta_predictions
from simsoftcond.model import UNetSR, load_weights
from simsoftcond.infer import reconstruct
from simsoftcond.physics import normalize

PX = 0.061176471


def fit_psnr(p, t):
    """POST-HOC secondary (added 2026-11-28 after the raw-PSNR read and the anchor found a background
    convention gap): PSNR after the per-image least-squares gain and offset onto the target."""
    a = np.vstack([p.ravel(), np.ones(p.size)]).T
    c, *_ = np.linalg.lstsq(a, t.ravel(), rcond=None)
    return float(-10 * np.log10(np.mean((c[0] * p + c[1] - t) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ds2", required=True)
    ap.add_argument("--sham-ckpt", required=True)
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

    split = json.load(open(os.path.join(a.ds2, "kit", "split.json")))
    data = os.path.join(a.ds2, "data", "BioTISR-CCPs")
    dev = "cuda"
    wnet, meta = load_weights(a.weights, device=dev)
    snet = UNetSR(in_ch=10, base=128, scale=2)
    snet.load_state_dict(torch.load(a.sham_ckpt, map_location="cpu"), strict=True)
    snet = snet.eval().to(dev).to(memory_format=torch.channels_last)
    ind = {}
    for cond in ("wiener", "widefield_sham"):
        ev = json.load(open(os.path.join(a.ds2, "kit", "bundle", "results", f"BioTISR-CCPs_{cond}_a-unet_w2.eval.json")))
        for r in ev["records"]:
            ind.setdefault(cond, {}).setdefault(r["cell"].rsplit("_t", 1)[0], []).append(r["psnr"])
    rows = []
    t0 = time.time()
    for c in split["test_cells"]:
        for t in (1, 10, 20):
            pc = f"{c}_t{t:02d}"
            gt = normalize(rd(os.path.join(data, pc, "SIM_gt.mrc"))).astype(np.float32)
            for lv in (1, 2, 3):
                raw = rd(os.path.join(data, pc, f"RawSIMData_level_{lv:02d}.mrc"))
                r = reconstruct(raw, wnet, meta, tta=8, device=dev, physics=dict(pixel_size_um=PX))
                xs = np.concatenate([r["input"][:9], r["input"][:9].mean(0, keepdims=True)], 0)
                with torch.no_grad():
                    ps = tta_predictions(snet, torch.from_numpy(xs)[None].to(dev).contiguous(
                        memory_format=torch.channels_last), n=8)
                sham = np.clip(ps.mean(0), 0, 1)
                rows.append(dict(cell=c, t=t, level=lv,
                                 wiener_net=M.panel(r["sr"], gt)["psnr"], sham_net=M.panel(sham, gt)["psnr"],
                                 wiener_only=M.panel(r["wiener"], gt)["psnr"],
                                 wiener_net_fit=fit_psnr(r["sr"], gt), sham_net_fit=fit_psnr(sham, gt),
                                 wiener_only_fit=fit_psnr(r["wiener"], gt),
                                 modulation_min=min(x["modulation"] for x in r["calibration"]["angles"])))
        print(f"{c}: {len(rows)} records, {time.time() - t0:.0f} s", flush=True)
    cells = split["test_cells"]
    per = {k: np.array([np.mean([r[k] for r in rows if r["cell"] == c]) for c in cells])
           for k in ("wiener_net", "sham_net", "wiener_only", "wiener_net_fit", "sham_net_fit", "wiener_only_fit")}
    ind_w = np.array([np.mean(ind["wiener"][c]) for c in cells])
    ind_s = np.array([np.mean(ind["widefield_sham"][c]) for c in cells])
    d = per["wiener_net"] - per["sham_net"]
    tt = stats.ttest_rel(per["wiener_net"], per["sham_net"])
    out = dict(cells=cells, per_cell={k: v.tolist() for k, v in per.items()}, indomain_wiener=ind_w.tolist(),
               indomain_sham=ind_s.tolist(), rows=rows,
               transfer_delta=dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), t=float(tt.statistic),
                                   p=float(tt.pvalue), improved=int((d > 0).sum())))
    json.dump(out, open(os.path.join(a.out, "crossscope_biotisr.json"), "w"), indent=1)
    print(f"BioTISR CCPs held-out, mean PSNR over {len(cells)} real cells (3 timepoints x 3 levels each):")
    print(f"  BioSR wiener network (sim-softcond, zero-shot)  {per['wiener_net'].mean():.3f} dB")
    print(f"  BioSR sham network (zero-shot)                  {per['sham_net'].mean():.3f} dB")
    print(f"  Wiener image alone                              {per['wiener_only'].mean():.3f} dB")
    print(f"  in-domain BioTISR wiener network                {ind_w.mean():.3f} dB")
    print(f"  in-domain BioTISR sham network                  {ind_s.mean():.3f} dB")
    print(f"P1 transfer gain wiener - sham: {d.mean():+.3f} dB (sd {d.std(ddof=1):.3f}, paired t {tt.statistic:.2f}, "
          f"p {tt.pvalue:.3g}, {int((d > 0).sum())}/{len(cells)} cells) -> {'HOLDS' if d.mean() >= 0.5 else 'DOES NOT HOLD'}")
    gap = ind_w.mean() - per["wiener_net"].mean()
    print(f"P2 in-domain wiener minus zero-shot wiener: {gap:+.3f} dB -> {'HOLDS' if 1 <= gap <= 3 else 'DOES NOT HOLD'}")
    df = per["wiener_net_fit"] - per["sham_net_fit"]
    tf = stats.ttest_rel(per["wiener_net_fit"], per["sham_net_fit"])
    out["transfer_delta_fit_posthoc"] = dict(mean=float(df.mean()), sd=float(df.std(ddof=1)), t=float(tf.statistic),
                                             p=float(tf.pvalue), improved=int((df > 0).sum()))
    json.dump(out, open(os.path.join(a.out, "crossscope_biotisr.json"), "w"), indent=1)
    print(f"POST-HOC fit-PSNR: wiener net {per['wiener_net_fit'].mean():.3f}, sham net {per['sham_net_fit'].mean():.3f}, "
          f"Wiener alone {per['wiener_only_fit'].mean():.3f} dB; wiener - sham {df.mean():+.3f} dB (sd {df.std(ddof=1):.3f}, "
          f"p {tf.pvalue:.3g}, {int((df > 0).sum())}/{len(cells)} cells)")


if __name__ == "__main__":
    main()
