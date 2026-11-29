"""Export the published BioSR U-Net w2 checkpoints (seed 0, base 128, wiener arm) into
sim-softcond weights files. Run on the HPC with the training bundle present.

    python export_weights.py --bundle <simarch/bundle> --out <dir>

Each file carries the state_dict, the tensor hash (must equal the training run's
final_state_hash, checked here), the acquisition constants, and the banked held-out
evaluation of that exact checkpoint (TTA 8) next to its sham partner."""
import argparse
import hashlib
import json
import os

import numpy as np
import torch

STRUCTURES = ("CCPs", "ER", "F-actin", "Microtubules")


def tensor_sha256(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="_a-unet_w2")
    ap.add_argument("--name-suffix", default="", help="e.g. -b16 for the 0.49M network")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for s in STRUCTURES:
        tag = f"{s}_wiener{a.suffix}"
        cfg = json.load(open(os.path.join(a.bundle, "configs", f"{tag}.json")))
        res = json.load(open(os.path.join(a.bundle, "logs", f"{tag}.result.json")))
        ev = json.load(open(os.path.join(a.bundle, "results", f"{tag}.eval.json")))
        evs = json.load(open(os.path.join(a.bundle, "results", f"{s}_widefield_sham{a.suffix}.eval.json")))
        sd = torch.load(os.path.join(a.bundle, "checkpoints", f"final_{tag}.pt"), map_location="cpu")
        th = tensor_sha256(sd)
        assert th == res["final_state_hash"] == ev["checkpoint_tensor_hash"], f"{tag}: hash chain broken"
        assert cfg["arch"] == "unet" and cfg["in_ch"] == 10 and cfg["condition"] == "wiener"
        name = f"biosr-{s}-unet-w2{a.name_suffix}"
        meta = dict(format="sim-softcond-weights-v1", name=name, structure=s, arch="unet",
                    in_ch=cfg["in_ch"], base=cfg["base"], scale=cfg["scale"], norm=cfg["norm"],
                    train_tag=tag, train_seed=cfg["seed"], config_hash=cfg["config_hash"],
                    tensor_sha256=th,
                    physics=dict(pixel_size_um=0.0626, na=1.40, n=1.515, wavelength_um=0.525,
                                 angles=3, phases=3, frame_order="angle-major"),
                    training=dict(dataset="BioSR (Qiao et al. 2021)", train_cells=cfg["train_cells"],
                                  test_cells=cfg["test_cells"], levels=cfg["levels"], epochs=cfg["epochs"],
                                  loss=cfg["loss"], patch=cfg["patch"]),
                    heldout_eval=dict(tta=ev["tta"], n_records=ev["n_records"],
                                      mean_psnr=float(np.mean([r["psnr"] for r in ev["records"]])),
                                      sham_mean_psnr=float(np.mean([r["psnr"] for r in evs["records"]]))))
        fp = os.path.join(a.out, f"{name}.pt")
        torch.save(dict(meta, state_dict=sd), fp)
        fh = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        rows.append((name, th[:16], fh, meta["heldout_eval"]["mean_psnr"], meta["heldout_eval"]["sham_mean_psnr"]))
        print(f"{name}: tensor {th[:16]} file sha256 {fh[:16]} held-out PSNR {meta['heldout_eval']['mean_psnr']:.3f} "
              f"(sham {meta['heldout_eval']['sham_mean_psnr']:.3f}, n {ev['n_records']})")
    import glob
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as fh:         # every weights file in the folder
        for fp in sorted(glob.glob(os.path.join(a.out, "*.pt"))):
            fh.write(f"{hashlib.sha256(open(fp, 'rb').read()).hexdigest()}  {os.path.basename(fp)}\n")
    print("EXPORT_OK")


if __name__ == "__main__":
    main()
