"""sim-softcond command line.

  sim-softcond recon RAW.tif --weights W.pt [-o OUT] [--tta 8] [--device auto]
                    [--reuse-calibration] [--save-calibration CAL.json] [--load-calibration CAL.json]
  sim-softcond calibrate PAIRS_DIR --weights W.pt -o NEW.pt [--steps 1000] [--pixel-size UM]
  sim-softcond info W.pt
  sim-softcond selftest [--weights W.pt]
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


STRUCTURES = ("CCPs", "Microtubules", "F-actin", "ER")


def _weight_names(w):
    """File names a short name stands for: 'CCPs' -> biosr-CCPs-unet-w2.pt, 'CCPs-b16' -> biosr-CCPs-unet-w2-b16.pt,
    'F-actin-b16-robust' -> biosr-F-actin-unet-w2-b16-robust.pt (structure names may contain a hyphen)."""
    names = [w, f"{w}.pt"]
    for s in STRUCTURES:
        if w == s:
            names.append(f"biosr-{s}-unet-w2.pt")
        elif w.startswith(s + "-"):
            names.append(f"biosr-{s}-unet-w2-{w[len(s) + 1:]}.pt")
    return names


def _resolve_weights(w):
    """A path, or a short name looked up in $SIMSOFTCOND_WEIGHTS (e.g. 'CCPs', 'CCPs-b16', 'CCPs-b16-robust')."""
    if os.path.exists(w):
        return w
    root = os.environ.get("SIMSOFTCOND_WEIGHTS", "")
    for name in _weight_names(w):
        cand = os.path.join(root, name)
        if root and os.path.exists(cand):
            return cand
    raise SystemExit(f"weights {w!r} not found (give a path, or set SIMSOFTCOND_WEIGHTS to the folder that holds "
                     "biosr-<structure>-unet-w2[-b16][-robust].pt and use <structure>[-b16][-robust])")


def cmd_recon(a):
    from .infer import reconstruct
    from .io import read_any, split_acquisitions, write_tiff
    from .model import load_weights
    dev = _device(a.device)
    model, meta = load_weights(_resolve_weights(a.weights), device=dev)
    phys = meta["physics"]
    nfr = phys["angles"] * phys["phases"]
    acqs = split_acquisitions(read_any(a.input), frames=nfr, order=a.order,
                              angles=phys["angles"], phases=phys["phases"])
    out = a.output or os.path.splitext(a.input)[0] + "_softcond"
    override = dict(pixel_size_um=a.pixel_size, wavelength_um=a.wavelength, na=a.na)
    px = a.pixel_size or phys["pixel_size_um"]
    if a.pixel_size and abs(a.pixel_size - phys["pixel_size_um"]) / phys["pixel_size_um"] > 0.05:
        print(f"WARNING: pixel size {a.pixel_size} um differs from the training data "
              f"({phys['pixel_size_um']} um): the network sees a different sampling than it learned",
              file=sys.stderr)
    phys = dict(phys)
    phys.update({k: v for k, v in override.items() if v is not None})
    pargs = dict(pixel_size_um=phys["pixel_size_um"], na=phys["na"], n_immersion=phys["n"],
                 wavelength_um=phys["wavelength_um"], angles=phys["angles"], phases=phys["phases"])
    from .physics import calibrated_processor, calibration_state, normalize
    proc, cal_mode, state = None, "every acquisition calibrated on its own frames", None
    if a.load_calibration:
        state = json.load(open(a.load_calibration))
        if list(state.get("shape", [])) != [int(acqs.shape[2]), int(acqs.shape[3])]:
            raise SystemExit(f"calibration {a.load_calibration} is for frames {state.get('shape')}, these are "
                             f"{acqs.shape[2]}x{acqs.shape[3]}")
        for k in ("pixel_size_um", "na", "wavelength_um"):
            if abs(state["physics"][k] - phys[k]) > 1e-6 * max(1.0, abs(phys[k])):
                print(f"WARNING: calibration {a.load_calibration} was made with {k} {state['physics'][k]}, "
                      f"this run uses {phys[k]}", file=sys.stderr)
        proc = calibrated_processor(normalize(acqs[0]).astype(np.float32), state=state, **pargs)
        cal_mode = f"loaded from {a.load_calibration} ({state.get('source', '')})"
    elif a.reuse_calibration or a.save_calibration:
        k = brightest_acquisition(acqs) if a.calibrate_on == "brightest" else min(max(int(a.calibrate_on), 0), len(acqs) - 1)
        proc = calibrated_processor(normalize(acqs[k]).astype(np.float32), **pargs)
        state = calibration_state(proc, phys, source=f"{os.path.basename(a.input)} acquisition {k}")
        if a.save_calibration:
            with open(a.save_calibration, "w") as fh:
                json.dump(state, fh, indent=1)
            print(f"wrote calibration {a.save_calibration} (from acquisition {k})")
        cal_mode = f"calibrated once on acquisition {k}, reused for all {len(acqs)}"
        if not a.reuse_calibration:
            proc, cal_mode = None, "every acquisition calibrated on its own frames"
    if proc is not None:
        proc._softcond_report = state["report"]
    elif str(dev).startswith("cuda") and a.gpu_calibration in ("auto", "on"):
        cal_mode += ", on the GPU"
    res = {k: [] for k in ("sr", "wiener", "tta_std", "departure")}
    calibs, warns, times = [], [], []
    t0 = time.time()
    for i, st in enumerate(acqs):
        t1 = time.time()
        r = reconstruct(st, model, meta, tta=a.tta, device=dev, physics=override, calibration=proc,
                        gpu_wiener={"auto": "auto", "on": True, "off": False}[a.gpu_wiener], diagnostics=not a.no_diagnostics,
                        gpu_calibration=a.gpu_calibration)
        times.append(time.time() - t1)
        for k in res:
            res[k].append(r[k])
        if proc is None or i == 0:
            calibs.append(r["calibration"])
            for w in r["calibration"]["warnings"]:
                msg = f"acquisition {i}: {w}" if proc is None else f"calibration ({cal_mode}): {w}"
                warns.append(msg)
                print(f"WARNING {msg}", file=sys.stderr)
    squeeze = len(acqs) == 1
    for k, v in res.items():
        if k != "sr" and a.no_diagnostics:
            continue
        arr = v[0] if squeeze else np.stack(v)
        write_tiff(f"{out}_{k}.tif", arr, pixel_size_um=px / 2)
    steady = times[1:] if len(times) > 1 else times
    with open(f"{out}_calibration.json", "w") as fh:
        json.dump(dict(weights=meta["name"], structure=meta["structure"], tta=a.tta, device=dev,
                       calibration_mode=cal_mode, physics=phys, warnings=warns,
                       ms_per_acquisition=dict(first=1000 * times[0], median_after_first=1000 * float(np.median(steady))),
                       acquisitions=calibs), fh, indent=1)
    with open(f"{out}_warnings.txt", "w") as fh:
        fh.write("\n".join(warns) + ("\n" if warns else ""))
    print(f"{len(acqs)} acquisition(s), {acqs.shape[2]}x{acqs.shape[3]} -> "
          f"{2 * acqs.shape[2]}x{2 * acqs.shape[3]}, model {meta['name']}, TTA {a.tta}, {dev}, "
          f"{time.time() - t0:.1f} s, {1000 * float(np.median(steady)):.0f} ms per acquisition after the first, "
          f"calibration: {cal_mode}")
    print(f"wrote {out}_sr.tif" + ("" if a.no_diagnostics else
          f", {out}_wiener.tif, {out}_tta_std.tif, {out}_departure.tif") + f", {out}_calibration.json, {out}_warnings.txt")
    if warns:
        print(f"{len(warns)} calibration warning(s), see {out}_warnings.txt")


def cmd_calibrate(a):
    """Fine-tune on a folder of pairs: <field>_ref.tif (high-SNR reference reconstruction, 2H x 2W) and one
    or more <field>_raw*.tif (raw stacks of the same field at working signal, 9 frames or T x 9)."""
    import glob
    from .adapt import calibrated_meta, finetune, prepare_pair, save_weights
    from .io import read_any, split_acquisitions
    from .model import load_weights
    dev = _device(a.device)
    model, meta = load_weights(_resolve_weights(a.weights), device="cpu")
    phys = dict(meta["physics"])
    override = dict(pixel_size_um=a.pixel_size, wavelength_um=a.wavelength, na=a.na)
    refs = sorted(glob.glob(os.path.join(a.pairs, "*_ref.tif")) + glob.glob(os.path.join(a.pairs, "*_ref.tiff")))
    if not refs:
        raise SystemExit(f"no <field>_ref.tif in {a.pairs}")
    pairs, fields = [], 0
    for rp in refs:
        field = os.path.basename(rp).rsplit("_ref.", 1)[0]
        raws = sorted(f for f in glob.glob(os.path.join(a.pairs, f"{field}_raw*")) if f.lower().endswith((".tif", ".tiff")))
        if not raws:
            print(f"WARNING: {field}: reference without raw stacks, skipped", file=sys.stderr)
            continue
        ref = read_any(rp)
        fields += 1
        for f in raws:
            for st in split_acquisitions(read_any(f), frames=phys["angles"] * phys["phases"], order=a.order,
                                         angles=phys["angles"], phases=phys["phases"]):
                pairs.append(prepare_pair(st, ref, meta, physics=override))
    print(f"{fields} field(s), {len(pairs)} raw stack(s), fine-tuning {a.steps} steps on {dev}")
    t0 = time.time()
    net, hist, _ = finetune(model, pairs, steps=a.steps, lr=a.lr, device=dev, seed=a.seed,
                            log=(lambda s: print(s)) if a.verbose else None)
    name = a.name or f"{meta['name']}-cal-{os.path.basename(os.path.normpath(a.pairs))}"
    m2 = calibrated_meta(meta, net, name, fields, len(pairs), physics=override, steps=a.steps, lr=a.lr, seed=a.seed,
                         loss_first=hist[0][1], loss_last=hist[-1][1])
    save_weights(a.output, net, m2)
    load_weights(a.output)                     # verifies the saved file and its tensor hash
    print(f"loss {hist[0][1]:.5f} -> {hist[-1][1]:.5f}, {time.time() - t0:.0f} s, wrote {a.output} ({name})")


def cmd_info(a):
    from .model import load_weights
    _, meta = load_weights(_resolve_weights(a.weights))
    print(json.dumps(meta, indent=1, default=str))


def cmd_selftest(a):
    """Install check that needs no data: simulate a SIM acquisition with a known pattern,
    check the calibration finds it, and run the network path end to end."""
    import torch
    from .infer import reconstruct
    from .model import UNetSR, WEIGHTS_FORMAT, load_weights, tensor_sha256
    from .physics import RAW_PX_UM, TRAIN_LAM_UM, TRAIN_N, TRAIN_NA
    from .simulate import make_object, simulate_sim
    n = 128
    obj = make_object(2 * n, seed=1)
    raw, truth = simulate_sim(obj, seed=1)
    if a.weights:
        model, meta = load_weights(_resolve_weights(a.weights), device=_device(a.device))
    else:
        torch.manual_seed(0)
        model = UNetSR(in_ch=10, base=16, scale=2).eval()
        meta = dict(format=WEIGHTS_FORMAT, name="random-init-base16", structure="none", arch="unet",
                    in_ch=10, base=16, scale=2, tensor_sha256=tensor_sha256(model.state_dict()),
                    physics=dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N,
                                 wavelength_um=TRAIN_LAM_UM, angles=3, phases=3))
    r = reconstruct(raw, model, meta, tta=2, device=_device(a.device))
    fs = sorted(x["carrier_cyc_per_um"] for x in r["calibration"]["angles"])
    angs = sorted(x["angle_deg"] % 180 for x in r["calibration"]["angles"])
    f_err = max(abs(f - truth["carrier_cyc_per_um"]) / truth["carrier_cyc_per_um"] for f in fs)
    a_err = max(min(abs(x - t) % 180, 180 - abs(x - t) % 180) for x, t in
                zip(angs, sorted(t % 180 for t in truth["angles_deg"])))
    ok_cal = f_err < 0.02 and a_err < 1.0
    ok_shape = r["sr"].shape == (2 * n, 2 * n) and np.isfinite(r["sr"]).all()
    print(f"calibration: carrier {', '.join(f'{f:.3f}' for f in fs)} cyc/um (true "
          f"{truth['carrier_cyc_per_um']:.3f}, max error {100 * f_err:.2f} %), angles "
          f"{', '.join(f'{x:.1f}' for x in angs)} deg (max error {a_err:.2f} deg) -> "
          f"{'PASS' if ok_cal else 'FAIL'}")
    print(f"network path: output {r['sr'].shape}, finite {bool(np.isfinite(r['sr']).all())}, "
          f"model {meta['name']} -> {'PASS' if ok_shape else 'FAIL'}")
    print("SELFTEST", "PASS" if (ok_cal and ok_shape) else "FAIL")
    return 0 if (ok_cal and ok_shape) else 1


def brightest_acquisition(acqs):
    """Index of the acquisition with the most signal above background (mean minus the 1st percentile of its frames).
    A calibration estimated there is the most reliable one to reuse across a time-lapse."""
    sig = [float(np.mean(x) - np.percentile(x, 1)) for x in acqs]
    return int(np.argmax(sig))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sim-softcond", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recon", help="reconstruct raw SIM stack(s)")
    r.add_argument("input", help="raw stack: .tif/.tiff/.mrc/.npy, (9,H,W) or (T,9,H,W) or (T*9,H,W)")
    r.add_argument("--weights", "-w", required=True,
                   help="weights file, or a structure name with $SIMSOFTCOND_WEIGHTS set")
    r.add_argument("-o", "--output", help="output prefix (default: <input>_softcond)")
    r.add_argument("--tta", type=int, default=8, help="flip/rotation averages, 1 to 8 (default 8)")
    r.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1 ...")
    r.add_argument("--order", default="angle-major", choices=("angle-major", "phase-major"))
    r.add_argument("--pixel-size", type=float, help="raw camera pixel at the sample, um (default: training value)")
    r.add_argument("--wavelength", type=float, help="Wiener calibration wavelength, um (default: training value)")
    r.add_argument("--na", type=float, help="objective NA for the Wiener step (default: training value)")
    r.add_argument("--no-diagnostics", action="store_true", help="write only the reconstruction")
    r.add_argument("--reuse-calibration", action="store_true",
                   help="time-lapse: calibrate the Wiener step once (on --calibrate-on) and reuse it for every acquisition")
    r.add_argument("--calibrate-on", default="brightest",
                   help="acquisition the calibration is taken from: 'brightest' (default, highest signal above background) "
                        "or an index. Measured on BioTISR: a calibration from the brightest acquisition reused on dim ones beats "
                        "calibrating each dim one on its own frames, one from the dimmest is worse")
    r.add_argument("--save-calibration", metavar="CAL.json", help="write the calibration (carrier, phases, modulation) to a file")
    r.add_argument("--load-calibration", metavar="CAL.json", help="reuse a saved calibration for every acquisition")
    r.add_argument("--gpu-calibration", default="auto", choices=("auto", "on", "off"),
                   help="calibrate each acquisition on the GPU (CUDA only, a port of the CPU calibration, same estimates "
                        "within float rounding): about 1 s per acquisition on a CPU becomes tens of ms")
    r.add_argument("--gpu-wiener", default="auto", choices=("auto", "on", "off"),
                   help="with a reused calibration on CUDA, run the Wiener step on the GPU (auto: yes)")
    r.set_defaults(fn=cmd_recon)
    c = sub.add_parser("calibrate", help="fine-tune to a new microscope from a few high-SNR reference fields")
    c.add_argument("pairs", help="folder with <field>_ref.tif and <field>_raw*.tif")
    c.add_argument("--weights", "-w", required=True)
    c.add_argument("-o", "--output", required=True, help="new weights file (.pt)")
    c.add_argument("--steps", type=int, default=1000)
    c.add_argument("--lr", type=float, default=5e-5)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--name", help="name stored in the new weights (default: <base>-cal-<folder>)")
    c.add_argument("--device", default="auto")
    c.add_argument("--order", default="angle-major", choices=("angle-major", "phase-major"))
    c.add_argument("--pixel-size", type=float, help="raw camera pixel at the sample, um")
    c.add_argument("--wavelength", type=float)
    c.add_argument("--na", type=float)
    c.add_argument("--verbose", action="store_true")
    c.set_defaults(fn=cmd_calibrate)
    i = sub.add_parser("info", help="print a weights file's metadata")
    i.add_argument("weights")
    i.set_defaults(fn=cmd_info)
    s = sub.add_parser("selftest", help="check the install on a simulated acquisition")
    s.add_argument("--weights", "-w", default=None)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    rc = a.fn(a)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
