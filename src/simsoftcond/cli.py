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

from . import __version__


def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


STRUCTURES = ("CCPs", "Microtubules", "F-actin", "ER")
IMAGE_RESULTS = ("sr", "wiener", "tta_std", "departure")


class UserError(Exception):
    """A problem with the input or the options: printed as one line, no traceback."""


def _index(s):
    try:
        return int(s)
    except ValueError:
        raise UserError(f"--calibrate-on takes 'brightest' or an acquisition index, got {s!r}") from None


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
    raise UserError(f"weights {w!r} not found (give a path, or set SIMSOFTCOND_WEIGHTS to the folder that holds "
                    "biosr-<structure>-unet-w2[-b16][-robust].pt and use <structure>[-b16][-robust])")


def cmd_recon(a):
    from .infer import reconstruct
    from .io import open_tiff_series, read_any, split_acquisitions
    from .model import load_weights
    from .physics import calibrate_series, check_frame_shape, merge_physics, processor_from_state
    dev = _device(a.device)
    model, meta = load_weights(_resolve_weights(a.weights), device=dev)
    phys = meta["physics"]
    acqs = split_acquisitions(read_any(a.input), frames=phys["angles"] * phys["phases"], order=a.order,
                              angles=phys["angles"], phases=phys["phases"])
    out = a.output or os.path.splitext(a.input)[0] + "_softcond"
    keys = ("sr",) if a.no_diagnostics else IMAGE_RESULTS
    final = {k: f"{out}_{k}.tif" for k in keys}
    final.update(calibration=f"{out}_calibration.json", warnings=f"{out}_warnings.txt")
    stale = [f"{out}_{k}.tif" for k in IMAGE_RESULTS] + [final["calibration"], final["warnings"]]
    part = {k: v[:-4] + ".partial" + v[-4:] if v.endswith(".tif") else v + ".partial" for k, v in final.items()}
    # nothing this run writes or deletes may be a file it reads (same file by inode where the file system has one,
    # so case-insensitive file systems, symlinks and hard links count too)
    reads = [("input", a.input), ("weights", _resolve_weights(a.weights)), ("--load-calibration", a.load_calibration)]
    writes = stale + list(part.values()) + [p for p in (a.save_calibration, a.error_file) if p]
    for name, path in reads:
        for w in writes:
            if path and _same_file(path, w):
                raise UserError(f"{w} would overwrite or delete the {name} file {path}: choose another -o, "
                                "--save-calibration or --error-file")
    # and the files the user asked for must not be among the results this run replaces or deletes
    for name, path in (("--save-calibration", a.save_calibration), ("--error-file", a.error_file)):
        for w in stale + list(part.values()):
            if path and _same_file(path, w):
                raise UserError(f"{w} would overwrite or delete the {name} file {path}: choose another -o "
                                f"or {name}")
    override = dict(pixel_size_um=a.pixel_size, wavelength_um=a.wavelength, na=a.na)
    if a.pixel_size and abs(a.pixel_size - phys["pixel_size_um"]) / phys["pixel_size_um"] > 0.05:
        print(f"WARNING: pixel size {a.pixel_size} um differs from the training data "
              f"({phys['pixel_size_um']} um): the network sees a different sampling than it learned",
              file=sys.stderr)
    phys = merge_physics(phys, override)
    px = phys["pixel_size_um"]
    proc, cal_mode = None, "every acquisition calibrated on its own frames"
    check_frame_shape(acqs.shape[1:], phys["angles"] * phys["phases"])
    if a.load_calibration:
        with open(a.load_calibration) as fh:
            state = json.load(fh)
        proc = processor_from_state(state, acqs, phys)            # checks the file, needs one usable acquisition
        for k in ("pixel_size_um", "na", "wavelength_um"):
            if abs(float(state["physics"][k]) - phys[k]) > 1e-6 * max(1.0, abs(phys[k])):
                print(f"WARNING: calibration {a.load_calibration} was made with {k} {state['physics'][k]}, "
                      f"this run uses {phys[k]}", file=sys.stderr)
        cal_mode = f"loaded from {a.load_calibration} ({state.get('source', '')})"
    elif a.reuse_calibration or a.save_calibration:
        on = a.calibrate_on if a.calibrate_on == "brightest" else _index(a.calibrate_on)
        proc, state, k = calibrate_series(acqs, phys, on=on, source=os.path.basename(a.input))
        if a.save_calibration:
            with open(a.save_calibration, "w") as fh:
                json.dump(state, fh, indent=1)
            print(f"wrote calibration {a.save_calibration} (from acquisition {k})")
        cal_mode = f"calibrated once on acquisition {k}, reused for all {len(acqs)}"
        if not a.reuse_calibration:
            proc, cal_mode = None, "every acquisition calibrated on its own frames"
    if proc is None and str(dev).startswith("cuda") and a.gpu_calibration in ("auto", "on"):
        cal_mode += ", on the GPU"
    n_acq, h, w = len(acqs), acqs.shape[2], acqs.shape[3]
    # Results are written under .partial names while the run goes (each acquisition as soon as it is done, low
    # memory on long time-lapses) and get their final names only when the whole run succeeded, <out>_sr.tif last.
    # Results an earlier run left under this prefix are removed first, so a failed run never leaves a result that
    # looks complete. A skipped acquisition stays a zero frame so the time axis keeps its length.
    for path in stale:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass                                   # not there, or removed by someone else meanwhile
        except OSError as e:
            if os.path.lexists(path):
                raise UserError(f"cannot remove the earlier result {path} ({e.strerror}): close it or choose "
                                "another -o") from e
            raise UserError(f"cannot write results with the output prefix {out!r} ({e.strerror})") from e
    files = {k: open_tiff_series(part[k], n_acq, (2 * h, 2 * w), px / 2) for k in keys}
    calibs, shared, warns, times, skipped, first_skip, done = [None] * n_acq, None, [], [], [], None, 0
    t0 = time.time()
    ok = False
    try:
        for i, st in enumerate(acqs):
            t1 = time.time()
            try:
                r = reconstruct(st, model, meta, tta=a.tta, device=dev, physics=override, calibration=proc,
                                gpu_wiener={"auto": "auto", "on": True, "off": False}[a.gpu_wiener],
                                diagnostics=not a.no_diagnostics, gpu_calibration=a.gpu_calibration)
            except ValueError as e:                        # blank, NaN, uncalibratable or a non-finite Wiener image
                if n_acq == 1:
                    raise UserError(str(e)) from e
                skipped.append(i)
                first_skip = first_skip or str(e)
                msg = f"acquisition {i}: skipped, written as a zero frame ({e})"
                warns.append(msg)
                print(f"WARNING {msg}", file=sys.stderr)
                continue
            times.append(time.time() - t1)
            for k in keys:
                if n_acq == 1:
                    files[k][:] = r[k]
                else:
                    files[k][i] = r[k]
            done += 1
            if proc is None:
                calibs[i] = r["calibration"]
            elif done == 1:
                shared = r["calibration"]
            if proc is None or done == 1:          # a reused calibration warns once
                for wn in r["calibration"]["warnings"]:
                    msg = f"acquisition {i}: {wn}" if proc is None else f"calibration ({cal_mode}): {wn}"
                    warns.append(msg)
                    print(f"WARNING {msg}", file=sys.stderr)
        if done == 0:
            raise UserError(f"every acquisition was skipped, the first because: {first_skip}")
        steady = times[1:] if len(times) > 1 else times
        with open(part["calibration"], "w") as fh:
            json.dump(dict(weights=meta["name"], structure=meta["structure"], tta=a.tta, device=dev,
                           calibration_mode=cal_mode, physics=phys, warnings=warns, skipped=skipped,
                           ms_per_acquisition=dict(first=1000 * times[0],
                                                   median_after_first=1000 * float(np.median(steady))),
                           # one record per acquisition (null if skipped), or the one shared record when a
                           # calibration is reused (the v0.3 layout)
                           shared_calibration=proc is not None,
                           acquisitions=calibs if proc is None else [shared]), fh, indent=1)
        with open(part["warnings"], "w") as fh:
            fh.write("\n".join(warns) + ("\n" if warns else ""))
        ok = True
    finally:
        for k in keys:
            files[k].flush()
        files.clear()                              # releases the file mappings before any rename (Windows)
        if ok:
            _publish(part, final)
        else:
            for k in ("calibration", "warnings"):
                _remove(part[k])
            if done == 0:
                for k in keys:
                    _remove(part[k])
            else:
                print(f"the {done} finished acquisition(s) are kept in {part['sr']}", file=sys.stderr)
    print(f"{n_acq} acquisition(s){f', {len(skipped)} skipped' if skipped else ''}, {h}x{w} -> {2 * h}x{2 * w}, "
          f"model {meta['name']}, TTA {a.tta}, {dev}, {time.time() - t0:.1f} s, "
          f"{1000 * float(np.median(steady)):.0f} ms per acquisition after the first, calibration: {cal_mode}")
    print("wrote " + ", ".join(final.values()))
    if warns:
        print(f"{len(warns)} warning(s), see {final['warnings']}")


def _publish(part, final):
    """Give every result its final name, <out>_sr.tif last. If a rename fails, the ones already done are moved back,
    so the folder never holds a mix of new and missing results."""
    done, failed = [], None
    try:
        for k in [k for k in final if k != "sr"] + ["sr"]:
            failed = k
            os.replace(part[k], final[k])
            done.append(k)
    except OSError as e:
        stuck = []
        for k in done:
            try:
                os.replace(final[k], part[k])
            except OSError:
                stuck.append(final[k])
        msg = f"could not give {final[failed]} its name ({e.strerror}), the results are kept as .partial files"
        if stuck:
            msg += f", except {', '.join(stuck)}, which could not be moved back"
        raise UserError(msg) from e


def _same_file(a, b):
    """True if the two paths name one file: the same inode when both exist (case-insensitive file systems, links),
    else the same normalised absolute path."""
    try:
        if os.path.exists(a) and os.path.exists(b):
            sa, sb = os.stat(a), os.stat(b)
            if sa.st_ino and sb.st_ino:            # some network and FUSE file systems report no inode (0)
                return os.path.samestat(sa, sb)
    except OSError:
        pass
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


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
    if a.steps < 1:
        raise UserError(f"--steps must be at least 1, got {a.steps}")
    if not os.path.isdir(a.pairs):
        raise UserError(f"no such folder: {a.pairs}")
    pd = glob.escape(a.pairs)
    refs = sorted(glob.glob(os.path.join(pd, "*_ref.tif")) + glob.glob(os.path.join(pd, "*_ref.tiff")))
    if not refs:
        raise UserError(f"no <field>_ref.tif in {a.pairs}")
    pairs, fields = [], 0
    for rp in refs:
        field = os.path.basename(rp).rsplit("_ref.", 1)[0]
        raws = sorted(f for f in glob.glob(os.path.join(pd, f"{glob.escape(field)}_raw*"))
                      if f.lower().endswith((".tif", ".tiff")))
        if not raws:
            print(f"WARNING: {field}: reference without raw stacks, skipped", file=sys.stderr)
            continue
        ref = read_any(rp)
        fields += 1
        for f in raws:
            for st in split_acquisitions(read_any(f), frames=phys["angles"] * phys["phases"], order=a.order,
                                         angles=phys["angles"], phases=phys["phases"]):
                pairs.append(prepare_pair(st, ref, meta, physics=override))
    if not pairs:
        raise UserError(f"no <field>_raw*.tif next to any reference in {a.pairs}")
    print(f"{fields} field(s), {len(pairs)} raw stack(s), fine-tuning {a.steps} steps on {dev}")
    t0 = time.time()
    net, hist, _ = finetune(model, pairs, steps=a.steps, lr=a.lr, device=dev, seed=a.seed,
                            log=(lambda s: print(s)) if a.verbose else None)
    name = a.name or f"{meta['name']}-cal-{os.path.basename(os.path.normpath(a.pairs))}"
    m2 = calibrated_meta(meta, net, name, fields, len(pairs), physics=override, steps=a.steps, lr=a.lr, seed=a.seed,
                         loss_first=hist[0][1], loss_last=hist[-1][1])
    tmp = a.output + ".partial"
    try:
        save_weights(tmp, net, m2)
        load_weights(tmp)                      # verifies the saved file and its tensor hash
    except BaseException:
        _remove(tmp)                           # never leave an unverified weights file behind
        raise
    os.replace(tmp, a.output)                  # only a verified file gets the requested name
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
    dev = _device(a.device)
    if a.weights:
        model, meta = load_weights(_resolve_weights(a.weights), device=dev)
    else:
        torch.manual_seed(0)
        model = UNetSR(in_ch=10, base=16, scale=2).eval().to(dev)
        meta = dict(format=WEIGHTS_FORMAT, name="random-init-base16", structure="none", arch="unet",
                    in_ch=10, base=16, scale=2, tensor_sha256=tensor_sha256(model.state_dict()),
                    physics=dict(pixel_size_um=RAW_PX_UM, na=TRAIN_NA, n=TRAIN_N,
                                 wavelength_um=TRAIN_LAM_UM, angles=3, phases=3))
    r = reconstruct(raw, model, meta, tta=2, device=dev)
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
          f"model {meta['name']}, {dev} -> {'PASS' if ok_shape else 'FAIL'}")
    print("SELFTEST", "PASS" if (ok_cal and ok_shape) else "FAIL")
    return 0 if (ok_cal and ok_shape) else 1


def _error_file_in(argv):
    for i, s in enumerate(argv):
        if s == "--error-file" and i + 1 < len(argv):
            return argv[i + 1]
        if s.startswith("--error-file="):
            return s.split("=", 1)[1]
    return None


class _Parser(argparse.ArgumentParser):
    """argparse that also writes its usage errors to --error-file (FIJI reads that file, not stderr)."""
    error_file = None

    def error(self, message):
        _write_error_file(_Parser.error_file, f"sim-softcond: error: {message}")
        super().error(message)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    _Parser.error_file = _error_file_in(argv)
    ap = _Parser(prog="sim-softcond", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                 allow_abbrev=False)
    ap.add_argument("--version", action="version", version=f"sim-softcond {__version__}")
    ap.add_argument("--debug", action="store_true", help="show the full Python traceback on an error")
    ap.add_argument("--error-file", help=argparse.SUPPRESS)
    common = _Parser(add_help=False, allow_abbrev=False)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show the full Python traceback on an error")
    common.add_argument("--error-file", metavar="PATH", default=argparse.SUPPRESS,
                        help="also write an error message to this file (used by the FIJI macros)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recon", help="reconstruct raw SIM stack(s)", parents=[common], allow_abbrev=False)
    r.add_argument("input", help="raw stack: .tif/.tiff/.mrc/.npy, (9,H,W) or (T,9,H,W) or (T*9,H,W)")
    r.add_argument("--weights", "-w", required=True,
                   help="weights file, or a structure name with $SIMSOFTCOND_WEIGHTS set")
    r.add_argument("-o", "--output", help="output prefix (default: <input>_softcond)")
    r.add_argument("--tta", type=int, default=8, choices=range(1, 9), metavar="1-8",
                   help="flip/rotation averages, 1 to 8 (default 8)")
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
    cg = r.add_mutually_exclusive_group()
    cg.add_argument("--save-calibration", metavar="CAL.json", help="write the calibration (carrier, phases, modulation) to a file")
    cg.add_argument("--load-calibration", metavar="CAL.json", help="reuse a saved calibration for every acquisition")
    r.add_argument("--gpu-calibration", default="auto", choices=("auto", "on", "off"),
                   help="calibrate each acquisition on the GPU (CUDA only, a port of the CPU calibration, same estimates "
                        "within float rounding): about 1 s per acquisition on a CPU becomes tens of ms")
    r.add_argument("--gpu-wiener", default="auto", choices=("auto", "on", "off"),
                   help="with a reused calibration on CUDA, run the Wiener step on the GPU (auto: yes)")
    r.set_defaults(fn=cmd_recon)
    c = sub.add_parser("calibrate", help="fine-tune to a new microscope from a few high-SNR reference fields", parents=[common], allow_abbrev=False)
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
    i = sub.add_parser("info", help="print a weights file's metadata", parents=[common], allow_abbrev=False)
    i.add_argument("weights")
    i.set_defaults(fn=cmd_info)
    s = sub.add_parser("selftest", help="check the install on a simulated acquisition", parents=[common], allow_abbrev=False)
    s.add_argument("--weights", "-w", default=None)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except (UserError, ValueError, OSError) as e:
        if a.debug:
            raise
        return _fail(a, f"sim-softcond: error: {e}", 2)
    except Exception as e:                          # RuntimeError (GPU), MemoryError and anything unexpected
        if a.debug:
            raise
        msg = str(e).splitlines()[0] if str(e) else ""
        hint = " (the GPU ran out of memory: try --tta 1, --device cpu or a smaller crop)" if "out of memory" in msg else ""
        return _fail(a, f"sim-softcond: error: {type(e).__name__}: {msg}{hint}. Run with --debug for the full traceback.", 1)


def _write_error_file(path, msg):
    """Write the error for FIJI. An existing file is replaced only if it looks like an earlier error file (a .txt
    under 64 KB), so a mistyped path can never overwrite data."""
    if path and os.path.exists(path) and not (path.lower().endswith(".txt") and os.path.getsize(path) < 65536):
        return
    if path:
        try:
            with open(path, "w") as fh:
                fh.write(msg + "\n")
        except OSError:
            pass


def _fail(a, msg, rc):
    print(msg, file=sys.stderr)
    _write_error_file(a.error_file, msg)
    return rc


if __name__ == "__main__":
    sys.exit(main())
