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
import re
import sys
import time

import numpy as np

from . import __version__


def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not re.fullmatch(r"cpu|mps|cuda(:\d+)?", name):
        raise UserError(f"--device takes auto, cpu, cuda, cuda:N or mps (Apple GPUs), got {name!r}")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise UserError(f"--device {name}: this PyTorch sees no CUDA GPU (use --device cpu, or install the CUDA "
                        "build pytorch.org lists for your driver)")
    if name == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise UserError("--device mps: this PyTorch has no Apple GPU support here (use --device cpu)")
    return name


STRUCTURES = ("CCPs", "Microtubules", "F-actin", "ER")
IMAGE_RESULTS = ("sr", "wiener", "tta_std", "departure")


class UserError(Exception):
    """A problem with the input or the options: printed as one line, no traceback."""


def _acquisition_index(s, n):
    """--calibrate-on N (acquisitions numbered from 1, as FIJI numbers frames) -> the 0-based index."""
    try:
        k = int(s)
    except ValueError:
        raise UserError(f"--calibrate-on takes 'brightest' or an acquisition number (1 to {n}), got {s!r}") from None
    if not 1 <= k <= n:
        raise UserError(f"--calibrate-on {k}: the series has {n} acquisition(s), numbered 1 to {n}")
    return k - 1


SATURATED_FRACTION = 1e-4
PHASE_DRIFT_WARN_DEG = 45.0       # BioSR without drift: under 32 deg from signal level 2 up (r128)
SHIPPED_WEIGHTS = re.compile(r"biosr-(CCPs|Microtubules|F-actin|ER)-unet-w2(-b16)?(-robust)?\.pt")


def _check_folder(path, what):
    """The folder a result goes to must exist: checked before any work, so a long run never fails at the end."""
    d = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(d):
        state = "is a file, not a folder" if os.path.exists(d) else "does not exist"
        raise UserError(f"the folder for {what} {state}: {os.path.dirname(path) or d} (create it or choose "
                        "another path)")


def _read_calibration(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise UserError(f"{path} is not a sim-softcond calibration file (not JSON text: give the .json file "
                        "--save-calibration wrote)") from None
    except FileNotFoundError:
        raise UserError(f"no such calibration file: {path}") from None
    except IsADirectoryError:
        raise UserError(f"{path} is a folder: give the .json file --save-calibration wrote") from None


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
    if os.path.isdir(w):
        raise UserError(f"{w} is a folder: give a weights file (.pt), or set SIMSOFTCOND_WEIGHTS to that folder "
                        "and give a short name such as CCPs-b16-robust")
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
    from .io import open_tiff_series, read_any, read_pixel_size, split_acquisitions
    from .model import load_weights
    from .physics import (calibrate_series, calibrated_processor, check_frame_shape, fourier_resize, merge_physics,
                          normalize, phase_drift_deg, processor_from_state, processor_kwargs)
    dev = _device(a.device)
    if a.calibrate_on != "brightest" and (a.load_calibration or not (a.reuse_calibration or a.save_calibration)):
        raise UserError("--calibrate-on needs --reuse-calibration or --save-calibration and cannot go with "
                        "--load-calibration (the loaded file already says where its calibration came from)")
    stem = os.path.splitext(os.path.basename(a.input))[0]
    stem = (stem[:-4] if stem.lower().endswith(".ome") else stem) + "_softcond"     # cell.ome.tif -> cell_softcond
    out = a.output or os.path.join(os.path.dirname(a.input), stem)
    if a.output and (a.output.endswith(("/", os.sep) + ((os.altsep,) if os.altsep else ())) or os.path.isdir(a.output)):
        out = os.path.join(a.output, stem)         # -o a folder: <folder>/<input name>_softcond_sr.tif ...
    _check_folder(out, "the results (-o)")
    for opt, path in (("--save-calibration", a.save_calibration), ("--error-file", a.error_file)):
        if path:
            _check_folder(path, opt)
    model, meta = load_weights(_resolve_weights(a.weights), device=dev)
    override = dict(pixel_size_um=a.pixel_size, wavelength_um=a.wavelength, na=a.na, pattern_period_um=a.pattern_period)
    if a.pattern_period is not None and not 0.05 <= a.pattern_period <= 5:
        raise UserError(f"--pattern-period {a.pattern_period} is outside 0.05 to 5 um: give the period at the sample in "
                        "um (for example 0.46)")
    merge_physics(meta["physics"], override)                       # a unit slip stops here, before any work
    phys = meta["physics"]
    acqs = split_acquisitions(read_any(a.input), frames=phys["angles"] * phys["phases"], order=a.order,
                              angles=phys["angles"], phases=phys["phases"])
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
    warns = []                                     # every warning goes to the console and to <out>_warnings.txt

    def warn(msg):
        warns.append(msg)
        print(f"WARNING {msg}", file=sys.stderr)
    # the pixel size: --pixel-size, else the one the input file stores (as the FIJI macro does), else the weights'
    file_px, px_from = read_pixel_size(a.input), "--pixel-size" if a.pixel_size else "the weights file"
    if a.pixel_size and file_px and abs(file_px - a.pixel_size) / a.pixel_size > 0.05:
        warn(f"the input file says {file_px:.5g} um per pixel, --pixel-size gives {a.pixel_size} um (used)")
    elif not a.pixel_size and file_px:
        try:
            merge_physics(phys, dict(override, pixel_size_um=file_px))
            override["pixel_size_um"], px_from = file_px, "the input file"
        except ValueError as e:
            warn(f"the input file's pixel size ({file_px:.5g} um) is not usable, so {phys['pixel_size_um']} um from "
                 f"the weights file is used: {e}. Give --pixel-size")
    deferred = []                                  # warnings printed only when the run succeeds (an error stays one line)
    if not override["pixel_size_um"]:
        deferred.append(f"the input has no pixel size and --pixel-size was not given: {phys['pixel_size_um']} um, the "
                        "training value, is assumed, so the scale of the result is a guess. Give --pixel-size")
        warns.append(deferred[-1])
    px_in = override["pixel_size_um"]
    px_train = phys["pixel_size_um"]
    resample_to = None                             # (H2, W2): the frames at the training sampling for the network
    if px_in and abs(px_in - px_train) / px_train > 0.05:
        if a.no_resample:
            warn(f"pixel size {px_in:.5g} um differs from the training data ({px_train} um) and --no-resample is "
                 "set: the network sees a different sampling than it learned")
        else:
            h0, w0 = acqs.shape[2], acqs.shape[3]
            resample_to = (int(round(h0 * px_in / px_train)), int(round(w0 * px_in / px_train)))
    for k, label in (("na", "NA"), ("wavelength_um", "wavelength")):
        v = override.get(k)
        if v and abs(v - phys[k]) / phys[k] > 0.05:
            warn(f"{label} {v:g} differs from the training data ({phys[k]:g}): the Wiener calibration uses it, read "
                 "its warnings (on BioTISR a 7 to 10 % change of NA or wavelength turned a right calibration wrong)")
    phys = merge_physics(phys, override)
    px = phys["pixel_size_um"]
    n_acq, h, w = len(acqs), acqs.shape[2], acqs.shape[3]
    # Saturated or hot pixels become the 99.9th percentile of the training normalisation and squeeze the real
    # signal into a small part of the range (audit 2026-11-29: 250 hot pixels, 0.1 %, already change the output,
    # 300 make it nearly black). Clean stacks have 1 or 2 pixels at their maximum (16 checked). Checked on the
    # frames as recorded, before any resampling.
    saturated = [None] * n_acq
    for i, st in enumerate(acqs):
        top = st.max()
        n_top = int(np.count_nonzero(st == top))
        if np.isfinite(top) and n_top > SATURATED_FRACTION * st.size and top > st.min():   # not a blank stack
            saturated[i] = (f"acquisition {i + 1}: {n_top} pixels ({100 * n_top / st.size:.2f} %) sit at the maximum "
                            f"{float(top):g}: saturated or hot pixels. They take over the intensity scaling the network "
                            "was trained with: from about 0.1 % hot pixels the reconstruction fails. Lower the exposure "
                            "or correct hot pixels first")
    px_net, phys_report = px, phys                 # the report keeps the recorded optics
    if resample_to is not None:
        px_net = px * h / resample_to[0]
        acqs = np.stack([np.clip(fourier_resize(st, resample_to), 0, None) for st in acqs])
        override["pixel_size_um"] = px_net
        phys = merge_physics(phys, override)
        print(f"pixel size {px:.5g} um: the frames are resampled to {px_net:.5g} um ({h}x{w} -> {resample_to[0]}x"
              f"{resample_to[1]}), the sampling the network was trained on, and the result back to {px / 2:.5g} um")
    proc, cal_mode, state = None, "every acquisition calibrated on its own frames", None
    check_frame_shape(acqs.shape[1:], phys["angles"] * phys["phases"])
    if a.refit_phases and not (a.reuse_calibration or a.load_calibration):
        raise UserError("--refit-phases needs --reuse-calibration or --load-calibration (without them every acquisition "
                        "is calibrated on its own frames anyway)")
    if a.load_calibration:
        state = _read_calibration(a.load_calibration)
        proc = processor_from_state(state, acqs, phys)            # checks the file, needs one usable acquisition
        for k in ("pixel_size_um", "na", "wavelength_um"):
            if abs(float(state["physics"][k]) - phys[k]) > 1e-6 * max(1.0, abs(phys[k])):
                warn(f"calibration {a.load_calibration} was made with {k} {state['physics'][k]}, this run uses "
                     f"{phys[k]}")
        cal_mode = f"loaded from {a.load_calibration} ({state.get('source', '')})"
    elif a.reuse_calibration or a.save_calibration:
        on = a.calibrate_on if a.calibrate_on == "brightest" else _acquisition_index(a.calibrate_on, len(acqs))
        proc, state, k = calibrate_series(acqs, phys, on=on, source=os.path.basename(a.input))
        if a.save_calibration:
            with open(a.save_calibration, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=1)
            print(f"wrote calibration {a.save_calibration} (from acquisition {k + 1})")
        cal_mode = f"calibrated once on acquisition {k + 1}, reused for all {len(acqs)}"
        if not a.reuse_calibration:
            proc, cal_mode = None, "every acquisition calibrated on its own frames"
    if proc is not None and a.refit_phases:
        cal_mode += ", phases measured on every acquisition"
    if proc is None and str(dev).startswith("cuda") and a.gpu_calibration in ("auto", "on"):
        cal_mode += ", on the GPU"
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
    calibs, shared, times, skipped, first_skip, done = [None] * n_acq, None, [], [], None, 0
    repeats = {}                                   # kind of calibration warning -> acquisitions that had it
    strength = [None] * n_acq                      # reused calibration: each acquisition's pattern / the calibration's
    if proc is not None and not getattr(proc, "_softcond_strength_ref", None):
        warn(f"calibration ({cal_mode}) was saved before sim-softcond 0.4.3 and has no pattern strength: acquisitions "
             "are not checked for a missing pattern. Save it again with this version")
    t0 = time.time()
    ok = False
    if a.progress:
        print(f"progress 0/{n_acq}", flush=True)
    try:
        for i, st in enumerate(acqs):
            t1 = time.time()
            if saturated[i]:
                warn(saturated[i])
            cal_i = proc
            if proc is not None and np.isfinite(st).all() and st.max() > st.min():
                stn = normalize(st).astype(np.float32)
                if a.refit_phases:                 # the saved carrier and modulation, this acquisition's phases
                    try:
                        cal_i = calibrated_processor(stn, state=state, refit_phases=True, **processor_kwargs(phys))
                        cal_i._softcond_strength_ref = getattr(proc, "_softcond_strength_ref", None)
                        cal_i._softcond_report = getattr(proc, "_softcond_report", None)
                    except ValueError:
                        cal_i = proc
                else:
                    # measured on BioSR without drift: under 32 deg from signal level 2 up (r128, 2026-12-08)
                    drift = phase_drift_deg(proc, stn)
                    if drift is not None and drift > PHASE_DRIFT_WARN_DEG:
                        warn(f"acquisition {i + 1}: the pattern phase moved {drift:.0f} deg from the calibration "
                             "acquisition, so the reused phases are off: use --refit-phases")
            try:
                r = reconstruct(st, model, meta, tta=a.tta, device=dev, physics=override, calibration=cal_i,
                                gpu_wiener={"auto": "auto", "on": True, "off": False}[a.gpu_wiener],
                                diagnostics=not a.no_diagnostics, gpu_calibration=a.gpu_calibration)
            except ValueError as e:                        # blank, NaN, uncalibratable or a non-finite Wiener image
                if n_acq == 1:
                    raise UserError(str(e)) from e
                skipped.append(i + 1)
                first_skip = first_skip or str(e)
                warn(f"acquisition {i + 1}: skipped, written as a zero frame ({e})")
                continue
            if resample_to is not None:            # back to twice the recorded sampling
                for k in keys:
                    r[k] = np.clip(fourier_resize(r[k], (2 * h, 2 * w)), 0, 1 if k == "sr" else None)
            times.append(time.time() - t1)
            if a.progress:
                print(f"progress {i + 1}/{n_acq}", flush=True)
            for k in keys:
                if n_acq == 1:
                    files[k][:] = r[k]
                else:
                    files[k][i] = r[k]
            done += 1
            if proc is None:
                calibs[i] = r["calibration"]
            else:
                strength[i] = r["calibration"].get("pattern_strength_ratio")
                if done == 1:
                    shared = {k: v for k, v in r["calibration"].items()
                              if k not in ("pattern_strength_ratio", "acquisition_warnings")}
            if done == 1:                          # the parameter fit, as fairSIM and SIMcheck show it
                print("pattern (acquisition %d): " % (i + 1) + "; ".join(
                    f"angle {r_['angle_deg'] % 180:.1f} deg, period {r_['pattern_period_nm']:.0f} nm, modulation "
                    f"{r_['modulation']:.2f}" for r_ in r["calibration"].get("angles", []) if r_.get("pattern_period_nm")))
            if proc is None or done == 1:          # a reused calibration's own warnings are given once
                for wn in r["calibration"]["warnings"]:
                    if proc is not None:
                        warn(f"calibration ({cal_mode}): {wn}")
                        continue
                    # a time-lapse repeats the same kind of warning: give it in full once, then list the acquisitions
                    kind = " ".join(wn.split()[:3])
                    if kind in repeats:
                        repeats[kind].append(i + 1)
                    else:
                        repeats[kind] = [i + 1]
                        warn(f"acquisition {i + 1}: {wn}")
            for wn in r["calibration"].get("acquisition_warnings", []):   # each acquisition checked for its pattern
                warn(f"acquisition {i + 1}: {wn}")
        for kind, where in repeats.items():
            if len(where) > 1:
                warn(f"the same warning ('{kind} ...') for acquisitions {', '.join(map(str, where[1:]))}: each one's "
                     "values are in _calibration.json")
        if done == 0:
            raise UserError(f"every acquisition was skipped, the first because: {first_skip}")
        steady = times[1:] if len(times) > 1 else times
        with open(part["calibration"], "w", encoding="utf-8") as fh:
            json.dump(dict(weights=meta["name"], structure=meta["structure"], tta=a.tta, device=dev,
                           calibration_mode=cal_mode, physics=phys_report, pixel_size_from=px_from, warnings=warns,
                           pixel_size_recorded_um=px, network_pixel_size_um=px_net,
                           skipped=skipped,
                           ms_per_acquisition=dict(first=1000 * times[0],
                                                   median_after_first=1000 * float(np.median(steady))),
                           # one record per acquisition (null if skipped), or the one shared record when a
                           # calibration is reused (the v0.3 layout). Acquisitions are numbered from 1
                           shared_calibration=proc is not None,
                           pattern_strength_ratio=strength if proc is not None else None,
                           acquisitions=calibs if proc is None else [shared]), fh, indent=1)
        with open(part["warnings"], "w", encoding="utf-8") as fh:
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
    for msg in deferred:
        print(f"WARNING {msg}", file=sys.stderr)
    print(f"{n_acq} acquisition(s){f', {len(skipped)} skipped' if skipped else ''}, {h}x{w} -> {2 * h}x{2 * w}, "
          f"pixel {px:.5g} um ({px_from}), "
          f"model {meta['name']}, TTA {a.tta}, {dev}, {time.time() - t0:.1f} s, "
          f"{1000 * float(np.median(steady)):.0f} ms per acquisition{' after the first' if len(times) > 1 else ''}, "
          f"calibration: {cal_mode}")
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
    from .adapt import (REGISTRATION_MAX_SHIFT, REGISTRATION_MIN_CORR, calibrated_meta, finetune, fit_loss,
                        heldout_psnr, prepare_pair, reference_registration, save_weights, shift_image)
    from .io import read_any, split_acquisitions
    from .model import load_weights
    from .physics import merge_physics
    dev = _device(a.device)
    if a.steps < 1:
        raise UserError(f"--steps must be at least 1, got {a.steps}")
    if not os.path.isdir(a.pairs):
        raise UserError(f"no such folder: {a.pairs}")
    _check_folder(a.output, "the new weights (-o)")
    wpath = _resolve_weights(a.weights)
    tmp = a.output + ".partial"
    for path in (a.output, tmp):
        if _same_file(path, wpath):
            raise UserError(f"-o {a.output} would overwrite the --weights file {wpath}: choose another name")
        if os.path.exists(path) and SHIPPED_WEIGHTS.fullmatch(os.path.basename(path)):
            raise UserError(f"-o {a.output} would overwrite the shipped weights file {path}: choose another name")
    model, meta = load_weights(wpath, device="cpu")
    phys = dict(meta["physics"])
    override = dict(pixel_size_um=a.pixel_size, wavelength_um=a.wavelength, na=a.na)
    merge_physics(phys, override)                                  # a unit slip stops here, before any work
    pd = glob.escape(a.pairs)
    ref_name = re.compile(r"_ref\.tiff?$", re.IGNORECASE)        # f1_ref.TIF as well (raw files match any case too)
    refs = sorted(f for f in glob.glob(os.path.join(pd, "*")) if ref_name.search(f) and os.path.isfile(f))
    if not refs:
        raise UserError(f"no <field>_ref.tif in {a.pairs}")
    pairs, fields, pair_field = [], 0, []
    for rp in refs:
        field = ref_name.sub("", os.path.basename(rp))
        raws = sorted(f for f in glob.glob(os.path.join(pd, f"{glob.escape(field)}_raw*"))
                      if f.lower().endswith((".tif", ".tiff")))
        if not raws:
            print(f"WARNING: {field}: reference without raw stacks, skipped", file=sys.stderr)
            continue
        for f in [rp] + raws:
            for path in (a.output, tmp):
                if _same_file(path, f):
                    raise UserError(f"-o {a.output} would overwrite the input {f}: choose another name")
        ref = read_any(rp)
        fields += 1
        stacks = [(f, split_acquisitions(read_any(f), frames=phys["angles"] * phys["phases"], order=a.order,
                                         angles=phys["angles"], phases=phys["phases"])) for f in raws]
        # the reference must sit on the raw frames: a shift of one output pixel cost 4.2 to 6.6 dB (audit 2026-12-08),
        # and FIJI opens some MRC files flipped top to bottom
        if ref.ndim == 2 and stacks[0][1].shape[-2:] == (ref.shape[0] // 2, ref.shape[1] // 2):
            reg = reference_registration(stacks[0][1][0], ref)
            if reg["best_flip"] != "none" and reg["best_flip_corr"] > reg["corr"] + 0.2 \
                    and reg["best_flip_corr"] >= REGISTRATION_MIN_CORR:
                raise UserError(f"{os.path.basename(rp)} is flipped {reg['best_flip']} against its raw frames "
                                f"(correlation {reg['corr']:.2f} as it is, {reg['best_flip_corr']:.2f} flipped): flip it "
                                "(FIJI: Image > Transform) so it lies on the raw frames")
            if reg["corr"] < REGISTRATION_MIN_CORR:
                raise UserError(f"{os.path.basename(rp)} does not look like the same field as {os.path.basename(raws[0])} "
                                f"(correlation {reg['corr']:.2f} with its widefield, matching BioSR pairs give 0.70 to "
                                "0.95): check the file names and the frame order")
            off = max(abs(reg["dy"]), abs(reg["dx"]))
            if off > REGISTRATION_MAX_SHIFT and not a.no_register:
                ref = shift_image(ref, -reg["dy"], -reg["dx"])
                print(f"{field}: the reference sat {reg['dy']:+.2f}, {reg['dx']:+.2f} output pixels off its raw frames "
                      f"(correlation {reg['corr']:.2f}), shifted back onto them")
            else:
                print(f"{field}: reference on its raw frames within {off:.2f} output pixels (correlation {reg['corr']:.2f})")
        for f, acqs_f in stacks:
            for t, st in enumerate(acqs_f):
                x, y, rep = prepare_pair(st, ref, meta, physics=override, with_report=True)
                pairs.append((x, y))
                pair_field.append(field)
                for wn in rep["warnings"]:          # stdout: the FIJI macro shows calibrate's stdout
                    print(f"WARNING {os.path.basename(f)} acquisition {t + 1}: {wn}")
    if not pairs:
        raise UserError(f"no <field>_raw*.tif next to any reference in {a.pairs}")
    print(f"{fields} field(s), {len(pairs)} raw stack(s), fine-tuning {a.steps} steps on {dev}")
    if fields < 2:
        print("WARNING one field only: on BioTISR a single field lost 0.98 dB in one of three tries, use 2 to 10")
    t0 = time.time()
    # with 3 or more fields one is held out and checked before and after (N2V's FIJI trainer keeps a validation image):
    # the training fit alone is not a test. --use-all-fields trains on every field without that check
    held, test = None, []
    if fields >= 3 and not a.use_all_fields:
        held = pair_field[-1]
        test = [p for p, fl in zip(pairs, pair_field) if fl == held]
        pairs = [p for p, fl in zip(pairs, pair_field) if fl != held]
        print(f"field {held} is held out to test the result (--use-all-fields trains on it too)")
    psnr0 = heldout_psnr(model, test, device=dev) if test else None
    fit0 = fit_loss(model, pairs, device=dev)
    def step_log(s):                              # "calibrate step 50/1000 loss ..." every 50 steps
        if a.verbose:
            print(s)
        if a.progress:
            print("progress " + s.split()[2], flush=True)
    net, hist, _ = finetune(model, pairs, steps=a.steps, lr=a.lr, device=dev, seed=a.seed,
                            log=step_log if (a.verbose or a.progress) else None)
    fit1 = fit_loss(net, pairs, device=dev)
    if test:
        psnr1 = heldout_psnr(net, test, device=dev)
        print(f"held-out field {held}: PSNR against its reference {psnr0:.2f} dB with {meta['name']}, {psnr1:.2f} dB after "
              f"fine-tuning ({psnr1 - psnr0:+.2f} dB)")
        if psnr1 < psnr0:
            print(f"WARNING the fine-tuned model is worse on the held-out field {held}: keep the original model, or "
                  "use more fields or fewer steps")
    name = a.name or f"{meta['name']}-cal-{os.path.basename(os.path.normpath(a.pairs))}"
    m2 = calibrated_meta(meta, net, name, fields - (1 if held else 0), len(pairs), physics=override, steps=a.steps,
                         lr=a.lr, seed=a.seed, loss_first=hist[0][1], loss_last=hist[-1][1], fit_loss_before=fit0,
                         fit_loss_after=fit1, heldout_field=held,
                         heldout_psnr_before=psnr0, heldout_psnr_after=psnr1 if test else None)
    try:
        save_weights(tmp, net, m2)
        load_weights(tmp)                      # verifies the saved file and its tensor hash
    except BaseException:
        _remove(tmp)                           # never leave an unverified weights file behind
        raise
    os.replace(tmp, a.output)                  # only a verified file gets the requested name
    print(f"fit to your fields (the training loss on fixed centre crops, lower is better): {fit0:.5f} with "
          f"{meta['name']}, {fit1:.5f} after {a.steps} steps, {time.time() - t0:.0f} s, wrote {a.output} ({name})")
    if fit1 >= fit0:
        # stdout, not stderr: the FIJI macro shows calibrate's stdout (exec returns stdout only)
        print(f"WARNING the new weights fit your fields no better than {meta['name']}: use more steps or more "
              "fields, or keep the original weights")
    if not test:
        print("This is the fit to the fields in your pairs folder, not a test. With 3 or more fields one is held out and "
              "tested automatically. Otherwise check the new weights on a field that is not in the folder: reconstruct it "
              "with the old and the new weights and compare both with its reference.")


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
        msg = f"sim-softcond: error: {message} (see: {self.prog} --help)"
        _write_error_file(_Parser.error_file, msg)
        self.exit(2, msg + "\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for s in (sys.stdout, sys.stderr):             # a path the console cannot encode (Windows cp1252) never fails a run
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(errors="backslashreplace")
            except (ValueError, OSError):
                pass
    _Parser.error_file = _error_file_in(argv)
    if not _Parser.error_file:
        return _main(argv)
    # FIJI (--error-file) reads only stdout through exec(): its unread stderr pipe (4 KB on Windows) would fill with
    # warnings and block this process for ever, so everything goes to stdout
    old, sys.stderr = sys.stderr, sys.stdout
    try:
        return _main(argv)
    finally:
        sys.stderr = old


def _main(argv):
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
    r.add_argument("--no-diagnostics", action="store_true",
                   help="skip the three diagnostic maps (the reconstruction, calibration report and warnings are written)")
    r.add_argument("--pattern-period", type=float, metavar="UM",
                   help="the illumination pattern's period at the sample, in um (for example 0.46): the pattern is "
                        "searched within 15 %% of it. For patterns the default search cannot find (chip-based SIM, "
                        "fringes coarser than about 0.75 of the detection cut-off)")
    r.add_argument("--progress", action="store_true",
                   help="print 'progress I/N' after every acquisition (the FIJI command shows it as a progress bar)")
    r.add_argument("--refit-phases", action="store_true",
                   help="with a reused or loaded calibration: keep its pattern direction, period and modulation, measure "
                        "the phases on every acquisition (for a pattern whose phase drifts; reuse warns above 45 deg)")
    r.add_argument("--no-resample", action="store_true",
                   help="run the network on the raw grid even when the pixel size differs from the training data by "
                        "more than 5 %% (by default the frames are Fourier-resampled to the training sampling and the "
                        "result back)")
    r.add_argument("--reuse-calibration", "--reuse-parameters", action="store_true",
                   help="time-lapse: calibrate the Wiener step once (on --calibrate-on) and reuse it for every acquisition")
    r.add_argument("--calibrate-on", default="brightest",
                   help="acquisition the calibration is taken from: 'brightest' (default, highest signal above background) "
                        "or its number, counted from 1. Measured on BioTISR: a calibration from the brightest acquisition reused on dim ones beats "
                        "calibrating each dim one on its own frames, one from the dimmest is worse")
    cg = r.add_mutually_exclusive_group()
    cg.add_argument("--save-calibration", "--save-parameters", metavar="CAL.json", help="write the calibration (carrier, phases, modulation) to a file")
    cg.add_argument("--load-calibration", "--load-parameters", metavar="CAL.json", help="reuse a saved calibration for every acquisition")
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
    c.add_argument("--progress", action="store_true",
                   help="print 'progress STEP/STEPS' every 50 steps (the FIJI command shows it as a progress bar)")
    c.add_argument("--use-all-fields", action="store_true",
                   help="train on every field (by default, with 3 or more fields, the last one is held out and the "
                        "result is tested on it)")
    c.add_argument("--no-register", action="store_true",
                   help="do not shift a reference that sits more than half an output pixel off its raw frames (it is "
                        "still checked for a flip and for being another field)")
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
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        except (OSError, ValueError):                  # also an unencodable path: the console line is still printed
            pass


def _fail(a, msg, rc):
    print(msg, file=sys.stderr)
    _write_error_file(a.error_file, msg)
    return rc


if __name__ == "__main__":
    sys.exit(main())
