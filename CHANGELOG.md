# Changelog

## 0.4.1 (2026-11-29)

Fixes from an acceptance test in which a microscopist followed the README on a CPU-only machine.

- New warning when the pattern angles are not evenly spaced: the calibration then found the sample's own structure instead of the illumination pattern (on BioTISR crops of 64 to 384 px this happened silently). On BioTISR and BioSR test stacks it flagged all 122 wrong calibrations and none of the 8 right ones. The carrier-spread warning now fires above 5 % (was 15 %). A loaded calibration file is judged with the current checks. The README explains crops.
- `calibrate` refuses an `-o` that is its `--weights` file, a shipped weights file or one of its inputs, and checks the output folder before training. It prints the fit to the reference fields before and after (fixed centre crops, no augmentation) and warns when the fit did not improve.
- Pixel size, wavelength and NA outside the range of real optics stop with one line that names the likely unit slip (`--pixel-size 65`: did you mean 0.065?). The vendored calibration no longer prints numpy warnings.
- `recon` checks the output folders (`-o`, `--save-calibration`, `--error-file`) before any work.
- Acquisitions are numbered from 1 everywhere (warnings, `--calibrate-on`, `skipped` in `_calibration.json`), as FIJI numbers frames.
- Every warning goes to `_warnings.txt`, including the optics warnings.
- One-line errors for a binary file given as `--load-calibration`, option typos (no usage block) and a folder given as the input or the weights.
- The calibration report lists the 3 phases of each angle (was 9, 6 of them noise).
- README: release checksum and `cd` step, the Python example picks the GPU only when there is one, the `-b16` weights as the measured starting point for `calibrate`, per-acquisition scaling of time-lapse outputs, `--no-diagnostics` wording. The release ships `tests/`.

## 0.4.0 (2026-11-29)

- Fixed: `sim-softcond selftest` crashed on every machine with a CUDA GPU.
- Fixed: the GPU path crashed on frames of 1366 x 1366 px and larger (2048 x 2048 sCMOS frames).
- Fixed: `calibrate` crashed on fields smaller than 128 px, on fields of different sizes, on a folder without raw stacks and with `--steps 0`.
- Fixed: a time-lapse is saved as T frames (FIJI showed it as Z slices).
- Errors in the input or the options print one line instead of a Python traceback. `--debug` shows the traceback.
- Inputs are checked first: frame count, frames of at least 64 x 64 px, NaN values, blank stacks.
- Weights files are loaded without running pickled code.
- The Wiener step always uses the method the networks were trained with and stops with the cause if it fails.
- Python API: `calibrate_series` and `processor_from_state` for time-lapse calibration, `read_any`, `split_acquisitions`, `write_tiff` at the package top level.
- Bounded GPU memory when one process sees many frame sizes.
- The GPU normalisation computes numpy's percentiles exactly: worst difference to the published evaluation 0.00008 dB (was 0.00027).
- Each acquisition is written to disk as soon as it is reconstructed (low memory on long time-lapses). The results get their final names only when the run succeeds, a run that stops keeps its finished frames in `<out>_sr.partial.tif`. A blank, NaN or unusable acquisition in a series is skipped with a warning and written as a zero frame, `<out>_calibration.json` lists the skipped ones.
- The FIJI macros show the tool's error message for every call (`--error-file`, also for usage errors), never open a stale result and report a calibration as done only when a new, verified weights file was written. `calibrate` writes the weights under their final name only after checking them.
- Results an earlier run left under the same output prefix are removed first (the run stops if one cannot be removed), and nothing a run writes or deletes may be its input or a calibration file (compared as files, so links and case-insensitive file systems count). `<out>_calibration.json` lists one record per acquisition, null for a skipped one (new in 0.4), or, when a calibration is reused, the one shared record with `shared_calibration: true`.
- `--debug` works after the subcommand, `--load-calibration` and `--save-calibration` cannot be combined, a malformed calibration file gives a plain error.
- Research code (forward model, parity and cross-microscope scripts) moved out of the package.
- BSD-3-Clause licence.

## 0.3.0 (2026-11-29)

- Wiener calibration on the GPU (`--gpu-calibration auto`, default on CUDA).

## 0.2.0 (2026-11-28)

- Calibrate once and reuse it for a time-lapse (`--reuse-calibration`, `--save-calibration`, `--load-calibration`).
- Robust 0.49M weights, short weight names.

## 0.1.0 (2026-11-28)

- First version: command line, Python API, FIJI macros, adaptation to a new microscope.
