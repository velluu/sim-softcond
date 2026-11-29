# Changelog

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
