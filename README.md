# sim-softcond

Deep-learning reconstruction for 2D structured illumination microscopy (SIM). The network sees the nine raw frames plus a Wiener SIM image calibrated from those same frames. On held-out BioSR cells this scores +0.56 to +3.58 dB PSNR above the same network trained on the raw frames alone (four structures, U-Net).

It runs from the command line, from Python or from FIJI. It reads raw TIFF or MRC stacks and writes the reconstruction, three diagnostic maps and a calibration report.

## What is included

| item | what it is |
|---|---|
| `sim_softcond-0.4.2-py3-none-any.whl` | the Python package and the `sim-softcond` command |
| `weights/` | 12 trained networks (4 structures x 3 variants) and `SHA256SUMS` |
| `fiji/SIM_SoftCond.ijm` | FIJI macro: reconstruct the open stack or a file |
| `fiji/SIM_SoftCond_Calibrate.ijm` | FIJI macro: adapt the weights to your microscope |
| `tests/` | the test suite (see Tests) |
| `SHA256SUMS.release` | checksums of every file in this folder |

## Requirements

- Python 3.10 or newer, PyTorch 2.4 or newer, NumPy 2. Tested on Linux with Python 3.10 (CPU) and 3.12 (CPU, RTX 4060 laptop, H100). Windows and macOS are not tested yet.
- An NVIDIA GPU is optional. With one, a 512 x 512 acquisition takes about 35 ms on an H100 and 68 ms on a laptop RTX 4060 (0.49M network, one pass). On a laptop CPU it takes about 1.2 to 1.4 s (2.5 to 2.9 s with 8 passes).
- Raw data: 2D-SIM with 3 angles x 3 phases, full camera frames (see Crops below).

## Install

0. Open a terminal in this folder (`cd sim-softcond-0.4.2`) and check that the download is complete:

   ```bash
   sha256sum -c SHA256SUMS.release        # every line ends in OK
   ```

1. Install PyTorch for your machine first, using the command pytorch.org gives for your system and CUDA version. On a machine without an NVIDIA GPU any recent PyTorch works.
2. Install the package (add `[mrc]` to read `.mrc` files):

   ```bash
   pip install "sim_softcond-0.4.2-py3-none-any.whl[mrc]"
   ```

3. Check the install. It simulates an acquisition, needs no data and prints `SELFTEST PASS`:

   ```bash
   sim-softcond selftest
   ```

4. Check the weights and tell the tool where they are:

   ```bash
   cd weights && sha256sum -c SHA256SUMS && cd ..
   export SIMSOFTCOND_WEIGHTS=$PWD/weights          # Windows PowerShell: $env:SIMSOFTCOND_WEIGHTS="C:\path\to\weights"
   ```

If a GPU run stops with a cuDNN or CUDA error, the PyTorch build does not match the GPU driver. Reinstall PyTorch with the build pytorch.org lists for your driver.

## Weights

| short name | file | network | size |
|---|---|---|---|
| `<structure>-b16-robust` | `biosr-<structure>-unet-w2-b16-robust.pt` | U-Net, 0.49M parameters, trained to tolerate a poor calibration. Recommended | 2 MB |
| `<structure>-b16` | `biosr-<structure>-unet-w2-b16.pt` | U-Net, 0.49M parameters, the published model | 2 MB |
| `<structure>` | `biosr-<structure>-unet-w2.pt` | U-Net, 31.4M parameters, up to 0.77 dB better, 62x more compute | 126 MB |

`<structure>` is `CCPs`, `Microtubules`, `F-actin` or `ER`. Use the weights of the structure you imaged. `sim-softcond info <file>` prints what a weights file was trained on.

## Quickstart

1. Save the raw frames of one acquisition as a TIFF stack of 9 frames, angle-major (the 3 phases of angle 1, then angle 2, then angle 3). A time-lapse is one stack of T x 9 frames.
2. Run

   ```bash
   sim-softcond recon raw.tif --weights F-actin-b16-robust -o cell1
   ```

3. Open `cell1_sr.tif` in FIJI. Its pixel size is half the raw pixel size given with `--pixel-size` (default: the training value, 0.0626 um). The raw file's own pixel size is not read, so pass `--pixel-size` for correct scale bars.
4. Read `cell1_warnings.txt`. Warnings about low modulation, pattern angles that are not evenly spaced or carriers that differ across angles mean the Wiener calibration is unreliable for that acquisition. Acquisitions are numbered from 1, as FIJI numbers the frames of `cell1_sr.tif`. On a time-lapse, rerun with `--reuse-calibration`: the calibration of the brightest acquisition is then used for all of them (on the BioTISR time-lapse of the tests this removed every warning).

### Crops

The Wiener step finds the illumination pattern from the frames themselves, and it needs the full field to do so.

- On BioTISR test data (CCPs Cell_006, 9 full 512 x 512 px frames at 3 signal levels) the full frame calibrated right in 3 of 3 at the highest level, 1 of 3 at the middle one and 0 of 3 at the lowest. On crops of 64 to 384 px of the 4 good frames it found the pattern in only 4 of 48 tries (all 4 at 384 px, none of 36 at 64 to 256 px): it locked onto the sample's own structure instead. The tool warns when this happens (pattern angles not evenly spaced). On these stacks plus one BioSR ER stack (130 calibrations) it flagged all 122 wrong calibrations and none of the 8 right ones.
- BioSR's own full test frames trip the same warning at the lowest signal: 37 of 111 acquisitions at levels 1 to 3, none of 213 at the higher levels.
- On BioSR test cells (72 acquisitions per setting), a crop reconstructed on its own scored below the same region cut from the full-frame reconstruction: 1.3 to 1.8 dB lower at 128 px and 0.4 dB lower at 256 px (PSNR after a linear fit of the intensities to the ground truth), or 3.8 to 4.6 dB and 2.7 dB with the plain PSNR of the published evaluation. The crop was worse in 67 to 71 of the 72.

So reconstruct the full frame and crop the result. If your camera records only a small region, calibrate once on a bright, dense sample recorded with the same region and settings (for example a bead layer), keep that calibration only if its `_warnings.txt` has no pattern-angle warning, and reuse it with `--load-calibration` (frames of the same size). This route is not tested on a real microscope yet.

## Command line

```text
sim-softcond recon RAW --weights W [-o PREFIX] [options]
sim-softcond calibrate PAIRS_FOLDER --weights W -o NEW.pt [--steps 1000]
sim-softcond info W
sim-softcond selftest [--weights W]
```

Main `recon` options:

| option | meaning |
|---|---|
| `--tta 1-8` | flip and rotation averages, 8 by default, 1 is fastest |
| `--order phase-major` | for stacks recorded as all angles at phase 1, then phase 2, ... |
| `--pixel-size`, `--na`, `--wavelength` | your optics for the Wiener step: raw pixel at the sample in um (for example 0.065), NA, emission wavelength in um (for example 0.525). The network still expects about 62 nm raw pixels |
| `--reuse-calibration` | time-lapse: calibrate once and reuse it, on the brightest acquisition or on `--calibrate-on N` (numbered from 1) |
| `--save-calibration CAL.json`, `--load-calibration CAL.json` | keep a calibration and reuse it in later runs on frames of the same size |
| `--device cpu` | force the CPU |
| `--no-diagnostics` | skip the three diagnostic maps (the reconstruction, `_calibration.json` and `_warnings.txt` are still written) |
| `--debug` | show the full Python traceback on an error |

Time-lapse: with `--reuse-calibration` the calibration comes from the brightest acquisition and is applied to every acquisition. On a stable pattern this is faster and, at low signal, better than calibrating each dim acquisition on its own frames.

### Adapting to your microscope

The weights were trained on BioSR (one microscope). On another microscope, calibrate them with a few fields that have a high-SNR reference:

1. Image 2 to 10 fixed fields twice: at your working signal (raw 9-frame stacks) and at high signal, reconstructed with your usual SIM software (the reference).
2. Put them in one folder as `<field>_ref.tif` (reference, twice the raw size in each direction) and `<field>_raw*.tif` (one or more raw stacks of that field).
3. Run (start from the `-b16` weights of your structure: the numbers below were measured that way, the `-b16-robust` weights were not tested as a starting point)

   ```bash
   sim-softcond calibrate my_pairs/ --weights CCPs-b16 -o ccps-mymicroscope.pt --pixel-size 0.0612
   sim-softcond recon cell01.tif --weights ccps-mymicroscope.pt
   ```

4. `calibrate` prints how well the network fits your reference fields before and after (lower is better), warns if it did not improve, and prints the Wiener-calibration warnings of each raw stack (a stack with such a warning trains on a wrong Wiener image: replace it or leave it out). The fit is measured on the fields in the pairs folder, so it is not a test: before using the new weights, reconstruct a field that is not in the folder with the old and the new weights and compare both with its reference.

Use at least 2 fields: on a second microscope (BioTISR) 2 fields gave +0.54 to +0.83 dB, while a single field lost 0.98 dB in one of three tries. The network also learns the reference's background and texture, so a reference with reconstruction artefacts passes them on.

## FIJI

1. Install the package (above), then in FIJI: Plugins > Macros > Install... and pick `fiji/SIM_SoftCond.ijm`.
2. Open a raw stack, run the macro from Plugins > Macros, pick the weights file. Give the full path of the `sim-softcond` command if FIJI does not find it (`which sim-softcond` shows it).
3. The macro opens the reconstruction and the diagnostics with the pixel size set, and shows calibration warnings.

`fiji/SIM_SoftCond_Calibrate.ijm` runs the adaptation above from FIJI and can build the pairs folder from open images. Both macros also run headless:

```bash
ImageJ-linux64 --headless --console --run SIM_SoftCond.ijm \
  'exe="sim-softcond",weights="biosr-CCPs-unet-w2-b16-robust.pt",input="raw.tif",tta=8,order="angle-major",pixel_um=0,na=0,wavelength_nm=0,calmode="every acquisition",calfile="",diag=true,outdir="out"'
```

## Python

```python
import torch
from simsoftcond import calibrate_series, load_weights, read_any, reconstruct, split_acquisitions

dev = "cuda" if torch.cuda.is_available() else "cpu"
model, meta = load_weights("weights/biosr-F-actin-unet-w2-b16-robust.pt", device=dev)
acqs = split_acquisitions(read_any("timelapse.tif"))            # (T, 9, H, W), acqs[0] is acquisition 1

one = reconstruct(acqs[0], model, meta, tta=8, device=dev)      # sr, wiener, tta_std, departure, calibration
print(one["calibration"]["warnings"])                           # the API prints nothing, the warnings are here

proc, state, k = calibrate_series(acqs, meta["physics"])        # time-lapse: calibrate once on the brightest, acqs[k]
frames = [reconstruct(a, model, meta, tta=1, device=dev, calibration=proc, diagnostics=False)["sr"] for a in acqs]
```

## Outputs

| file | what it is |
|---|---|
| `_sr.tif` | reconstruction, twice the raw sampling, values 0 to 1. A time-lapse is saved as T frames. Each acquisition is scaled to 0 to 1 on its own (as in training), so intensities are not comparable across a time-lapse: use the raw frames for photometry |
| `_wiener.tif` | the Wiener SIM image the network is conditioned on |
| `_tta_std.tif` | spread of the flip and rotation predictions. High where the network is unstable |
| `_departure.tif` | smoothed difference between the reconstruction and the gain-matched Wiener image. It marks where to look (added or removed structure, but also removed noise), not where the output is wrong |
| `_calibration.json` | per angle: direction, carrier frequency, pattern period, the phase of each of its 3 frames, modulation (for each acquisition, or once when a calibration is reused), skipped acquisitions (numbered from 1), timing and settings |
| `_warnings.txt` | every warning of the run (calibration, skipped acquisitions, optics that differ from the training data), empty when there are none |

## Tests

From this folder, after the install:

```bash
pip install pytest
pytest tests        # 103 tests, the 7 GPU tests are skipped without CUDA
```

## Licence

BSD-3-Clause, see `LICENSE`. The calibration and Wiener reconstruction in `src/simsoftcond/_vendor` are from napari-sim-processor, Copyright (c) 2022 Andrea Bassi and Mark Neil, BSD-3-Clause. Training data of the shipped weights: BioSR (Qiao et al., Nature Methods 2021).
