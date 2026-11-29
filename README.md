# sim-softcond

Deep-learning reconstruction for 2D structured illumination microscopy (SIM). The network sees the nine raw frames plus a Wiener SIM image calibrated from those same frames. On held-out BioSR cells this scores +0.56 to +3.58 dB PSNR above the same network trained on the raw frames alone (four structures, U-Net).

It runs from the command line, from Python or from FIJI. It reads raw TIFF or MRC stacks and writes the reconstruction, three diagnostic maps and a calibration report.

## What is included

| item | what it is |
|---|---|
| `sim_softcond-0.4.0-py3-none-any.whl` | the Python package and the `sim-softcond` command |
| `weights/` | 12 trained networks (4 structures x 3 variants) and `SHA256SUMS` |
| `fiji/SIM_SoftCond.ijm` | FIJI macro: reconstruct the open stack or a file |
| `fiji/SIM_SoftCond_Calibrate.ijm` | FIJI macro: adapt the weights to your microscope |

## Requirements

- Python 3.10 or newer, PyTorch 2.4 or newer, NumPy 2. Tested on Linux with Python 3.10 (CPU) and 3.12 (CPU, RTX 4060 laptop, H100). Windows and macOS are not tested yet.
- An NVIDIA GPU is optional. With one, a 512 x 512 acquisition takes about 35 ms on an H100 and 68 ms on a laptop RTX 4060 (0.49M network, one pass). On a laptop CPU it takes about 1.2 s (2.5 s with 8 passes).
- Raw data: 2D-SIM with 3 angles x 3 phases, frames of at least 64 x 64 px.

## Install

1. Install PyTorch for your machine first, using the command pytorch.org gives for your system and CUDA version. On a machine without an NVIDIA GPU any recent PyTorch works.
2. Install the package (add `[mrc]` to read `.mrc` files):

   ```bash
   pip install "sim_softcond-0.4.0-py3-none-any.whl[mrc]"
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

3. Open `cell1_sr.tif` in FIJI. The pixel size is set, so scale bars work.
4. Read `cell1_warnings.txt`. Warnings about low modulation or carriers that differ across angles mean the Wiener calibration is unreliable for that acquisition.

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
| `--pixel-size`, `--na`, `--wavelength` | your optics for the Wiener step (um, NA, um). The network still expects about 62 nm raw pixels |
| `--reuse-calibration` | time-lapse: calibrate once on the brightest acquisition (`--calibrate-on`) and reuse it |
| `--save-calibration CAL.json`, `--load-calibration CAL.json` | keep a calibration and reuse it in later runs |
| `--device cpu` | force the CPU |
| `--no-diagnostics` | write only the reconstruction |
| `--debug` | show the full Python traceback on an error |

Time-lapse: with `--reuse-calibration` the calibration comes from the brightest acquisition and is applied to every acquisition. On a stable pattern this is faster and, at low signal, better than calibrating each dim acquisition on its own frames.

### Adapting to your microscope

The weights were trained on BioSR (one microscope). On another microscope, calibrate them with a few fields that have a high-SNR reference:

1. Image 2 to 10 fixed fields twice: at your working signal (raw 9-frame stacks) and at high signal, reconstructed with your usual SIM software (the reference).
2. Put them in one folder as `<field>_ref.tif` (reference, twice the raw size in each direction) and `<field>_raw*.tif` (one or more raw stacks of that field).
3. Run

   ```bash
   sim-softcond calibrate my_pairs/ --weights CCPs-b16 -o ccps-mymicroscope.pt --pixel-size 0.0612
   sim-softcond recon cell01.tif --weights ccps-mymicroscope.pt
   ```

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
from simsoftcond import calibrate_series, load_weights, read_any, reconstruct, split_acquisitions

model, meta = load_weights("weights/biosr-F-actin-unet-w2-b16-robust.pt", device="cuda")
acqs = split_acquisitions(read_any("timelapse.tif"))            # (T, 9, H, W)

one = reconstruct(acqs[0], model, meta, tta=8, device="cuda")   # sr, wiener, tta_std, departure, calibration

proc, state, k = calibrate_series(acqs, meta["physics"])        # time-lapse: calibrate once on the brightest
frames = [reconstruct(a, model, meta, tta=1, device="cuda", calibration=proc, diagnostics=False)["sr"] for a in acqs]
```

## Outputs

| file | what it is |
|---|---|
| `_sr.tif` | reconstruction, twice the raw sampling, values 0 to 1. A time-lapse is saved as T frames |
| `_wiener.tif` | the Wiener SIM image the network is conditioned on |
| `_tta_std.tif` | spread of the flip and rotation predictions. High where the network is unstable |
| `_departure.tif` | smoothed difference between the reconstruction and the gain-matched Wiener image. It marks where to look (added or removed structure, but also removed noise), not where the output is wrong |
| `_calibration.json` | per angle: carrier frequency, pattern period, phases, modulation (for each acquisition, or once when a calibration is reused), skipped acquisitions, timing and settings |
| `_warnings.txt` | calibration warnings and skipped acquisitions, empty when there are none |

## Tests

```bash
pip install pytest
pytest tests        # 76 tests, the 7 GPU tests are skipped without CUDA
```

## Licence

BSD-3-Clause, see `LICENSE`. The calibration and Wiener reconstruction in `src/simsoftcond/_vendor` are from napari-sim-processor, Copyright (c) 2022 Andrea Bassi and Mark Neil, BSD-3-Clause. Training data of the shipped weights: BioSR (Qiao et al., Nature Methods 2021).
