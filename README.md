# sim-softcond

Deep-learning reconstruction of 2D structured illumination microscopy (SIM) that feeds the network the nine raw frames plus a Wiener SIM image calibrated from those same noisy frames. On the held-out cells of BioSR it scores +0.56 to +3.58 dB PSNR above the same network trained without the physics image (four structures, U-Net).

It runs from the command line, from Python, or from FIJI, takes raw TIFF stacks, and writes the reconstruction together with three diagnostic maps and a calibration report.

## Install

```bash
pip install sim-softcond            # from a wheel or this folder: pip install .
pip install "sim-softcond[mrc]"     # to read .mrc files too
sim-softcond selftest               # simulated acquisition, no data needed, prints SELFTEST PASS
```

A CUDA GPU is used when present, otherwise the CPU. One command on one acquisition takes about 8 s, almost all of it one-time start-up (Python, the model and GPU set-up during the first acquisition). Inside a run, an H100 needs 34 ms per 502 x 502 acquisition with the 0.49M network (78 ms with 8 test-time averages), the Wiener calibration included (v0.3, below).

If a GPU run stops with a cuDNN error, the PyTorch build does not match the GPU driver. Install the build pytorch.org lists for your CUDA version first, then sim-softcond. Tested: torch 2.11 with CUDA 12.8 on driver 595 (H100). The default PyPI torch 2.15 with CUDA 13.2 failed to load cuDNN on that driver.

Weights, three files per structure. Put them in one folder and point `SIMSOFTCOND_WEIGHTS` at it, then a short name is enough for `--weights`: `CCPs` (31.4M), `CCPs-b16` (0.49M), `CCPs-b16-robust` (0.49M robust), the same for `Microtubules`, `F-actin` and `ER`.

| file | network | size | held-out BioSR PSNR (CCPs / Microtubules / F-actin / ER) |
|---|---|---|---|
| `biosr-<structure>-unet-w2-b16-robust.pt` | U-Net base 16, 0.49M parameters, trained to survive a bad Wiener channel (recommended) | 2 MB | 32.10 / 29.98 / 29.72 / 26.35 dB |
| `biosr-<structure>-unet-w2-b16.pt` | U-Net base 16, 0.49M parameters, the published model | 2 MB | 32.07 / 30.19 / 29.65 / 26.52 dB |
| `biosr-<structure>-unet-w2.pt` | U-Net base 128, 31.4M parameters | 126 MB | 32.04 / 30.96 / 29.96 / 26.97 dB |

The 0.49M network is 0.03 dB better to 0.77 dB worse than the 31.4M one and needs 62 times fewer operations. Use it for time-lapse and laptops, the 31.4M one when every 0.1 dB counts.

Use the robust 0.49M weights when the calibration may be off (a new or drifting microscope). They were trained like the published 0.49M model, except that in 15 % of training samples the Wiener channel was zeroed and in 30 % it came from a calibration with a carrier 3 to 5 % off. On held-out BioSR (mean of 3 training seeds) they are within 0.22 dB of the published model on clean data (+0.00, -0.22, +0.01, -0.12 dB for CCPs, Microtubules, F-actin, ER, the Microtubules and ER losses significant). With a carrier 2 to 10 % too high (the direction tested) they stay above the frames-only network in 35 or 36 of 37 cells, where the published model does in 18 or 19. With the Wiener channel missing they fall at most 0.9 dB below it (still below it in 3 of 4 structures), where the published model falls 6.6 to 10.4 dB below. They have not been tested on a time-lapse yet. On another microscope (BioTISR, without its ground truth) they score +0.07 dB over the published 0.49M weights (8 of 10 cells, not significant), so calibrate to your microscope as below. Robust training at 31.4M costs 0.22 and 0.37 dB on clean ER and Microtubules data, so no robust 31.4M weights are shipped. Use the published weights to reproduce the paper's numbers exactly.

## Quickstart (5 minutes)

1. Save the raw frames of one acquisition as a TIFF stack of 9 frames, angle-major (the 3 phases of angle 1, then angle 2, then angle 3). A time series can be one stack of 9 x T frames.
2. Run

   ```bash
   export SIMSOFTCOND_WEIGHTS=/path/to/weights
   sim-softcond recon raw.tif --weights F-actin -o cell1
   ```

3. Open `cell1_sr.tif` in FIJI. Pixel size is set (half the raw pixel), so scale bars work.
4. Check `cell1_calibration.json`: carrier frequency, pattern period, phases and modulation per angle, plus any warnings.

For frames recorded phase-major (all angles at phase 1, then phase 2 ...) add `--order phase-major`.

## GPU calibration (v0.3)

Calibrating the Wiener step (finding the illumination carrier, phases and modulation) takes about 1 to 2 s per acquisition on a CPU. With a CUDA GPU, v0.3 runs the calibration on the GPU (`--gpu-calibration auto`, the default, `off` keeps the CPU). It is a port of the same calibration code, step by step at the same precision, except that the GPU builds the reconstruction factors in 64-bit where the CPU uses 32-bit (largest difference 2.8e-4). On an H100, over 72 held-out BioSR and 90 BioTISR acquisitions, the carrier estimates are identical, the phases agree within 7e-5 rad and the Wiener image within 1.2e-5 (on a 0 to 1 scale), and the command line matches the published evaluation within 0.0003 dB on the 72 BioSR parity acquisitions.

| per acquisition, H100, BioSR 502 x 502 | 0.49M, 1 pass | 0.49M, 8 passes | 31.4M, 1 pass | 31.4M, 8 passes |
|---|---|---|---|---|
| calibrated on the CPU (v0.2) | 1749 ms | 1728 ms | 1754 ms | 1818 ms |
| calibrated on the GPU (v0.3 default) | 34.5 ms | 78.3 ms | 45.2 ms | 164 ms |
| one calibration reused (time-lapse) | 11.7 ms | 55.0 ms | 22.4 ms | 140 ms |

On a laptop RTX 4060 (one BioTISR field, 9 acquisitions of 512 x 512, published 0.49M CCPs weights) a new acquisition calibrated from scratch inside a run takes 74.7 ms with one pass and 200 ms with 8 passes, against 1404 and 1462 ms with the CPU calibration.

## Time-lapse: calibrate once (v0.2)

On a CPU the calibration dominates the run time, and even on a GPU one good calibration can beat a fresh one on every dim acquisition (below). In a time-lapse the illumination pattern usually stays put between frames, so calibrate once and reuse it:

```bash
sim-softcond recon timelapse.tif -w CCPs-b16 --tta 1 --reuse-calibration --save-calibration scope.json   # calibrates on the brightest acquisition
sim-softcond recon next_run.tif  -w CCPs-b16 --tta 1 --load-calibration scope.json                       # reuses it, no recalibration
```

The calibration comes from the brightest acquisition (`--calibrate-on brightest`, the default, or give an index). Measured on 10 held-out BioTISR CCPs fields, 9 acquisitions each (3 timepoints x 3 signal levels): with the published 0.49M CCPs weights, one calibration from the brightest acquisition reused on all 9 gives a higher fit-PSNR than calibrating each acquisition on its own frames, +0.46 dB at the lowest signal (30 of 30) and +0.20 dB at the middle one (23 of 30), a tie at the highest (+0.01), and a similar gain at timepoints 10 and 20 (+0.25, +0.21) as at timepoint 1 (+0.20). This is one instrument and one structure over 3 timepoints. A calibration taken from the dimmest acquisition and reused is 1.2 and 2.4 dB worse on the middle and highest signal. Reuse assumes the illumination pattern does not move between acquisitions: on simulated data a new set of phase offsets breaks it (tested), how much drift is tolerable is not measured, on BioTISR it held from timepoint 1 to 20. Recalibrate after you change the pattern, the objective or the camera. With a CUDA GPU the cached Wiener step runs on the GPU (`--gpu-wiener auto`, equal to the CPU path within about 1e-6 (measured maximum 1.13e-6)). A reloaded calibration rebuilds exactly the same Wiener filters as the acquisition it came from (tested). Measured in a separate v0.2 run (calibration on the CPU) on one real BioTISR field (9 acquisitions, 512 x 512), 0.49M network, laptop RTX 4060: 1.79 s per acquisition when each is calibrated on the CPU, 32.5 ms (31 per second) with one calibration reused and `--tta 1`, 208 ms with `--tta 8`. On an H100 (one field, 9 acquisitions x 3 repeats, median of 26 timings after the first): 1.02 s calibrated each time, 12.1 ms (83 per second) reused with `--tta 1`, 79.6 ms with `--tta 8`.

A reused calibration is only as good as the acquisition it came from. The published weights are not robust to a wrong carrier frequency (a 2 % error costs CCPs and F-actin their whole gain), the robust ones are (above). Check `_calibration.json` and `_warnings.txt`, and recalibrate after changing the objective, the grating or the camera.

## FIJI

`fiji/SIM_SoftCond.ijm`: Plugins > Macros > Install..., open the raw stack (or pick its file in the dialog), run the macro, pick the weights file. It saves the stack to a TIFF, calls the command line tool and opens the reconstruction and the diagnostics with their pixel size set.

- Pixel size: read from the image (Image > Properties) when the dialog says 0, otherwise the weights file's training value with a warning. NA and emission wavelength (nm) default to the weights file's values. A pixel size more than 5 % from the training value is warned about.
- Wiener calibration: every acquisition (published path), once and reused for the time-lapse (saved as `calibration_saved.json`), or loaded from a file.
- Calibration warnings (low modulation, carrier spread across angles) are printed to the Log and shown in a dialog.

`fiji/SIM_SoftCond_Calibrate.ijm`: adapts the weights to your microscope from 2 to 10 fields with a high-SNR reference, from FIJI (see Calibrating to your microscope). It can build the pairs folder from open images, one field at a time.

Headless use:

```bash
fiji-linux-x64 --headless --console --run SIM_SoftCond.ijm \
  'exe="sim-softcond",weights="biosr-CCPs-unet-w2-b16.pt",input="raw.tif",tta=8,order="angle-major",pixel_um=0,na=0,wavelength_nm=0,calmode="once, reuse for the time-lapse",calfile="",diag=true,outdir="out"'
fiji-linux-x64 --headless --console --run SIM_SoftCond_Calibrate.ijm \
  'exe="sim-softcond",weights="biosr-CCPs-unet-w2-b16.pt",pairs="pairs",output="mine.pt",steps=1000,pixel_um=0,na=0,wavelength_nm=0,build=false,field=""'
```

## Python

```python
from simsoftcond import load_weights, reconstruct
from simsoftcond.io import read_any
model, meta = load_weights("biosr-F-actin-unet-w2.pt", device="cuda")
out = reconstruct(read_any("raw.tif"), model, meta, tta=8, device="cuda")
out["sr"], out["wiener"], out["tta_std"], out["departure"], out["calibration"]

# time-lapse: calibrate once, reuse
import json
from simsoftcond.physics import calibrated_processor, calibration_state, normalize
a = read_any("timelapse.tif")
stacks = a.reshape(-1, 9, *a.shape[-2:])
ph = meta["physics"]                                            # pass your microscope's optics if they differ
p = calibrated_processor(normalize(stacks[0]), pixel_size_um=ph["pixel_size_um"], na=ph["na"],
                         n_immersion=ph["n"], wavelength_um=ph["wavelength_um"])
json.dump(calibration_state(p, meta["physics"]), open("scope.json", "w"))
frames = [reconstruct(st, model, meta, tta=1, device="cuda", calibration=p, diagnostics=False)["sr"] for st in stacks]
```

## Outputs

| file | what it is |
|---|---|
| `_sr.tif` | reconstruction, 2x the raw sampling, values in [0, 1] |
| `_wiener.tif` | the Wiener SIM image the network is conditioned on, calibrated from the raw frames themselves |
| `_tta_std.tif` | spread of the 8 flip and rotation predictions. High where the network is unstable |
| `_departure.tif` | low-pass difference between the reconstruction and the gain-matched Wiener image. High where the network adds or removes structure the Wiener image does not show at its own resolution. It also lights up where the network removes noise, so it marks where to look, not where the output is wrong |
| `_calibration.json` | per angle: carrier in cycles per um, pattern period in nm, phase steps, modulation, warnings |

## How it works

1. The 9 frames are scaled to [0, 1] by their 0.1 and 99.9 percentiles.
2. A generalised Wiener SIM reconstruction (napari-sim-processor, Bassi and Neil, BSD-3) is calibrated on those frames: carrier, phases and modulation come from the noisy data, with no ground truth and no separate calibration image.
3. The Wiener image is reduced to the raw grid by 2 x 2 averaging and stacked with the frames as a 10th input channel.
4. A U-Net (base width 128, 2x pixel-shuffle head) maps the 10 channels to the super-resolved image. The output is the mean over the 8 flips and rotations.

Steps 1 to 4 are byte for byte the pipeline the weights were trained and evaluated with. `scripts/parity_biosr.py` checks this on held-out BioSR cells against the published evaluation.

## Validated scope

| structure | held-out PSNR, this tool | same U-Net without the Wiener channel | cells x levels |
|---|---|---|---|
| CCPs | 32.04 dB | 31.49 dB | 9 x 9 |
| ER | 26.97 dB | 25.80 dB | 11 x 6 |
| F-actin | 29.96 dB | 28.32 dB | 8 x 12 |
| Microtubules | 30.96 dB | 27.38 dB | 9 x 9 |

Training and test data: BioSR (Qiao et al., Nature Methods 2021), 2D-SIM, 3 angles x 3 phases, raw pixel 62.6 nm, test cells never seen in training.

### On another microscope

Measured on BioTISR CCPs (TIRF-SIM, a different instrument, 61.2 nm raw pixel), 10 held-out cells, with the CCPs weights unchanged and `--pixel-size 0.0612`:

| | PSNR after a per-image gain and offset fit |
|---|---|
| sim-softcond, BioSR weights, no retraining | 26.52 dB |
| same network trained without the Wiener channel | 25.38 dB |
| Wiener image alone | 24.79 dB |

The reconstructions show the same structures as the BioTISR ground truth, on a clean dark background. Plain PSNR is low (15.0 dB) because the BioTISR ground truth sits on a raised, textured background that the BioSR-trained network does not reproduce. A network trained on the instrument's own data is still better (about 1.6 dB in the same fit-PSNR on the first timepoint), so treat these weights as a strong start on a new instrument, not a finished model for it.

### Calibrating to your microscope

Image a few fixed fields twice: at your working signal (the raw 9-frame stacks you will reconstruct) and at high signal, reconstructed with your usual SIM software (the reference). Put them in one folder as `<field>_ref.tif` (reference, twice the raw size) and `<field>_raw*.tif` (one or more raw stacks of that field), then:

```bash
sim-softcond calibrate my_pairs/ --weights CCPs -o ccps-mymicroscope.pt --pixel-size 0.0612
sim-softcond recon cell01.tif --weights ccps-mymicroscope.pt
```

This fine-tunes with the training loss for 1000 steps (about 25 s on an H100) and writes a normal weights file that records the base model, the fields used and the settings (`sim-softcond info ccps-mymicroscope.pt`).

Measured on BioTISR CCPs, 10 held-out cells, 3 different sets of calibration fields per size, gain in fit-PSNR over the uncalibrated BioSR weights:

| calibration fields | gain (3 sets) | share of the gap to a network trained on 50 fields |
|---|---|---|
| 1 | -0.98, +0.71, +0.91 dB | 13 % (one field can hurt) |
| 2 | +0.54, +0.83, +0.71 dB | 43 % |
| 5 | +0.71, +0.79, +0.72 dB | 46 % |
| 10 | +0.83, +0.81, +0.98 dB | 54 % |

Use at least 2 fields. The network also learns the reference's background and texture, so a reference with reconstruction artefacts passes them on.

On your own microscope, first compare `_sr.tif` with `_wiener.tif` and read the calibration report. `--pixel-size`, `--wavelength` and `--na` change the Wiener step only, the network still expects BioSR-like sampling (raw pixel near 62 nm, 3 x 3 frames).

## Tests

v0.3 adds `tests/test_gpucal.py` (the GPU calibration gives the CPU estimates and Wiener image, `reconstruct` with `gpu_calibration="off"` (CPU) and `"on"` (GPU) gives the same Wiener channel and output, and the default uses the GPU on CUDA). v0.2 adds `tests/test_calibration_reuse.py` (saved and reloaded calibrations rebuild identical filters, a reused calibration equals the acquisition's own on the same stack and tracks it on a new object under the same pattern, a new set of phase offsets breaks it, the brightest acquisition is the default calibration source, the CLI save, load and reuse paths, short weight names).

```bash
pip install "sim-softcond[test]"
pytest tests            # unit tests, simulator-based calibration, forward model and calibrate (28 tests, 2 need CUDA)
```

## Licence and credit

Vendored calibration and reconstruction code: napari-sim-processor, Copyright (c) 2022 Andrea Bassi and Mark Neil, BSD-3-Clause (`src/simsoftcond/_vendor`). Data for the shipped weights: BioSR, Qiao et al. 2021.
