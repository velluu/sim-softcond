<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-wordmark-dark.svg">
    <img src="docs/images/logo-wordmark-light.svg" alt="sim-softcond" width="420">
  </picture>
</p>

<p align="center"><b>Super-resolved structured illumination microscopy from the raw frames, in FIJI, from the command line or from Python.</b></p>

<p align="center">
  <a href="https://github.com/velluu/sim-softcond/actions/workflows/tests.yml"><img src="https://github.com/velluu/sim-softcond/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/velluu/sim-softcond/actions/workflows/installers.yml"><img src="https://github.com/velluu/sim-softcond/actions/workflows/installers.yml/badge.svg" alt="installers"></a>
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-informational" alt="macOS, Linux, Windows">
  <img src="https://img.shields.io/badge/python-3.10%2B-informational" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-BSD--3--Clause-informational" alt="BSD-3-Clause"></a>
</p>

<p align="center"><img src="docs/images/hero.png" alt="Widefield, Wiener SIM, sim-softcond and the reference SIM image of four BioSR structures" width="100%"></p>

> **What it is for:** 2D-SIM with 3 angles x 3 phases. The shipped models are trained on BioSR (TIRF-SIM and GI-SIM, 62.6 nm camera pixels, 488 nm excitation) for four structures: CCPs, microtubules, F-actin and ER. Other structures and other microscopes need **Adapt to my microscope** with a few reference fields. Not for 3D-SIM or 5-phase data. Details in [what it is tested on](#what-it-is-tested-on-and-where-it-stops).

sim-softcond reconstructs 2D-SIM with a small neural network that sees the nine raw frames together with a Wiener SIM image calibrated from those same frames. On held-out BioSR cells this 0.49-million-parameter network scores a higher PSNR than a 125-million-parameter network trained on the raw frames alone, in all four structures.

<p align="center">
  <a href="https://github.com/velluu/sim-softcond/releases/latest"><b>Download</b></a> &nbsp;·&nbsp;
  <a href="docs/guide.md"><b>Guide</b></a> &nbsp;·&nbsp;
  <a href="#cite"><b>Cite</b></a>
</p>

## Install

Download the file for your computer from the [latest release](https://github.com/velluu/sim-softcond/releases/latest), unpack it, then:

| your computer | to install |
|---|---|
| **macOS** (Apple Silicon) | double-click `Install sim-softcond.command` |
| **Linux** | run `bash install.sh` in the unpacked folder |
| **Windows** | double-click `Install sim-softcond.bat` |

The downloads are not signed. If macOS says it cannot check the file, open System Settings > Privacy & Security and click **Open Anyway**. If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.

The installer downloads Python and PyTorch (the CUDA build on a PC with an NVIDIA GPU), puts the tool and its weights in a folder of its own, adds **Plugins > SIM SoftCond** to FIJI and checks the result. It needs internet and takes a few minutes. Each download's `README.txt` says where it installs and how to remove it. To install into a Python environment of your own instead, see [Install with pip](docs/guide.md#install-with-pip-without-the-installer).

## Use it in FIJI

The dialog follows FIJI's deep-learning plugins (StarDist, CSBDeep): it runs on the open image, the model is picked by name and the rarely needed settings sit under Advanced options. Like fairSIM and MUSICAL it asks for the optics up front, and frame order and parameter estimation use fairSIM's names. Unlike those plugins it is installed with its own installer for now. The commands are ready to be served from a FIJI update site too, with the engine from the installer ([docs/update-site.md](docs/update-site.md)).

1. Restart FIJI after the install and open a raw SIM stack: 9 frames per acquisition (3 angles x 3 phases), or T x 9 frames for a time-lapse. A 9-channel hyperstack works too. The whole frame is always used: the pattern estimation needs full frames. The image needs its pixel size (Image > Properties), or type it in the dialog: FIJI opens BioSR's `.mrc` files without one, enter 62.6 nm for them.
2. Choose **Plugins > SIM SoftCond > SIM SoftCond Reconstruct**, pick the model of the structure you imaged, the frame order (`p,a` = phases fastest, fairSIM's default and the OMX order) and, if they differ from the model's, your pixel size, NA and emission wavelength.
3. FIJI opens `<image>_SR` with its pixel size set, and the Log shows the pattern it found (angle, period and modulation per angle). Under **Show** you can also open the widefield image, the Wiener SIM image and two diagnostic maps. Parameter estimation, the model file and the output folder are under **Advanced options**.

**Plugins > SIM SoftCond > SIM SoftCond Adapt to my microscope** fine-tunes a model with 2 to 10 fields that have a high-signal reference ([guide](docs/guide.md#adapting-to-your-microscope)).

Both commands can be recorded with Plugins > Macros > Record... and looped over files:

```
run("SIM SoftCond Reconstruct", "model=F-actin frameorder=[p,a (phases fastest: fairSIM default, OMX)] show=[result only] pixel_nm=0 na=0 wavelength_nm=0 calmode=[every acquisition] tta=8");
```

Headless use is in the [guide](docs/guide.md#fiji).

## What it is tested on, and where it stops

- **Tested on:** BioSR (TIRF-SIM and GI-SIM, 2D, 3 angles x 3 phases, 62.6 nm camera pixels, 488 nm excitation), four structures, cells held out from training. A second dataset (BioTISR) and W2S in the paper.
- **The structure must match the model.** A model applied to another structure can invent or remove structure without any warning: the CCPs model on microtubules drew the filaments as chains of beads, worse than the widefield image. For structures other than the four, use **Adapt to my microscope** with a few reference fields, and compare with a classical reconstruction.
- **Other pixel sizes** (for example 80 nm on an OMX) are resampled to the 62.6 nm the models were trained on, and the result back to twice your sampling (on BioSR resampled to 80 nm this recovered 1.2 to 4.2 dB over running at the camera grid).
- **Not supported yet:** 3D-SIM and 5-phase data. Patterns coarser than about 0.75 of the detection cut-off (for example some chip-based SIM) are not found by the default search (a warning says so): give their period in **Pattern period** (Advanced options, `--pattern-period`) and the search looks there.
- **Intensities:** each acquisition is scaled to 0 to 1 on its own, so the result is not for photometry across a time-lapse.
- **Memory:** the 2 MB models need about 5 GB of RAM for a 2048 x 2048 frame. The optional 31.4M models need about 34 GB for that frame.
- **Compared with fairSIM** on held-out BioSR cells (below). Not yet compared with HiFi-SIM or commercial software, or on data from another microscope.

## Compared with fairSIM

fairSIM 1.5.0 (the FIJI SIM plugin) and sim-softcond on the same raw frames of 8 held-out BioSR cells, every signal level (72 stacks), fairSIM's Wiener parameter, apodization and attenuation tuned on a training cell. PSNR against BioSR's high-signal reference, mean of 2 cells:

| structure | low signal | medium | high |
|---|---|---|---|
| CCPs | 37.7 vs 33.1 dB | 38.7 vs 36.2 | 40.1 vs 37.7 |
| Microtubules | 32.2 vs 28.8 | 33.6 vs 30.1 | 37.4 vs 33.6 |
| F-actin | 29.7 vs 28.3 | 30.8 vs 29.3 | 32.3 vs 30.6 |
| ER | 30.1 vs 26.8 | 32.8 vs 30.3 | 37.3 vs 34.9 |

sim-softcond is ahead on all 72 stacks, by 1.1 to 6.3 dB (median 2.3), and also against fairSIM's best setting picked on each test image (median 2.0 dB). fairSIM's own pattern fit failed at low signal on 21 of the 72. Two things favour fairSIM: at high signal with its default settings it agrees with the reference down to finer detail (FRC) on 16 of 56 stacks (F-actin, one microtubule cell, ER at its top level: 111 against 144 nm), at a PSNR cost of 1.9 to 14.4 dB; and the reference is BioSR's own processed reconstruction, which sim-softcond was trained to reproduce, so PSNR rewards its look. A comparison without a reference (two independent acquisitions, beads) is not done yet.

<p align="center"><img src="docs/images/fairsim-comparison.png" alt="Widefield, fairSIM tuned, sim-softcond and the reference on held-out BioSR cells at low and medium signal" width="100%"></p>

## Use it from the command line

```bash
sim-softcond recon raw.tif --weights F-actin-b16-robust -o cell1
```

This writes `cell1_sr.tif` (the reconstruction), `cell1_wiener.tif`, two diagnostic maps, `cell1_calibration.json` and `cell1_warnings.txt`. For a time-lapse add `--reuse-calibration`. All options are in the [guide](docs/guide.md#command-line).

## Use it from Python

```python
from simsoftcond import load_weights, read_any, reconstruct, split_acquisitions

model, meta = load_weights("biosr-F-actin-unet-w2-b16-robust.pt", device="cpu")
acqs = split_acquisitions(read_any("raw.tif"))       # (T, 9, H, W)
out = reconstruct(acqs[0], model, meta, tta=8, device="cpu")
sr = out["sr"]                                       # also wiener, tta_std, departure, calibration
```

## How it works

<p align="center"><img src="docs/images/pipeline.png" alt="Raw frames, pattern calibration, Wiener image, network, result" width="100%"></p>

The illumination pattern (angles, period, phases) is measured from the raw frames of each acquisition, so no pattern calibration from the microscope is needed. The network then gets both the raw frames and the Wiener image computed from them.

## What you get

| file | what it is |
|---|---|
| `_sr.tif` | the reconstruction at twice the raw sampling, with its pixel size in µm |
| `_wiener.tif` | the Wiener SIM image the network is conditioned on |
| `_tta_std.tif`, `_departure.tif` | diagnostic maps (`<image>_spread` and `<image>_vs_Wiener` in FIJI): the spread over flips and rotations, and where the result differs from the Wiener image ([what they show](docs/guide.md#outputs)). They do not catch a model used on the wrong structure |
| `_calibration.json` | the measured pattern (angles, period, phases, modulation) and the settings used |
| `_warnings.txt` | every warning of the run, empty when there are none |

## Weights

| short name | network | use |
|---|---|---|
| in FIJI | on the command line | network | use |
|---|---|---|---|
| `F-actin` ... | `<structure>-b16-robust` | U-Net, 0.49M parameters, 2 MB | recommended, trained to tolerate a poor pattern fit |
| `F-actin (paper version)` ... | `<structure>-b16` | U-Net, 0.49M parameters, 2 MB | the model of the paper, the starting point for Adapt to my microscope |
| From file... | `<structure>` | U-Net, 31.4M parameters, 126 MB | from the release page, needs much more memory |

`<structure>` is `CCPs`, `Microtubules`, `F-actin` or `ER`, trained on BioSR. Use the model of the structure you imaged.

## Requirements

- macOS on Apple Silicon, Linux (x86-64 or ARM64) or Windows. Intel Macs are not supported: PyTorch 2.4 and newer is not built for them.
- An NVIDIA GPU is optional. A 512 x 512 acquisition takes about 35 ms on an H100, 68 ms on a laptop RTX 4060 and 1.2 to 1.6 s on a laptop CPU (Core Ultra 9 185H), after the first acquisition (0.49M network, one pass). With FIJI's default of 8 flip and rotation averages and the pattern estimation on the CPU, a 502 x 502 acquisition takes about 2.6 s on 8 CPU threads and a 2048 x 2048 one about 44 s (5 GB of RAM). FIJI prints an estimate before each run and shows a progress bar; press Esc to cancel, as in other ImageJ commands.
- Raw data: 2D-SIM with 3 angles x 3 phases, full camera frames ([why full frames](docs/guide.md#crops)).

Every change is tested on Linux (Ubuntu), macOS (Apple Silicon) and Windows (Server 2025), and the installers are installed, used and removed on each.

## Cite

A paper describing the method is in preparation. Until it is out, please cite this repository.

## Licence

BSD-3-Clause, see [LICENSE](LICENSE). The calibration and Wiener reconstruction in `src/simsoftcond/_vendor` are from napari-sim-processor, Copyright (c) 2022 Andrea Bassi and Mark Neil, BSD-3-Clause. Training data of the shipped weights: BioSR (Qiao et al., Nature Methods 2021), which its authors make freely available for non-commercial use with citation. Please treat the weights the same way and cite BioSR with them.
