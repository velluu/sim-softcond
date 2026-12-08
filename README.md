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

It works like FIJI's other deep-learning plugins (StarDist, CSBDeep, DeepImageJ): it runs on the open image and you pick the model by name.

1. Restart FIJI after the install and open a raw SIM stack: 9 frames per acquisition (3 angles x 3 phases), or T x 9 frames for a time-lapse. A 9-channel hyperstack works too.
2. Choose **Plugins > SIM SoftCond > SIM SoftCond Reconstruct**, pick the model of the structure you imaged and the frame order (`p,a` = the phases of angle 1, then angle 2, the fairSIM notation).
3. FIJI opens `<image>_SR` with its pixel size set. Under **Show** you can also open the widefield image, the Wiener SIM image and two diagnostic maps. Pixel size, NA, wavelength, parameter estimation and the output folder are under **Advanced options**.

**Plugins > SIM SoftCond > SIM SoftCond Adapt to my microscope** fine-tunes a model with 2 to 10 fields that have a high-signal reference ([guide](docs/guide.md#adapting-to-your-microscope)).

For batch work both commands run from a macro or headless on a file, see the [guide](docs/guide.md#fiji).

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
| `_tta_std.tif`, `_departure.tif` | diagnostic maps: the spread over flips and rotations, and where the result departs from the Wiener image ([what they show](docs/guide.md#outputs)) |
| `_calibration.json` | the measured pattern (angles, period, phases, modulation) and the settings used |
| `_warnings.txt` | every warning of the run, empty when there are none |

## Weights

| short name | network | use |
|---|---|---|
| `<structure>-b16-robust` | U-Net, 0.49M parameters, 2 MB | recommended |
| `<structure>-b16` | U-Net, 0.49M parameters, 2 MB | the published model, the starting point for calibration |
| `<structure>` | U-Net, 31.4M parameters, 126 MB | from the release page |

`<structure>` is `CCPs`, `Microtubules`, `F-actin` or `ER`, trained on BioSR. Use the weights of the structure you imaged.

## Requirements

- macOS on Apple Silicon, Linux (x86-64 or ARM64) or Windows. Intel Macs are not supported: PyTorch 2.4 and newer is not built for them.
- An NVIDIA GPU is optional. A 512 x 512 acquisition takes about 35 ms on an H100, 68 ms on a laptop RTX 4060 and 1.2 to 1.6 s on a laptop CPU (Core Ultra 9 185H), after the first acquisition (0.49M network, one pass).
- Raw data: 2D-SIM with 3 angles x 3 phases, full camera frames ([why full frames](docs/guide.md#crops)).

Every change is tested on Linux (Ubuntu), macOS (Apple Silicon) and Windows (Server 2025), and the installers are installed, used and removed on each.

## Cite

A paper describing the method is in preparation. Until it is out, please cite this repository.

## Licence

BSD-3-Clause, see [LICENSE](LICENSE). The calibration and Wiener reconstruction in `src/simsoftcond/_vendor` are from napari-sim-processor, Copyright (c) 2022 Andrea Bassi and Mark Neil, BSD-3-Clause. Training data of the shipped weights: BioSR (Qiao et al., Nature Methods 2021), which its authors make freely available for non-commercial use with citation. Please treat the weights the same way and cite BioSR with them.
