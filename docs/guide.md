# sim-softcond guide

Everything beyond the [README](../README.md): input files, crops, all command-line options, time-lapse, adapting the weights to your microscope, FIJI details, the Python API, outputs and tests.

## First reconstruction from the command line

1. Save the raw frames of one acquisition as a TIFF stack of 9 frames, angle-major (the 3 phases of angle 1, then angle 2, then angle 3). A time-lapse is one stack of T x 9 frames.
2. Run

   ```bash
   sim-softcond recon raw.tif --weights F-actin-b16-robust -o cell1
   ```

3. Open `cell1_sr.tif` in FIJI. Its pixel size is half the raw pixel size: `--pixel-size` if you give it, else the one the raw TIFF stores (ImageJ or OME metadata, as the FIJI macro reads it), else the training value 0.0626 um. `cell1_calibration.json` says which one was used (`pixel_size_from`).
4. Read `cell1_warnings.txt`. Warnings about low modulation, pattern angles that are not evenly spaced or carriers that differ across angles mean the Wiener calibration is unreliable for that acquisition. Acquisitions are numbered from 1, as FIJI numbers the frames of `cell1_sr.tif`. On a time-lapse whose dim acquisitions warn, try `--reuse-calibration`: the calibration of the brightest acquisition is then used for all of them. Each acquisition is still checked for its own pattern, and one too weak to use (dark, out of focus, no pattern) is warned.

## Input files

- One raw stack per file: TIFF (`.tif`, `.tiff`, `.btf`, OME-TIFF, ImageJ hyperstacks, compressed TIFF), MRC or `.npy`, any integer or float pixel type. A file that holds several image series (several positions, or a preview image) or several colours is refused with what it holds: save each position and colour as its own stack and give each colour its own `--wavelength`.
- Saturated or hot pixels are warned when more than 0.01 % of the pixels sit at the maximum. They take over the intensity scaling the network was trained with: from about 0.1 % hot pixels the reconstruction fails (saturated pixels in bright structure: 0.5 % still gave a correlation of 0.98 with the clean result, 1 % gave 0.87 and a wrong calibration). Lower the exposure, or correct hot pixels first.

## Crops

The Wiener step finds the illumination pattern from the frames themselves, and it needs the full field to do so.

- On BioTISR test data (CCPs Cell_006, 9 full 512 x 512 px frames at 3 signal levels) the full frame calibrated right in 3 of 3 at the highest level, 1 of 3 at the middle one and 0 of 3 at the lowest. On crops of 64 to 384 px of the 4 good frames it found the pattern in only 4 of 48 tries (all 4 at 384 px, none of 36 at 64 to 256 px): it locked onto the sample's own structure instead. The tool warns when this happens (pattern angles not evenly spaced). On these stacks plus one BioSR ER stack (130 calibrations) it flagged all 122 wrong calibrations and none of the 8 right ones.
- BioSR's own full test frames trip the same warning at the lowest signal: 37 of 111 acquisitions at levels 1 to 3, none of 213 at the higher levels.
- On BioSR test cells (72 acquisitions per setting), a crop reconstructed on its own scored below the same region cut from the full-frame reconstruction: 1.3 to 1.8 dB lower at 128 px and 0.4 dB lower at 256 px (PSNR after a linear fit of the intensities to the ground truth), or 3.8 to 4.6 dB and 2.7 dB with the plain PSNR of the published evaluation. The crop was worse in 67 to 71 of the 72.

So reconstruct the full frame and crop the result. If your camera records only a small region, calibrate once on a bright, dense sample recorded with the same region and settings (for example a bead layer), keep that calibration only if its `_warnings.txt` has no pattern-angle warning, and reuse it with `--load-calibration` (frames of the same size). This route is not tested on a real microscope yet.

## Weights

| short name | file | network | size |
|---|---|---|---|
| `<structure>-b16-robust` | `biosr-<structure>-unet-w2-b16-robust.pt` | U-Net, 0.49M parameters, trained to tolerate a poor calibration. Recommended | 2 MB |
| `<structure>-b16` | `biosr-<structure>-unet-w2-b16.pt` | U-Net, 0.49M parameters, the published model | 2 MB |
| `<structure>` | `biosr-<structure>-unet-w2.pt` | U-Net, 31.4M parameters, up to 0.77 dB better, 62x more compute | 126 MB |

The 2 MB networks come with the installer and are in `weights/` of this repository. The 31.4M networks (126 MB each) are on the release page. They need much more memory: about 34 GB of RAM and 9 minutes on 32 CPU threads for one 2048 x 2048 acquisition (the 2 MB networks: about 5 GB and under a minute). `<structure>` is `CCPs`, `Microtubules`, `F-actin` or `ER`. Use the weights of the structure you imaged: a model used on another structure can invent or remove structure without any warning (the CCPs model on microtubules drew filaments as chains of beads). `sim-softcond info <file>` prints what a weights file was trained on.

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
| `--pixel-size`, `--na`, `--wavelength` | your optics: raw pixel at the sample in um (for example 0.08), NA, emission wavelength in um (for example 0.525). A pixel size more than 5 % from the model's is handled by Fourier-resampling the frames to the model's sampling (62.6 nm for the shipped models) and the result back to twice your sampling |
| `--no-resample` | run the network on your camera grid as it is (the 0.5 behaviour) |
| `--reuse-calibration` | time-lapse: calibrate once and reuse it, on the brightest acquisition or on `--calibrate-on N` (numbered from 1) |
| `--save-calibration CAL.json`, `--load-calibration CAL.json` | keep a calibration and reuse it in later runs on frames of the same size |
| `-o PREFIX` | results go to `PREFIX_sr.tif` and so on. A folder (existing, or ending in `/`) puts `<input name>_softcond_sr.tif` and so on in it |
| `--device cpu` | force the CPU. Also `cuda`, `cuda:1` (a second GPU) or `mps` (Apple GPU, untested) |
| `--no-diagnostics` | skip the three diagnostic maps (the reconstruction, `_calibration.json` and `_warnings.txt` are still written) |
| `--debug` | show the full Python traceback on an error |

Time-lapse: with `--reuse-calibration` the calibration comes from the brightest acquisition and is applied to every acquisition. On a stable pattern this is faster and, at low signal, better than calibrating each dim acquisition on its own frames. Every acquisition is checked for its own pattern (its strength relative to the calibration acquisition's is in `_calibration.json`, `pattern_strength_ratio`), and one below a quarter of it is warned (measured on one BioTISR cell calibrated at signal level 2, t01: the lowest level 1 gave 0.41 at t01, 0.26 at t10 and 0.13 at t20, so its most bleached acquisition is warned, level 2 gave 0.44 at t20, a dark frame 0.15, 1.5 px of defocus blur 0.09).

## Adapting to your microscope

The weights were trained on BioSR (one microscope). On another microscope, calibrate them with a few fields that have a high-SNR reference:

1. Image 2 to 10 fixed fields twice: at your working signal (raw 9-frame stacks) and at high signal, reconstructed with your usual SIM software (the reference).
2. Put them in one folder as `<field>_ref.tif` (reference, twice the raw size in each direction) and `<field>_raw*.tif` (one or more raw stacks of that field). The reference must sit on the raw frames: a shift of one output pixel (about 31 nm) cost 4.2 to 6.6 dB in an audit. `calibrate` checks each field against the widefield of its raw frames: a reference more than half an output pixel off is shifted back onto them (`--no-register` turns that off), a flipped reference or one of another field stops the run with a message. On 48 BioSR pairs the references sat within 0.32 output pixels, correlation 0.70 to 0.95. Give your real pixel size: the new model stores it and is used at that sampling.
3. Run (start from the `-b16` weights of your structure: the numbers below were measured that way, the `-b16-robust` weights were not tested as a starting point)

   ```bash
   sim-softcond calibrate my_pairs/ --weights CCPs-b16 -o ccps-mymicroscope.pt --pixel-size 0.0612
   sim-softcond recon cell01.tif --weights ccps-mymicroscope.pt
   ```

4. With 3 or more fields, `calibrate` holds the last field out, fine-tunes on the others and prints that field's PSNR against its reference before and after, with a warning if it got worse (as Noise2Void's FIJI trainer keeps a validation image; `--use-all-fields` trains on every field instead). It also prints how well the network fits your reference fields before and after (lower is better), warns if it did not improve, and prints the Wiener-calibration warnings of each raw stack (a stack with such a warning trains on a wrong Wiener image: replace it or leave it out). The fit is measured on the fields in the pairs folder, so it is not a test: before using the new weights, reconstruct a field that is not in the folder with the old and the new weights and compare both with its reference.

Time-lapse: "once, reuse" keeps the pattern phases of the calibration acquisition, and warns when an acquisition's phase moved more than 45 degrees from them (on BioSR without drift the measured movement stays under 32 degrees from signal level 2 up). For a pattern whose phase drifts (possible with chip-based phase stepping) choose "once for the pattern, phases every acquisition" (`--reuse-calibration --refit-phases`): the pattern direction, period and modulation come from the brightest acquisition, the phases from each acquisition. In a simulated drift test the reused phases lowered the paper CCPs model from 0.60 to 0.43 correlation with the truth, the re-fit brought it back to 0.60 (the robust models moved little either way).

Use at least 2 fields: on a second microscope (BioTISR) 2 fields gave +0.54 to +0.83 dB, while a single field lost 0.98 dB in one of three tries. The network also learns the reference's background and texture, so a reference with reconstruction artefacts passes them on.

## FIJI

The installer adds Plugins > SIM SoftCond > SIM SoftCond Reconstruct and > SIM SoftCond Adapt to my microscope to every FIJI it finds, with the program and the models filled in. For a FIJI installed later, or one in an unusual place, run (with the default install folder):

- macOS: `bash ~/Library/Application\ Support/sim-softcond/bin/sim-softcond-add-to-fiji /path/to/Fiji.app`
- Linux: `bash ~/.local/share/sim-softcond/bin/sim-softcond-add-to-fiji /path/to/Fiji.app`
- Windows, in PowerShell: `powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\sim-softcond\bin\sim-softcond-add-to-fiji.ps1" -Fiji C:\path\to\Fiji.app` (in Command Prompt, write `%LOCALAPPDATA%` instead of `$env:LOCALAPPDATA`)

Restart FIJI afterwards. On Linux, FIJI needs a UTF-8 locale (the desktop default) to use an install folder with letters outside ASCII. A FIJI you cannot write into (one an administrator installed in C:\Program Files, /Applications or /opt) is skipped with a message; a FIJI in your own folders works.

The dialog follows StarDist's layout and fairSIM's names:

| field | what it does |
|---|---|
| Model | the network of the structure you imaged, trained on BioSR. The plain names (F-actin ...) are recommended, "(paper version)" are the models of the paper. "From file..." takes a .pt file (Advanced options), for example one written by Adapt to my microscope or the 31.4M weights from the release page. A model used on another structure can invent or remove structure |
| Frame order (fastest first) | `p,a`: the 3 phases of angle 1, then of angle 2, then of angle 3 (fairSIM's default, the OMX order). `a,p`: the 3 angles of phase 1, then phase 2 ... |
| Pixel size, NA, wavelength | your optics, back to 0 at every run: pixel size 0 = from the image (an image without one is refused, so the scale of the result is never a guess), NA and wavelength 0 = the model's |
| Show | the result only, or also the widefield (mean of the 9 frames), the Wiener SIM image and the two diagnostic maps. "Result only" writes only the result, its report and its warnings |
| Advanced options | the model file, the pattern period (0 = search; give it for chip-based SIM or fringes coarser than about 0.75 of the detection cut-off, which the default search does not reach), parameter estimation (every acquisition, once for a time-lapse, or load a saved `calibration_saved.json`), flip and rotation averages, output folder |

While it runs, FIJI shows a progress bar (per acquisition, or every 50 steps in Adapt) and Esc cancels the run, as in other ImageJ commands: nothing half written is kept. The whole frame is always reconstructed: a selection on the image is ignored (the pattern estimation needs full frames), so crop the result. A colour image is refused: split the channels (Image > Color > Split Channels) and run each with its emission wavelength. A pixel size more than 5 % from the model's is handled by resampling the frames to the model's sampling and the result back.

The results open as `<image>_SR`, `<image>_widefield`, `<image>_Wiener`, `<image>_spread` and `<image>_vs_Wiener`, and are saved as `<image>_softcond_*.tif` in the output folder (empty = a new folder in FIJI's temporary folder, where they stay until you delete them). Only 2D-SIM with 3 angles x 3 phases is supported: when the pattern estimation warns and the frame count is a multiple of 15, the warning adds that 3D-SIM and 5-phase data are not supported.

Both commands can be recorded with Plugins > Macros > Record... The recorded line runs on the active image, so a batch loop opens each file and calls it:

```
list = getFileList("/path/to/raw/");
for (i = 0; i < list.length; i++) {
    open("/path/to/raw/" + list[i]);
    run("SIM SoftCond Reconstruct", "model=F-actin frameorder=[p,a (phases fastest: fairSIM default, OMX)] show=[result only] pixel_nm=0 na=0 wavelength_nm=0 calmode=[every acquisition] tta=8 outdir=[/path/to/out]");
    close("*");
}
```

A recorded line leaves the raw stack as the active image: use `selectWindow("<image>_SR")` to work on the result. Headless, give every field (a field left out is not filled from FIJI's memory), the full path of the installed command and the raw file with `input=` (the launcher in the Fiji.app folder, for example `fiji-linux-x64` on Linux with a current FIJI):

```bash
/path/to/Fiji.app/fiji-linux-x64 --headless --run /path/to/Fiji.app/scripts/Plugins/SIM_SoftCond/SIM_SoftCond_Reconstruct.ijm \
  'input="raw.tif",model="CCPs",frameorder="p,a (phases fastest: fairSIM default, OMX)",show="result only",pixel_nm=0,na=0,wavelength_nm=0,calmode="every acquisition",calfile="",tta=8,modelfile="",outdir="/path/to/out"'
```

With a pip install (below), install the macros by hand: copy `fiji/SIM_SoftCond.ijm` to `Fiji.app/scripts/Plugins/SIM_SoftCond/SIM_SoftCond_Reconstruct.ijm` and `fiji/SIM_SoftCond_Calibrate.ijm` to `.../SIM_SoftCond_Adapt_to_my_microscope.ijm`. In each, put the full path of the `sim-softcond` program in the `value="sim-softcond"` of the `exe` line and the full path of one of the `weights/*.pt` files in the `weights` line (`where.exe sim-softcond` on Windows, `which sim-softcond` on macOS and Linux). Restart FIJI.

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

`reconstruct` raises a `ValueError` with the reason for an acquisition it cannot use (blank, NaN, no pattern found), where the command line skips it: catch it in a loop over a time-lapse. With a reused calibration, `["calibration"]["acquisition_warnings"]` holds the warning for a pattern too weak to use.

## Outputs

| file | what it is |
|---|---|
| `_sr.tif` | reconstruction, twice the raw sampling, values 0 to 1. A time-lapse is saved as T frames. Each acquisition is scaled to 0 to 1 on its own (as in training), so intensities are not comparable across a time-lapse: use the raw frames for photometry |
| `_wiener.tif` | the Wiener SIM image the network is conditioned on |
| `_tta_std.tif` (`<image>_spread` in FIJI) | spread of the flip and rotation predictions. It mostly follows where the signal is: on BioTISR it marked the largest errors no better than the reconstruction's own brightness |
| `_departure.tif` (`<image>_vs_Wiener` in FIJI) | smoothed difference between the reconstruction and the gain-matched Wiener image, at about 300 nm and coarser (it keeps 21 % of a 333 nm grating, 6 % at 250 nm, under 1 % at the 188 nm diffraction limit). It marks where to look (added or removed structure, but also removed noise), not where the output is wrong, and it cannot show detail added or removed below the diffraction limit. It does not catch a model used on the wrong structure (audit 2026-12-08) |
| `_calibration.json` | per angle: direction, carrier frequency, pattern period, the phase of each of its 3 frames, modulation (for each acquisition, or once when a calibration is reused, then with each acquisition's `pattern_strength_ratio`), skipped acquisitions (numbered from 1), the pixel size and where it came from, the sampling the network ran at (`network_pixel_size_um`), timing and settings |
| `_warnings.txt` | every warning of the run (calibration, weak patterns, saturated pixels, skipped acquisitions, optics that differ from the training data), empty when there are none |

## Install with pip (without the installer)

For a Python environment you manage yourself. The release page has the wheel and `SHA256SUMS`.

1. Install PyTorch for your machine first, using the command pytorch.org gives for your system and CUDA version. On a machine without an NVIDIA GPU any recent PyTorch works. Then check it: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` must show 2.4 or newer, and `True` on a PC with an NVIDIA GPU. With an older PyTorch, step 2 replaces it with PyPI's build, which on Windows runs on the CPU only.
2. Install the package (add `[mrc]` to read `.mrc` files):

   ```bash
   pip install "sim_softcond-0.6.0-py3-none-any.whl[mrc]"        # the wheel from the release page; Windows: py -m pip install "..."
   ```

3. Check the install. It simulates an acquisition, needs no data and prints `SELFTEST PASS`:

   ```bash
   sim-softcond selftest
   ```

4. Tell the tool where the weights are (the `weights/` folder of this repository, plus the 31.4M networks from the release page if you want them):

   ```bash
   export SIMSOFTCOND_WEIGHTS=/path/to/weights          # Windows PowerShell: $env:SIMSOFTCOND_WEIGHTS="C:\path\to\weights"
   ```

   The Windows line holds for the open window only. To keep it: `setx SIMSOFTCOND_WEIGHTS "C:\path\to\weights"` and open a new window.

If a GPU run stops with a cuDNN or CUDA error, the PyTorch build does not match the GPU driver. Reinstall PyTorch with the build pytorch.org lists for your driver.

## Known limits of the installers

- Install folder names: on macOS and Linux a path containing " $ ` or \ is refused, on Windows one containing [ or ]. Avoid ! as well: the commands the installer prints then fail when pasted into bash or zsh. A comma makes the uv download step print a harmless "sed" message.
- Linux: FIJI needs a UTF-8 locale (the desktop default) to use an install folder with letters outside ASCII.
- The downloads are not signed (macOS: Open Anyway in System Settings > Privacy & Security; Windows: More info > Run anyway). Intel Macs are not supported: PyTorch 2.4 and newer is not built for them.
- A FIJI you cannot write into (one an administrator installed) gets no menu entries; the installer says so. Install FIJI in your own folders, or ask the administrator to run the add-to-FIJI command above with the full path of your install folder (on Windows, $env:LOCALAPPDATA in an administrator's own account points to theirs).
- The dependencies have minimum versions, not fixed ones: a later install gets newer PyTorch, NumPy and matplotlib than the tested ones.
- Uninstalling leaves matplotlib's font cache and settings folders (shared with other programs) and, with --prefix, a parent folder the installer created.
- Linux: with XDG_DATA_HOME set, the default install folder is $XDG_DATA_HOME/sim-softcond. macOS with bash as the login shell: the PATH line goes into ~/.bashrc, which Terminal does not read; run the command by its full path or add the line to ~/.bash_profile.
- Tested on every change (GitHub Actions): install, run and uninstall on Linux, macOS (Apple Silicon) and Windows Server with CPU PyTorch, with the FIJI folder given by hand. Tested by hand: the FIJI menu entries of 0.6.0 in a real FIJI 2.x on Linux (headless), the search for FIJI unpacked from its zip (`Downloads/fiji-latest-*/Fiji`) on Linux and with a test folder on Windows. Not yet tested: a full install on a Windows 10 or 11 desktop, the double-click on a Mac with Gatekeeper, the dialogs on screen, a GPU on macOS or Windows.

## Tests

Every change is tested on Linux (Python 3.10 and 3.12), macOS and Windows, and the installers are installed, used and removed on each (GitHub Actions). To run the tests yourself from a clone:

```bash
pip install ".[mrc]" pytest
SIMSOFTCOND_WEIGHTS=weights pytest tests        # the GPU tests are skipped without CUDA
```
