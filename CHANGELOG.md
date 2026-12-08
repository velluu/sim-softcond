# Changelog

## 0.6.0 (2026-12-08)

The FIJI commands now work like FIJI's deep-learning plugins (StarDist, CSBDeep, DeepImageJ) and use fairSIM's names, so they feel familiar to SIM users. The Python package and the command line are unchanged.

- Runs on the open image. The model is chosen by name (F-actin (robust) ...), "From file..." takes any .pt file. The program path and the weights file are no longer in the dialog: the installer sets them.
- Frame order in fairSIM's notation, `p,a` or `a,p`. Pixel size in nm. "Wiener calibration" is now "Parameter estimation", and "Calibrate to my microscope" is now "Adapt to my microscope", so "calibration" no longer means two things.
- Show: the result only, or also a widefield image (the mean of the 9 frames, as fairSIM shows), the Wiener image and the diagnostic maps. Windows are named `<image>_SR`, `<image>_widefield` ...
- The rarely needed fields sit under Advanced options, with a header line linking the guide.
- Menu entries are named SIM SoftCond Reconstruct and SIM SoftCond Adapt to my microscope, so a macro line names the tool. Installing over 0.5.x removes the old entries.
- A 9-channel hyperstack is read as it is. When the pattern estimation warns and the frame count is a multiple of 15, the warning adds that 3D-SIM and 5-phase data are not supported.

Fixes from two independent audits (2026-12-08):

- Pixel sizes more than 5 % from the model's (for example 80 nm on an OMX) are now Fourier-resampled to the model's sampling for the network and the result back, in the command line and FIJI. On BioSR resampled to 80 nm this recovered 1.2 to 4.2 dB. `--no-resample` keeps the old behaviour. Models written by Adapt to my microscope carry your pixel size and are not resampled.
- Some frame and pixel size combinations (for example 502 px at 58 nm) crashed in the pattern estimation with "operands could not be broadcast": a float-step grid could get one point too many. Fixed in all backends, results on every size that worked before are unchanged bit for bit.
- FIJI: a selection on the image no longer crops the input (the whole frame is used), "Show: result only" no longer writes the diagnostic maps, an empty output folder means a new temporary folder (it was FIJI's working folder), temporary names are unique, a colour image gets a message on how to split it, the pixel size, NA and wavelength fields start at 0 every run, and the 3D-SIM hint no longer fires on every 2D time-lapse with a multiple of 5 acquisitions.
- Plainer names: the models are "F-actin" (recommended) and "F-actin (paper version)", "flip and rotation averages", the maps open as `<image>_spread` and `<image>_vs_Wiener`, the Log says "warnings" instead of "calibration warnings".
- FIJI asks for the optics up front, as fairSIM and MUSICAL do, and refuses an image without a pixel size instead of assuming 62.6 nm (the scale of the result was then a guess). Adapt to my microscope needs the real pixel size, which the new model stores. No model is preselected. The Log shows the pattern found per angle (period, modulation). Result names drop any file extension (.mrc, .dv, .czi).
- A pattern period finer than about the wavelength / (2 NA) is warned: it means the pixel size, NA or wavelength is wrong (an 80 nm stack read as 62.6 nm gave a 148 nm period and no warning). The command line warns when no pixel size is given or stored in the file.
- The installers also find FIJI one folder down, where its zip unpacks (Downloads/fiji-latest-win64-jdk/Fiji).
- FIJI shows a progress bar while sim-softcond runs and Esc cancels it (the run stops, its half-written files are removed), as ImageJ commands and CSBDeep do. The command line prints `progress I/N` with `--progress`. A plain stack saved with every frame as a channel is read as frames.
- FIJI prints an estimated duration before each run, shows command-line option names in messages as the dialog's field names, and "Show: all of these and power spectra" opens the spectra of the result and the Wiener image (as fairSIM shows them). The dialog header names the BioSR licence. The command line also accepts --reuse-parameters, --save-parameters and --load-parameters. The uninstaller says when it could not remove the folder (network drives).
- Adapt to my microscope checks each reference against the widefield of its raw frames: more than half an output pixel off is shifted back (`--no-register` keeps it as it is), a flipped reference or one of another field stops with a message (FIJI opens some MRC files flipped). Measured on 48 BioSR pairs: within 0.32 output pixels, correlation 0.70 to 0.95.
- Time-lapse: reused parameters now warn when an acquisition's pattern phase moved more than 45 degrees, and a new mode keeps the pattern but measures the phases on every acquisition (`--refit-phases`, FIJI "once for the pattern, phases every acquisition"). Simulated drift: 0.43 with reuse, 0.60 with the re-fit, as estimating every acquisition.
- Pattern period hint (`--pattern-period`, FIJI Advanced options): the pattern is searched within 15 % of it, for chip-based SIM and fringes coarser than about 0.75 of the cut-off that the default search misses (simulated at 0.6 of the cut-off: missed without, found within 3 % with). The "finer than the objective can project" warning says to ignore it for chip-based SIM.
- Adapt to my microscope with 3 or more fields holds the last field out and reports its PSNR against its reference before and after fine-tuning, with a warning if it got worse (`--use-all-fields` to train on every field). The new model records the held-out field and both values.
- A time-lapse gives each kind of parameter-estimation warning in full once, then one line listing the other acquisitions that had it.
- Guide: references for Adapt must be registered to the raw frames, and reused parameters keep the pattern phases (estimate on every acquisition if your phase drifts).
- The FIJI commands find the engine on their own (SIMSOFTCOND_HOME or the installer's default folder) when no installer filled in its place, and otherwise say how to install it, so they can be served from a FIJI update site: `installer/stage-update-site.sh` lays the site out, docs/update-site.md says how to publish it.
- README: a comparison with fairSIM 1.5.0 on 72 held-out BioSR stacks (sim-softcond ahead in PSNR on all 72, median 2.3 dB over tuned fairSIM; fairSIM finer in FRC at high signal on 16 of 56, and the reference caveat).
- README and guide: what it is tested on and where it stops (matching structure, chip-SIM, 3D-SIM, photometry, memory), the recorded macro form, and the headless command for current FIJI.

## 0.5.6 (2026-11-29)

Documentation fixes from the independent check of 0.5.5. The installers behave as in 0.5.3 and the Python package is unchanged apart from the version.

- docs/guide.md no longer states a test count (it said 146 after 0.5.5's new test made 147).
- The known limit for a FIJI installed by an administrator says to give the full path of your install folder (on Windows, $env:LOCALAPPDATA in the administrator's own account points to theirs).

## 0.5.5 (2026-11-29)

Documentation fixes from the independent check of 0.5.4. The installers' code and the Python package are unchanged apart from the version.

- The Windows README gives the folder matplotlib 3.11 really uses for its font cache: %LOCALAPPDATA%\matplotlib, or %USERPROFILE%\.matplotlib when that folder already exists (0.5.4 gave only the second).
- docs/guide.md: the pip step names the current wheel (it named 0.5.0), and a test keeps it equal to the package version. The known limits add a FIJI installed by an administrator, unpinned dependencies, XDG_DATA_HOME on Linux and bash as the login shell on macOS, and separate what CI tests on every change from the real-FIJI runs done by hand.
- install.sh's help names the matplotlib folders per system.

## 0.5.4 (2026-11-29)

Documentation fixes from the independent check of 0.5.3. The installers' code and the Python package are unchanged apart from the version.

- The Windows README in the download names matplotlib's font cache, which the uninstaller leaves (the folder it gave was wrong for matplotlib 3.11, corrected in 0.5.5); the Linux one also names ~/.config/matplotlib. 0.5.3's notes said all the READMEs named it.
- docs/guide.md gives the command to add the FIJI menu later per system, each working as typed: the full path on macOS and Linux (the short name needs the shell-profile line), and on Windows the PowerShell form with $env:LOCALAPPDATA (0.5.3 gave %LOCALAPPDATA%, which only Command Prompt expands).
- docs/guide.md has a "Known limits of the installers" section: refused folder-name characters, the Linux UTF-8 locale for FIJI, unsigned downloads, Intel Macs, what uninstalling leaves, and what is and is not tested.

## 0.5.3 (2026-11-29)

Installer fixes from the independent check of 0.5.2. The Python package is unchanged apart from its version.

- Windows: the message for a FIJI you cannot write into now gives a command that runs as written (`powershell -ExecutionPolicy Bypass -File ...`). 0.5.2 named the .ps1 alone, which Windows' default settings do not run.
- macOS and Linux: a } in the install folder's path (for example "Lab {2026}") no longer breaks short weights names such as `-w CCPs-b16-robust` in the `sim-softcond` command. The same message on these systems names the full path of `sim-softcond-add-to-fiji`.
- Windows: an install folder or unpacked download whose path contains [ or ] is refused with a message (PowerShell reads them as wildcards), before anything is created.
- The macOS and Linux READMEs in the downloads name matplotlib's font cache, which the uninstaller leaves (it is shared with other programs). Windows followed in 0.5.4.
- CI: every condition of the read-only FIJI test stops the run when it fails (0.5.2's form could not fail), the Linux install folder has { } in its name, and the Windows refusal of [ ] is tested.

## 0.5.2 (2026-11-29)

Installer fixes from the independent check of 0.5.1. The Python package is unchanged apart from its version.

- A FIJI you cannot write into (one an administrator installed in C:\Program Files, /Applications or /opt) is skipped with a message saying so, and the install finishes. On Windows it stopped the install with a PowerShell error before the PATH was set (since 0.5.0). On macOS and Linux it printed "Permission denied" and then "FIJI: not found".
- macOS and Linux: an install folder whose path contains " $ ` or \ is refused with a message. This corrects 0.5.1's notes: a quote or $ in the folder name broke the `sim-softcond` command, and FIJI read a backslash as an escape. Windows was not affected (" is not allowed in its folder names, and the command holds no path).
- Corrects 0.5.1's "works in any FIJI": the menu entries read the paths whether FIJI's Java reads files as UTF-8 or as Windows-1252. On Linux, FIJI also needs a UTF-8 locale (the desktop default) to open a folder with letters outside ASCII.
- The uninstallers say which FIJI folder they could not remove and carry on. The installer records a FIJI folder before writing into it, so the uninstaller removes a half-finished write too.

## 0.5.1 (2026-11-29)

Installer fixes from the independent check of 0.5.0. The Python package is unchanged apart from its version.

- Windows: a user folder with letters outside ASCII (for example C:\Users\Müller) broke the `sim-softcond` command, which now finds its folder by itself. The double-click uninstaller can delete its own folder. PATH is edited in the registry with its type kept, so entries such as %USERPROFILE%\... stay expandable.
- macOS and Linux: an install folder given as a relative path is made absolute (the command failed outside that folder). Uninstalling keeps a symlinked shell profile a symlink with its permissions, and leaves no blank line.
- Both: the self-test runs before FIJI, PATH or the shell profile are changed. An existing folder named `sim-softcond` that is not an install is refused instead of being used.
- FIJI: the program and weights paths go into the menu entries percent-encoded, so an install folder with letters outside ASCII, or % or + in its name, works in FIJI whether its Java reads the macros as UTF-8 or as Windows-1252 (an older FIJI on Java 8 on Windows; wording corrected in 0.5.2) (0.5.0 gave "FIJI cannot find the sim-softcond program" there; checked in a real FIJI with that encoding forced). Such a folder shows in the dialog as %XX codes, for example M%C3%BCller.
- FIJI: each dialog remembers its own last values. Before, FIJI kept one remembered value per field name for all its scripts, so Calibrate could start from the weights last used in Reconstruct (or another plugin's "input" or "output" could appear in these dialogs).
- Windows: the double-click uninstaller no longer prints "The batch file cannot be found" after deleting its folder, and if another program still holds the folder it says so and what to do. The record of FIJI folders is UTF-8, so FIJI folders with letters outside Windows-1252 are found again at uninstall.
- README: what to do when macOS or Windows warns about the unsigned download (it was only in each download's README.txt).
- Licence holder and package author: Karthik Nambiar Puthiyedathu Velluva (was "the sim-softcond authors").

## 0.5.0 (2026-11-29)

Installers and a repository. The Python package is unchanged from 0.4.4 apart from its version and description.

- Installers for macOS (Apple Silicon), Linux and Windows: a private Python and PyTorch (the CUDA build on a PC with an NVIDIA GPU), the tool, the 2 MB weights, a `sim-softcond` command and FIJI menu entries Plugins > SIM SoftCond > Reconstruct and > Calibrate to my microscope, with the program and the recommended weights filled in (FIJI needs no PATH). An uninstaller removes all of it. Intel Macs are refused with the reason: PyTorch 2.4 and newer is not built for them.
- Tests on Linux (Python 3.10 and 3.12), macOS and Windows on every change, and the installers installed, used and removed on each (GitHub Actions).
- The README is a short landing page. Everything else, unchanged, is in `docs/guide.md`.

## 0.4.4 (2026-11-29)

Fixes from the independent check of 0.4.3.

- An RGB TIFF or array is refused as RGB (0.4.3 called a 9-frame RGB file 9 frames x 512 time points), with how to save SIM frames that carry an RGB tag as grey frames.
- A damaged TIFF gives the one-line error only: tifffile's own log lines no longer come first, and its logger is left as the caller set it.
- A `(9, H, W, 1)` array is read as 9 frames (it was named 9 frames x H time points).
- A folder or file name containing "requires" or "imagecodecs" no longer turns every TIFF error into "needs the imagecodecs package".
- A weak pattern under a reused calibration is described as dim or bleached too (on a BioTISR time-lapse the lowest signal level gave 0.41 at t01, 0.26 at t10 and 0.13 at t20).
- README and the 0.4.3 notes corrected: the departure map keeps 21 % of a 333 nm grating, 6 % at 250 nm and under 1 % at the 188 nm diffraction limit (was "about 200 nm and coarser"), the 0.1 % limit is for hot pixels (saturated pixels in bright structure: 0.5 % still correlated 0.98 with the clean result, 1 % 0.87 with a wrong calibration), the measured pattern-strength ratios cover the whole time-lapse, the memory saving is for the input array.

## 0.4.3 (2026-11-29)

Fixes from four independent audits (real lab files, SIM optics, code and architecture, Windows and installation).

Wrong results without a warning, fixed:
- A reused calibration (`--reuse-calibration`, `--load-calibration`) now checks every acquisition for its own illumination pattern and warns when it is below a quarter of the calibration acquisition's (a dark, defocused or pattern-free acquisition came out as confident texture with no warning). Saved calibrations carry the reference strength, older files are named as unchecked.
- A TIFF with several image series (positions, a preview) or several colours is refused with what it holds (an OME-TIFF with 2 colours was read as 2 time points, a second position was dropped).
- Saturated or hot pixels above 0.01 % of a stack are warned (from about 0.1 % hot pixels take over the training normalisation and the output fails).
- `-o` a folder names the results after the input (it wrote `_sr.tif` into the folder, the next input overwrote it).

Crashes and blocking, fixed:
- FIJI could freeze on a long or dim time-lapse: with `--error-file` everything now goes to stdout, the only stream FIJI's exec() reads.
- A path the console cannot encode (Windows cp1252) no longer fails a finished run, text files are written as UTF-8.
- A pixel size the vendored calibration cannot handle stops with one line: refused above wavelength / (3 NA), and an IndexError inside the calibration is a plain error.
- `--device` is checked (cpu, cuda, cuda:N, mps).

Behaviour:
- The pixel size stored in the input TIFF (ImageJ or OME) is used when `--pixel-size` is not given, as the FIJI macro already did, and recorded as `pixel_size_from`. An implausible stored value falls back to the weights' with a warning.
- A CPU run no longer touches the GPU: the vendored calibration is pinned to its numpy path (it also switched on torch, pyfftw, OpenCV and CuPy when installed). Outputs are unchanged.
- NA or wavelength more than 5 % from the training values are warned, like the pixel size. Phase steps far from 120 deg are warned (a 5-phase stack read as 3 x 3).
- The file's own pixel type is kept until each acquisition is converted (the input array takes about the file size in memory, was 2.5 times). `.btf`, compressed TIFFs (new dependency imagecodecs) and `(9, 1, H, W)` arrays are read. Frames on the last axis, a 9 frames x T layout and a truncated or damaged TIFF are named as such. `name.ome.tif` gives `name_softcond_*`.
- Python API: `calibrate_series` and `processor_from_state` take a partial optics record and check it like the command line, `reconstruct` refuses a `tta` outside 1 to 8 and always returns its input as an array, `import simsoftcond` no longer imports torch.
- `--calibrate-on` with `--load-calibration` is refused, `_ref.TIF` in any case is found (command line and FIJI).
- FIJI macros: a clear message when FIJI cannot find `sim-softcond` (it blamed the weights), results named after the image, the temporary copy of the raw stack deleted, no `raw.tif` of the user's overwritten.
- README: Windows and macOS commands, the PyTorch check, input files, the departure and TTA-spread maps described by what they measure (neither marks errors better than the image's brightness, the departure map keeps 21 % of a 333 nm grating, 6 % at 250 nm and under 1 % at 188 nm).
- Tests: 141 (38 new), a known-output test with a shipped network, the GPU path of a reused calibration.

## 0.4.2 (2026-11-29)

Fixes from the second acceptance test (0.4.1 was accepted, these are the items it still found).

- README Crops: measured cost of reconstructing a crop on its own (BioSR, 72 acquisitions: 1.3 to 1.8 dB below cropping the full-frame reconstruction at 128 px, 0.4 dB at 256 px, PSNR after a linear intensity fit; 3.8 to 4.6 and 2.7 dB with the evaluation's plain PSNR), and how often full frames calibrate right. The small-region advice now says to calibrate on a bright, dense sample of the same region and keep it only without a pattern-angle warning (the earlier advice, a bright acquisition of that region, failed on BioTISR crops).
- The uneven-angle warning names the remedies that work: `--reuse-calibration` in a time-lapse, the full frame for a crop.
- `calibrate` prints the Wiener-calibration warnings of every raw stack it trains on, and warns when the folder has a single field.
- A pixel size coarser than the optical resolution (wavelength / 2 NA) stops with one line, and a non-finite Wiener image names the optics and frame order as what to check.
- `--calibrate-on` without `--reuse-calibration` or `--save-calibration` is refused (it was ignored). A missing `--load-calibration` file is one plain line.
- MRC files with nonstandard headers (BioSR) are read without mrcfile's warnings.
- README: the output pixel size comes from `--pixel-size` (the raw file's is not read), `--reuse-calibration` as the first remedy for time-lapse warnings, where the Python API keeps its warnings, how to check adapted weights on a field outside the pairs folder.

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
