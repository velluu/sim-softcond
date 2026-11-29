// SIM_SoftCond.ijm (v0.4.3) - run sim-softcond on a raw SIM stack from FIJI / ImageJ.
//
// Install: Plugins > Macros > Install... and pick this file (or copy it into
// Fiji.app/plugins/Macros/ and restart). It then appears under Plugins > Macros.
// Needs the sim-softcond package installed (README, Install). Give the full path of the
// sim-softcond executable below if it is not on the PATH FIJI sees.
//
// Input: a raw stack file, or (leave the file empty) the active image. 9 frames per
// acquisition, angle-major (all phases of angle 1, then angle 2, then angle 3). A time-lapse
// is T x 9 frames.
// Optics: pixel size 0 = read from the image (Image > Properties), else the weights file's value.
// NA 0 and wavelength 0 = the weights file's values. The weights file stores the optics it was
// trained with (sim-softcond info W.pt). A pixel size more than 5 % from it is warned about.
// Calibration: "every acquisition" calibrates the Wiener step on each acquisition's own frames
// (the published evaluation). "once, reuse" calibrates on the brightest acquisition and reuses it for
// the whole time-lapse (fast, saved to the output folder as calibration_saved.json). "load file"
// reuses a calibration saved earlier.
// Output: <image name>_softcond_sr.tif and the other results in the output folder (empty = FIJI's temporary
// folder, where the results stay). The copy of the raw stack handed to the tool is deleted after the run.
// Headless: ImageJ-linux64 --headless --console --run SIM_SoftCond.ijm 'exe="...",weights="...",input="...",
//   tta=8,order="angle-major",pixel_um=0,na=0,wavelength_nm=0,calmode="every acquisition",calfile="",diag=true,outdir="..."'

// persistKey: FIJI remembers each field under this name; without it every FIJI script with a field called
// "weights" or "input" would share one remembered value
#@ String (label="sim-softcond executable", value="sim-softcond", persistKey="simsoftcond.exe") exe
#@ File (label="Weights file (.pt)", style="file", persistKey="simsoftcond.reconstruct.weights") weights
#@ File (label="Raw stack (empty = active image)", style="file", required=false, persistKey="simsoftcond.reconstruct.input") input
#@ Integer (label="Test-time averages (1 to 8, 1 = fastest)", value=8, min=1, max=8, persistKey="simsoftcond.reconstruct.tta") tta
#@ String (label="Frame order", choices={"angle-major", "phase-major"}, persistKey="simsoftcond.reconstruct.order") order
#@ Double (label="Raw pixel size at the sample, um (0 = from the image)", value=0, persistKey="simsoftcond.reconstruct.pixel_um") pixel_um
#@ Double (label="Objective NA (0 = from the weights)", value=0, persistKey="simsoftcond.reconstruct.na") na
#@ Double (label="Emission wavelength, nm (0 = from the weights)", value=0, persistKey="simsoftcond.reconstruct.wavelength_nm") wavelength_nm
#@ String (label="Wiener calibration", choices={"every acquisition", "once, reuse for the time-lapse", "load file"}, persistKey="simsoftcond.reconstruct.calmode") calmode
#@ File (label="Calibration file (load file only)", style="file", required=false, persistKey="simsoftcond.reconstruct.calfile") calfile
#@ Boolean (label="Also open diagnostics (Wiener, TTA spread, departure)", value=true, persistKey="simsoftcond.reconstruct.diag") diag
#@ File (label="Output folder (empty = temporary folder)", style="directory", required=false, persistKey="simsoftcond.reconstruct.outdir") outdir

// The installer writes this install's program and weights paths percent-encoded (%XX for letters outside ASCII
// and for % + "), so FIJI reads them right under any text encoding: an old Java 8 FIJI on Windows reads this
// file as Windows-1252. A path that does not exist as written is decoded.
exe = installedPath(exe);
weights = installedPath(weights);

if (input != "" && File.exists(input)) open(input);
if (nImages == 0) exit("Open the raw SIM stack first, or choose a raw stack file.");
src = getTitle();
if (nSlices % 9 != 0) exit("The stack has " + nSlices + " frames, not a multiple of 9.");

// optics: the weights file's values, the image's pixel size, then the dialog's overrides
// FIJI exec() returns stdout only, so every call also writes its error message to a file of its own
infoerr = getDirectory("temp") + "simsoftcond_info_error_" + getTime() + ".txt";
info = exec(exe, "info", weights, "--error-file", infoerr);
if (File.exists(infoerr)) { info = info + notIn(File.openAsString(infoerr), info); dummy = File.delete(infoerr); }
if (indexOf(info, "Cannot run program") >= 0)
    exit("FIJI cannot find the sim-softcond program (" + exe + "). Give its full path in the first field of the dialog.\nWindows: run  where.exe sim-softcond  in the terminal where you installed it.\nmacOS and Linux: run  which sim-softcond");
w_px = jsonNumber(info, "pixel_size_um");
w_na = jsonNumber(info, "na");
w_wl = jsonNumber(info, "wavelength_um");
if (isNaN(w_px) || isNaN(w_na) || isNaN(w_wl)) exit("Could not read the weights file's optics. sim-softcond said:\n" + info);
px = w_px; px_from = "weights file";
img_px = imagePixelUm();
if (pixel_um > 0) { px = pixel_um; px_from = "dialog"; }
else if (img_px > 0) { px = img_px; px_from = "image metadata"; }
else print("SIM_SoftCond: WARNING the image has no pixel size (Image > Properties), using the weights file's " + w_px + " um");
use_na = w_na; if (na > 0) use_na = na;
use_wl = w_wl; if (wavelength_nm > 0) use_wl = wavelength_nm / 1000;
if (abs(px - w_px) / w_px > 0.05)
    print("SIM_SoftCond: WARNING pixel size " + d2s(px, 5) + " um (" + px_from + ") differs from the training " + w_px + " um by " + d2s(100 * abs(px - w_px) / w_px, 1) + " %");
print("SIM_SoftCond: pixel " + d2s(px, 5) + " um (" + px_from + "), NA " + use_na + ", wavelength " + d2s(1000 * use_wl, 1) + " nm, calibration: " + calmode);

if (outdir == "" || !File.isDirectory(outdir)) {
    work = getDirectory("temp") + "simsoftcond_" + getTime() + File.separator;
    File.makeDirectory(work);
} else {
    work = outdir + File.separator;
}
// a name of its own, so a raw.tif of the user's in the output folder is never overwritten
rawfile = work + "simsoftcond_input_" + getTime() + ".tif";
run("Duplicate...", "title=simsoftcond_raw duplicate");
saveAs("Tiff", rawfile);
close();

// results named after the image, so several cells can share one output folder
stem = src;
if (endsWith(toLowerCase(stem), ".tiff")) stem = substring(stem, 0, lengthOf(stem) - 5);
else if (endsWith(toLowerCase(stem), ".tif")) stem = substring(stem, 0, lengthOf(stem) - 4);
prefix = work + stem + "_softcond";
// clear what an earlier run left in this folder, so a failed run cannot open a stale result
if (File.exists(prefix + "_error.txt")) dummy = File.delete(prefix + "_error.txt");
if (File.exists(prefix + "_sr.tif")) dummy = File.delete(prefix + "_sr.tif");
showStatus("sim-softcond: reconstructing " + src + " ...");
a_px = d2s(px, 7); a_na = d2s(use_na, 4); a_wl = d2s(use_wl, 6);
if (calmode == "load file") {
    if (calfile == "" || !File.exists(calfile)) exit("Choose the calibration file to load.");
    msg = exec(exe, "recon", rawfile, "-w", weights, "-o", prefix, "--error-file", prefix + "_error.txt", "--tta", "" + tta, "--order", order,
               "--pixel-size", a_px, "--na", a_na, "--wavelength", a_wl, "--load-calibration", calfile);
} else if (calmode == "once, reuse for the time-lapse") {
    msg = exec(exe, "recon", rawfile, "-w", weights, "-o", prefix, "--error-file", prefix + "_error.txt", "--tta", "" + tta, "--order", order,
               "--pixel-size", a_px, "--na", a_na, "--wavelength", a_wl, "--reuse-calibration",
               "--save-calibration", work + "calibration_saved.json");
} else {
    msg = exec(exe, "recon", rawfile, "-w", weights, "-o", prefix, "--error-file", prefix + "_error.txt", "--tta", "" + tta, "--order", order,
               "--pixel-size", a_px, "--na", a_na, "--wavelength", a_wl);
}
dummy = File.delete(rawfile);                      // the temporary copy of the raw stack
// the tool writes _sr.tif only when the whole run succeeded, and _error.txt when it failed. With --error-file its
// warnings and its error also come on stdout (the one stream exec() reads), so each is shown once below
if (File.exists(prefix + "_error.txt")) {
    err = String.trim(File.openAsString(prefix + "_error.txt"));
    out = notIn(msg, err); if (out != "") print(out);
    exit("sim-softcond failed. Its message:\n" + err);
}
if (!File.exists(prefix + "_sr.tif"))
    exit("sim-softcond did not produce an output. Its message:\n" + msg);
out = noWarnings(msg); if (out != "") print(out);  // the warnings are printed from _warnings.txt below

// warnings (low modulation, uneven pattern angles, carrier spread across angles, optics), one per line
warn = "";
if (File.exists(prefix + "_warnings.txt")) warn = String.trim(File.openAsString(prefix + "_warnings.txt"));
if (warn != "") {
    print("SIM_SoftCond: CALIBRATION WARNINGS\n" + warn);
    if (getInfo("java.awt.headless") != "true")
        showMessage("sim-softcond calibration warnings", warn + "\n \nThe Wiener channel may be unreliable: check the frame order, pixel size, NA and wavelength. For a crop, reconstruct the full frame and crop the result.");
} else print("SIM_SoftCond: calibration warnings: none");

open(prefix + "_sr.tif");
rename(src + " sim-softcond SR");
run("Enhance Contrast", "saturated=0.35");
print("SIM_SoftCond: opened " + getTitle() + " " + getWidth() + "x" + getHeight() + "x" + nSlices + ", pixel " + d2s(imagePixelUm(), 5) + " um");
if (diag) {
    names = newArray("wiener", "tta_std", "departure");
    labels = newArray("Wiener (physics prior)", "TTA spread", "departure from Wiener");
    for (i = 0; i < names.length; i++) {
        if (!File.exists(prefix + "_" + names[i] + ".tif")) continue;
        open(prefix + "_" + names[i] + ".tif");
        rename(src + " " + labels[i]);
        run("Enhance Contrast", "saturated=0.35");
    }
}
print("SIM_SoftCond: done, calibration report " + prefix + "_calibration.json");

function imagePixelUm() {
    getPixelSize(unit, pw, ph);
    u = toLowerCase(unit);
    if (u == "micron" || u == "microns" || u == "um" || u == fromCharCode(181) + "m" || u == fromCharCode(956) + "m") return pw;
    if (u == "nm" || u == "nanometer" || u == "nanometers") return pw / 1000;
    if (u == "mm") return pw * 1000;
    return 0;
}

// the lines of text that are not lines of other
function notIn(text, other) {
    lines = split(text, "\n"); out = "";
    for (i = 0; i < lines.length; i++)
        if (indexOf("\n" + other + "\n", "\n" + lines[i] + "\n") < 0) out = out + lines[i] + "\n";
    return out;
}

// the lines of text that are not warnings
function noWarnings(text) {
    lines = split(text, "\n"); out = "";
    for (i = 0; i < lines.length; i++) if (!startsWith(lines[i], "WARNING ")) out = out + lines[i] + "\n";
    return out;
}

function jsonNumber(text, key) {
    i = indexOf(text, "\"" + key + "\"");
    if (i < 0) return NaN;
    j = indexOf(text, ":", i);
    k = j + 1;
    while (k < lengthOf(text) && indexOf(",}\n", substring(text, k, k + 1)) < 0) k++;
    return parseFloat(String.trim(substring(text, j + 1, k)));
}

// a path as written if it exists or has no %XX in it, else decoded from %XX (UTF-8)
function installedPath(p) {
    if (File.exists(p) || !matches(p, "(?s).*%[0-9A-Fa-f]{2}.*") || matches(p, "(?s).*%(?![0-9A-Fa-f]{2}).*")) return p;
    return call("java.net.URLDecoder.decode", p, "UTF-8");
}
