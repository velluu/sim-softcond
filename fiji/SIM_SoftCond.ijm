// SIM_SoftCond.ijm (v0.6.0) - Plugins > SIM SoftCond > SIM SoftCond Reconstruct.
// Reconstructs the open raw 2D-SIM stack with sim-softcond, the way FIJI's deep-learning plugins work
// (StarDist, CSBDeep, DeepImageJ): it runs on the active image, the model is chosen by name, the rarely needed
// settings sit under Advanced options, and the result opens as <image>_SR.
//
// Input: the active image. 9 frames per acquisition (3 angles x 3 phases), angle-major by default, or T x 9 for
// a time-lapse. A 9-channel image or a 9-channel time-lapse hyperstack works as it is.
// Model: the network trained on that structure (BioSR). "robust" is the recommended one. "From file..." takes a
// .pt file, for example one written by SIM SoftCond Calibrate or the 31.4M weights from the release page.
// Optics: pixel size 0 = read from the image (Image > Properties), else the model's value. NA 0 and wavelength 0 =
// the model's values. A pixel size more than 5 % from the model's is warned about.
// Calibration: "every acquisition" measures the pattern on each acquisition's own frames. "once, reuse" measures
// it on the brightest acquisition and reuses it for the whole time-lapse (saved as calibration_saved.json in the
// output folder). "load file" reuses a calibration saved earlier.
// Output: <image>_SR, and with "Show Wiener image and diagnostic maps" also <image>_Wiener, <image>_TTA_spread and
// <image>_departure. The files are written to the output folder (empty = FIJI's temporary folder).
// Headless or batch: --run this file with input="/path/to/raw.tif",model="CCPs (robust)",... (docs/guide.md).

// persistKey: FIJI remembers each field under this name; without it every FIJI script with a field called
// "model" or "order" would share one remembered value
#@ String (visibility=MESSAGE, value="<html><b>sim-softcond</b>: 2D-SIM reconstruction of the open raw stack (3 angles x 3 phases).<br>Guide and how to cite: github.com/velluu/sim-softcond</html>", required=false, persist=false) header
#@ String (label="Model", choices={"F-actin (robust)", "Microtubules (robust)", "CCPs (robust)", "ER (robust)", "F-actin", "Microtubules", "CCPs", "ER", "From file..."}, persistKey="simsoftcond.reconstruct.model") model
#@ String (label="Frame order (fastest first)", choices={"p,a (phases of angle 1, then angle 2 ...)", "a,p (angles of phase 1, then phase 2 ...)"}, persistKey="simsoftcond.reconstruct.frameorder") frameorder
#@ String (label="Show", choices={"result only", "result and widefield", "result, widefield, Wiener and diagnostic maps"}, persistKey="simsoftcond.reconstruct.show") show
#@ String (visibility=MESSAGE, value="<html><b>Advanced options</b></html>", required=false, persist=false) advanced
#@ File (label="Model file (.pt, for From file...)", style="file", required=false, persistKey="simsoftcond.reconstruct.modelfile") modelfile
#@ Double (label="Raw pixel size at the sample, nm (0 = from the image)", value=0, persistKey="simsoftcond.reconstruct.pixel_nm") pixel_nm
#@ Double (label="Objective NA (0 = from the model)", value=0, persistKey="simsoftcond.reconstruct.na") na
#@ Double (label="Emission wavelength, nm (0 = from the model)", value=0, persistKey="simsoftcond.reconstruct.wavelength_nm") wavelength_nm
#@ String (label="Parameter estimation", choices={"every acquisition", "once, reuse for the time-lapse", "load file"}, persistKey="simsoftcond.reconstruct.calmode") calmode
#@ File (label="Parameter file (load file only, a saved _calibration.json)", style="file", required=false, persistKey="simsoftcond.reconstruct.calfile") calfile
#@ Integer (label="Test-time averages (1 to 8, 1 = fastest)", value=8, min=1, max=8, persistKey="simsoftcond.reconstruct.tta") tta
#@ File (label="Output folder (empty = temporary folder)", style="directory", required=false, persistKey="simsoftcond.reconstruct.outdir") outdir
// set by the installer, not shown. input: a raw stack file read instead of the active image (headless, batch)
#@ String (visibility=INVISIBLE, value="", required=false, persist=false) input
#@ String (visibility=INVISIBLE, persist=false, label="sim-softcond executable", value="sim-softcond", persistKey="simsoftcond.exe") exe
#@ File (visibility=INVISIBLE, persist=false, label="Default weights", required=false, style="file", persistKey="simsoftcond.reconstruct.weights") weights

// The installer writes this install's program and weights paths percent-encoded (%XX for letters outside ASCII
// and for % + "), so FIJI reads them right under any text encoding: an old Java 8 FIJI on Windows reads this
// file as Windows-1252. A path that does not exist as written is decoded.
exe = installedPath(exe);
weights = installedPath(weights);
weights = modelPath(model, modelfile, weights);
order = "angle-major"; if (startsWith(frameorder, "a,p")) order = "phase-major";
diag = startsWith(show, "result, widefield");
pixel_um = pixel_nm / 1000;

if (input != "" && File.exists(input)) open(input);
if (nImages == 0) exit("Open the raw SIM stack first (9 frames per acquisition).");
src = getTitle();
if (nSlices % 15 == 0) print("SIM_SoftCond: WARNING " + nSlices + " frames is also a multiple of 15. sim-softcond reconstructs 2D-SIM with 3 angles x 3 phases. A 3D-SIM or 5-phase stack (15 frames per plane) is not supported and would be cut into wrong groups of 9.");
if (nSlices % 9 != 0) exit("The image has " + nSlices + " frames (slices x channels x time points), not a multiple of 9.\nsim-softcond needs 9 raw frames per acquisition: 3 angles x 3 phases.");

// optics: the weights file's values, the image's pixel size, then the dialog's overrides
// FIJI exec() returns stdout only, so every call also writes its error message to a file of its own
infoerr = getDirectory("temp") + "simsoftcond_info_error_" + getTime() + ".txt";
info = exec(exe, "info", weights, "--error-file", infoerr);
if (File.exists(infoerr)) { info = info + notIn(File.openAsString(infoerr), info); dummy = File.delete(infoerr); }
if (indexOf(info, "Cannot run program") >= 0)
    exit("FIJI cannot find the sim-softcond program (" + exe + "). Install sim-softcond again with the installer from the release page, then restart FIJI.");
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
if (Stack.isHyperstack || is("composite")) run("Hyperstack to Stack");   // channels, slices, frames in one plain stack (C fastest)
saveAs("Tiff", rawfile);
if (show != "result only") {
    // widefield: the mean of the 9 frames of each acquisition, as fairSIM shows next to its result
    run("Grouped Z Project...", "projection=[Average Intensity] group=9");
    wfid = getImageID();
}
selectWindow(File.getName(rawfile));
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

if (show != "result only") {
    selectImage(wfid);
    rename(stem + "_widefield");
    saveAs("Tiff", prefix + "_widefield.tif");
    rename(stem + "_widefield");
    run("Enhance Contrast", "saturated=0.35");
}
open(prefix + "_sr.tif");
rename(stem + "_SR");
run("Enhance Contrast", "saturated=0.35");
print("SIM_SoftCond: opened " + getTitle() + " " + getWidth() + "x" + getHeight() + "x" + nSlices + ", pixel " + d2s(imagePixelUm(), 5) + " um");
if (diag) {
    names = newArray("wiener", "tta_std", "departure");
    labels = newArray("Wiener", "TTA_spread", "departure");
    for (i = 0; i < names.length; i++) {
        if (!File.exists(prefix + "_" + names[i] + ".tif")) continue;
        open(prefix + "_" + names[i] + ".tif");
        rename(stem + "_" + labels[i]);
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

// the weights file of the chosen model: the installed weights folder (next to the default weights) or the file given
function modelPath(m, file, deflt) {
    if (m == "From file...") {
        if (file == "" || !File.exists(file)) exit("Choose the model file (.pt) under Advanced options, or pick a model by name.");
        return file;
    }
    robust = endsWith(m, " (robust)");
    name = m; if (robust) name = substring(m, 0, lengthOf(m) - 9);
    f = "biosr-" + name + "-unet-w2-b16";
    if (robust) f = f + "-robust";
    dir = File.getParent(deflt);
    p = dir + File.separator + f + ".pt";
    if (deflt == "" || !File.exists(p)) exit("The weights of " + m + " are not installed (" + p + ").\nInstall sim-softcond again, or choose From file... under Advanced options.");
    return p;
}

// a path as written if it exists or has no %XX in it, else decoded from %XX (UTF-8)
function installedPath(p) {
    if (File.exists(p) || !matches(p, "(?s).*%[0-9A-Fa-f]{2}.*") || matches(p, "(?s).*%(?![0-9A-Fa-f]{2}).*")) return p;
    return call("java.net.URLDecoder.decode", p, "UTF-8");
}
