// SIM_SoftCond.ijm (v0.6.0) - Plugins > SIM SoftCond > SIM SoftCond Reconstruct.
// Reconstructs the open raw 2D-SIM stack with sim-softcond, the way FIJI's deep-learning plugins work
// (StarDist, CSBDeep, DeepImageJ): it runs on the active image, the model is chosen by name, the rarely needed
// settings sit under Advanced options, and the result opens as <image>_SR.
//
// Input: the active image, always the whole frame (a selection is ignored). 9 frames per acquisition (3 angles x
// 3 phases), phases fastest (p,a) by default, or T x 9 for a time-lapse. A 9-channel image or a 9-channel
// time-lapse hyperstack works as it is. A colour image (2 or more channels other than 9) is refused: split it first.
// Model: the network trained on that structure (BioSR). The plain names are the recommended models, trained to
// tolerate a poor pattern fit. "(paper version)" are the models of the paper. "From file..." takes a .pt file,
// for example one written by SIM SoftCond Adapt to my microscope or the 31.4M weights from the release page.
// Optics: pixel size 0 = read from the image (Image > Properties), else the model's value. NA 0 and wavelength 0 =
// the model's values. These three start at 0 every time. A pixel size more than 5 % from the model's: the frames
// are resampled to the model's sampling for the network and the result back.
// Parameter estimation: "every acquisition" measures the pattern on each acquisition's own frames. "once, reuse"
// measures it on the brightest acquisition and reuses it for the whole time-lapse (saved as calibration_saved.json
// in the output folder). "load file" reuses parameters saved earlier.
// Output: <image>_SR, and with Show also <image>_widefield, <image>_Wiener,
// <image>_spread (spread over flips and rotations) and <image>_vs_Wiener (where the result differs from the Wiener
// image). The files are written to the output folder (empty = a new folder in FIJI's temporary folder).
// Macro: run("SIM SoftCond Reconstruct", "model=F-actin frameorder=[p,a (phases fastest: fairSIM default, OMX)]
// show=[result only] pixel_nm=0 na=0 wavelength_nm=0 calmode=[every acquisition] tta=8"); on the active image.
// Headless or batch: --run this file with input="/path/to/raw.tif",model="CCPs",... (docs/guide.md).

// persistKey: FIJI remembers each field under this name; without it every FIJI script with a field called
// "model" or "order" would share one remembered value
#@ String (visibility=MESSAGE, value="<html><b>sim-softcond</b>: 2D-SIM reconstruction of the open raw stack (3 angles x 3 phases).<br>Pick the model of the structure you imaged: a model for another structure can invent or remove structure.<br>Guide and how to cite: github.com/velluu/sim-softcond. Models trained on BioSR (non-commercial use, cite it).</html>", required=false, persist=false) header
#@ String (label="Model", choices={"choose the structure you imaged", "F-actin", "Microtubules", "CCPs", "ER", "F-actin (paper version)", "Microtubules (paper version)", "CCPs (paper version)", "ER (paper version)", "From file..."}, persistKey="simsoftcond.reconstruct.model") model
#@ String (label="Frame order (fastest first)", choices={"p,a (phases fastest: fairSIM default, OMX)", "a,p (angles fastest)"}, persistKey="simsoftcond.reconstruct.frameorder") frameorder
#@ Double (label="Raw pixel size at the sample, nm (0 = from the image)", value=0, persist=false) pixel_nm
#@ Double (label="Objective NA (0 = from the model)", value=0, persist=false) na
#@ Double (label="Emission wavelength, nm (0 = from the model)", value=0, persist=false) wavelength_nm
#@ String (label="Show", choices={"result only", "result and widefield", "result, widefield, Wiener and diagnostic maps", "all of these and power spectra"}, persistKey="simsoftcond.reconstruct.show") show
#@ String (visibility=MESSAGE, value="<html><b>Advanced options</b></html>", required=false, persist=false) advanced
#@ File (label="Model file (.pt, for From file...)", style="file", required=false, persistKey="simsoftcond.reconstruct.modelfile") modelfile
#@ String (label="Parameter estimation", choices={"every acquisition", "once, reuse for the time-lapse", "once for the pattern, phases every acquisition", "load file"}, persistKey="simsoftcond.reconstruct.calmode") calmode
#@ File (label="Parameter file (load file only, a saved calibration_saved.json)", style="file", required=false, persistKey="simsoftcond.reconstruct.calfile") calfile
#@ Double (label="Pattern period, nm (0 = search; for chip-SIM or coarse fringes)", value=0, persist=false) period_nm
#@ Integer (label="Flip and rotation averages (1 to 8, 1 = fastest)", value=8, min=1, max=8, persistKey="simsoftcond.reconstruct.tta") tta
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
found = locateEngine(exe, weights); exe = found[0]; weights = found[1];
weights = modelPath(model, modelfile, weights);
order = "angle-major"; if (startsWith(frameorder, "a,p")) order = "phase-major";
diag = startsWith(show, "result, widefield") || startsWith(show, "all");
spectra = startsWith(show, "all");
pixel_um = pixel_nm / 1000;

if (input != "" && File.exists(input)) open(input);
if (nImages == 0) exit("Open the raw SIM stack first (9 frames per acquisition).");
src = getTitle();
srcid = getImageID();
nframes = nSlices;
Stack.getDimensions(sw, sh, nch, nz, nt);
// a plain stack saved with every frame as a channel (C = 9 x T, no Z or T) is read as frames, not colours
if (nch > 1 && nch != 9 && !(nch % 9 == 0 && nz == 1 && nt == 1)) exit("This image has " + nch + " channels. Reconstruct one colour at a time: Image > Color > Split Channels,\nthen run SIM SoftCond Reconstruct on each channel with its emission wavelength (Advanced options).");
if (nSlices % 9 != 0) exit("The image has " + nSlices + " frames (slices x channels x time points), not a multiple of 9.\nsim-softcond needs 9 raw frames per acquisition: 3 angles x 3 phases.");

// optics: the weights file's values, the image's pixel size, then the dialog's overrides
// FIJI exec() returns stdout only, so every call also writes its error message to a file of its own
infoerr = getDirectory("temp") + "simsoftcond_info_error_" + d2s(getTime(), 0) + ".txt";
info = exec(exe, "info", weights, "--error-file", infoerr);
if (File.exists(infoerr)) { info = info + notIn(File.openAsString(infoerr), info); dummy = File.delete(infoerr); }
if (indexOf(info, "Cannot run program") >= 0)
    exit("The sim-softcond engine (Python, PyTorch and the models) is not installed on this computer.\nDownload the installer for your system from github.com/velluu/sim-softcond/releases/latest,\nrun it (one double-click, a few minutes), then run this command again.");
w_px = jsonNumber(info, "pixel_size_um");
w_na = jsonNumber(info, "na");
w_wl = jsonNumber(info, "wavelength_um");
if (isNaN(w_px) || isNaN(w_na) || isNaN(w_wl)) exit("Could not read the weights file's optics. sim-softcond said:\n" + info);
px = w_px; px_from = "weights file";
img_px = imagePixelUm();
if (pixel_um > 0) { px = pixel_um; px_from = "dialog"; }
else if (img_px > 0) { px = img_px; px_from = "image metadata"; }
else exit("The image has no pixel size. Enter the raw pixel size at the sample in nm in the dialog, or set it in\nImage > Properties (BioSR: 62.6 nm). The pattern estimation and the scale of the result depend on it.");
use_na = w_na; if (na > 0) use_na = na;
use_wl = w_wl; if (wavelength_nm > 0) use_wl = wavelength_nm / 1000;
if (abs(px - w_px) / w_px > 0.05)
    print("SIM_SoftCond: pixel size " + d2s(px, 5) + " um differs from the model's " + w_px + " um: the frames are resampled to " + w_px + " um for the network and the result back");
print("SIM_SoftCond: pixel " + d2s(px, 5) + " um (" + px_from + "), NA " + use_na + ", wavelength " + d2s(1000 * use_wl, 1) + " nm, parameter estimation: " + calmode);

// SciJava turns an empty folder field into the working directory (audit 2026-12-08), which is not what "empty" means
cwd = call("java.lang.System.getProperty", "user.dir");
usetemp = false;
if (outdir == "") usetemp = true;
else if (!File.isDirectory(outdir)) usetemp = true;
else {
    od = replace(outdir, "\\\\", "/"); cw = replace(cwd, "\\\\", "/");
    if (endsWith(od, "/")) od = substring(od, 0, lengthOf(od) - 1);
    if (endsWith(cw, "/")) cw = substring(cw, 0, lengthOf(cw) - 1);
    if (od == cw) usetemp = true;
}
if (usetemp) {
    work = getDirectory("temp") + "simsoftcond_" + d2s(getTime(), 0) + File.separator;
    File.makeDirectory(work);
} else {
    work = outdir + File.separator;
}
// a name of its own, so a raw.tif of the user's in the output folder is never overwritten
rawfile = work + "simsoftcond_input_" + d2s(getTime(), 0) + ".tif";
// the whole frame always: the pattern estimation needs full frames, a selection on the image is ignored
had_roi = selectionType() != -1;
if (had_roi) { run("Select None"); print("SIM_SoftCond: the selection on " + src + " is ignored, the whole frame is reconstructed (crop the result instead)"); }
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
if (had_roi) { selectImage(srcid); run("Restore Selection"); }

// results named after the image, so several cells can share one output folder
stem = src;
if (endsWith(toLowerCase(stem), ".ome.tif")) stem = substring(stem, 0, lengthOf(stem) - 8);
dot = lastIndexOf(stem, ".");
if (dot > 0 && lengthOf(stem) - dot <= 5) stem = substring(stem, 0, dot);   // .tif .tiff .mrc .dv .czi .nd2 ...
prefix = work + stem + "_softcond";
// clear what an earlier run left in this folder, so a failed run cannot open a stale result
if (File.exists(prefix + "_error.txt")) dummy = File.delete(prefix + "_error.txt");
if (File.exists(prefix + "_sr.tif")) dummy = File.delete(prefix + "_sr.tif");
// a rough duration, so a blocked FIJI is expected: measured 2.6 s per 502 x 502 acquisition with 8 averages on 8 CPU
// threads, scaling with the pixel count, plus a few seconds to start (audit 2026-12-08). A GPU is much faster.
nacq = nframes / 9;
est = 4 + nacq * 2.6 * (getWidth() * getHeight()) / (502 * 502) * (0.35 + 0.65 * tta / 8);
print("SIM_SoftCond: reconstructing " + nacq + " acquisition(s) of " + getWidth() + " x " + getHeight() + ", about " + d2s(est, 0) + " s on a laptop CPU (press Esc to cancel)");
showStatus("sim-softcond: reconstructing " + src + ", about " + d2s(est, 0) + " s ...");
a_px = d2s(px, 7); a_na = d2s(use_na, 4); a_wl = d2s(use_wl, 6);
// without the maps the tool skips them; with them it gets its own default again (exec() takes a fixed list of arguments)
dflag = "--no-diagnostics"; if (diag) dflag = "--gpu-wiener=auto";
pflag = "--gpu-wiener=auto"; if (period_nm > 0) pflag = "--pattern-period=" + d2s(period_nm / 1000, 6);
args = newArray(exe, "recon", rawfile, "-w", weights, "-o", prefix, "--error-file", prefix + "_error.txt", "--tta", "" + tta,
                "--order", order, "--pixel-size", a_px, "--na", a_na, "--wavelength", a_wl, dflag, pflag, "--progress");
if (calmode == "load file") {
    if (calfile == "" || !File.exists(calfile)) exit("Choose the parameter file to load (Advanced options).");
    args = Array.concat(args, newArray("--load-calibration", calfile));
} else if (calmode == "once for the pattern, phases every acquisition") {
    args = Array.concat(args, newArray("--reuse-calibration", "--refit-phases", "--save-calibration", work + "calibration_saved.json"));
} else if (calmode == "once, reuse for the time-lapse") {
    args = Array.concat(args, newArray("--reuse-calibration", "--save-calibration", work + "calibration_saved.json"));
}
msg = runEngine(args, "sim-softcond: acquisition");
if (startsWith(msg, "__SIMSOFTCOND_CANCELLED__")) {
    dummy = File.delete(rawfile);
    list = getFileList(work);                      // what the stopped run left half written
    for (i = 0; i < list.length; i++)
        if (startsWith(list[i], stem + "_softcond") && indexOf(list[i], ".partial") > 0) dummy = File.delete(work + list[i]);
    exit("Cancelled (Esc). Nothing was opened.");
}
dummy = File.delete(rawfile);                      // the temporary copy of the raw stack
// the tool writes _sr.tif only when the whole run succeeded, and _error.txt when it failed. With --error-file its
// warnings and its error also come on stdout (the one stream exec() reads), so each is shown once below
if (File.exists(prefix + "_error.txt")) {
    err = String.trim(File.openAsString(prefix + "_error.txt"));
    out = notIn(msg, err); if (out != "") print(out);
    exit("sim-softcond failed. Its message:\n" + uiWords(err));
}
if (!File.exists(prefix + "_sr.tif"))
    exit("sim-softcond did not produce an output. Its message:\n" + msg);
out = noWarnings(msg); if (out != "") print(out);  // the warnings are printed from _warnings.txt below

// warnings (low modulation, uneven pattern angles, carrier spread across angles, optics), one per line
warn = "";
if (File.exists(prefix + "_warnings.txt")) warn = String.trim(File.openAsString(prefix + "_warnings.txt"));
if (warn != "") {
    hint = "The Wiener image the network relies on may be wrong: check the frame order, pixel size, NA and wavelength. If the image is a crop, reconstruct the full frame and crop the result.";
    if (nframes % 15 == 0) hint = hint + " If this is 3D-SIM or 5-phase data (15 frames per plane), it is not supported.";
    warn = uiWords(warn);
    print("SIM_SoftCond: WARNINGS\n" + warn + "\n" + hint);
    if (getInfo("java.awt.headless") != "true")
        showMessage("sim-softcond warnings", warn + "\n \n" + hint);
} else print("SIM_SoftCond: warnings: none");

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
srid = getImageID();
print("SIM_SoftCond: opened " + getTitle() + " " + getWidth() + "x" + getHeight() + "x" + nSlices + ", pixel " + d2s(imagePixelUm(), 5) + " um");
if (diag) {
    names = newArray("wiener", "tta_std", "departure");
    labels = newArray("Wiener", "spread", "vs_Wiener");
    for (i = 0; i < names.length; i++) {
        if (!File.exists(prefix + "_" + names[i] + ".tif")) continue;
        open(prefix + "_" + names[i] + ".tif");
        rename(stem + "_" + labels[i]);
        run("Enhance Contrast", "saturated=0.35");
    }
}
if (spectra) {                                     // as fairSIM shows: the spectra of the result and the Wiener image
    selectImage(srid); run("FFT"); rename(stem + "_SR_spectrum");
    if (isOpen(stem + "_Wiener")) { selectWindow(stem + "_Wiener"); run("FFT"); rename(stem + "_Wiener_spectrum"); }
}
selectImage(srid);                                 // the result is the active image after the command
print("SIM_SoftCond: done, report " + prefix + "_calibration.json");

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
    if (startsWith(m, "choose")) exit("Choose the model of the structure you imaged. A model for another structure can invent or remove structure.");
    if (m == "From file...") {
        if (file == "" || !File.exists(file)) exit("Choose the model file (.pt) under Advanced options, or pick a model by name.");
        return file;
    }
    robust = !endsWith(m, " (paper version)");
    name = m; if (!robust) name = substring(m, 0, lengthOf(m) - 16);
    f = "biosr-" + name + "-unet-w2-b16";
    if (robust) f = f + "-robust";
    if (deflt == "" || deflt == "0") exit("The sim-softcond engine (Python, PyTorch and the models) is not installed on this computer.\nDownload the installer for your system from github.com/velluu/sim-softcond/releases/latest,\nrun it (one double-click, a few minutes), then run this command again.");
    dir = File.getParent(deflt);
    p = dir + File.separator + f + ".pt";
    if (deflt == "" || !File.exists(p)) exit("The weights of " + m + " are not installed (" + p + ").\nInstall sim-softcond again, or choose From file... under Advanced options.");
    return p;
}

// Runs sim-softcond and returns its output, as exec() does, but shows its progress lines in FIJI's progress bar and
// stops it when Esc is pressed (ImageJ's way to abort), as CSBDeep's progress dialog does. exec() blocks without
// either. The arguments go to the JavaScript (Nashorn, shipped with FIJI) through a Java system property, so paths
// with any letters need no quoting. A cancelled run returns "__SIMSOFTCOND_CANCELLED__" first.
function runEngine(args, label) {
    joined = "";
    for (i = 0; i < args.length; i++) { if (i > 0) joined = joined + fromCharCode(10); joined = joined + args[i]; }
    dummy = call("java.lang.System.setProperty", "simsoftcond.args", joined);
    js = "var IJ = Java.type('ij.IJ');"
       + "var a = java.lang.System.getProperty('simsoftcond.args').split('\\n');"
       + "var cmd = new java.util.ArrayList(); for (var i = 0; i < a.length; i++) cmd.add(a[i]);"
       + "var pb = new java.lang.ProcessBuilder(cmd); pb.redirectErrorStream(true);"
       + "pb.environment().put('PYTHONUNBUFFERED', '1'); pb.environment().put('PYTHONIOENCODING', 'utf-8');"
       + "var p = pb.start();"
       + "var r = new java.io.BufferedReader(new java.io.InputStreamReader(p.getInputStream(), 'UTF-8'));"
       + "var out = new java.lang.StringBuilder(); var cancelled = false; IJ.resetEscape();"
       + "function take(line) { if (line.startsWith('progress ')) { var f = line.substring(9).split('/');"
       + "  IJ.showProgress(parseInt(f[0]), parseInt(f[1])); IJ.showStatus('" + label + " ' + f[0] + ' of ' + f[1] + ' (Esc to cancel)'); }"
       + "  else { out.append(line).append('\\n'); } }"
       + "while (true) {"
       + "  while (r.ready()) { var line = r.readLine(); if (line == null) break; take(line); }"
       + "  if (IJ.escapePressed()) { cancelled = true;"
       + "    try { p.descendants().forEach(function(h) { h.destroyForcibly(); }); } catch (e) {}"
       + "    p.destroyForcibly(); IJ.resetEscape(); break; }"
       + "  if (!p.isAlive()) { var l2; while ((l2 = r.readLine()) != null) take(l2); break; }"
       + "  java.lang.Thread.sleep(100); }"
       + "IJ.showProgress(1.0);"
       + "(cancelled ? '__SIMSOFTCOND_CANCELLED__\\n' : '') + out.toString();";
    return eval("script", js);
}

// the command line's option names in a message, replaced by the names of the dialog's fields
function uiWords(t) {
    t = replace(t, "--pixel-size", "Raw pixel size");
    t = replace(t, "--wavelength", "Emission wavelength");
    t = replace(t, "--na", "Objective NA");
    t = replace(t, "--order", "Frame order");
    t = replace(t, "use --refit-phases", "use Parameter estimation: once for the pattern, phases every acquisition");
    t = replace(t, "--reuse-calibration", "Parameter estimation: once, reuse for the time-lapse");
    t = replace(t, "--load-calibration", "Parameter estimation: load file");
    t = replace(t, "the Wiener calibration", "the parameter estimation");
    t = replace(t, "the calibration", "the parameter estimation");
    return t;
}

// The engine (Python, PyTorch, the models) when these commands came without the installer filling in its place (a FIJI
// update site, a copy by hand): SIMSOFTCOND_HOME, then the installer's default folder for this system. As DeepImageJ
// and Cellpose do for their engines, a missing engine gets one message that says how to install it.
function locateEngine(exe0, w0) {
    if (exe0 != "sim-softcond" && File.exists(exe0)) return newArray(exe0, w0);
    sep = fromCharCode(10);                        // the candidate folders, one per line
    list = "";
    h = "" + call("java.lang.System.getenv", "SIMSOFTCOND_HOME");
    if (h != "" && h != "null") list = list + h + sep;
    os = toLowerCase(getInfo("os.name")); user = getInfo("user.home");
    if (indexOf(os, "win") >= 0) {
        la = "" + call("java.lang.System.getenv", "LOCALAPPDATA");
        if (la != "" && la != "null") list = list + la + File.separator + "sim-softcond" + sep;
    } else if (indexOf(os, "mac") >= 0) {
        list = list + user + "/Library/Application Support/sim-softcond" + sep;
    } else {
        xdg = "" + call("java.lang.System.getenv", "XDG_DATA_HOME");
        if (xdg != "" && xdg != "null") list = list + xdg + "/sim-softcond" + sep;
        list = list + user + "/.local/share/sim-softcond" + sep;
    }
    homes = split(list, sep);
    for (k = 0; k < homes.length; k++) {
        e = homes[k] + File.separator + "env" + File.separator + "bin" + File.separator + "sim-softcond";
        if (indexOf(os, "win") >= 0) e = homes[k] + File.separator + "env" + File.separator + "Scripts" + File.separator + "sim-softcond.exe";
        if (File.exists(e)) {
            w = w0;
            if (w == "" || !File.exists(w)) w = homes[k] + File.separator + "weights" + File.separator + "biosr-CCPs-unet-w2-b16-robust.pt";
            return newArray(e, w);
        }
    }
    return newArray(exe0, w0);                     // as it was: the program on the PATH, or the error below
}

// a path as written if it exists or has no %XX in it, else decoded from %XX (UTF-8)
function installedPath(p) {
    if (File.exists(p) || !matches(p, "(?s).*%[0-9A-Fa-f]{2}.*") || matches(p, "(?s).*%(?![0-9A-Fa-f]{2}).*")) return p;
    return call("java.net.URLDecoder.decode", p, "UTF-8");
}
