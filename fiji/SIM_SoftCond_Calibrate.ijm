// SIM_SoftCond_Calibrate.ijm (v0.6.0) - Plugins > SIM SoftCond > SIM SoftCond Adapt to my microscope.
// Fine-tunes a sim-softcond model on 2 to 10 fields of your own microscope for which you have a high-signal
// reference reconstruction (for example a long-exposure SIM image reconstructed with your usual software).
// On BioTISR, 2 fields recovered about half of the gap to a network trained on that microscope, 10 fields 54 %.
// Pairs folder, one entry per field:
//   <field>_ref.tif    the high-signal reference reconstruction, 2H x 2W
//   <field>_raw.tif    one or more raw stacks of the same field at your working signal (9 frames, or T x 9),
//                      extra ones as <field>_raw2.tif, <field>_raw_t10.tif ...
// "First add a field from open images" copies the active reference image and the raw stacks you pick into the
// folder under one field name, so you can build it field by field from FIJI.
// Output: a new model file (.pt). Reconstruct with it: Model "From file..." under Advanced options.
// Headless or batch: --run this file with model="F-actin",pairs="/path/pairs",output="/path/mine.pt",... (docs/guide.md).

// persistKey: FIJI remembers each field under this name; without it every FIJI script with a field called
// "model" or "output" would share one remembered value
#@ String (visibility=MESSAGE, value="<html><b>sim-softcond</b>: adapt a model to your microscope with 2 to 10 reference fields.<br>Guide: github.com/velluu/sim-softcond</html>", required=false, persist=false) header
#@ String (label="Start from model", choices={"choose the structure you imaged", "F-actin (paper version)", "Microtubules (paper version)", "CCPs (paper version)", "ER (paper version)", "F-actin", "Microtubules", "CCPs", "ER", "From file..."}, persistKey="simsoftcond.calibrate.model") model
#@ File (label="Pairs folder (<field>_ref.tif + <field>_raw*.tif)", style="directory", persistKey="simsoftcond.calibrate.pairs") pairs
#@ File (label="New model file to write (.pt)", style="save", persistKey="simsoftcond.calibrate.output") output
#@ Boolean (label="First add a field from open images (active image = reference)", value=false, persistKey="simsoftcond.calibrate.build") build
#@ String (label="Field name when adding (e.g. cell01)", value="", persistKey="simsoftcond.calibrate.field") field
#@ String (visibility=MESSAGE, value="<html><b>Advanced options</b></html>", required=false, persist=false) advanced
#@ File (label="Model file (.pt, for From file...)", style="file", required=false, persistKey="simsoftcond.calibrate.modelfile") modelfile
#@ Integer (label="Fine-tuning steps", value=1000, min=50, max=20000, persistKey="simsoftcond.calibrate.steps") steps
#@ Double (label="Raw pixel size at the sample, nm (needed)", value=0, persist=false) pixel_nm
#@ Double (label="Objective NA (0 = from the model)", value=0, persist=false) na
#@ Double (label="Emission wavelength, nm (0 = from the model)", value=0, persist=false) wavelength_nm
// set by the installer, not shown
#@ String (visibility=INVISIBLE, persist=false, label="sim-softcond executable", value="sim-softcond", persistKey="simsoftcond.exe") exe
#@ File (visibility=INVISIBLE, persist=false, label="Default weights", required=false, style="file", persistKey="simsoftcond.calibrate.weights") weights

// The installer writes this install's program and weights paths percent-encoded (%XX for letters outside ASCII
// and for % + "), so FIJI reads them right under any text encoding: an old Java 8 FIJI on Windows reads this
// file as Windows-1252. A path that does not exist as written is decoded.
exe = installedPath(exe);
weights = installedPath(weights);
found = locateEngine(exe, weights); exe = found[0]; weights = found[1];
weights = modelPath(model, modelfile, weights);
pixel_um = pixel_nm / 1000;
// the new model stores this pixel size, and Reconstruct resamples other data to it, so it must be the real one
if (pixel_nm <= 0) exit("Enter the raw pixel size of your microscope in nm (Advanced options). The new model is trained\nat that sampling and remembers it.");

if (build) {
    if (nImages == 0) exit("Open the reference reconstruction first (it becomes <field>_ref.tif).");
    if (field == "") exit("Give a field name.");
    ref = getTitle();
    saveAs("Tiff", pairs + File.separator + field + "_ref.tif");
    rename(ref);
    n = 0;
    while (true) {
        rawpath = File.openDialog("Raw stack for field " + field + " (Cancel when done)");
        if (rawpath == "") break;
        open(rawpath);
        if (nSlices % 9 != 0) { close(); showMessage("Skipped", rawpath + " has " + nSlices + " frames, not a multiple of 9."); continue; }
        n++;
        suffix = ""; if (n > 1) suffix = "" + n;
        saveAs("Tiff", pairs + File.separator + field + "_raw" + suffix + ".tif");
        close();
    }
    print("SIM SoftCond Adapt: field " + field + ": reference and " + n + " raw stack(s) written to " + pairs);
}

list = getFileList(pairs);
nref = 0; nraw = 0;
for (i = 0; i < list.length; i++) {
    low = toLowerCase(list[i]);                    // f1_REF.TIF counts too, as in the command line tool
    if (endsWith(low, "_ref.tif") || endsWith(low, "_ref.tiff")) nref++;
    if (indexOf(list[i], "_raw") > 0 && (endsWith(low, ".tif") || endsWith(low, ".tiff"))) nraw++;
}
print("SIM SoftCond Adapt: " + nref + " reference field(s), " + nraw + " raw stack(s) in " + pairs);
if (nref == 0 || nraw == 0) exit("The pairs folder needs <field>_ref.tif and <field>_raw*.tif files.");
if (nref < 2) print("SIM SoftCond Adapt: WARNING one field only. On BioTISR a single field sometimes hurt, use 2 to 10.");

// FIJI exec() returns stdout only, so every call also writes its error message to a file of its own
infoerr = getDirectory("temp") + "simsoftcond_info_error_" + d2s(getTime(), 0) + ".txt";
info = exec(exe, "info", weights, "--error-file", infoerr);
if (File.exists(infoerr)) { info = info + notIn(File.openAsString(infoerr), info); dummy = File.delete(infoerr); }
if (indexOf(info, "Cannot run program") >= 0)
    exit("The sim-softcond engine (Python, PyTorch and the models) is not installed on this computer.\nDownload the installer for your system from github.com/velluu/sim-softcond/releases/latest,\nrun it (one double-click, a few minutes), then run this command again.");
px = jsonNumber(info, "pixel_size_um"); if (pixel_um > 0) px = pixel_um;
use_na = jsonNumber(info, "na"); if (na > 0) use_na = na;
use_wl = jsonNumber(info, "wavelength_um"); if (wavelength_nm > 0) use_wl = wavelength_nm / 1000;
if (isNaN(px) || isNaN(use_na) || isNaN(use_wl)) exit("Could not read the weights file's optics. sim-softcond said:\n" + info);
print("SIM SoftCond Adapt: pixel " + d2s(px, 5) + " um, NA " + use_na + ", wavelength " + d2s(1000 * use_wl, 1) + " nm, " + steps + " steps");
showStatus("sim-softcond: adapting on " + nref + " field(s) ...");
errfile = getDirectory("temp") + "simsoftcond_calibrate_error_" + d2s(getTime(), 0) + ".txt";
before = "";
if (File.exists(output)) before = File.dateLastModified(output);
msg = runEngine(newArray(exe, "calibrate", pairs, "-w", weights, "-o", output, "--steps", "" + steps, "--error-file", errfile,
           "--pixel-size", d2s(px, 7), "--na", d2s(use_na, 4), "--wavelength", d2s(use_wl, 6), "--progress"), "sim-softcond: fine-tuning step");
if (startsWith(msg, "__SIMSOFTCOND_CANCELLED__")) {
    if (File.exists(errfile)) dummy = File.delete(errfile);
    if (File.exists(output + ".partial")) dummy = File.delete(output + ".partial");
    exit("Cancelled (Esc). No model was written.");
}
// success only if no error was written and the weights file is new (the tool renames it into place after checking it).
// With --error-file the error also comes on stdout (the one stream exec() reads), so it is shown once
if (File.exists(errfile)) {
    err = String.trim(File.openAsString(errfile));
    dummy = File.delete(errfile);
    out = notIn(msg, err); if (out != "") print(out);
    exit("sim-softcond adapt failed. Its message:\n" + err);
}
if (!File.exists(output) || File.dateLastModified(output) == before)
    exit("sim-softcond adapt did not write " + output + ". Its message:\n" + msg);
print(msg);
print("SIM SoftCond Adapt: done, new model " + output + ". To use it: SIM SoftCond Reconstruct, Model From file... and this file under Advanced options.");

// the lines of text that are not lines of other
function notIn(text, other) {
    lines = split(text, "\n"); out = "";
    for (i = 0; i < lines.length; i++)
        if (indexOf("\n" + other + "\n", "\n" + lines[i] + "\n") < 0) out = out + lines[i] + "\n";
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
            if (w == "" || !File.exists(w)) w = homes[k] + File.separator + "weights" + File.separator + "biosr-CCPs-unet-w2-b16.pt";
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
