// SIM_SoftCond_Calibrate.ijm (v0.4.3) - adapt sim-softcond weights to your microscope from FIJI, no terminal.
//
// Install like SIM_SoftCond.ijm (Plugins > Macros > Install...).
// What it does: fine-tunes the network on 2 to 10 fields of your own instrument for which you have a
// high-SNR reference reconstruction (for example a long-exposure SIM image reconstructed with your usual
// software). On BioTISR, 2 fields recovered about half of the gap to a network trained on that instrument,
// 10 fields about 54 %.
// Pairs folder, one entry per field:
//   <field>_ref.tif    the high-SNR reference reconstruction, 2H x 2W
//   <field>_raw.tif    one or more raw stacks of the same field at your working signal (9 frames, or T x 9),
//                      extra ones as <field>_raw2.tif, <field>_raw_t10.tif ...
// Optional: "Build the pairs folder from open images" copies the active reference image and the raw
// stacks you pick into the folder under one field name, so you can build it field by field from FIJI.
// Output: a new weights file. Use it in SIM_SoftCond.ijm (Weights file).
// Headless: ImageJ-linux64 --headless --console --run SIM_SoftCond_Calibrate.ijm 'exe="...",weights="...",
//   pairs="...",output="...",steps=1000,pixel_um=0,na=0,wavelength_nm=0,build=false,field=""'

// persistKey: FIJI remembers each field under this name; without it every FIJI script with a field called
// "weights" or "input" would share one remembered value
#@ String (label="sim-softcond executable", value="sim-softcond", persistKey="simsoftcond.exe") exe
#@ File (label="Base weights file (.pt)", style="file", persistKey="simsoftcond.calibrate.weights") weights
#@ File (label="Pairs folder (<field>_ref.tif + <field>_raw*.tif)", style="directory", persistKey="simsoftcond.calibrate.pairs") pairs
#@ File (label="New weights file to write (.pt)", style="save", persistKey="simsoftcond.calibrate.output") output
#@ Integer (label="Fine-tuning steps", value=1000, min=50, max=20000, persistKey="simsoftcond.calibrate.steps") steps
#@ Double (label="Raw pixel size at the sample, um (0 = from the weights)", value=0, persistKey="simsoftcond.calibrate.pixel_um") pixel_um
#@ Double (label="Objective NA (0 = from the weights)", value=0, persistKey="simsoftcond.calibrate.na") na
#@ Double (label="Emission wavelength, nm (0 = from the weights)", value=0, persistKey="simsoftcond.calibrate.wavelength_nm") wavelength_nm
#@ Boolean (label="First add a field from open images (active image = reference)", value=false, persistKey="simsoftcond.calibrate.build") build
#@ String (label="Field name when adding (e.g. cell01)", value="", persistKey="simsoftcond.calibrate.field") field

// The installer writes this install's program and weights paths percent-encoded (%XX for letters outside ASCII
// and for % + "), so FIJI reads them right under any text encoding: an old Java 8 FIJI on Windows reads this
// file as Windows-1252. A path that does not exist as written is decoded.
exe = installedPath(exe);
weights = installedPath(weights);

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
    print("SIM_SoftCond_Calibrate: field " + field + ": reference and " + n + " raw stack(s) written to " + pairs);
}

list = getFileList(pairs);
nref = 0; nraw = 0;
for (i = 0; i < list.length; i++) {
    low = toLowerCase(list[i]);                    // f1_REF.TIF counts too, as in the command line tool
    if (endsWith(low, "_ref.tif") || endsWith(low, "_ref.tiff")) nref++;
    if (indexOf(list[i], "_raw") > 0 && (endsWith(low, ".tif") || endsWith(low, ".tiff"))) nraw++;
}
print("SIM_SoftCond_Calibrate: " + nref + " reference field(s), " + nraw + " raw stack(s) in " + pairs);
if (nref == 0 || nraw == 0) exit("The pairs folder needs <field>_ref.tif and <field>_raw*.tif files.");
if (nref < 2) print("SIM_SoftCond_Calibrate: WARNING one field only. On BioTISR a single field sometimes hurt, use 2 to 10.");

// FIJI exec() returns stdout only, so every call also writes its error message to a file of its own
infoerr = getDirectory("temp") + "simsoftcond_info_error_" + getTime() + ".txt";
info = exec(exe, "info", weights, "--error-file", infoerr);
if (File.exists(infoerr)) { info = info + notIn(File.openAsString(infoerr), info); dummy = File.delete(infoerr); }
if (indexOf(info, "Cannot run program") >= 0)
    exit("FIJI cannot find the sim-softcond program (" + exe + "). Give its full path in the first field of the dialog.\nWindows: run  where.exe sim-softcond  in the terminal where you installed it.\nmacOS and Linux: run  which sim-softcond");
px = jsonNumber(info, "pixel_size_um"); if (pixel_um > 0) px = pixel_um;
use_na = jsonNumber(info, "na"); if (na > 0) use_na = na;
use_wl = jsonNumber(info, "wavelength_um"); if (wavelength_nm > 0) use_wl = wavelength_nm / 1000;
if (isNaN(px) || isNaN(use_na) || isNaN(use_wl)) exit("Could not read the weights file's optics. sim-softcond said:\n" + info);
print("SIM_SoftCond_Calibrate: pixel " + d2s(px, 5) + " um, NA " + use_na + ", wavelength " + d2s(1000 * use_wl, 1) + " nm, " + steps + " steps");
showStatus("sim-softcond: calibrating on " + nref + " field(s) ...");
errfile = getDirectory("temp") + "simsoftcond_calibrate_error_" + getTime() + ".txt";
before = "";
if (File.exists(output)) before = File.dateLastModified(output);
msg = exec(exe, "calibrate", pairs, "-w", weights, "-o", output, "--steps", "" + steps, "--error-file", errfile,
           "--pixel-size", d2s(px, 7), "--na", d2s(use_na, 4), "--wavelength", d2s(use_wl, 6));
// success only if no error was written and the weights file is new (the tool renames it into place after checking it).
// With --error-file the error also comes on stdout (the one stream exec() reads), so it is shown once
if (File.exists(errfile)) {
    err = String.trim(File.openAsString(errfile));
    dummy = File.delete(errfile);
    out = notIn(msg, err); if (out != "") print(out);
    exit("sim-softcond calibrate failed. Its message:\n" + err);
}
if (!File.exists(output) || File.dateLastModified(output) == before)
    exit("sim-softcond calibrate did not write " + output + ". Its message:\n" + msg);
print(msg);
print("SIM_SoftCond_Calibrate: done, new weights " + output + ". Choose them as the Weights file when you reconstruct.");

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

// a path as written if it exists or has no %XX in it, else decoded from %XX (UTF-8)
function installedPath(p) {
    if (File.exists(p) || !matches(p, "(?s).*%[0-9A-Fa-f]{2}.*") || matches(p, "(?s).*%(?![0-9A-Fa-f]{2}).*")) return p;
    return call("java.net.URLDecoder.decode", p, "UTF-8");
}
