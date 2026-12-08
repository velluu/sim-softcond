"""0.4.3 and 0.4.4: regressions for the faults the 2026-11-29 audit round (I32) and its independent check found."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import tifffile
import torch

from simsoftcond import cli
from simsoftcond import physics as P
from simsoftcond.infer import reconstruct
from simsoftcond.model import UNetSR, WEIGHTS_FORMAT, load_weights, tensor_sha256
from simsoftcond.simulate import make_object, simulate_sim

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SRC = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))


def _meta(model):
    return dict(format=WEIGHTS_FORMAT, name="t", structure="none", arch="unet", in_ch=10, base=16, scale=2,
                tensor_sha256=tensor_sha256(model.state_dict()), physics=dict(P.DEFAULT_PHYSICS))


def _weights(tmp_path, name="w.pt"):
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    f = str(tmp_path / name)
    torch.save(dict(_meta(m), state_dict=m.state_dict()), f)
    return f


def _raw(tmp_path, name="raw.tif", n=1, size=128, **tiff):
    acqs = [np.asarray(simulate_sim(make_object(2 * size, seed=50 + s), seed=50 + s)[0], np.float32) for s in range(n)]
    f = str(tmp_path / name)
    tifffile.imwrite(f, np.concatenate(acqs, 0), **tiff)
    return f


def _one_line(err):
    lines = [x for x in err.strip().splitlines() if x.strip()]
    return len(lines) == 1 and lines[0].startswith("sim-softcond: error:") and "Traceback" not in err


def _run(code):
    """Python in a fresh process (import side effects are per process)."""
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)


# C1: -o a folder

def test_output_to_a_folder_names_the_results_after_the_input(tmp_path):
    w = _weights(tmp_path)
    a, b = _raw(tmp_path, "cell1.tif"), _raw(tmp_path, "cell2.tif")
    d = tmp_path / "out"
    d.mkdir()
    for f, o in ((a, str(d) + "/"), (b, str(d))):                     # with and without the trailing slash
        assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--no-diagnostics"]) == 0
    names = sorted(os.listdir(d))
    assert "cell1_softcond_sr.tif" in names and "cell2_softcond_sr.tif" in names and "_sr.tif" not in names


def test_output_to_a_missing_folder_is_one_line(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "missing") + "/", "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "does not exist" in err and ".partial" not in err


# C2: a CPU run never touches the GPU

def test_a_cpu_reconstruction_does_not_initialise_cuda():
    r = _run("import torch\n"
             "from simsoftcond.model import UNetSR\n"
             "from simsoftcond.infer import reconstruct\n"
             "from simsoftcond.simulate import make_object, simulate_sim\n"
             "from simsoftcond import physics as P\n"
             "from simsoftcond.model import WEIGHTS_FORMAT, tensor_sha256\n"
             "m = UNetSR(in_ch=10, base=16, scale=2).eval()\n"
             "meta = dict(format=WEIGHTS_FORMAT, name='t', structure='none', arch='unet', in_ch=10, base=16, scale=2,"
             " tensor_sha256=tensor_sha256(m.state_dict()), physics=dict(P.DEFAULT_PHYSICS))\n"
             "raw, _ = simulate_sim(make_object(256, seed=1), seed=1)\n"
             "reconstruct(raw, m, meta, tta=1, device='cpu', diagnostics=False)\n"
             "print('CUDA', torch.cuda.is_initialized())\n")
    assert r.returncode == 0, r.stderr
    assert "CUDA False" in r.stdout


def test_the_vendored_calibration_uses_numpy_only():
    P._processor_class()
    from simsoftcond._vendor.napari_sim_processor.processors import baseSimProcessor as B
    assert (B.pytorch, B.cupy, B.opencv) == (False, False, False) and B.fft is np.fft


# C3: the Python API checks the optics like the CLI

def test_calibrate_series_checks_the_optics_and_takes_a_partial_record():
    acq = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32)
    with pytest.raises(ValueError, match="Did you mean 0.065"):
        P.calibrate_series(acq, dict(P.DEFAULT_PHYSICS, pixel_size_um=65.0))
    proc, state, k = P.calibrate_series(acq, dict(pixel_size_um=0.0626))           # no angles, phases or n
    assert k == 0 and state["physics"]["angles"] == 3
    assert P.processor_from_state(state, acq, dict(na=1.4)) is not None


def test_reconstruct_refuses_a_tta_outside_one_to_eight():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32)
    for bad in (0, 9, -3, 2.5, True):
        with pytest.raises(ValueError, match="tta must be 1 to 8"):
            reconstruct(raw, m, _meta(m), tta=bad, device="cpu", diagnostics=False)
    r = reconstruct(raw, m, _meta(m), tta=np.int64(2), device="cpu", diagnostics=False)
    assert isinstance(r["input"], np.ndarray) and r["input"].shape == (10, 128, 128)


# C4, C5

def test_calibrate_finds_references_in_any_case(tmp_path):
    w = _weights(tmp_path)
    d = tmp_path / "pairs"
    d.mkdir()
    for s in (3, 4):
        obj = make_object(128, seed=s)
        tifffile.imwrite(d / f"f{s}_raw.TIF", simulate_sim(obj, seed=s)[0])
        tifffile.imwrite(d / f"f{s}_REF.TIF", obj.astype(np.float32))
    out = str(tmp_path / "m.pt")
    assert cli.main(["calibrate", str(d), "-w", w, "-o", out, "--steps", "1", "--device", "cpu"]) == 0
    assert load_weights(out)[1]["calibration"]["n_fields"] == 2


def test_calibrate_on_with_a_loaded_calibration_is_refused(tmp_path, capsys):
    w, f, cal = _weights(tmp_path), _raw(tmp_path, n=2), str(tmp_path / "cal.json")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--save-calibration", cal]) == 0
    capsys.readouterr()
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "b"), "--device", "cpu", "--load-calibration", cal,
                     "--reuse-calibration", "--calibrate-on", "2"]) == 2
    assert _one_line(capsys.readouterr().err)


# C6: the input file's pixel size, as in the FIJI macro

def test_the_pixel_size_stored_in_the_tiff_is_used(tmp_path):
    w = _weights(tmp_path)
    f = _raw(tmp_path, imagej=True, resolution=(1 / 0.072, 1 / 0.072), metadata=dict(unit="um"))
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--no-diagnostics"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert c["pixel_size_from"] == "the input file" and c["physics"]["pixel_size_um"] == pytest.approx(0.072, rel=1e-4)
    with tifffile.TiffFile(o + "_sr.tif") as t:
        num, den = t.pages[0].tags["XResolution"].value
    assert den / num == pytest.approx(0.036, rel=1e-4)
    # 15 % > 5 %: since 0.6.0 the frames are resampled to the training sampling instead of a warning
    assert c["network_pixel_size_um"] == pytest.approx(0.0626, rel=0.01)
    assert "differs from the training" not in open(o + "_warnings.txt").read()


def test_a_tiff_pixel_size_and_a_different_option_warn(tmp_path):
    w = _weights(tmp_path)
    f = _raw(tmp_path, imagej=True, resolution=(1 / 0.072, 1 / 0.072), metadata=dict(unit="um"))
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--pixel-size", "0.0626"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert c["pixel_size_from"] == "--pixel-size" and "the input file says 0.072 um" in open(o + "_warnings.txt").read()


def test_an_implausible_tiff_pixel_size_falls_back_with_a_warning(tmp_path):
    w = _weights(tmp_path)
    f = _raw(tmp_path, imagej=True, resolution=(1.0, 1.0), metadata=dict(unit="micron"))   # FIJI's 1 um default
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--no-diagnostics"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert c["pixel_size_from"] == "the weights file" and c["physics"]["pixel_size_um"] == P.RAW_PX_UM
    assert "is not usable" in open(o + "_warnings.txt").read()


def test_a_tiff_without_a_physical_unit_uses_the_weights_value(tmp_path):
    from simsoftcond.io import read_pixel_size
    assert read_pixel_size(_raw(tmp_path, "plain.tif")) is None
    assert read_pixel_size(_raw(tmp_path, "pix.tif", imagej=True, resolution=(2.0, 2.0), metadata=dict(unit="pixel"))) is None
    assert read_pixel_size(_raw(tmp_path, "nm.tif", imagej=True, resolution=(1 / 65.0, 1 / 65.0),
                                metadata=dict(unit="nm"))) == pytest.approx(0.065, rel=1e-4)


# C7: importing the package does not import torch

def test_import_is_lazy():
    r = _run("import sys, simsoftcond\nprint('torch' in sys.modules, simsoftcond.__version__)\n"
             "from simsoftcond import reconstruct, read_any\nprint(callable(reconstruct), 'torch' in sys.modules)\n")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", r.stdout.split()[1], "True", "True"]


# C9: a known output from a shipped network, and the GPU path of a reused calibration

def _shipped(name):
    for d in (os.environ.get("SIMSOFTCOND_WEIGHTS"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")):
        if d and os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    pytest.skip(f"{name} not found (set SIMSOFTCOND_WEIGHTS)")


def test_a_shipped_network_gives_its_known_output():
    m, meta = load_weights(_shipped("biosr-CCPs-unet-w2-b16.pt"), device="cpu")
    raw, _ = simulate_sim(make_object(256, seed=1), seed=1)
    r = reconstruct(raw, m, meta, tta=1, device="cpu", diagnostics=False)
    sr, wi = r["sr"], r["wiener"]
    # measured 2026-11-29 with 0.4.2 (b1c2f05) on a laptop CPU, the same with 0.4.3
    assert sr.shape == (256, 256)
    assert (sr.mean(), sr.std()) == (pytest.approx(0.029901, abs=2e-4), pytest.approx(0.107786, abs=2e-4))
    assert (wi.mean(), wi.std()) == (pytest.approx(0.116981, abs=1e-5), pytest.approx(0.134718, abs=1e-5))
    assert [float(np.percentile(sr, q)) for q in (90, 99, 99.9)] == pytest.approx([0.03844, 0.56963, 0.86217], abs=2e-3)


@cuda
def test_a_reused_calibration_on_the_gpu_matches_the_cpu():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    acqs = np.stack([np.asarray(simulate_sim(make_object(256, seed=s), seed=s)[0], np.float32) for s in (1, 2)])
    proc, _, _ = P.calibrate_series(acqs, P.DEFAULT_PHYSICS)
    cpu = reconstruct(acqs[1], m, _meta(m), tta=1, device="cpu", calibration=proc, diagnostics=False)
    gpu = reconstruct(acqs[1], m.cuda(), _meta(m), tta=1, device="cuda", calibration=proc, diagnostics=False)
    assert np.abs(cpu["wiener"] - gpu["wiener"]).max() < 1e-4
    assert np.abs(cpu["input"] - gpu["input"]).max() < 1e-4
    assert gpu["calibration"]["warnings"] == cpu["calibration"]["warnings"]


# B1: a reused calibration checks every acquisition for its own pattern

def _timelapse_with_dark_and_flat(tmp_path):
    good = np.asarray(simulate_sim(make_object(256, seed=7), seed=7)[0], np.float32)
    rng = np.random.default_rng(0)
    dark = (100 + rng.normal(0, 2, good.shape)).astype(np.float32)          # camera offset and read noise only
    flat = np.repeat(good.mean(0, keepdims=True), 9, 0)                      # the field without a pattern
    f = str(tmp_path / "tl.tif")
    tifffile.imwrite(f, np.concatenate([good, dark, flat], 0))
    return f


def test_a_reused_calibration_flags_dark_and_patternless_acquisitions(tmp_path):
    w, f, o = _weights(tmp_path), _timelapse_with_dark_and_flat(tmp_path), str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "1", "--no-diagnostics"]) == 0
    text = open(o + "_warnings.txt").read()
    assert "acquisition 2: illumination pattern too weak" in text and "acquisition 3: illumination pattern too weak" in text
    assert "acquisition 1: illumination pattern" not in text
    r = json.load(open(o + "_calibration.json"))["pattern_strength_ratio"]
    assert r[0] == pytest.approx(1.0, abs=1e-6) and r[1] < P.WEAK_PATTERN_RATIO and r[2] < 0.05


def test_a_saved_calibration_carries_its_pattern_strength_and_old_files_are_named(tmp_path):
    w, f, cal = _weights(tmp_path), _timelapse_with_dark_and_flat(tmp_path), str(tmp_path / "cal.json")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--calibrate-on", "1", "--save-calibration", cal, "--no-diagnostics"]) == 0
    s = json.load(open(cal))
    assert len(s["pattern_strength"]) == 3 and min(s["pattern_strength"]) > 0
    o = str(tmp_path / "b")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--load-calibration", cal,
                     "--no-diagnostics"]) == 0
    assert "acquisition 2: illumination pattern too weak" in open(o + "_warnings.txt").read()
    del s["pattern_strength"]                      # as a file saved by 0.4.2
    json.dump(s, open(cal, "w"))
    o = str(tmp_path / "c")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--load-calibration", cal,
                     "--no-diagnostics"]) == 0
    assert "saved before sim-softcond 0.4.3" in open(o + "_warnings.txt").read()


def test_pattern_strength_equals_the_vendored_find_phase_amplitude():
    acq = P.normalize(np.asarray(simulate_sim(make_object(256, seed=3), seed=3)[0], np.float32)).astype(np.float32)
    p = P.calibrated_processor(acq)
    mine = P.pattern_strength(p, acq)
    k = p._nsteps // p._nbands
    vendored = [float(np.mean(p.find_phase(p.kx[b], p.ky[b], acq)[1][b * k:(b + 1) * k])) for b in range(p._nbands)]
    assert mine == pytest.approx(vendored, rel=1e-4)
    assert P.pattern_strength(p, torch.from_numpy(acq)) == pytest.approx(mine, rel=1e-3)     # the torch path


# B2: a pixel size the calibration cannot handle stops cleanly

def test_a_pixel_size_too_coarse_for_any_pattern_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="too coarse for these optics"):
        P.check_optics(dict(pixel_size_um=0.13, na=1.4, wavelength_um=0.525))
    P.check_optics(dict(pixel_size_um=0.12, na=1.4, wavelength_um=0.525))


def test_an_index_error_inside_the_vendored_calibration_is_a_plain_error(monkeypatch):
    cls = P._processor_class()
    monkeypatch.setattr(cls, "calibrate", lambda self, img: (_ for _ in ()).throw(IndexError("index 514 is out of bounds")))
    acq = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32)
    with pytest.raises(ValueError, match="no illumination pattern inside the sampled frequencies"):
        P.calibrated_processor(P.normalize(acq).astype(np.float32))


# B5: NA and wavelength away from the training values are warned like the pixel size

def test_na_and_wavelength_away_from_training_are_warned(tmp_path):
    w, f, o = _weights(tmp_path), _raw(tmp_path), str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--na", "1.3",
                     "--wavelength", "0.58", "--no-diagnostics"]) == 0
    text = open(o + "_warnings.txt").read()
    assert "NA 1.3 differs from the training data" in text and "wavelength 0.58 differs" in text


# D1: with --error-file (FIJI) nothing goes to stderr, so an unread stderr pipe can never block the tool

def test_fiji_mode_writes_nothing_to_stderr(tmp_path):
    w = _weights(tmp_path)
    rng = np.random.default_rng(0)
    f = str(tmp_path / "dim.tif")
    tifffile.imwrite(f, rng.poisson(2.0, size=(12 * 9, 64, 64)).astype(np.float32))   # 12 dim acquisitions, warnings
    r = subprocess.run([sys.executable, "-m", "simsoftcond.cli", "recon", f, "-w", w, "-o", str(tmp_path / "o"),
                        "--tta", "1", "--device", "cpu", "--no-diagnostics", "--error-file", str(tmp_path / "e.txt")],
                       capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", "")))
    assert r.returncode == 0 and r.stderr == "" and r.stdout.count("WARNING acquisition") >= 12


# D2: a path the console cannot encode (Windows cp1252) never turns a finished run into a failure

def test_a_path_outside_the_console_encoding_still_succeeds(tmp_path):
    w, f = _weights(tmp_path), _raw(tmp_path)
    d = tmp_path / "Łódź μm 显微镜"
    d.mkdir()
    r = subprocess.run([sys.executable, "-m", "simsoftcond.cli", "recon", f, "-w", w, "-o", str(d / "cell"),
                        "--tta", "1", "--device", "cpu", "--no-diagnostics", "--pixel-size", "0.08", "--no-resample"],
                       capture_output=True, timeout=600,
                       env=dict(os.environ, PYTHONIOENCODING="cp1252",
                                PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", "")))
    assert r.returncode == 0, r.stderr.decode("cp1252", "replace")
    assert os.path.exists(d / "cell_sr.tif") and "differs from the training" in open(d / "cell_warnings.txt", encoding="utf-8").read()


# D8: --device is checked

@pytest.mark.parametrize("dev", ["gpu", "cuda0", "mps"])
def test_an_unusable_device_is_one_line(tmp_path, capsys, dev):
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        pytest.skip("this machine has an Apple GPU")
    w, f = _weights(tmp_path), _raw(tmp_path)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", dev]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "--device" in err


# A: files from microscope software

def test_an_ome_tiff_with_two_colours_is_refused_not_read_as_time(tmp_path, capsys):
    w = _weights(tmp_path)
    a = np.stack([np.asarray(simulate_sim(make_object(256, seed=s), seed=s)[0], np.float32) for s in (1, 2)])
    f = str(tmp_path / "two.ome.tif")
    tifffile.imwrite(f, a, ome=True, metadata=dict(axes="CZYX"))                # 2 channels x 9 frames
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "2 channels" in err


def test_a_tiff_with_several_series_is_refused(tmp_path, capsys):
    w = _weights(tmp_path)
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32)
    f = str(tmp_path / "multi.tif")
    with tifffile.TiffWriter(f) as tw:
        tw.write(raw)
        tw.write(raw)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "2 image series" in err


def test_nine_frames_stored_as_channels_with_time_are_read(tmp_path):
    from simsoftcond.io import read_any
    a = np.stack([np.asarray(simulate_sim(make_object(128, seed=s), seed=s)[0], np.uint16) for s in (1, 2)])
    f = str(tmp_path / "tc.ome.tif")
    tifffile.imwrite(f, a, ome=True, metadata=dict(axes="TCYX"))                # T=2, C=9: the frames as channels
    assert read_any(f).shape == (2, 9, 64, 64)


def test_a_truncated_imagej_tiff_is_named_as_damaged(tmp_path):
    from simsoftcond.io import read_any
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.uint16)
    f = str(tmp_path / "t.tif")
    tifffile.imwrite(f, np.concatenate([raw, raw, raw]), imagej=True)
    data = open(f, "rb").read()
    open(f, "wb").write(data[:len(data) // 3])
    with pytest.raises(ValueError, match="truncated or damaged|cannot read|not a multiple"):
        read_any(f)


def test_read_any_keeps_the_file_number_type():
    from simsoftcond.io import read_any
    import tempfile
    d = tempfile.mkdtemp()
    for dt in (np.uint16, np.int16, np.float32):
        f = os.path.join(d, f"x_{np.dtype(dt).name}.tif")
        tifffile.imwrite(f, np.ones((9, 64, 64), dt))
        assert read_any(f).dtype == dt                                        # converted one acquisition at a time
    np.save(os.path.join(d, "h.npy"), np.ones((9, 64, 64), np.float16))
    assert read_any(os.path.join(d, "h.npy")).dtype == np.float32
    np.save(os.path.join(d, "c.npy"), np.ones((9, 64, 64), np.complex64))
    with pytest.raises(ValueError, match="not a number type"):
        read_any(os.path.join(d, "c.npy"))


def test_singleton_axes_are_dropped_and_frames_last_is_named():
    from simsoftcond.io import split_acquisitions
    raw = np.asarray(simulate_sim(make_object(128, seed=1), seed=1)[0], np.float32)
    assert split_acquisitions(raw[:, None]).shape == (1, 9, 64, 64)
    with pytest.raises(ValueError, match="last axis"):
        split_acquisitions(np.moveaxis(raw, 0, -1))


def test_compressed_tiffs_are_read(tmp_path):
    pytest.importorskip("imagecodecs")
    from simsoftcond.io import read_any
    raw = np.asarray(simulate_sim(make_object(128, seed=1), seed=1)[0], np.uint16)
    for comp in ("lzw", "zlib"):
        f = str(tmp_path / f"{comp}.tif")
        tifffile.imwrite(f, raw, compression=comp)
        assert np.array_equal(read_any(f), raw)


def test_saturated_pixels_are_warned(tmp_path):
    w = _weights(tmp_path)
    raw = (np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32) * 1000).astype(np.uint16)
    rng = np.random.default_rng(0)
    flat = raw.reshape(-1)
    flat[rng.choice(flat.size, int(0.002 * flat.size), replace=False)] = 65535    # 0.2 % hot pixels
    f = str(tmp_path / "hot.tif")
    tifffile.imwrite(f, raw)
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--no-diagnostics"]) in (0, 2)
    assert "saturated or hot pixels" in open(o + "_warnings.txt").read()


def test_phase_steps_far_from_120_degrees_are_warned():
    def rep(ph):
        return dict(angles=[dict(angle_deg=a, carrier_cyc_per_um=5.0, modulation=0.3, phases_deg=ph)
                            for a in (0, 60, 120)])
    assert any("phase steps" in w for w in P.calibration_warnings(rep([0.0, 75.0, 150.0])))     # a 5-phase stack
    assert not any("phase steps" in w for w in P.calibration_warnings(rep([2.0, 137.0, -128.0])))  # real, 25 off


def test_btf_and_ome_names(tmp_path):
    w = _weights(tmp_path)
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.float32)
    for name in ("cell.btf", "cell2.ome.tif"):
        tifffile.imwrite(str(tmp_path / name), raw, bigtiff=name.endswith(".btf"))
        assert cli.main(["recon", str(tmp_path / name), "-w", w, "--tta", "1", "--device", "cpu", "--no-diagnostics"]) == 0
    assert os.path.exists(tmp_path / "cell_softcond_sr.tif") and os.path.exists(tmp_path / "cell2_softcond_sr.tif")


def test_nine_frames_by_time_is_named(tmp_path):
    from simsoftcond.io import split_acquisitions
    a = np.zeros((9, 3, 64, 64), np.float32)
    with pytest.raises(ValueError, match="9 frames x 3 time points"):
        split_acquisitions(a)


def test_a_compressed_tiff_cut_short_is_named_as_damaged(tmp_path):
    pytest.importorskip("imagecodecs")
    from simsoftcond.io import read_any
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0] * 1000, np.uint16)
    f = str(tmp_path / "cut.tif")
    tifffile.imwrite(f, raw, compression="lzw")
    data = open(f, "rb").read()
    open(f, "wb").write(data[:int(len(data) * 0.6)])
    with pytest.raises(ValueError, match="truncated or damaged"):
        read_any(f)


# 0.4.4: what the independent check of 0.4.3 found

def test_rgb_files_are_named_as_rgb(tmp_path):
    from simsoftcond.io import read_any, split_acquisitions
    f = str(tmp_path / "rgb.tif")
    tifffile.imwrite(f, np.zeros((9, 64, 64, 3), np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="RGB image"):
        read_any(f)
    with pytest.raises(ValueError, match="RGB image"):                             # .npy and other arrays
        split_acquisitions(np.zeros((9, 64, 64, 3), np.float32))
    f9 = str(tmp_path / "frames_last.tif")                       # 9 samples per pixel: frames on the last axis
    tifffile.imwrite(f9, np.zeros((64, 64, 9), np.uint16), planarconfig="contig")
    with pytest.raises(ValueError, match="last axis"):
        split_acquisitions(read_any(f9))


def test_a_damaged_tiff_prints_no_tifffile_lines_before_the_error(tmp_path, caplog):
    import logging
    from simsoftcond.io import read_any
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.uint16)
    f = str(tmp_path / "t.tif")
    tifffile.imwrite(f, np.concatenate([raw, raw, raw]), imagej=True)
    data = open(f, "rb").read()
    open(f, "wb").write(data[:len(data) // 3])
    level = logging.getLogger("tifffile").level
    with pytest.raises(ValueError, match="truncated or damaged"):
        read_any(f)
    assert not [r for r in caplog.records if r.name == "tifffile"]
    assert logging.getLogger("tifffile").level == level                       # the caller's setting is kept


def test_a_folder_named_requires_gives_no_codec_hint(tmp_path):
    from simsoftcond.io import read_any
    d = tmp_path / "requires imagecodecs"
    d.mkdir()
    f = str(d / "two.tif")
    tifffile.imwrite(f, np.zeros((9, 64, 64), np.uint16))
    tifffile.imwrite(f, np.zeros((9, 64, 64), np.uint16), append=True)       # two series
    with pytest.raises(ValueError, match="2 image series") as e:
        read_any(f)
    assert "pip install imagecodecs" not in str(e.value)


def test_read_any_takes_a_pathlib_path_on_every_refusal(tmp_path):
    from simsoftcond.io import read_any
    rgb = tmp_path / "requires" / "rgb.tif"                   # a Path, in a folder whose name once confused the hint
    rgb.parent.mkdir()
    tifffile.imwrite(rgb, np.zeros((9, 64, 64, 3), np.uint8), photometric="rgb")
    two = tmp_path / "two.tif"
    tifffile.imwrite(two, np.zeros((9, 64, 64), np.uint16))
    tifffile.imwrite(two, np.zeros((9, 64, 64), np.uint16), append=True)
    cut = tmp_path / "cut.tif"
    raw = np.asarray(simulate_sim(make_object(256, seed=1), seed=1)[0], np.uint16)
    tifffile.imwrite(cut, np.concatenate([raw, raw, raw]), imagej=True)
    cut.write_bytes(cut.read_bytes()[:cut.stat().st_size // 3])
    for f, msg in ((rgb, "RGB image"), (two, "2 image series"), (cut, "truncated or damaged")):
        with pytest.raises(ValueError, match=msg):
            read_any(f)
    good = tmp_path / "good.tif"
    tifffile.imwrite(good, raw)
    assert read_any(good).shape == (9, 128, 128)


def test_a_trailing_singleton_axis_is_dropped():
    from simsoftcond.io import split_acquisitions
    raw = np.asarray(simulate_sim(make_object(128, seed=1), seed=1)[0], np.float32)
    assert split_acquisitions(raw[..., None]).shape == (1, 9, 64, 64)
