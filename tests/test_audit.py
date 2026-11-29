"""0.4.3: regressions for the faults the 2026-11-29 audit round (I32) found."""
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
    assert "pixel size 0.072 um differs from the training" in open(o + "_warnings.txt").read()   # 15 % > 5 %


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
