"""v0.4: regressions for the faults found in the 2026-11-29 review (each test failed on v0.3)."""
import numpy as np
import pytest
import torch

from simsoftcond import cli
from simsoftcond import physics as P
from simsoftcond.adapt import finetune
from simsoftcond.infer import departure_map, reconstruct
from simsoftcond.io import write_tiff
from simsoftcond.model import UNetSR, WEIGHTS_FORMAT, load_weights, tensor_sha256
from simsoftcond.simulate import make_object, simulate_sim

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _meta(model):
    return dict(format=WEIGHTS_FORMAT, name="t", structure="none", arch="unet", in_ch=10, base=16, scale=2,
                tensor_sha256=tensor_sha256(model.state_dict()),
                physics=dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM,
                             angles=3, phases=3))


def _weights(tmp_path):
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    f = str(tmp_path / "w.pt")
    torch.save(dict(_meta(m), state_dict=m.state_dict()), f)
    return f


@cuda
def test_selftest_without_weights_runs_on_cuda(capsys):
    assert cli.main(["selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


@pytest.mark.parametrize("shape", [(9, 64, 80), (9, 1400, 1400)])
def test_torch_normalize_matches_numpy_at_any_size(shape):
    x = np.random.default_rng(0).gamma(2.0, 100.0, size=shape).astype(np.float32)
    a = P.normalize(x).astype(np.float32)
    b = P.torch_normalize(torch.from_numpy(x)).numpy()
    # equal to numpy >= 2.4 within 1e-6. numpy 2.0 to 2.3 round the float32 percentile differently (99.9th
    # percentile 924.333 vs 924.32904 on this array), which moves the normalised image by up to 4.4e-6
    assert np.max(np.abs(a - b)) < (1e-6 if np.lib.NumpyVersion(np.__version__) >= "2.4.0" else 1e-5)


@cuda
def test_gpu_path_reconstructs_frames_above_the_quantile_limit():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval().cuda()
    small, _ = simulate_sim(make_object(2 * 344, seed=2), seed=2)
    raw = np.tile(np.asarray(small, np.float32), (1, 4, 4))             # 9 x 1376 x 1376 > 2**24 elements (tiled: fast)
    r = reconstruct(raw, m, _meta(m), tta=1, device="cuda", diagnostics=False)
    assert r["sr"].shape == (2752, 2752) and np.isfinite(r["sr"]).all()
    assert r["calibration"]["method"].startswith("calibrated on the GPU")


class Payload:
    """Stands in for an object a malicious weights file would unpickle."""


def test_load_weights_refuses_pickled_code(tmp_path):
    f = str(tmp_path / "bad.pt")
    torch.save(dict(format=WEIGHTS_FORMAT, extra=Payload()), f)
    with pytest.raises(ValueError, match="not a sim-softcond weights file"):
        load_weights(f)


@pytest.mark.parametrize("case", ["8 frames", "blank", "too small", "missing file", "bad index", "nan"])
def test_cli_user_errors_are_one_line(tmp_path, capsys, case):
    import tifffile
    w = _weights(tmp_path)
    f = str(tmp_path / "in.tif")
    raw, _ = simulate_sim(make_object(256, seed=3), seed=3)
    extra = []
    if case == "8 frames":
        tifffile.imwrite(f, np.asarray(raw[:8], np.float32))
    elif case == "blank":
        tifffile.imwrite(f, np.zeros((9, 128, 128), np.uint16))
    elif case == "too small":
        tifffile.imwrite(f, np.asarray(raw[:, :40, :40], np.float32))
    elif case == "missing file":
        f = str(tmp_path / "nope.tif")
    elif case == "bad index":
        tifffile.imwrite(f, np.asarray(raw, np.float32))
        extra = ["--reuse-calibration", "--calibrate-on", "5"]
    elif case == "nan":
        r = np.asarray(raw, np.float32)
        r[0, 3, 3] = np.nan
        tifffile.imwrite(f, r)
    rc = cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--tta", "1", "--device", "cpu"] + extra)
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" not in err and err.startswith("sim-softcond: error:") and len(err.strip().splitlines()) == 1


def test_time_series_tiff_is_frames_not_slices(tmp_path):
    import tifffile
    f = str(tmp_path / "t.tif")
    write_tiff(f, np.zeros((3, 32, 32), np.float32), pixel_size_um=0.0313)
    with tifffile.TiffFile(f) as t:
        md = t.imagej_metadata
    assert md.get("frames") == 3 and md.get("slices", 1) == 1 and md.get("unit") == "um"


def test_finetune_on_small_and_unequal_fields():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    rng = np.random.default_rng(0)
    pairs = [(rng.random((10, 70, 70), dtype=np.float32), rng.random((1, 140, 140), dtype=np.float32)),
             (rng.random((10, 66, 90), dtype=np.float32), rng.random((1, 132, 180), dtype=np.float32))]
    net, hist, _ = finetune(m, pairs, steps=2, batch=4, device="cpu")
    assert len(hist) == 2 and np.isfinite(hist[-1][1])


def test_finetune_guards():
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    with pytest.raises(ValueError, match="no training pairs"):
        finetune(m, [], steps=5)
    pair = (np.zeros((10, 64, 64), np.float32), np.zeros((1, 128, 128), np.float32))
    with pytest.raises(ValueError, match="steps"):
        finetune(m, [pair], steps=0)


def test_calibration_reuse_refuses_a_changed_estimator_sequence(monkeypatch):
    raw, _ = simulate_sim(make_object(256, seed=4), seed=4)
    rn = P.normalize(np.asarray(raw, np.float32)).astype(np.float32)
    state = P.calibration_state(P.calibrated_processor(rn), dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA,
                                                                 n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM))
    P.calibrated_processor(rn, state=state)                         # the normal sequence passes
    orig = P._new_processor

    def no_phases(*a, **k):
        p = orig(*a, **k)
        p.usePhases = False                                          # the vendored loop then refines once per band
        return p
    monkeypatch.setattr(P, "_new_processor", no_phases)
    with pytest.raises(RuntimeError, match="calibration reuse"):
        P.calibrated_processor(rn, state=state)


@cuda
def test_gpu_calibrator_cache_is_bounded():
    from simsoftcond import infer
    infer._GPU_CALIBRATORS.clear()
    g = dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n_immersion=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM,
             angles=3, phases=3)
    for n in (64, 72, 80, 96, 112, 128):
        infer._gpu_calibrator("cuda", (n, n), g)
    assert len(infer._GPU_CALIBRATORS) == infer._GPU_CALIBRATORS_MAX


@cuda
def test_gpu_calibration_matches_cpu_on_non_square_frames():
    from simsoftcond.gpucal import GpuCalibrator
    raw, _ = simulate_sim(make_object(512, seed=7), seed=7)
    rn = P.normalize(np.asarray(raw, np.float32)[:, :256, :320]).astype(np.float32)
    p = P.calibrated_processor(rn)
    w_cpu, _ = P.wiener_from_processor(p, rn)
    x = torch.as_tensor(rn, device="cuda")
    g = GpuCalibrator(rn.shape[1:], device="cuda")(x)
    assert np.allclose(g.kx, p.kx, rtol=0, atol=1e-6) and np.allclose(g.ky, p.ky, rtol=0, atol=1e-6)
    assert np.max(np.abs(g.wiener(x).cpu().numpy() - w_cpu)) < 1e-4


def test_departure_map_closed_form_equals_least_squares():
    rng = np.random.default_rng(1)
    w = rng.random((64, 64)).astype(np.float32)
    sr = (0.7 * w + 0.1 + 0.01 * rng.random((64, 64))).astype(np.float32)
    a = np.vstack([w.ravel(), np.ones(w.size)]).T
    coef, *_ = np.linalg.lstsq(a, sr.ravel(), rcond=None)
    from scipy.ndimage import gaussian_filter
    ref = np.abs(gaussian_filter(sr, 3.0) - gaussian_filter((coef[0] * w + coef[1]).astype(np.float32), 3.0))
    assert np.max(np.abs(departure_map(sr, w) - ref)) < 1e-6


# second review (2026-11-29 10:11)

def _series(tmp_path, blank=()):
    import tifffile
    acqs = []
    for s in range(3):
        raw, _ = simulate_sim(make_object(256, seed=30 + s), seed=30 + s)
        acqs.append(np.zeros_like(np.asarray(raw, np.float32)) if s in blank else np.asarray(raw, np.float32))
    f = str(tmp_path / f"series_blank{''.join(map(str, blank))}.tif")
    tifffile.imwrite(f, np.concatenate(acqs, 0))
    return f


def test_debug_and_error_file_work_after_the_subcommand(tmp_path):
    import tifffile
    w, f, ef = _weights(tmp_path), str(tmp_path / "blank.tif"), str(tmp_path / "err.txt")
    tifffile.imwrite(f, np.zeros((9, 128, 128), np.uint16))
    args = ["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--tta", "1", "--device", "cpu"]
    assert cli.main(args + ["--error-file", ef]) == 2
    assert open(ef).read().startswith("sim-softcond: error:") and "blank" in open(ef).read()
    with pytest.raises(cli.UserError):
        cli.main(args + ["--debug"])


def test_a_blank_acquisition_in_a_series_is_skipped_not_fatal(tmp_path, capsys):
    import tifffile
    w, f, o = _weights(tmp_path), _series(tmp_path, blank=(1,)), str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 0
    sr = tifffile.imread(o + "_sr.tif")
    assert sr.shape == (3, 256, 256) and sr[1].max() == 0 and sr[0].max() > 0 and sr[2].max() > 0
    assert "acquisition 2: skipped" in open(o + "_warnings.txt").read()        # numbered from 1, as in FIJI
    f2 = _series(tmp_path, blank=(0, 1, 2))
    assert cli.main(["recon", f2, "-w", w, "-o", o + "b", "--tta", "1", "--device", "cpu"]) == 2
    assert "every acquisition was skipped" in capsys.readouterr().err


@pytest.mark.parametrize("content", ['["not", "a", "dict"]', '{"format": "sim-softcond-calibration-v1"}', "not json"])
def test_a_bad_calibration_file_is_one_line(tmp_path, capsys, content):
    w, f, cal = _weights(tmp_path), _series(tmp_path), str(tmp_path / "cal.json")
    open(cal, "w").write(content)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--load-calibration", cal]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_load_and_save_calibration_cannot_be_combined(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["recon", "x.tif", "-w", "w.pt", "--load-calibration", "a.json", "--save-calibration", "b.json"])


def test_series_api_accepts_one_acquisition_and_checks_saved_state_input():
    raw, _ = simulate_sim(make_object(256, seed=8), seed=8)
    raw = np.asarray(raw, np.float32)
    phys = dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM, angles=3, phases=3)
    p, state, k = P.calibrate_series(raw, phys)                      # (9, H, W) is one acquisition
    assert k == 0
    bad = raw.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        P.processor_from_state(state, bad, phys)


def test_weights_path_that_is_a_folder_reports_the_access_problem(tmp_path, capsys):
    with pytest.raises(OSError):
        load_weights(str(tmp_path))
    assert cli.main(["info", str(tmp_path)]) == 2
    assert "not a sim-softcond weights file" not in capsys.readouterr().err


# third review (2026-11-29 10:30)

def test_a_failed_run_leaves_no_result_file(tmp_path):
    import os
    import tifffile
    w, ef = _weights(tmp_path), str(tmp_path / "err.txt")
    f = str(tmp_path / "blank.tif")
    tifffile.imwrite(f, np.zeros((9, 128, 128), np.uint16))
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--error-file", ef]) == 2
    assert os.path.exists(ef) and not any(os.path.exists(o + s) for s in ("_sr.tif", "_sr.partial.tif"))
    f2 = _series(tmp_path, blank=(0, 1, 2))
    assert cli.main(["recon", f2, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 2
    assert not any(os.path.exists(o + s) for s in ("_sr.tif", "_sr.partial.tif"))


def test_loaded_or_reused_calibration_skips_blank_and_nan_acquisitions(tmp_path):
    import json
    import tifffile
    w, o = _weights(tmp_path), str(tmp_path / "o")
    good = _series(tmp_path)
    cal = str(tmp_path / "cal.json")
    assert cli.main(["recon", good, "-w", w, "-o", o + "s", "--tta", "1", "--device", "cpu", "--save-calibration", cal]) == 0
    f = _series(tmp_path, blank=(0,))
    assert cli.main(["recon", f, "-w", w, "-o", o + "l", "--tta", "1", "--device", "cpu", "--load-calibration", cal]) == 0
    a = tifffile.imread(good).astype(np.float32)
    a[18, 5, 5] = np.nan                                              # the third acquisition has one NaN pixel
    fn = str(tmp_path / "nan.tif")
    tifffile.imwrite(fn, a)
    assert cli.main(["recon", fn, "-w", w, "-o", o + "n", "--tta", "1", "--device", "cpu", "--reuse-calibration"]) == 0
    c = json.load(open(o + "n_calibration.json"))
    assert c["skipped"] == [3]                                        # acquisitions are numbered from 1
    assert "acquisition 3," not in c["calibration_mode"]                 # the NaN one is never the calibration source


@pytest.mark.parametrize("field,value", [("physics", [1, 2]), ("shape", 256), ("report", "x"), ("kx", ["a", "b", "c"])])
def test_a_calibration_file_with_wrong_types_is_one_line(tmp_path, capsys, field, value):
    import json
    w, f, cal, ef = _weights(tmp_path), _series(tmp_path), str(tmp_path / "cal.json"), str(tmp_path / "err.txt")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--save-calibration", cal]) == 0
    capsys.readouterr()
    s = json.load(open(cal))
    s[field] = value
    json.dump(s, open(cal, "w"))
    rc = cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "b"), "--device", "cpu", "--load-calibration", cal,
                   "--error-file", ef])
    cap = capsys.readouterr()
    err = cap.err + cap.out                        # with --error-file (FIJI) everything goes to stdout since 0.4.3
    assert rc == 2 and "Traceback" not in err and len(err.strip().splitlines()) == 1 and open(ef).read().strip()


def test_unexpected_errors_and_usage_errors_reach_the_error_file(tmp_path, monkeypatch):
    import simsoftcond.infer
    w, f, ef = _weights(tmp_path), _series(tmp_path), str(tmp_path / "err.txt")

    def boom(*a, **k):
        raise KeyError("something unexpected")
    monkeypatch.setattr(simsoftcond.infer, "reconstruct", boom)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--error-file", ef]) == 1
    assert "KeyError" in open(ef).read()
    ef2 = str(tmp_path / "err2.txt")
    with pytest.raises(SystemExit):
        cli.main(["recon", f, "-w", w, "--no-such-option", "--error-file", ef2])
    assert "unrecognized arguments" in open(ef2).read()


def test_calibration_records_line_up_with_acquisitions(tmp_path):
    import json
    w, o = _weights(tmp_path), str(tmp_path / "o")
    f = _series(tmp_path, blank=(1,))
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert len(c["acquisitions"]) == 3 and c["acquisitions"][1] is None and c["skipped"] == [2]
    assert c["acquisitions"][0]["angles"] and c["acquisitions"][2]["angles"]


# fourth review (2026-11-29 10:41)

def test_a_failed_run_removes_results_an_earlier_run_left(tmp_path):
    import os
    import tifffile
    w, o = _weights(tmp_path), str(tmp_path / "o")
    good = _series(tmp_path)
    assert cli.main(["recon", good, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 0
    assert os.path.exists(o + "_sr.tif") and os.path.exists(o + "_calibration.json")
    bad = str(tmp_path / "blank.tif")
    tifffile.imwrite(bad, np.zeros((9, 128, 128), np.uint16))
    assert cli.main(["recon", bad, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 2
    left = sorted(p for p in os.listdir(tmp_path) if p.startswith("o_"))
    assert left == [], left


def test_reused_calibration_records_line_up_with_acquisitions(tmp_path):
    import json
    w, o = _weights(tmp_path), str(tmp_path / "o")
    f = _series(tmp_path, blank=(1,))
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert c["skipped"] == [2] and c["shared_calibration"] and len(c["acquisitions"]) == 1


@pytest.mark.parametrize("field,value", [("na", None), ("ampl", [0.0, 0.0, 0.0])])
def test_calibration_file_values_are_checked(tmp_path, capsys, field, value):
    import json
    w, f, cal = _weights(tmp_path), _series(tmp_path), str(tmp_path / "cal.json")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--save-calibration", cal]) == 0
    s = json.load(open(cal))
    if field == "na":
        s["physics"]["na"] = value
    else:
        s[field] = value
    json.dump(s, open(cal, "w"))
    capsys.readouterr()
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "b"), "--device", "cpu", "--load-calibration", cal]) == 2
    assert "not a valid sim-softcond calibration file" in capsys.readouterr().err


def test_abbreviated_options_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["recon", "x.tif", "-w", "w.pt", "--error=e.txt"])


def test_calibrate_leaves_no_unverified_weights(tmp_path, monkeypatch):
    import os
    import tifffile
    import simsoftcond.model as M
    w = _weights(tmp_path)
    pairs = tmp_path / "pairs"
    pairs.mkdir()
    raw, _ = simulate_sim(make_object(256, seed=40), seed=40)
    tifffile.imwrite(str(pairs / "f_raw.tif"), np.asarray(raw, np.float32))
    tifffile.imwrite(str(pairs / "f_ref.tif"), make_object(256, seed=40).astype(np.float32))
    real = M.load_weights

    def check_fails(path, *a, **k):
        if str(path).endswith(".partial"):
            raise ValueError("tensor hash does not match")
        return real(path, *a, **k)
    monkeypatch.setattr(M, "load_weights", check_fails)
    out = str(tmp_path / "new.pt")
    assert cli.main(["calibrate", str(pairs), "-w", w, "-o", out, "--steps", "2", "--device", "cpu"]) == 2
    assert not os.path.exists(out) and not os.path.exists(out + ".partial")


@cuda
def test_gpu_path_skips_a_non_finite_wiener_image(monkeypatch):
    from simsoftcond import gpucal
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval().cuda()
    raw, _ = simulate_sim(make_object(256, seed=9), seed=9)
    monkeypatch.setattr(gpucal.GpuCalibration, "wiener", lambda self, raw_t: torch.full((256, 256), float("nan"), device="cuda"))
    with pytest.raises(ValueError, match="not finite"):
        reconstruct(raw, m, _meta(m), tta=1, device="cuda", diagnostics=False)


# fifth review (2026-11-29 10:46)

def test_output_prefix_never_overwrites_the_input_or_a_calibration_file(tmp_path, capsys):
    import os
    w, f = _weights(tmp_path), _series(tmp_path)
    o = str(tmp_path / "cell1")
    cal = o + "_calibration.json"
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration",
                     "--save-calibration", cal]) == 2
    assert "would overwrite or delete the --save-calibration file" in capsys.readouterr().err and not os.path.exists(cal)
    src = str(tmp_path / "x_sr.tif")
    os.replace(f, src)
    assert cli.main(["recon", src, "-w", w, "-o", str(tmp_path / "x"), "--tta", "1", "--device", "cpu"]) == 2
    assert os.path.exists(src)


def test_an_earlier_result_that_cannot_be_removed_stops_the_run(tmp_path, capsys):
    import os
    w, f, o = _weights(tmp_path), _series(tmp_path), str(tmp_path / "o")
    os.mkdir(o + "_sr.tif")                                           # stands in for a locked file
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 2
    assert "cannot remove the earlier result" in capsys.readouterr().err


def test_a_failed_rename_leaves_no_mix_of_results(tmp_path, monkeypatch):
    import os
    w, f, o = _weights(tmp_path), _series(tmp_path), str(tmp_path / "o")
    real = os.replace

    def flaky(src, dst):
        if dst.endswith("_sr.tif"):
            raise PermissionError(13, "Permission denied")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    assert cli.main(["recon", f, "-w", w, "-o", o, "--error-file", str(tmp_path / "e.txt"), "--tta", "1",
                     "--device", "cpu"]) == 2
    assert "could not give " + o + "_sr.tif its name" in open(tmp_path / "e.txt").read()
    finals = [p for p in os.listdir(tmp_path) if p.startswith("o_") and ".partial" not in p]
    assert finals == [], finals
    assert os.path.exists(o + "_sr.partial.tif")


def test_shared_calibration_is_stored_once(tmp_path):
    import json
    w, o = _weights(tmp_path), str(tmp_path / "o")
    f = _series(tmp_path, blank=(1,))
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration"]) == 0
    c = json.load(open(o + "_calibration.json"))
    assert c["shared_calibration"] and len(c["acquisitions"]) == 1 and c["acquisitions"][0]["angles"]
    assert c["skipped"] == [2]


def test_calibration_state_accepts_numpy_numbers_and_refuses_bools():
    raw, _ = simulate_sim(make_object(256, seed=12), seed=12)
    raw = np.asarray(raw, np.float32)
    phys = dict(pixel_size_um=P.RAW_PX_UM, na=np.float32(1.4), n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM,
                angles=3, phases=3)
    p, state, _ = P.calibrate_series(raw, phys)
    P.processor_from_state(state, raw, phys)
    state["physics"]["na"] = True
    with pytest.raises(ValueError, match="not a valid"):
        P.processor_from_state(state, raw, phys)


def test_api_reports_small_frames_as_small():
    raw = np.random.default_rng(0).random((2, 9, 48, 48)).astype(np.float32)
    phys = dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM, angles=3, phases=3)
    with pytest.raises(ValueError, match="48 x 48 px"):
        P.calibrate_series(raw, phys)


# sixth review (2026-11-29 10:51)

def test_partial_names_and_save_calibration_never_overwrite_the_input(tmp_path, capsys):
    import os
    w, f = _weights(tmp_path), _series(tmp_path)
    src = str(tmp_path / "cell_sr.partial.tif")
    os.replace(f, src)
    size = os.path.getsize(src)
    assert cli.main(["recon", src, "-w", w, "-o", str(tmp_path / "cell"), "--tta", "1", "--device", "cpu"]) == 2
    assert os.path.getsize(src) == size
    assert cli.main(["recon", src, "-w", w, "-o", str(tmp_path / "z"), "--tta", "1", "--device", "cpu",
                     "--reuse-calibration", "--save-calibration", src]) == 2
    assert os.path.getsize(src) == size and "would overwrite or delete the input" in capsys.readouterr().err


def test_a_result_removed_by_someone_else_meanwhile_is_not_an_error(tmp_path, monkeypatch):
    import os
    w, f, o = _weights(tmp_path), _series(tmp_path), str(tmp_path / "o")
    real = os.remove

    def gone(path):
        if path.endswith("_wiener.tif"):
            raise FileNotFoundError(2, "No such file or directory")
        return real(path)
    monkeypatch.setattr(os, "remove", gone)
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu"]) == 0


def test_processor_from_state_takes_a_series_as_lists():
    raw, _ = simulate_sim(make_object(256, seed=13), seed=13)
    raw = np.asarray(raw, np.float32)
    phys = dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM, angles=3, phases=3)
    _, state, _ = P.calibrate_series(raw, phys)
    P.processor_from_state(state, np.stack([np.zeros_like(raw), raw]).tolist(), phys)


# seventh review (2026-11-29 10:59)

def test_no_written_file_may_be_the_weights_or_the_input(tmp_path, capsys):
    import os
    w, f = _weights(tmp_path), _series(tmp_path)
    wsize, fsize = os.path.getsize(w), os.path.getsize(f)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--reuse-calibration", "--save-calibration", w]) == 2
    assert os.path.getsize(w) == wsize and "would overwrite or delete the weights file" in capsys.readouterr().err
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "b"), "--tta", "1", "--device", "cpu",
                     "--error-file", f]) == 2
    assert os.path.getsize(f) == fsize
    with pytest.raises(SystemExit):                                   # a usage error with --error-file on the input
        cli.main(["recon", f, "-w", w, "--tta", "9", "--error-file", f])
    assert os.path.getsize(f) == fsize


def test_a_prefix_in_a_folder_that_cannot_exist_is_reported_as_such(tmp_path, capsys):
    w, f = _weights(tmp_path), _series(tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    assert cli.main(["recon", f, "-w", w, "-o", str(notes / "out"), "--tta", "1", "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert "is a file, not a folder" in err and "earlier result" not in err
