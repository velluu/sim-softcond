"""v0.4.1: regressions for the faults the 2026-11-29 acceptance test (a microscopist following the README) found."""
import json
import os

import numpy as np
import pytest
import tifffile
import torch

from simsoftcond import cli
from simsoftcond import physics as P
from simsoftcond.adapt import save_weights
from simsoftcond.infer import reconstruct
from simsoftcond.model import UNetSR, WEIGHTS_FORMAT, tensor_sha256
from simsoftcond.simulate import make_object, simulate_sim


def _meta(model, base=16):
    return dict(format=WEIGHTS_FORMAT, name="t", structure="none", arch="unet", in_ch=10, base=base, scale=2,
                tensor_sha256=tensor_sha256(model.state_dict()),
                physics=dict(pixel_size_um=P.RAW_PX_UM, na=P.TRAIN_NA, n=P.TRAIN_N, wavelength_um=P.TRAIN_LAM_UM,
                             angles=3, phases=3))


def _weights(tmp_path, name="w.pt"):
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    f = str(tmp_path / name)
    torch.save(dict(_meta(m), state_dict=m.state_dict()), f)
    return f


def _raw(tmp_path, n=2, size=256):
    acqs = [np.asarray(simulate_sim(make_object(size, seed=40 + s), seed=40 + s)[0], np.float32) for s in range(n)]
    f = str(tmp_path / "raw.tif")
    tifffile.imwrite(f, np.concatenate(acqs, 0))
    return f


def _pairs(tmp_path, base):
    d = tmp_path / "pairs"
    d.mkdir()
    for s in (3, 4):
        obj = make_object(128, seed=s)
        raw, _ = simulate_sim(obj, seed=s)
        tifffile.imwrite(d / f"f{s}_raw.tif", raw)
        tifffile.imwrite(d / f"f{s}_ref.tif", obj.astype(np.float32))
    return str(d)


def _one_line(err):
    lines = [x for x in err.strip().splitlines() if x.strip()]
    return len(lines) == 1 and lines[0].startswith("sim-softcond: error:") and "Traceback" not in err


# 1. a calibration that found the sample instead of the pattern is reported

def test_unevenly_spaced_pattern_angles_are_reported():
    # angles and carriers measured on a 256 px crop of BioTISR CCPs Cell_006 (wrong, and silent in v0.4.0) and on
    # the full 512 px frame of the same acquisition (right)
    def rep(angles, carriers):
        return dict(angles=[dict(angle_deg=a, carrier_cyc_per_um=f, modulation=0.3) for a, f in zip(angles, carriers)])
    bad = P.calibration_warnings(rep([137.5, 19.8, 60.9], [3.89, 4.49, 4.2]))
    assert any("not evenly spaced" in w for w in bad)
    assert P.calibration_warnings(rep([-10.9, -70.7, -130.6], [5.71, 5.72, 5.73])) == []
    assert P.angle_spacing_error([-10.9, -70.7, -130.6]) < 0.5
    assert P.angle_spacing_error([137.5, 19.8, 60.9]) > 10


def test_carrier_spread_above_five_percent_is_reported():
    rep = dict(angles=[dict(angle_deg=a, carrier_cyc_per_um=f, modulation=0.3)
                       for a, f in zip([0, 60, 120], [5.0, 5.1, 5.4])])
    assert any("differ by more than 5 %" in w for w in P.calibration_warnings(rep))


def test_a_good_simulated_calibration_has_no_warning():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    raw, _ = simulate_sim(make_object(256, seed=1), seed=1)
    r = reconstruct(raw, m, _meta(m), tta=1, device="cpu", diagnostics=False)
    assert r["calibration"]["warnings"] == []


def test_report_lists_each_angles_own_phases():
    torch.manual_seed(0)
    m = UNetSR(in_ch=10, base=16, scale=2).eval()
    raw, _ = simulate_sim(make_object(256, seed=1), seed=1)
    r = reconstruct(raw, m, _meta(m), tta=1, device="cpu", diagnostics=False)
    for row in r["calibration"]["angles"]:
        assert len(row["phases_deg"]) == 3
        steps = np.diff(np.unwrap(np.radians(row["phases_deg"])))
        assert np.allclose(np.abs(np.degrees(steps)), 120, atol=10)        # the simulated 120 deg phase steps


def test_a_loaded_calibration_is_judged_with_the_current_checks(tmp_path):
    w, f, cal = _weights(tmp_path), _raw(tmp_path), str(tmp_path / "cal.json")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--save-calibration", cal]) == 0
    s = json.load(open(cal))
    for row, a in zip(s["report"]["angles"], (137.5, 19.8, 60.9)):
        row["angle_deg"] = a                       # as a file saved with wrong angles and no warning would hold
    s["report"]["warnings"] = []
    json.dump(s, open(cal, "w"))
    o = str(tmp_path / "b")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--load-calibration", cal]) == 0
    assert "not evenly spaced" in open(o + "_warnings.txt").read()


# 2. calibrate never overwrites the weights it starts from

def test_calibrate_refuses_to_overwrite_its_weights(tmp_path, capsys, monkeypatch):
    import simsoftcond.adapt
    monkeypatch.setattr(simsoftcond.adapt, "finetune", lambda *a, **k: pytest.fail("trained before the check"))
    w = _weights(tmp_path)
    before = open(w, "rb").read()
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", w, "--steps", "2", "--device", "cpu"]) == 2
    assert _one_line(capsys.readouterr().err) and open(w, "rb").read() == before


def test_calibrate_refuses_a_shipped_weights_name(tmp_path, capsys, monkeypatch):
    import simsoftcond.adapt
    monkeypatch.setattr(simsoftcond.adapt, "finetune", lambda *a, **k: pytest.fail("trained before the check"))
    w = _weights(tmp_path)
    shipped = _weights(tmp_path, "biosr-CCPs-unet-w2-b16.pt")
    before = open(shipped, "rb").read()
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", shipped, "--steps", "2", "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "shipped weights" in err and open(shipped, "rb").read() == before


def test_calibrate_checks_the_output_folder_before_training(tmp_path, capsys, monkeypatch):
    import simsoftcond.adapt
    monkeypatch.setattr(simsoftcond.adapt, "finetune", lambda *a, **k: pytest.fail("trained before the check"))
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "nodir" / "x.pt"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "does not exist" in err and "nodir" in err


def test_calibrate_reports_the_fit_and_warns_when_it_did_not_improve(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    out = str(tmp_path / "mine.pt")
    assert cli.main(["calibrate", d, "-w", w, "-o", out, "--steps", "2", "--lr", "0", "--device", "cpu"]) == 0
    cap = capsys.readouterr()
    assert "fit to your fields" in cap.out and "no better than" in cap.out        # FIJI shows stdout only
    meta = torch.load(out, map_location="cpu", weights_only=True)
    c = meta["calibration"]
    assert c["fit_loss_after"] == pytest.approx(c["fit_loss_before"])


# 4, 5, 8, 15: mistakes give one line, early

@pytest.mark.parametrize("opt,value,hint", [("--pixel-size", "65", "0.065"), ("--wavelength", "525", "0.525"),
                                            ("--na", "14", "NA")])
def test_unit_slips_are_one_line_with_the_fix(tmp_path, capsys, opt, value, hint):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", opt, value]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and hint in err and "RuntimeWarning" not in err
    assert not os.path.exists(str(tmp_path / "o_sr.partial.tif"))


def test_unit_slip_in_calibrate_stops_before_training(tmp_path, capsys, monkeypatch):
    import simsoftcond.adapt
    monkeypatch.setattr(simsoftcond.adapt, "finetune", lambda *a, **k: pytest.fail("trained before the check"))
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "x.pt"), "--pixel-size", "61.2"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "Did you mean 0.0612?" in err


def test_the_vendored_calibration_raises_no_numpy_warnings():
    """In v0.4.0 a stack it could not calibrate printed 12 to 17 RuntimeWarning lines from the vendored code."""
    import warnings
    raw, _ = simulate_sim(make_object(256, seed=1), seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            P.calibrated_processor(P.normalize(raw).astype(np.float32), pixel_size_um=65.0)
        except np.linalg.LinAlgError:
            pass                                   # failing is fine, warning is not


def test_recon_into_a_missing_folder_names_the_folder(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "nosuchdir" / "cell1"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "nosuchdir" in err and "does not exist" in err and ".partial" not in err


def test_a_binary_file_as_calibration_is_one_line(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--load-calibration", f]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "not a sim-softcond calibration file" in err and "codec" not in err


def test_an_option_typo_is_one_line(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    with pytest.raises(SystemExit) as e:
        cli.main(["recon", f, "-w", w, "--tta", "9"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and _one_line(err) and "--help" in err
    with pytest.raises(SystemExit):
        cli.main(["recon", f, "-w", w, "--no-such-option"])
    assert _one_line(capsys.readouterr().err)


def test_folders_given_as_input_or_weights_are_named_as_folders(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    d = tmp_path / "adir"
    d.mkdir()
    assert cli.main(["recon", str(d), "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "is a folder" in err and "no such file" not in err
    assert cli.main(["recon", f, "-w", str(d), "-o", str(tmp_path / "o"), "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "is a folder" in err and "Errno" not in err


# 6, 7: acquisitions numbered from 1, every warning in the warnings file

def test_calibrate_on_counts_from_one(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=2, size=128)
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "1"]) == 0
    assert "acquisition 1," in json.load(open(o + "_calibration.json"))["calibration_mode"]
    capsys.readouterr()                            # the finished run's own warnings (no pixel size in this file)
    assert cli.main(["recon", f, "-w", w, "-o", o, "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "3"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "numbered 1 to 2" in err
    assert cli.main(["recon", f, "-w", w, "-o", o, "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "0"]) == 2


def test_every_warning_reaches_the_warnings_file(tmp_path):
    w, f, cal = _weights(tmp_path), _raw(tmp_path, n=1, size=128), str(tmp_path / "cal.json")
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "a"), "--tta", "1", "--device", "cpu",
                     "--save-calibration", cal]) == 0
    o = str(tmp_path / "b")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--pixel-size", "0.08",
                     "--load-calibration", cal, "--no-resample"]) == 0
    text = open(o + "_warnings.txt").read()
    assert "pixel size 0.08 um differs" in text and "was made with pixel_size_um" in text
    assert json.load(open(o + "_calibration.json"))["warnings"] == text.strip().splitlines()


# 0.6.0: the two audits of 2026-12-08

def test_another_pixel_size_is_resampled_to_the_training_grid_and_back(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    o = str(tmp_path / "r")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--pixel-size", "0.08"]) == 0
    assert "resampled to" in capsys.readouterr().out
    rep = json.load(open(o + "_calibration.json"))
    assert rep["pixel_size_recorded_um"] == 0.08 and rep["physics"]["pixel_size_um"] == 0.08
    assert abs(rep["network_pixel_size_um"] - 0.0626) / 0.0626 < 0.01        # 128 px at 80 nm -> 164 px at 62.4 nm
    assert not any("differs from the training data" in x for x in rep["warnings"])
    h, w = tifffile.imread(f).shape[-2:]
    sr = tifffile.imread(o + "_sr.tif")
    assert sr.shape == (2 * h, 2 * w) and 0 <= sr.min() and sr.max() <= 1


def test_the_float_step_grid_no_longer_crashes(tmp_path):
    # 502 px at 58 nm gave 503 grid points and "operands could not be broadcast" in the phase estimation
    from simsoftcond.physics import wiener_sim
    raw = np.asarray(tifffile.imread(_raw(tmp_path, n=1, size=128)), np.float32)
    big = np.zeros((9, 502, 502), np.float32)
    big[:, :raw.shape[-2], :raw.shape[-1]] = raw.reshape(9, *raw.shape[-2:])
    big += 100
    for px in (0.058, 0.069):
        try:
            wiener_sim(big, pixel_size_um=px)
        except ValueError as e:                    # no pattern in this padded frame is fine, a broadcast error is not
            assert "broadcast" not in str(e), str(e)


# 0.4.2: the second acceptance round

def test_a_pixel_coarser_than_the_resolution_is_one_line(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--pixel-size", "0.65"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "too coarse for these optics" in err          # bound lambda/(3 NA) since 0.4.3


def test_calibrate_on_without_reuse_is_refused(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=2, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--calibrate-on", "1"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "--reuse-calibration" in err
    assert not os.path.exists(str(tmp_path / "o_sr.tif"))


def test_a_missing_calibration_file_is_one_line(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu",
                     "--load-calibration", str(tmp_path / "none.json")]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "no such calibration file" in err and "Errno" not in err


def test_calibrate_prints_the_calibration_warnings_of_its_stacks(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(P, "calibration_warnings", lambda rep: ["pattern angles 1, 2, 3 deg are not evenly spaced"])
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 0
    out = capsys.readouterr().out                                     # stdout: FIJI shows it
    assert "WARNING f3_raw.tif acquisition 1: pattern angles" in out and "WARNING f4_raw.tif acquisition 1" in out


def test_calibrate_warns_about_a_single_field(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    for f in ("f4_raw.tif", "f4_ref.tif"):
        os.remove(os.path.join(d, f))
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 0
    assert "one field only" in capsys.readouterr().out


def test_an_mrc_with_a_nonstandard_header_reads_without_warnings(tmp_path):
    import warnings
    mrcfile = pytest.importorskip("mrcfile")
    from simsoftcond.io import read_any
    f = str(tmp_path / "x.mrc")
    data = np.arange(9 * 64 * 64, dtype=np.float32).reshape(9, 64, 64)
    mrcfile.new(f, data=data).close()
    with open(f, "r+b") as fh:                     # break the MAP identifier, as in BioSR's files
        fh.seek(208)
        fh.write(b"XXXX")
    with warnings.catch_warnings():
        # the RuntimeWarnings mrcfile printed in 0.4.1. Its own DeprecationWarnings (numpy 2.5 deprecates setting
        # an array's dtype) are not shown to users by Python's default filters
        warnings.simplefilter("error", RuntimeWarning)
        a = read_any(f)
    assert a.shape == (9, 64, 64) and np.array_equal(a, data)


def test_the_uneven_angle_warning_points_to_the_remedies():
    rep = dict(angles=[dict(angle_deg=a, carrier_cyc_per_um=4.0, modulation=0.3) for a in (137.5, 19.8, 60.9)])
    w = [x for x in P.calibration_warnings(rep) if "not evenly spaced" in x][0]
    assert "--reuse-calibration" in w and "reconstruct the full frame" in w and "--load-calibration" not in w


# 0.6.0: the reference must sit on its raw frames (Fable audit 2026-12-08)

def test_the_reference_is_checked_against_its_raw_frames(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    # the simulator's pairs sit about 0.8 output pixels off in x (their downsampling convention), so they may be moved
    assert "f3: reference on its raw frames within" in out or "f3: the reference sat" in out


def test_a_shifted_reference_is_shifted_back(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    ref = tifffile.imread(os.path.join(d, "f3_ref.tif"))
    tifffile.imwrite(os.path.join(d, "f3_ref.tif"), np.roll(ref, 3, 0))
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "f3: the reference sat +3." in out or "f3: the reference sat +2.9" in out, out


def test_a_flipped_reference_is_refused(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    ref = tifffile.imread(os.path.join(d, "f3_ref.tif"))
    tifffile.imwrite(os.path.join(d, "f3_ref.tif"), ref[::-1].copy())
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "flipped top-bottom" in err


def test_the_reference_of_another_field_is_refused(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    a, b = (tifffile.imread(os.path.join(d, f"f{s}_ref.tif")) for s in (3, 4))
    tifffile.imwrite(os.path.join(d, "f3_ref.tif"), b)
    tifffile.imwrite(os.path.join(d, "f4_ref.tif"), a)
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "m.pt"), "--steps", "1", "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "does not look like the same field" in err


# 0.6.0: a pattern whose phase drifts between acquisitions (Fable audit 2026-12-08, measured in r128)

def _drifting(tmp_path, n=3):
    obj = make_object(128, seed=5)
    acqs = [np.asarray(simulate_sim(obj, seed=70 + t)[0], np.float32) for t in range(n)]   # new phases each seed
    f = str(tmp_path / "drift.tif")
    tifffile.imwrite(f, np.concatenate(acqs, 0))
    return f


def test_a_drifting_phase_is_warned_in_reuse_and_refit_removes_it(tmp_path, capsys):
    w, f = _weights(tmp_path), _drifting(tmp_path)
    o = str(tmp_path / "r")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "1", "--pixel-size", "0.0626"]) == 0
    assert "the pattern phase moved" in open(o + "_warnings.txt").read()
    o2 = str(tmp_path / "f")
    assert cli.main(["recon", f, "-w", w, "-o", o2, "--tta", "1", "--device", "cpu", "--reuse-calibration",
                     "--calibrate-on", "1", "--refit-phases", "--pixel-size", "0.0626"]) == 0
    assert "the pattern phase moved" not in open(o2 + "_warnings.txt").read()
    assert "phases measured on every acquisition" in json.load(open(o2 + "_calibration.json"))["calibration_mode"]


def test_refit_phases_alone_is_refused(tmp_path, capsys):
    w, f = _weights(tmp_path), _raw(tmp_path, n=1, size=128)
    assert cli.main(["recon", f, "-w", w, "-o", str(tmp_path / "o"), "--device", "cpu", "--refit-phases"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "--reuse-calibration" in err


def test_refit_with_stable_phases_matches_reuse_closely(tmp_path):
    # the same acquisition: refit measures the phases the calibration already holds
    from simsoftcond.physics import calibrate_series, calibrated_processor, normalize, processor_kwargs, merge_physics, DEFAULT_PHYSICS
    phys = merge_physics(DEFAULT_PHYSICS, None)
    raw = np.asarray(tifffile.imread(_raw(tmp_path, n=1, size=128)), np.float32)
    proc, state, _ = calibrate_series(raw, phys, on=0)
    q = calibrated_processor(normalize(raw).astype(np.float32), state=state, refit_phases=True, **processor_kwargs(phys))
    a = np.asarray(proc.reconstruct_rfftw(normalize(raw).astype(np.float32)))
    b = np.asarray(q.reconstruct_rfftw(normalize(raw).astype(np.float32)))
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.999


# 0.6.0: a pattern the default search cannot reach is found with a period hint (audits 2026-12-08)

def test_a_coarse_pattern_needs_and_takes_a_period_hint(tmp_path):
    from simsoftcond.physics import wiener_sim, normalize
    # cut-off 2 NA / wavelength = 5.33 cyc/um for the training optics: 3.2 cyc/um is 0.6 of it, below the default search
    raw, truth = simulate_sim(make_object(256, seed=9), carrier_cyc_per_um=3.2, seed=9)
    x = normalize(np.asarray(raw, np.float32)).astype(np.float32)
    try:
        _, rep0 = wiener_sim(x)
        found0 = [a["carrier_cyc_per_um"] for a in rep0["angles"]]
    except ValueError:
        found0 = []
    assert not found0 or max(abs(f - 3.2) / 3.2 for f in found0) > 0.05      # the default search misses it
    _, rep = wiener_sim(x, pattern_period_um=1 / 3.2)
    found = [a["carrier_cyc_per_um"] for a in rep["angles"]]
    assert max(abs(f - 3.2) / 3.2 for f in found) < 0.03, found
    angs = sorted(a["angle_deg"] % 180 for a in rep["angles"])
    assert max(abs(a - b) for a, b in zip(angs, (10.0, 70.0, 130.0))) < 2, angs


def test_the_period_hint_reaches_the_command_line_report(tmp_path):
    raw, _ = simulate_sim(make_object(256, seed=9), carrier_cyc_per_um=3.2, seed=9)
    f = str(tmp_path / "coarse.tif")
    tifffile.imwrite(f, np.asarray(raw, np.float32))
    w, o = _weights(tmp_path), str(tmp_path / "c")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--pixel-size", "0.0626",
                     "--pattern-period", "0.3125"]) == 0
    rep = json.load(open(o + "_calibration.json"))
    assert rep["physics"]["pattern_period_um"] == 0.3125
    per = [a["pattern_period_nm"] for a in rep["acquisitions"][0]["angles"]]
    assert max(abs(p - 312.5) / 312.5 for p in per) < 0.03, per


# 0.6.0: Adapt keeps one field out to test the result when there are 3 or more (Fable audit 2026-12-08)

def test_adapt_holds_out_a_field_and_reports_it(tmp_path, capsys):
    w = _weights(tmp_path)
    d = _pairs(tmp_path, w)
    obj = make_object(128, seed=5)
    raw, _ = simulate_sim(obj, seed=5)
    tifffile.imwrite(os.path.join(d, "f5_raw.tif"), raw)
    tifffile.imwrite(os.path.join(d, "f5_ref.tif"), obj.astype(np.float32))
    out = str(tmp_path / "m.pt")
    assert cli.main(["calibrate", d, "-w", w, "-o", out, "--steps", "2", "--device", "cpu"]) == 0
    text = capsys.readouterr().out
    assert "field f5 is held out" in text and "held-out field f5: PSNR against its reference" in text
    from simsoftcond.model import load_weights
    _, meta = load_weights(out)
    assert meta["calibration"]["heldout_field"] == "f5" and meta["calibration"]["n_fields"] == 2
    assert cli.main(["calibrate", d, "-w", w, "-o", str(tmp_path / "all.pt"), "--steps", "2", "--device", "cpu",
                     "--use-all-fields"]) == 0
    assert "is held out to test" not in capsys.readouterr().out


def test_a_repeated_calibration_warning_is_listed_once(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "calibration_warnings", lambda rep: ["pattern angles 1, 2, 3 deg are not evenly spaced"])
    w, f = _weights(tmp_path), _raw(tmp_path, n=3, size=128)
    o = str(tmp_path / "o")
    assert cli.main(["recon", f, "-w", w, "-o", o, "--tta", "1", "--device", "cpu", "--pixel-size", "0.0626"]) == 0
    lines = open(o + "_warnings.txt").read().splitlines()
    assert sum("pattern angles 1, 2, 3" in x for x in lines) == 1
    assert any("the same warning ('pattern angles 1," in x and "acquisitions 2, 3" in x for x in lines), lines
