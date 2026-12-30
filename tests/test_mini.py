"""Mini-CBF: geometry from the header and a profile."""

import json

import h5py
import numpy as np
import pytest

from cbf2nxmx.cli import main
from cbf2nxmx.compare import goniometer_matrices
from cbf2nxmx.frames import beam_centre, rotation
from cbf2nxmx.geometry import GeometryError, build_sweep
from cbf2nxmx.mini import Profile, ProfileError, load_profile, parse_axis
from cbf2nxmx.nxmx import WriteOptions, panel_in_imgcif, write_nxmx
from cbf2nxmx.readback import read_models

from synth import make_mini
from test_geometry import write_sweep

# As the Eiger 16M at NE-CAT 24-ID-E writes it.
HEADER = """\
# Detector: Dectris Eiger 16M, S/N {serial}
# 2026-12-04T17:00:35.305347-06:00
# Pixel_size 75e-6 m x 75e-6 m
# Silicon sensor, thickness 0.000450 m
# Exposure_time 0.0490950 s
# Exposure_period 0.0500000 s
# Count_cutoff 147285 counts
# Threshold_setting: 6330.89 eV
# N_excluded_pixels = 1198799
# Image_path: /ramdisk/
# Wavelength 0.97905 A
# Detector_distance 0.18000 m
# Beam_xy (2108.00, 2191.60) pixels
# Start_angle {angle:.4f} deg.
# Angle_increment 0.2000 deg.
# Detector_2theta 0.0000 deg.
# Kappa 47.3000 deg.
# Phi -21.7000 deg.
# Ring_current {current:.1f} mA
"""


def write_mini(tmp_path, n=3, serial="E-32-0108", edit=lambda h: h):
    files = []
    for i in range(n):
        data = np.random.default_rng(i).integers(0, 500, (40, 30)).astype(np.int32)
        data[5, :] = -1
        p = tmp_path / f"m_{i + 100:06d}.cbf"
        make_mini(p, data, edit(HEADER.format(serial=serial, angle=19.8 + 0.2 * i,
                                              current=150.3 - 0.1 * i)))
        files.append(p)
    return files


def models(sweep, tmp_path):
    out = tmp_path / "m.nxs"
    write_nxmx(sweep, out, WriteOptions(nproc=1, quiet=True))
    return read_models(str(out))


def test_against_dials_import(tmp_path):
    """The numbers dials.import (DIALS 3.31) gives for the real images."""
    sweep = build_sweep(write_mini(tmp_path))
    m = models(sweep, tmp_path)
    p = m["detector"][0]["panels"][0]
    assert np.allclose(p["origin"], [-158.1, 164.37, -180], atol=1e-9)
    assert np.allclose(p["fast_axis"], [1, 0, 0])
    assert np.allclose(p["slow_axis"], [0, -1, 0])
    assert np.allclose(p["pixel_size"], 0.075)
    assert p["trusted_range"] == [0, 147285]  # Count_cutoff itself
    assert (p["material"], p["thickness"]) == ("Si", pytest.approx(0.45))
    g = m["goniometer"][0]
    assert g["names"] == ["omega"] and np.allclose(g["axes"], [[1, 0, 0]])
    assert m["scan"][0]["oscillation"] == pytest.approx([19.8, 0.2])
    assert m["beam"][0]["wavelength"] == 0.97905
    with h5py.File(tmp_path / "m.nxs") as f:
        assert f["/entry/start_time"][()] == b"2026-12-04T17:00:35.305347-06:00"
        assert f["/entry/source/name"][()] == b"APS BEAMLINE 24-ID-E"
        assert f["/entry/instrument/detector/beam_center_x"][()] == pytest.approx(2108.0)
        assert f["/entry/instrument/detector/beam_center_y"][()] == pytest.approx(2191.6)
        assert f["/entry/instrument/detector/distance"][()] == pytest.approx(180.0)


@pytest.mark.parametrize("serial,axis,guess", [
    ("E-32-0108", (1, 0, 0), False),
    ("E-32-0105", (0, 1, 0), False),
    ("60-0125, somewhere", (-1, 0, 0), False),
    ("E-99-9999", (1, 0, 0), True),
])
def test_axis_by_serial(tmp_path, serial, axis, guess):
    sweep = build_sweep(write_mini(tmp_path, serial=serial))
    assert tuple(sweep.axes[sweep.scan_axis].vector) == axis
    assert any("is assumed" in n for n in sweep.notes) == guess


def test_unsettled_detector_needs_a_goniometer(tmp_path):
    files = write_mini(tmp_path, serial="60-0119")
    with pytest.raises(GeometryError, match="--goniometer"):
        build_sweep(files)
    assert tuple(build_sweep(files, axis=(0, 1, 0)).axes["GON_OMEGA"].vector) == (0, 1, 0)


def test_axis_overrides_profile(tmp_path):
    sweep = build_sweep(write_mini(tmp_path, serial="E-32-0105"), axis=(0, -1, 0))
    assert sweep.goniometer_chain == ["GON_OMEGA"]
    assert tuple(sweep.axes["GON_OMEGA"].vector) == (0, -1, 0)


def test_profile_file(tmp_path):
    """A kappa goniometer and a detector on its side."""
    kappa = [0.914, 0.279, -0.297]
    path = tmp_path / "kappa.json"
    path.write_text(json.dumps({
        "source": "Somewhere",
        "goniometer": [
            {"name": "phi", "vector": [1, 0, 0], "angle": "Phi"},
            {"name": "kappa", "vector": kappa, "angle": "Kappa"},
            {"name": "chi", "vector": [0, 0, 1], "angle": 12.5},
            {"name": "omega", "vector": [-1, 0, 0]},
        ],
        "scan_axis": "omega", "fast": [0, 1, 0], "slow": [1, 0, 0],
    }))
    sweep = build_sweep(write_mini(tmp_path), profile=load_profile(path))
    m = models(sweep, tmp_path)
    axis, F, S = goniometer_matrices(m["goniometer"][0])
    assert np.allclose(axis, [-1, 0, 0]) and np.allclose(S, np.eye(3))
    assert np.allclose(
        F, rotation([0, 0, 1], 12.5) @ rotation(kappa, 47.3) @ rotation([1, 0, 0], -21.7)
    )
    assert np.allclose(np.linalg.norm(m["goniometer"][0]["axes"], axis=1), 1, atol=1e-12)
    origin, fast, slow = panel_in_imgcif(sweep)
    assert np.allclose(fast, [0, 1, 0]) and np.allclose(slow, [1, 0, 0])
    assert np.allclose(origin, [-2191.6 * 0.075, -2108 * 0.075, -180])
    assert np.allclose(beam_centre(origin, fast, slow, 0.075, 0.075), [2108, 2191.6, 180])


@pytest.mark.parametrize("kw", [
    {"fast": (1, 0, 0), "slow": (1, 0, 0)},
    {"fast": (0, 0, 1)},
    {"fast": (2, 0, 0)},
    {"scan_axis": "phi"},
])
def test_bad_profile(kw):
    with pytest.raises(ProfileError):
        Profile("bad", **kw)


def test_bad_profile_file(tmp_path):
    path = tmp_path / "p.json"
    for text in ("{", "[]", '{"distance": 3}', '{"goniometer": [{"name": "omega"}]}',
                 '{"goniometer": [{"name": "omega", "vector": [0, 0, 0]}]}',
                 '{"goniometer": [{"name": "omega", "vector": [1, 0, 0], "angle": [1]}]}'):
        path.write_text(text)
        with pytest.raises(ProfileError, match="p.json"):
            load_profile(path)


def test_header_refused(tmp_path):
    def drop(key):
        return lambda h: "\n".join(x for x in h.splitlines() if key not in x)

    with pytest.raises(GeometryError, match="no Beam_xy, Wavelength"):
        build_sweep(write_mini(tmp_path, edit=lambda h: drop("Beam_xy")(drop("Wavelength")(h))))
    with pytest.raises(GeometryError, match="Detector_2theta is 10"):
        build_sweep(write_mini(
            tmp_path, edit=lambda h: h.replace("2theta 0.0000", "2theta 10.0000")))


def test_moving_beam_centre_refused(tmp_path):
    files = write_mini(tmp_path, n=2)
    files += [write_mini(tmp_path, n=3, edit=lambda h: h.replace("2108.00", "2109.00"))[2]]
    write_mini(tmp_path, n=2)
    with pytest.raises(GeometryError, match="Beam_xy"):
        build_sweep(files)


def test_full_header_refuses_an_axis(tmp_path):
    with pytest.raises(GeometryError, match="imgCIF axis tables"):
        build_sweep(write_sweep(tmp_path, n=2), axis=(1, 0, 0))


def test_parse_axis():
    assert parse_axis("x") == (1, 0, 0)
    assert parse_axis("-Y") == (0, -1, 0)
    assert parse_axis("-0.5, 0,1e-3") == (-0.5, 0, 0.001)
    for bad in ("w", "1,2", "0,0,0", "nan,0,1", ""):
        with pytest.raises(ProfileError):
            parse_axis(bad)


@pytest.mark.parametrize("args,axis", [
    ([], [1, 0, 0]),
    (["--goniometer", "-x"], [-1, 0, 0]),
    (["--goniometer", "-3,0,4"], [-0.6, 0, 0.8]),  # made a unit vector
    (["--goniometer=y"], [0, 1, 0]),
])
def test_command_line(tmp_path, args, axis):
    first = write_mini(tmp_path)[0]
    out = tmp_path / "c.nxs"
    assert main([str(first), "-o", str(out), "-q", "--nproc", "1", *args]) == 0
    assert np.allclose(read_models(str(out))["goniometer"][0]["axes"], [axis])


def test_command_line_bad_axis(tmp_path, capsys):
    first = write_mini(tmp_path)[0]
    out = tmp_path / "c.nxs"
    assert main([str(first), "-o", str(out), "--goniometer", "up"]) == 1
    assert "rotation axis" in capsys.readouterr().err
    assert not out.exists()
