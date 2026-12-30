"""Mini-CBF: geometry from the PILATUS header and a beamline profile.

A mini-CBF has no imgCIF axis tables. Its header gives the distance, the beam
centre, the pixel size and the scan. A Profile gives what it leaves out: the
goniometer, and which way the detector's fast and slow directions run.
`fill_tables` writes the two out as the imgCIF tables the file lacks, so a
mini-CBF then takes the same path, with the same checks, as a full one.

The detector is assumed perpendicular to the beam, Detector_distance from the
sample, with the beam striking it at Beam_xy.

Vectors are in the imgCIF frame, which is dxtbx's: seen from the source,
looking along the beam, x is horizontal and to the right, y is up, and z points
back at the source. An axis is thus the same three numbers as DIALS'
geometry.goniometer.axis.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .cbf import CbfFile

__all__ = ["GonioAxis", "Profile", "ProfileError", "find_profile", "load_profile",
           "parse_axis", "fill_tables"]


class ProfileError(ValueError):
    pass


Vector = tuple  # of three floats

X, Y = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
MINUS_X, MINUS_Y = (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)


@dataclass(frozen=True)
class GonioAxis:
    name: str
    vector: Vector
    # Degrees, or the header key that holds them ("Kappa"). Not used for the
    # scan axis, which has Start_angle and Angle_increment.
    angle: float | str = 0.0


@dataclass(frozen=True)
class Profile:
    name: str
    goniometer: tuple[GonioAxis, ...] = (GonioAxis("omega", X),)  # innermost first
    scan_axis: str = "omega"
    fast: Vector = X
    slow: Vector = MINUS_Y
    source: str | None = None  # the beamline, for NXsource and NXinstrument

    def __post_init__(self):
        names = [a.name for a in self.goniometer]
        for n in names:
            if not re.fullmatch(r"[A-Za-z]\w*", n):
                raise ProfileError(f"{self.name}: goniometer axis name {n!r}")
        if len({n.lower() for n in names}) != len(names):
            raise ProfileError(f"{self.name}: goniometer axis names repeat: {names}")
        if self.scan_axis not in names:
            raise ProfileError(
                f"{self.name}: scan axis {self.scan_axis!r} is not one of {names}"
            )
        for a in self.goniometer:
            _check_vector(a.vector, f"{self.name}: axis {a.name}")
            if not isinstance(a.angle, (int, float, str)):
                raise ProfileError(f"{self.name}: axis {a.name}: angle {a.angle!r}")
        f = _check_vector(self.fast, f"{self.name}: fast")
        s = _check_vector(self.slow, f"{self.name}: slow")
        if not np.allclose([f @ f, s @ s, f @ s, f[2], s[2]], [1, 1, 0, 0, 0], atol=1e-6):
            raise ProfileError(
                f"{self.name}: fast {self.fast} and slow {self.slow} must be unit "
                "vectors at right angles to each other and to the beam (z)"
            )

    def with_axis(self, vector: Vector) -> Profile:
        """The same detector on a single-axis goniometer."""
        return replace(self, goniometer=(GonioAxis("omega", vector),), scan_axis="omega")


def _check_vector(v, what: str) -> np.ndarray:
    try:
        a = np.array([float(x) for x in v])
    except (TypeError, ValueError):
        a = np.zeros(0)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or not np.any(a):
        raise ProfileError(f"{what} {v!r} is not a direction of three numbers")
    return a


DEFAULT = Profile("default")

# Detectors whose goniometer is a single axis, by serial number. 24-ID-E was
# checked by indexing; the rest are as in dxtbx's FormatCBFMini* classes.
_SINGLE_AXIS = {
    "E-32-0108": ("APS BEAMLINE 24-ID-E", X),
    "E-32-0105": ("MAX IV BEAMLINE BioMAX", Y),
    "E-32-0111": ("SSRF BEAMLINE BL17U1", MINUS_X),
    "E-32-0123": ("CHESS BEAMLINE 7B2", MINUS_X),
    "E-32-0129": ("PETRA III, EMBL c/o DESY BEAMLINE P14 (MX2)", Y),
    "60-0115-F": (None, Y),
    "60-0123": ("SSRF BEAMLINE BL18U1", MINUS_X),
    "60-0125": (None, MINUS_X),
    "60-0127": (None, MINUS_X),
    "60-0132": ("APS BEAMLINE 19-ID", MINUS_X),
}

# Detectors that dxtbx gives a goniometer that depends on the date, or on more
# of the header than one axis. The default would be a wrong guess.
_NOT_SIMPLE = {"60-0100", "60-0106", "60-0114", "60-0114-F", "60-0119", "60-0126",
               "120-0100", "160-0001", "E-32-0107", "XX-XXX"}


def _serial(c: CbfFile) -> str:
    return re.split(r"[\s,]", (c.header.serial or "").strip())[0]


def find_profile(c: CbfFile, stated: bool = False) -> tuple[Profile, str | None]:
    """The profile for an image's detector, and a warning if it is a guess.
    `stated`: the user gives the goniometer, so nothing is guessed."""
    serial = _serial(c)
    if serial in _SINGLE_AXIS:
        source, axis = _SINGLE_AXIS[serial]
        return Profile(f"detector {serial}", source=source).with_axis(axis), None
    if stated:
        return DEFAULT, None
    if serial in _NOT_SIMPLE:
        raise ProfileError(
            f"the goniometer of detector {serial} cannot be told from its serial "
            "number: give --goniometer or --profile"
        )
    return DEFAULT, (
        f"no profile for detector {serial or '(no serial number)'}: a horizontal "
        "rotation axis +x is assumed; --goniometer or --profile override it"
    )


def parse_axis(text: str) -> Vector:
    """'x', '+x', '-y' or 'x,y,z' numbers."""
    m = re.fullmatch(r"([-+]?)([xyz])", text.strip().lower())
    if m:
        v = [0.0, 0.0, 0.0]
        v["xyz".index(m.group(2))] = -1.0 if m.group(1) == "-" else 1.0
        return tuple(v)
    v = _check_vector(text.split(","), "rotation axis")
    return tuple(v.tolist())


def load_profile(path: str | Path) -> Profile:
    """A profile from JSON: Profile's fields, each optional."""
    path = Path(path)
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ProfileError(f"{path}: {e}") from e
    try:
        if not isinstance(d, dict):
            raise TypeError("not a JSON object")
        kw = dict(d)
        kw.setdefault("name", path.stem)
        if "goniometer" in kw:
            kw["goniometer"] = tuple(
                GonioAxis(**{**a, "vector": tuple(a["vector"])}) for a in kw["goniometer"]
            )
            if len(kw["goniometer"]) == 1:
                kw.setdefault("scan_axis", kw["goniometer"][0].name)
        for k in ("fast", "slow"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return Profile(**kw)
    except (TypeError, KeyError, ValueError) as e:
        raise ProfileError(f"{path}: {e}") from e


def _angle(c: CbfFile, axis: GonioAxis) -> float:
    if not isinstance(axis.angle, str):
        return float(axis.angle)
    if axis.angle not in c.header.angles_deg:
        raise ProfileError(f"{c.path.name}: no {axis.angle} in the header for {axis.name}")
    return c.header.angles_deg[axis.angle]


def fill_tables(c: CbfFile, profile: Profile) -> CbfFile:
    """The image with the imgCIF tables that its header and `profile` imply."""
    h = c.header
    need = {
        "Pixel_size": h.pixel_size_m,
        "Detector_distance": h.detector_distance_m,
        "Beam_xy": h.beam_xy_px,
        "Wavelength": h.wavelength_a,
        "Start_angle": h.angles_deg.get("Start_angle"),
        "Angle_increment": h.angles_deg.get("Angle_increment"),
    }
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise ProfileError(f"{c.path.name}: no {', '.join(missing)} in the header")
    if h.angles_deg.get("Detector_2theta"):
        raise ProfileError(
            f"{c.path.name}: Detector_2theta is {h.angles_deg['Detector_2theta']}: "
            "only a detector perpendicular to the beam is supported"
        )

    axes, scan, frame = [], [], []

    def add_axis(id_, type_, equipment, depends_on, vector, offset=(0, 0, 0)):
        row = {"id": id_, "type": type_, "equipment": equipment, "depends_on": depends_on}
        for k in range(3):
            row[f"vector[{k + 1}]"] = repr(float(vector[k]))
            row[f"offset[{k + 1}]"] = repr(float(offset[k]))
        axes.append(row)

    ids = [f"GON_{a.name.upper()}" for a in profile.goniometer]
    for a, id_, outer in zip(profile.goniometer, ids, [*ids[1:], None]):
        # A unit vector: readers scale the angles by its length.
        vector = np.array(a.vector, float) / np.linalg.norm(a.vector)
        add_axis(id_, "rotation", "goniometer", outer, vector)
        moves = a.name == profile.scan_axis
        angle = need["Start_angle"] if moves else _angle(c, a)
        frame.append({"axis_id": id_, "angle": repr(angle)})
        if moves:
            scan.append({"axis_id": id_, "angle_increment": repr(need["Angle_increment"])})

    pixel = [1000.0 * p for p in h.pixel_size_m]
    fast, slow = np.array(profile.fast, float), np.array(profile.slow, float)
    corner = -(h.beam_xy_px[0] * pixel[0] * fast + h.beam_xy_px[1] * pixel[1] * slow)
    add_axis("DET_Z", "translation", "detector", None, (0, 0, -1))
    frame.append({"axis_id": "DET_Z", "displacement": repr(1000.0 * h.detector_distance_m)})
    add_axis("ELEMENT_X", "translation", "detector", "DET_Z", fast, corner)
    add_axis("ELEMENT_Y", "translation", "detector", "ELEMENT_X", slow)

    block = copy.copy(c.block)
    block.tables = {
        **c.block.tables,
        "axis": axes,
        "diffrn_scan_axis": scan,
        "diffrn_scan_frame_axis": frame,
        "array_structure_list": [
            {"array_id": "ARRAY1", "index": str(k + 1), "precedence": str(k + 1),
             "dimension": str(n), "direction": "increasing", "axis_set_id": id_}
            for k, (n, id_) in enumerate(
                [(c.binary.fast, "ELEMENT_X"), (c.binary.slow, "ELEMENT_Y")]
            )
        ],
        "array_structure_list_axis": [
            {"axis_set_id": id_, "axis_id": id_, "displacement": "0.0",
             "displacement_increment": repr(p)}
            for id_, p in zip(("ELEMENT_X", "ELEMENT_Y"), pixel)
        ],
    }
    if h.count_cutoff is not None:
        # dxtbx trusts a mini-CBF up to Count_cutoff itself, but a full one up
        # to _array_intensities.overload - 1.
        block.tables["array_intensities"] = [{"overload": str(h.count_cutoff + 1)}]
    if profile.source:
        block.tables["diffrn_source"] = [{"type": profile.source}]
    return replace(c, block=block)
