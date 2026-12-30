# cbf2nxmx

Convert a sweep of CBF images to one NXmx HDF5 file. The geometry comes from the
imgCIF axis tables where the images have them, otherwise ([mini-CBF](#mini-cbf))
from the PILATUS header and a beamline profile. The output reads in DIALS (`dials.import`) and in `mxi_import` with the same
geometry as `dials.import` gives for the CBFs.

```
pip install .            # numpy, h5py, hdf5plugin
cbf2nxmx CIX1_1_00001.cbf -o CIX1_1.nxs                 # the first image: the rest follow
cbf2nxmx 'l-cyst_01_#####.cbf' -o l-cyst_01.nxs --dtype uint16 --overflow clip
cbf2nxmx 'x_*.cbf' -o x_master.h5 --frames-per-file 1000   # data files + VDS
```

Images may be compressed: `.cbf.bz2` or `.cbf.gz`.

## Options

| option | default | |
|---|---|---|
| `--dtype` | `auto` | `uint16`, `int32`. `auto` is uint16 when count cutoff - 1 <= 65533, else int32 |
| `--overflow` | `error` | `clip`: counts above 2^n-3 become 2^n-3, and saturation_value drops below them |
| `--compression` | `bslz4` | `lz4`, `none`: the three mxi reads; one frame per chunk |
| `--frames-per-file` | 0 | >0: `<stem>_data_NNNNNN.h5` files, a VDS `/entry/data/data` and `data_NNNNNN` links |
| `--image-range a,b` | all | 1-based, inclusive |
| `--nproc` | all cores | decoding processes |
| `--polarization` | off | write the CBF's polarisation ratio (dxtbx ignores it in CBF, so it changes DIALS' answer) |
| `--goniometer AXIS` | by serial number | mini-CBF: the rotation axis, `x`, `-x`, `y`, `-y` or `x,y,z` |
| `--profile FILE` | by serial number | mini-CBF: goniometer and detector directions, JSON |
| `--no-md5`, `--no-consistency-check` | | skip the checksum / header-agreement checks |

## Pixels

PILATUS CBF use -1 for module gaps and -2 for bad pixels.

* **uint16:** these become 65535 (gap) and 65534 (bad), the DECTRIS/mxi
  markers, so the largest count is 65533.
* **int32:** they stay -1 and -2, the same bits as the unsigned markers
  2^32-1 and 2^32-2 that mxi reads. 32-bit data are written signed because
  dxtbx cannot read uint32, and no count comes near 2^31.

Either way they are also recorded in `pixel_mask` (bit 0 gap, bit 1 bad, the
union over all frames). Other negative values are marked bad and counted in
the provenance note. `saturation_value` is the CBF's
`_array_intensities.overload` - 1, which is dxtbx's trusted maximum for the
CBF, capped at the type's largest count; `underload_value` is 0. For a mini-CBF
it is `Count_cutoff` itself, again as dxtbx has it.

## Geometry

The imgCIF axis tables are authoritative. The PILATUS header in the CBF can
contradict them; on I24, for example, the header says `Oscillation_axis X.CW`
while the vertical omega is (0,1,0). The header supplies only the sensor
material and thickness, the exposure and the detector's name.

* Every imgCIF vector v is written as C v, with C = diag(-1, 1, -1), because
  dxtbx and mxi go from McStas back to imgCIF with that half turn.
* Vectors are written as given, not normalised. Only the pixel directions
  are unit vectors.
* The goniometer chain is the CBF's: `/entry/sample/depends_on` points to
  the innermost axis. Every axis has one value per image, and the scan axis
  also has `_increment_set` and `_end`.
* The detector chain is the CBF's (e.g. two_theta, det_z, det_y, det_x). The
  two element axes fold into `module_offset` (their offsets plus
  displacements), and `fast_` / `slow_pixel_direction` both depend on it.
* Axis names lose `GON_` and are lower-cased; `DET_2THETA` becomes `two_theta`.

What is checked: consecutive images; every header identical apart from
angles, dates and binary details; only the scan axis moves; even steps (to
1e-3 deg); a single goniometer chain; translation element axes; a source
along -z; MD5 of every binary.

## Mini-CBF

Without imgCIF axis tables, `cbf2nxmx.mini` fills them in and the rest is as
above, checks included:

* **Detector:** perpendicular to the beam, `Detector_distance` from the sample,
  with the beam striking it at `Beam_xy`; fast is +x and slow -y. A non-zero
  `Detector_2theta` is refused.
* **Scan:** `Start_angle` and `Angle_increment`.
* **Goniometer:** one horizontal axis, +x, unless the detector's serial number
  is known to need another, or you say otherwise. A guess is reported as a note.

Axes are in the imgCIF frame, the numbers of DIALS'
`geometry.goniometer.axis`: y is up, z points to the source, and x is to the
right looking along the beam. XDS' `ROTATION_AXIS` has y and z reversed.

```
cbf2nxmx x_00001.cbf -o x.nxs                      # by serial number, else +x
cbf2nxmx x_00001.cbf -o x.nxs --goniometer -x      # horizontal, reversed
cbf2nxmx x_00001.cbf -o x.nxs --profile kappa.json
```

The table of serial numbers is in `mini.py`. APS 24-ID-E (E-32-0108) was
checked by indexing: +x indexes 98.5% of the spots of a 2 degree wedge, and -x,
+y and -y fail. The others are dxtbx's. Some detectors have a goniometer in
dxtbx that depends on the date or on more than one axis; those are refused until
you give `--goniometer` or `--profile`.

A profile is for a goniometer of several axes or a turned detector. Every field
is optional:

```json
{
  "name": "my beamline",
  "source": "written as the source's name",
  "goniometer": [
    {"name": "phi", "vector": [1, 0, 0], "angle": "Phi"},
    {"name": "kappa", "vector": [0.914, 0.279, -0.297], "angle": "Kappa"},
    {"name": "omega", "vector": [1, 0, 0]}
  ],
  "scan_axis": "omega",
  "fast": [1, 0, 0],
  "slow": [0, -1, 0]
}
```

The goniometer's axes are innermost (nearest the sample) first. `angle` is in
degrees, or the header key that holds it; without one it is 0. The scan axis
takes `Start_angle`, whatever its `angle` says. Vectors are made unit length.

## Checking a conversion

```
cbf2nxmx.verify out.nxs 'x_#####.cbf'                    # pixel round trip, no DIALS
dials.import out.nxs output.experiments=nxs.expt
cbf2nxmx.compare cbf.expt nxs.expt                        # geometry, from DIALS
mxi_import out.nxs -o mxi.expt && cbf2nxmx.compare cbf.expt mxi.expt
python3 -m cbf2nxmx.verify out.nxs cbf.expt --dxtbx --every 10   # DIALS' masks and counts
```

With the CMake build of DIALS there is no `dials.python`: its `python3` is
the one with dxtbx, and it needs this package on `PYTHONPATH` or installed.

`cbf2nxmx.compare` also reads an NXmx file directly (`cbf2nxmx.readback`,
dxtbx's reading rules in numpy). It reports these as expected differences:

* exposure time and epochs: dxtbx takes the integration time and frame dates
  from CBF, and frame_time from NXmx;
* the panel's mask list: PILATUS module gaps, which are in `pixel_mask` here;
* identifiers and axis names.

The image range does count as a difference: NXmx images are numbered from 1,
whatever number the first CBF had.

## Not yet

* Mini-CBF with the detector swung out in two-theta.
* Several arrays or detector elements per image; moving detectors;
  `decreasing` array directions or non-zero element displacements (handled,
  but untested against dxtbx).
* Time zones: dates are written as given, and most CBF carry no UTC offset.
