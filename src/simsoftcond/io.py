"""Reading raw SIM stacks and writing calibrated TIFFs that FIJI opens with the right pixel size."""
import os
from contextlib import contextmanager

import numpy as np


TIFF_EXT = (".tif", ".tiff", ".btf")


@contextmanager
def _quiet_tifffile():
    """tifffile logs its own ERROR lines for a damaged file before the one-line error sim-softcond gives: silenced
    while a file is read, and the logger's level restored for the caller."""
    import logging
    log = logging.getLogger("tifffile")
    old = log.level
    log.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        log.setLevel(old)


def _needs_codec(e, path):
    """True when tifffile says a codec package is missing. The file's path is left out of the message first: a folder
    named "requires" must not turn every TIFF error into an imagecodecs hint."""
    path = os.fspath(path)
    m = str(e).replace(os.path.abspath(path), "").replace(path, "")
    return "imagecodecs" in m or "requires" in m


def read_any(path):
    """TIFF (.tif/.tiff/.btf), MRC (.mrc, needs mrcfile) or NumPy (.npy) -> array in the file's own number type
    (integers or floats, float16 as float32): one acquisition at a time is converted to float32 later, so the input
    array of a long time-lapse takes about its file size in memory, not 2.5 times it. path: a str or pathlib.Path."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder: give one raw stack file (.tif, .tiff, .mrc or .npy)")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if ext in TIFF_EXT:
        a = _read_tiff(path)
    elif ext == ".mrc":
        try:
            import mrcfile
        except ImportError as e:
            raise ImportError("reading .mrc needs: pip install mrcfile") from e
        import warnings
        # permissive mode reads BioSR's files, whose headers mrcfile calls "not an MRC file, or file is corrupt"
        # (4 RuntimeWarning lines). The data are checked downstream (frame count, size, NaN, blank)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with mrcfile.open(path, permissive=True) as m:
                a = np.array(m.data)
        if a.ndim < 2:
            raise ValueError(f"{path}: mrcfile could read no image data from it")
    elif ext == ".npy":
        a = np.load(path)
    else:
        raise ValueError(f"unsupported file type {ext!r} (use .tif, .tiff, .mrc or .npy)")
    a = np.asarray(a)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{path}: pixel type {a.dtype} is not a number type sim-softcond reads (integers or floats)")
    return a.astype(np.float32) if a.dtype == np.float16 else a


def _read_tiff(path):
    """One raw stack from a TIFF. Files that hold more than that are refused with what they hold, instead of being read
    in part or with channels taken for time points (measured on OME-TIFF and multi-series files from microscope
    software, audit 2026-11-29)."""
    import tifffile
    try:
        with _quiet_tifffile(), tifffile.TiffFile(path) as tf:
            if len(tf.series) > 1:
                raise ValueError(f"{path} holds {len(tf.series)} image series "
                                 f"({', '.join(str(tuple(s.shape)) for s in tf.series)}): several positions, or a "
                                 "preview image. Save one raw stack per TIFF")
            s = tf.series[0]
            # 3 or 4 samples per pixel: RGB(A). 9 samples are frames saved on the last axis, named in split_acquisitions
            if "S" in s.axes and s.shape[s.axes.index("S")] in (3, 4):
                raise ValueError(f"{path} is an RGB image (axes {s.axes}, shape {tuple(s.shape)}): give the camera's "
                                 "raw frames, one grey value per pixel. If these are SIM frames saved with an RGB tag, "
                                 "save them again as 9 grey frames (tifffile: photometric='minisblack')")
            dims = [(ax, n) for ax, n in zip(s.axes[:-2], s.shape[:-2]) if n > 1]
            # colours stored as channels next to the frames (9 "channels" are the frames themselves, kept)
            if len(dims) > 1 and any(ax == "C" and n != 9 for ax, n in dims):
                raise ValueError(f"{path} has {dict(dims)['C']} channels (axes {s.axes}, shape {tuple(s.shape)}): "
                                 "save each colour as its own stack and reconstruct it with its own --wavelength")
            if len(tf.pages) > 1 and len(s.pages) < len(tf.pages):
                raise ValueError(f"{path} has {len(tf.pages)} image pages that do not form one stack: truncated or "
                                 "damaged")
            try:
                a = s.asarray()
            except (OSError, ValueError, EOFError) as e:
                if _needs_codec(e, path):
                    raise
                raise ValueError(f"{path} cannot be read completely ({e}): truncated or damaged") from None
            n_ij = int((tf.imagej_metadata or {}).get("images", 0) or 0)
            n_read = a.size // (a.shape[-1] * a.shape[-2]) if a.ndim >= 2 else 0
            if n_ij > n_read:
                raise ValueError(f"{path} is truncated or damaged: it lists {n_ij} images, {n_read} can be read")
    except ValueError as e:
        if _needs_codec(e, path):
            raise ValueError(f"{path} is compressed with a codec that needs the imagecodecs package "
                             "(pip install imagecodecs)") from e
        raise
    except (ImportError, ModuleNotFoundError) as e:
        raise ValueError(f"{path} uses a compression this Python cannot read ({e}): pip install imagecodecs") from e
    return a


_UNIT_UM = {"micron": 1.0, "microns": 1.0, "um": 1.0, "\u00b5m": 1.0, "\u03bcm": 1.0, "nm": 1e-3, "nanometer": 1e-3,
            "nanometers": 1e-3, "mm": 1e3}


def read_pixel_size(path):
    """The pixel size in um a TIFF stores (OME PhysicalSizeX, or the ImageJ resolution with its unit, the same units the
    FIJI macro reads), or None for other files, a missing or unknown unit, or anything unreadable."""
    if os.path.splitext(path)[1].lower() not in TIFF_EXT:
        return None
    try:
        import re
        import tifffile
        with _quiet_tifffile(), tifffile.TiffFile(path) as t:
            if t.is_ome and t.ome_metadata:
                m = re.search(r'PhysicalSizeX="([^"]+)"', t.ome_metadata)
                u = re.search(r'PhysicalSizeXUnit="([^"]+)"', t.ome_metadata)
                scale = _UNIT_UM.get((u.group(1) if u else "\u00b5m").lower())
                if m and scale:
                    return float(m.group(1)) * scale
            if t.is_imagej:
                scale = _UNIT_UM.get(str((t.imagej_metadata or {}).get("unit", "")).lower())
                tag = t.pages[0].tags.get("XResolution")
                if scale and tag and tag.value[0] > 0:
                    return tag.value[1] / tag.value[0] * scale
    except Exception:                              # metadata is a hint: never let it stop a run
        return None
    return None


def split_acquisitions(a, frames=9, order="angle-major", angles=3, phases=3):
    """Any of (frames, H, W), (T, frames, H, W), (T*frames, H, W) -> (T, frames, H, W).

    order: 'angle-major' (all phases of angle 1, then angle 2, ...; BioSR and most
    commercial systems) or 'phase-major' (all angles at phase 1, then phase 2, ...),
    which is reordered to angle-major."""
    a = np.asarray(a)
    a = a.reshape([n for i, n in enumerate(a.shape) if n != 1 or i >= a.ndim - 2])   # (9, 1, H, W) -> (9, H, W)
    if a.ndim >= 3 and a.shape[-1] == 1:                                             # (9, H, W, 1) -> (9, H, W)
        a = a[..., 0]
    if a.ndim >= 3 and a.shape[-1] in (3, 4) and min(a.shape[-3:-1]) >= 16:
        raise ValueError(f"shape {a.shape} looks like an RGB image ({a.shape[-1]} colour values per pixel on the last "
                         "axis): give the camera's raw frames, one grey value per pixel")
    if a.ndim == 3 and a.shape[-1] % frames == 0 and a.shape[0] % frames and a.shape[-1] < min(a.shape[:2]):
        raise ValueError(f"shape {a.shape}: the {a.shape[-1]} frames look like the last axis. Put them first "
                         "(numpy: np.moveaxis(a, -1, 0))")
    if a.ndim == 2:
        raise ValueError("got a single 2D image: sim-softcond needs the raw SIM frames "
                         f"({frames} per acquisition), not a reconstructed image")
    if a.ndim == 3:
        if a.shape[0] % frames:
            raise ValueError(f"{a.shape[0]} frames is not a multiple of {frames}")
        a = a.reshape(-1, frames, *a.shape[1:])
    elif a.ndim == 4 and a.shape[0] == frames and a.shape[1] != frames:
        raise ValueError(f"shape {a.shape} looks like {frames} frames x {a.shape[1]} time points: save the stack time "
                         f"point after time point ({a.shape[1]} x {frames} frames, numpy: a.transpose(1, 0, 2, 3))")
    elif a.ndim != 4 or a.shape[1] != frames:
        raise ValueError(f"cannot read shape {a.shape} as acquisitions of {frames} frames")
    if order == "phase-major":
        idx = [p * angles + an for an in range(angles) for p in range(phases)]
        a = a[:, idx]
    elif order != "angle-major":
        raise ValueError(f"unknown frame order {order!r}")
    return a


def open_tiff_series(path, n, shape, pixel_size_um=None):
    """A file-backed float32 ImageJ TIFF to fill one acquisition at a time: (n, H, W) as T frames, or (H, W) when
    n is 1. Frames not written read as zeros. Call .flush() when done."""
    import tifffile
    shp = tuple(shape) if n == 1 else (int(n),) + tuple(shape)
    return tifffile.memmap(path, shape=shp, dtype=np.float32, **_imagej_kwargs(len(shp), pixel_size_um))


def write_tiff(path, arr, pixel_size_um=None):
    """float32 ImageJ TIFF. A (T, H, W) array is a time series (FIJI shows T frames, not Z slices).
    With pixel_size_um FIJI shows the image in microns."""
    import tifffile
    arr = np.asarray(arr, dtype=np.float32)
    tifffile.imwrite(path, arr, **_imagej_kwargs(arr.ndim, pixel_size_um))


def _imagej_kwargs(ndim, pixel_size_um):
    """ImageJ TIFF settings: a 3D array is T frames, the pixel size in microns when given."""
    meta = {"axes": "TYX" if ndim == 3 else "YX"}
    kw = dict(imagej=True, metadata=meta)
    if pixel_size_um:
        kw["resolution"] = (1.0 / pixel_size_um, 1.0 / pixel_size_um)
        meta["unit"] = "um"
    return kw
