"""Reading raw SIM stacks and writing calibrated TIFFs that FIJI opens with the right pixel size."""
import os

import numpy as np


def read_any(path):
    """TIFF (.tif/.tiff), MRC (.mrc, needs mrcfile) or NumPy (.npy) -> float32 array."""
    ext = os.path.splitext(path)[1].lower()
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder: give one raw stack file (.tif, .tiff, .mrc or .npy)")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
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
    return np.asarray(a, dtype=np.float32)


_UNIT_UM = {"micron": 1.0, "microns": 1.0, "um": 1.0, "\u00b5m": 1.0, "\u03bcm": 1.0, "nm": 1e-3, "nanometer": 1e-3,
            "nanometers": 1e-3, "mm": 1e3}


def read_pixel_size(path):
    """The pixel size in um a TIFF stores (OME PhysicalSizeX, or the ImageJ resolution with its unit, the same units the
    FIJI macro reads), or None for other files, a missing or unknown unit, or anything unreadable."""
    if os.path.splitext(path)[1].lower() not in (".tif", ".tiff"):
        return None
    try:
        import re
        import tifffile
        with tifffile.TiffFile(path) as t:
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
    if a.ndim == 2:
        raise ValueError("got a single 2D image: sim-softcond needs the raw SIM frames "
                         f"({frames} per acquisition), not a reconstructed image")
    if a.ndim == 3:
        if a.shape[0] % frames:
            raise ValueError(f"{a.shape[0]} frames is not a multiple of {frames}")
        a = a.reshape(-1, frames, *a.shape[1:])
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
