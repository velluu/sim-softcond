"""sim-softcond: soft physics-conditioned deep-learning reconstruction for 2D-SIM."""
__version__ = "0.4.3"

# The public names load on first use (PEP 562), so `sim-softcond --version`, usage errors and the FIJI macros' calls do
# not pay for importing torch before they need it (measured 3.6 s and 675 MB eager, 0.17 s and 28 MB lazy).
_EXPORTS = dict(reconstruct="infer", read_any="io", split_acquisitions="io", write_tiff="io", load_weights="model",
                calibrate_series="physics", processor_from_state="physics")
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__)
