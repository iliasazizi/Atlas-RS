"""Atlas RS: product search and recommendation over any catalogue."""
__version__ = "0.3.0"


def __getattr__(name):  # lazy, so `import atlas_rs` does not load torch
    if name == "Atlas":
        from .atlas import Atlas
        return Atlas
    raise AttributeError(name)
