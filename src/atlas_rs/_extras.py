"""Optional dependencies."""
import importlib


def need(module, extra):
    """Import an optional module, or say which extra provides it."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        raise ImportError(f"this feature needs '{e.name}': pip install 'atlas-rs[{extra}]'") from e
