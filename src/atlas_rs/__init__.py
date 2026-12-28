"""Atlas RS: product search and recommendation over any catalogue."""
from importlib import import_module
from typing import TYPE_CHECKING

__version__ = "0.3.0"
__all__ = ["Atlas", "Constraints", "Plan", "Profile", "__version__"]

if TYPE_CHECKING:
    from .advisor import Constraints, Plan
    from .atlas import Atlas
    from .profile import Profile

_WHERE = {"Atlas": "atlas", "Constraints": "advisor", "Plan": "advisor", "Profile": "profile"}


def __getattr__(name):  # lazy, so `import atlas_rs` does not load torch
    if name in _WHERE:
        return getattr(import_module(f".{_WHERE[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
