"""nebula-relief: turn one image of an emission nebula into an interactive 3D relief volume."""
__version__ = "0.1.0"
from .model import estimate_height, prior_height, luminance  # noqa: F401
from .bake import bake  # noqa: F401
