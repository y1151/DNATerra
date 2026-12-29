"""DNATerra DNA storage noise simulator.

Use src.mode.normal_mode.run_normal or src.mode.simple_mode.run_simple from Python.
The command line is available through python -m src.cli.
"""

from .postprocess.statistics import RunResult
from .io.parameters import ExplicitSpec, OutputOptions, ProfileSpec, RunSpec
from .io.settings import Settings, get_settings

__all__ = ["ExplicitSpec", "OutputOptions", "ProfileSpec", "RunResult", "RunSpec", "Settings", "get_settings"]
