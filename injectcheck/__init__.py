"""InjectCheck: advisory prompt-injection risk screening."""

from .core import Finding, Report, check_prompt, heuristic_scan

__version__ = "0.1.0"
__all__ = ["Finding", "Report", "check_prompt", "heuristic_scan", "__version__"]
