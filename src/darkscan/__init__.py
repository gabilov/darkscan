"""darkscan: detect manipulative UX copy (dark patterns) in e-commerce interfaces."""

from .model import DarkScanModel, Prediction
from .scan import extract_segments, scan_html

__all__ = ["DarkScanModel", "Prediction", "extract_segments", "scan_html"]
__version__ = "0.1.0"
