"""DriftSID-Bench: Longitudinal Benchmark for Semantic-ID Codebook Drift & Cold-Start Generative Recommendation."""

from .loader import (
    DOMAINS,
    load_domain,
    load_benchmark_summary,
    build_window_trie,
    evaluate_predictions,
)

__version__ = "1.1.0"
__all__ = [
    "DOMAINS",
    "load_domain",
    "load_benchmark_summary",
    "build_window_trie",
    "evaluate_predictions",
]
