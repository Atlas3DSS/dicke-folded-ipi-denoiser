"""Dicke (1946) Lock-In + Sperm Whale Folded-IPI Low-Distortion Coherent Signal Extractor."""
from .core import (
    SR,
    apply_folded_ipi_comb,
    apply_local_fovea_projection,
    dicke_lockin_extract,
    linear_boost_baseline,
    measure_snr_and_distortion,
    universal_broadband_gate_baseline,
)

__all__ = [
    "SR",
    "apply_local_fovea_projection",
    "apply_folded_ipi_comb",
    "dicke_lockin_extract",
    "linear_boost_baseline",
    "universal_broadband_gate_baseline",
    "measure_snr_and_distortion",
]
