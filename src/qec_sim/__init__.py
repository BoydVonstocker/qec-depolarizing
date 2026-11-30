"""qec_sim: Monte Carlo and exact simulation of quantum error correction
under single-qubit depolarizing noise (code-capacity model)."""

from .noise import sample_depolarizing, depolarizing_kraus, apply_depolarizing_dm
from .codes import CSSCode, repetition_code, steane_code, shor_code, rotated_surface_code
from .decoders import (
    LookupDecoder,
    MajorityDecoder,
    MatchingDecoder,
    CSSDecoder,
    make_decoder,
)
from .simulate import (
    SimResult,
    simulate_code_capacity,
    exact_failure_enumerator,
    exact_logical_error_rate,
    repetition_bitflip_analytic,
)

__version__ = "0.1.0"

__all__ = [
    "sample_depolarizing",
    "depolarizing_kraus",
    "apply_depolarizing_dm",
    "CSSCode",
    "repetition_code",
    "steane_code",
    "shor_code",
    "rotated_surface_code",
    "LookupDecoder",
    "MajorityDecoder",
    "MatchingDecoder",
    "CSSDecoder",
    "make_decoder",
    "SimResult",
    "simulate_code_capacity",
    "exact_failure_enumerator",
    "exact_logical_error_rate",
    "repetition_bitflip_analytic",
]
