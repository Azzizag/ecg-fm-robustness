"""Lead bookkeeping for 12-lead ECG.

PTB-XL stores leads in the order I, II, III, aVR, aVL, aVF, V1..V6.
Only 8 of them are independent: I, II and V1..V6. The four limb leads
III, aVR, aVL, aVF are exact linear combinations of I and II (Einthoven
and Goldberger), so a lead-loss scenario must be defined on the
independent leads and the derived leads recomputed, otherwise the
scenario is physically impossible (e.g. "lead I missing but aVL present").
"""
from __future__ import annotations

import numpy as np

LEADS_12 = ["I", "II", "III", "aVR", "aVL", "aVF",
            "V1", "V2", "V3", "V4", "V5", "V6"]
IDX = {name: i for i, name in enumerate(LEADS_12)}
INDEPENDENT_8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
JEPA_8_IDX = [IDX[n] for n in INDEPENDENT_8]  # [0, 1, 6, 7, 8, 9, 10, 11]


def derive_limb_leads(lead_i: np.ndarray, lead_ii: np.ndarray) -> dict:
    """Return III, aVR, aVL, aVF from I and II."""
    return {
        "III": lead_ii - lead_i,
        "aVR": -(lead_i + lead_ii) / 2.0,
        "aVL": lead_i - lead_ii / 2.0,
        "aVF": lead_ii - lead_i / 2.0,
    }


# Lead-availability scenarios, expressed on the 8 independent leads.
LEAD_SCENARIOS = {
    "full": INDEPENDENT_8,
    "limb_only": ["I", "II"],                 # 6-lead limb ECG (I, II + 4 derived)
    "precordial_only": ["V1", "V2", "V3", "V4", "V5", "V6"],
    "single_I": ["I"],                        # smartwatch-like
    "single_II": ["II"],                      # Holter / monitor-like
    "I_II_V2": ["I", "II", "V2"],             # reduced 3-electrode-pair set
}


def apply_lead_scenario(x12: np.ndarray, available: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Zero-fill unavailable leads and recompute derived limb leads.

    Args:
        x12: (12, T) signal in PTB-XL lead order.
        available: independent leads that are still recorded.

    Returns:
        (x12_out, mask12) where mask12[i] is 1 if lead i carries signal.
    """
    assert x12.shape[0] == 12
    out = np.zeros_like(x12)
    mask = np.zeros(12, dtype=np.float32)
    for name in available:
        out[IDX[name]] = x12[IDX[name]]
        mask[IDX[name]] = 1.0
    if "I" in available and "II" in available:
        for name, sig in derive_limb_leads(x12[IDX["I"]], x12[IDX["II"]]).items():
            out[IDX[name]] = sig
            mask[IDX[name]] = 1.0
    # With only one of I/II the derived leads cannot be computed: stay zero.
    return out, mask
