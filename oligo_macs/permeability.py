"""Macrocycle bRo5 permeability guardrails and 3D IMM1-GB physics integration.

Bridges ``oligo-macs`` with ``leelasd/metadock``'s Practitioner Handbook cutoffs
and zero-fit 3D ``IMM1-GB`` bilayer PMF engine (``openmm_dock.permeability.suite``),
providing fast 2D pre-filters for combinatorial screening plus full 3D conformational
desolvation, interface trapping, IMHB shielding, and P-gp efflux risk evaluation.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from oligo_macs.screen import compute_bro5_properties

# Default search paths for a sibling checkout of leelasd/metadock
DEFAULT_METADOCK_PATHS = (
    Path("/home/antigravity/leelasd/metadock"),
    Path(__file__).resolve().parents[2] / "metadock",
)

# Empirical MMFF94 -> AIMNet2 scaling ratio calibrated across the 25 JM4C02314
# clinical-class KRAS(G12V) macrocycles (median = 2.33, IQR = 2.16-2.40).
MMFF_TO_AIMNET2_BAR85_RATIO = 2.33


@dataclass
class PermeabilityGuardrails:
    """Strict bRo5 & metadock Practitioner Handbook pre-filters for macrocycle design."""

    max_mw: float = 900.0
    max_heavy_atoms: int = 66
    max_hbd: int = 2
    min_clogp: float = 2.0
    max_clogp: float = 5.48
    max_n_plus_o: int = 13
    min_ring_size: int = 15
    max_ring_size: int = 19
    ban_pahs: bool = True

    def check(self, smiles: str, seq: Optional[Sequence[str]] = None) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Return ``(passes, failure_reasons, props)`` for a macrocycle SMILES."""
        props = compute_bro5_properties(smiles)
        reasons: List[str] = []
        if self.ban_pahs and seq is not None:
            bad = [m for m in seq if m in ("PYR3", "ANT9", "PYR3_pp", "ANT9_pp")]
            if bad:
                reasons.append(f"banned_PAH={bad}")
        if float(props["mw"]) > self.max_mw:
            reasons.append(f"MW={props['mw']:.1f}>{self.max_mw}")
        if int(props["heavy_atoms"]) > self.max_heavy_atoms:
            reasons.append(f"Heavy={props['heavy_atoms']}>{self.max_heavy_atoms}")
        if int(props["hbd"]) > self.max_hbd:
            reasons.append(f"HBD={props['hbd']}>{self.max_hbd}")
        if float(props["clogp"]) > self.max_clogp or float(props["clogp"]) < self.min_clogp:
            reasons.append(f"cLogP={props['clogp']:.2f} not in [{self.min_clogp},{self.max_clogp}]")
        if int(props["n_plus_o"]) > self.max_n_plus_o:
            reasons.append(f"N+O={props['n_plus_o']}>{self.max_n_plus_o}")
        if not (self.min_ring_size <= int(props["max_ring_size"]) <= self.max_ring_size):
            reasons.append(f"Ring={props['max_ring_size']} not in [{self.min_ring_size},{self.max_ring_size}]")
        return (len(reasons) == 0), reasons, props


def _resolve_metadock_suite(metadock_root: Optional[Path] = None):
    """Import ``UnifiedPermeabilitySuite`` from ``leelasd/metadock`` if available."""
    candidates: List[Path] = []
    if metadock_root is not None:
        candidates.append(Path(metadock_root))
    env_root = os.environ.get("METADOCK_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(DEFAULT_METADOCK_PATHS)

    for root in candidates:
        if (root / "openmm_dock" / "permeability" / "suite.py").is_file():
            r_str = str(root)
            if r_str not in sys.path:
                sys.path.insert(0, r_str)
            from openmm_dock.permeability.suite import UnifiedPermeabilitySuite
            return UnifiedPermeabilitySuite
    raise ImportError(
        "Could not locate leelasd/metadock (openmm_dock/permeability/suite.py). "
        "Clone leelasd/metadock or set METADOCK_ROOT."
    )


def evaluate_handbook_triage_calibrated(
    props_2d: Dict[str, Any],
    physics: Dict[str, Any],
    charge_mode_used: str = "mmff",
) -> Dict[str, Any]:
    """Evaluate metadock Practitioner Handbook traffic light with charge-mode calibration.

    In ``charge_mode='aimnet2'``, uses exact Handbook cutoffs (``Bar85 < 11`` Green,
    ``> 15`` Red). In ``charge_mode='mmff'``, converts ``Bar85_MMFF`` to its
    AIMNet2-equivalent barrier (``Bar85_MMFF / 2.33``, calibrated on the 25 JM4C02314
    KRAS macrocycles where RMC-7977 has ``Bar85_MMFF = 22.24 -> 9.04 AIMNet2 GREEN``)
    so traffic-light triage remains apples-to-apples across charge modes.
    """
    clogp = float(props_2d["clogp_2d"])
    hbd = int(props_2d["hbd_2d"])
    n_plus_o = int(props_2d["n_plus_o"])
    q74 = int(props_2d.get("ph74_charge", 0))

    bar_raw = float(physics["imm1_gb_pmf_barrier_kcal"])
    bar_eq = bar_raw if charge_mode_used == "aimnet2" else (bar_raw / MMFF_TO_AIMNET2_BAR85_RATIO)
    trap = float(physics["imm1_gb_pmf_trap_kcal"])
    hbd_q2b = float(physics["hbd_q2B_max_min"])
    imhb = float(physics["imhb_tight_mem"])

    red_flags: List[str] = []
    yellow_flags: List[str] = []

    if bar_eq > 15.0:
        red_flags.append(f"IMM1-GB barrier_eq {bar_eq:.1f} > 15 kcal/mol")
    elif bar_eq > 11.0:
        yellow_flags.append(f"IMM1-GB barrier_eq {bar_eq:.1f} in 11-15 kcal/mol")

    if trap > 2.5 or clogp > 5.5:
        red_flags.append(f"Lipophilic/membrane trap (cLogP={clogp:.2f}, trap={trap:.2f})")
    elif trap > 1.5:
        yellow_flags.append(f"Borderline interface trap ({trap:.2f} kcal/mol)")

    if abs(q74) >= 2:
        red_flags.append(f"Multiply charged pH 7.4 (q74={q74:+d})")
    elif abs(q74) == 1:
        yellow_flags.append(f"Ionizable pH 7.4 (q74={q74:+d})")

    if hbd >= 4 and imhb < 1.5:
        red_flags.append(f"High unshielded HBD ({hbd} donors, IMHB={imhb:.1f})")
    elif hbd_q2b > 0.14:
        yellow_flags.append(f"Exposed HBD-H hotspot (q2/B={hbd_q2b:.3f})")

    light = "RED" if red_flags else ("YELLOW" if yellow_flags else "GREEN")
    if n_plus_o >= 8 and bar_eq > 10.0:
        pgp_risk = "HIGH"
    elif n_plus_o >= 8:
        pgp_risk = "MODERATE"
    else:
        pgp_risk = "LOW"

    return {
        "traffic_light_calibrated": light,
        "bar85_aimnet2_equiv_kcal": round(bar_eq, 2),
        "pgp_efflux_risk_calibrated": pgp_risk,
        "red_flags": red_flags,
        "yellow_flags": yellow_flags,
    }


def score_permeability_batch(
    items: Sequence[Dict[str, str]],
    charge_mode: str = "mmff",
    n_confs: int = 8,
    n_workers: int = 4,
    seed: int = 42,
    metadock_root: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run ``leelasd/metadock`` 3D ``IMM1-GB`` physics + calibrated Handbook triage on a batch."""
    SuiteCls = _resolve_metadock_suite(metadock_root)
    suite = SuiteCls()
    caps = suite.capabilities
    eff_charge = charge_mode if charge_mode in caps["supported_charge_modes"] else "mmff"
    preds = suite.predict(
        list(items),
        mode="physics",
        charge_mode=eff_charge,
        n_confs=n_confs,
        seed=seed,
        n_workers=n_workers,
    )
    out: Dict[str, Dict[str, Any]] = {}
    for p in preds:
        if p.error:
            out[p.id] = {"error": p.error}
            continue
        cal = evaluate_handbook_triage_calibrated(p.props_2d, p.physics, charge_mode_used=p.charge_mode_used)
        out[p.id] = {
            "charge_mode_used": p.charge_mode_used,
            "mw": round(float(p.props_2d["mw"]), 2),
            "hbd": int(p.props_2d["hbd_2d"]),
            "hba": int(p.props_2d["hba_2d"]),
            "clogp": round(float(p.props_2d["clogp_2d"]), 2),
            "tpsa": round(float(p.props_2d["tpsa_2d"]), 1),
            "n_plus_o": int(p.props_2d["n_plus_o"]),
            "max_ring_size": int(p.props_2d["max_ring_size"]),
            "ph74_charge": int(p.props_2d["ph74_charge"]),
            "bar85_kcal": round(float(p.physics["imm1_gb_pmf_barrier_kcal"]), 2),
            "bar100_kcal": round(float(p.physics["imm1_gb_hct100_barrier_kcal"]), 2),
            "trap_kcal": round(float(p.physics["imm1_gb_pmf_trap_kcal"]), 2),
            "hct_asym1_kcal": round(float(p.physics["hct_asym1_kT40"]), 2),
            "min_3d_psa_A2": round(float(p.physics["min_3d_psa_A2"]), 1),
            "hbd_q2b_max": round(float(p.physics["hbd_q2B_max_min"]), 4),
            "imhb_tight_mem": round(float(p.physics["imhb_tight_mem"]), 2),
            "sasa_hbdH_mem_A2": round(float(p.physics["sasa_hbdH_mem_A2"]), 1),
            "traffic_light_raw": p.triage.get("traffic_light"),
            **cal,
        }
    return out
