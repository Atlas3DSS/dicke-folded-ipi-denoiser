#!/usr/bin/env python3
"""Standalone S=0 Verifier for Atlas3DSS/dicke-folded-ipi-denoiser (DFI-T1..DFI-T6)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_dicke_benchmark import run_benchmark


def verify_hygiene() -> None:
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p.name == "verify_dicke_denoiser.py":
            continue
        if p.suffix in (".md", ".py", ".json", ".txt", ".html"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            for tok in ("walk the dogs", "4 dogs", "dog-1", "dog-2", "dog-3", "dog-4", "monkeyism"):
                if tok in low:
                    raise AssertionError(f"Forbidden token '{tok}' in {p}")
            if re.search(r"/home/[A-Za-z0-9._-]+/", txt):
                raise AssertionError(f"Home path leak in {p}")


def verify_strict_sums() -> int:
    lines = [ln.strip() for ln in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp, rel = ln.split("  ", 1)
        act = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if act != exp:
            raise AssertionError(f"SHA256 mismatch on {rel}")
    return len(lines)


def verify_invariants(res: dict) -> None:
    assert res["certifies_zero_unknowns"] is False
    assert "compute_environment" in res
    for key, sub, min_uni_gain in [
        ("DFI_T1_whale_minus12dB", "dicke_folded_ipi", 6.0),
        ("DFI_T2_ant_queen_minus12dB", "dicke_local_queen_fovea", 6.0),
        ("DFI_T3_voice_minus10dB", "dicke_folded_pitch", 1.5),
    ]:
        d = res[key]
        assert d["is_synthetic"] is True and d["certifies_zero_unknowns"] is False
        assert d[sub]["si_snr_db"] > d["linear_clipped_boost"]["si_snr_db"] + 14.0
        assert d[sub]["si_snr_db"] > d["universal_broadband_gate"]["si_snr_db"] + min_uni_gain
        assert d[sub]["corr_with_clean"] > 0.75 and d[sub]["distortion_ratio"] < d["linear_clipped_boost"]["distortion_ratio"] - 0.50

    t2 = res["DFI_T2_ant_queen_minus12dB"]
    assert t2["dicke_local_queen_fovea"]["corr_with_clean"] > t2["dicke_mismatched_worker_band_ctrl"]["corr_with_clean"] + 0.45

    assert res["DFI_T4_toggle_off"]["toggle_off_exact"] is True and res["DFI_T4_toggle_off"]["toggle_off_max_abs_diff"] == 0.0
    assert res["DFI_T4_toggle_off"]["blind_toggle_off_exact"] is True
    assert res["DFI_T5_pure_noise_null"]["zero_hallucination_pass"] is True

    # DFI-T6: 100% Blind 3D Ocean Subspace Sieve invariants
    t6 = res["DFI_T6_blind_3d_ocean_subspace"]
    assert t6["null_shipping_shrimp_only"]["false_positive_locks"] == 0
    assert t6["on_axis_whale_minus12dB_blind"]["ipi_lock_rate"] == 1.0
    assert t6["on_axis_whale_minus12dB_blind"]["zero_overlap_ipi_vs_null"] is True
    assert t6["on_axis_whale_minus12dB_blind"]["zero_overlap_ici_vs_null"] is True
    assert t6["on_axis_whale_minus12dB_blind"]["blind_si_snr_db_median"] > t6["on_axis_whale_minus12dB_blind"]["universal_gate_si_snr_db_median"] + 14.0
    assert t6["severe_offaxis_smeared_blind"]["ipi_score_median_collapsed"] < 0.30
    assert t6["severe_offaxis_smeared_blind"]["ici_rescue_count_of_10"] >= 6
    assert t6["real_public_domain_buoy"]["ici_z"] >= 4.0
    assert t6["real_public_domain_normal_clicks"]["raw_discovered_ici_ms"] is not None

    wavs = sorted((ROOT / "docs" / "audio").glob("*.wav"))
    assert len(wavs) == 12
    for wp in wavs:
        with wave.open(str(wp), "rb") as wf:
            assert wf.getframerate() == 44100 and wf.getnchannels() == 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    verify_hygiene()
    res = run_benchmark() if args.recompute else json.loads((ROOT / "results" / "dicke_folded_ipi_results.json").read_text(encoding="utf-8"))
    verify_invariants(res)
    n_sums = verify_strict_sums() if args.strict_sums else 0
    print(f"VERIFY_DICKE_FOLDED_IPI_OK | tests=DFI-T1..T6 | audio_demos=12/12 | toggle_off=0.0 | strict_sums={n_sums}")


if __name__ == "__main__":
    main()
