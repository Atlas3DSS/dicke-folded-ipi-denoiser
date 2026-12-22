# Dicke (1946) Lock-In + Folded-IPI + Blind 3D Ocean Subspace Sieve

**Live Interactive Inline Audio A/B Comparison (GitHub Pages):**  
**[https://atlas3dss.github.io/dicke-folded-ipi-denoiser/](https://atlas3dss.github.io/dicke-folded-ipi-denoiser/)**

![Six-panel benchmark of Dicke lock-in + folded-IPI extraction and blind 3D ocean subspace separation](docs/dicke_folded_ipi_proof.png)

## Mechanism: Local Chart Extraction & Zero-Oracle 3D Subspace Separation

Naive linear scalar amplification boosts noise alongside signal (`0 dB` SNR gain) and clips loudly (severe distortion). A universal broadband spectral gate lacks local structure and collapses on colored shipping noise and snapping shrimp.

This workbench pairs three classical zero-clipping physical primitives (`dicke_denoiser/core.py`) with a **100% blind 3D Product-Subspace Atlas Sieve** (`dicke_denoiser/blind_subspace.py`), guaranteeing exact `Toggle-OFF = 0.0` in both oracle and blind modes:
1. **Low-Rank Local Foveal Biquad Projection (*Bristow-Johnson 1994*):** Projects onto local resonant frequency charts.
2. **Sperm-Whale Folded-IPI Coherent Reflection (*Norris & Harvey 1972*; *Møhl et al., JASA 2003*):** Coherently stacks phase-locked echoes separated by exact internal reflection / repetition period $\tau$.
3. **Robert H. Dicke (1946) Lock-In Radiometer Reference (*Rev. Sci. Instrum.* 17, 268):** Subtracts an orthogonal off-fovea ambient noise reference channel so pure white noise triggers zero phantom detections.
4. **Blind 3D Product-Subspace Sieve ($\mathcal{F} \times \mathcal{T}_{\text{IPI}} \times \mathcal{T}_{\text{ICI}}$):** Requires **zero oracle `fovea_hz` or `ipi_lag`**. Projects the mixture blindly across 8 log-spaced frequency charts, interior-prominent micro-delay $\tau_{\text{IPI}} \in [1.8, 8.5]\text{ ms}$ (rejecting $\tau=0$ snapping shrimp Dirac cracks), and macro-rhythm $\Delta t_{\text{ICI}} \in [120, 1100]\text{ ms}$ (rescuing severely off-axis whales when single-click IPI smears out while rejecting Poisson snapping shrimp and low-frequency $1/f^2$ shipping rumble).

## S=0 Verification Summary (`DFI-T1..DFI-T6`, deterministic `seed=20261222`)

### Oracle Local Chart Upper Bound in White Noise (`DFI-T1..DFI-T5`)
- **`DFI-T1` (Whale Coda in `-12 dB` White Noise):** `-11.98 dB` (`r=0.244`) $\to$ Linear Clipped `-15.92 dB` $\to$ Universal Gate `-4.93 dB` $\to$ **Dicke + Folded-IPI (`3.6 ms`): `+2.48 dB` (`+14.5 dB` gain, `r = 0.799`)**.
- **`DFI-T2` (*Myrmica* Queen in `-12 dB` Noise + Mismatched Band Control):** Local `816 Hz` lifts `-12.05 dB` $\to$ **`+9.23 dB` (`+21.3 dB`, `r = 0.945`)**, whereas mismatched Worker band (`1,930 Hz`) collapses `-17.8 dB` to `-8.56 dB` (`r = 0.350`).
- **`DFI-T3` (Consented-Voice Glide in `-10 dB` Noise):** `-10.03 dB` $\to$ **`+5.13 dB` (`r = 0.875`)**.
- **`DFI-T4` (`Toggle-OFF = 0.0`):** `max_abs_diff = 0.0` bit-exact passthrough on both oracle and blind extractors.
- **`DFI-T5` (Pure White Noise Negative Control):** **`99.25%`** RMS suppressed (`output_rms_ratio = 0.0075`, zero hallucinations).

### `DFI-T6`: 100% Blind 3D Ocean Subspace Sieve (Colored Shipping + Snapping Shrimp + Real Hydrophones)
- **10-Seed Null (Colored $1/f^2$ Shipping `+10 dB` + Snapping Shrimp `+4 dB` + White `+6 dB`, ZERO Whale):** **`0/10` false locks** (`ipi_score max = 0.679`, `ici_score max = 0.465`).
- **10-Seed On-Axis Whale (`-12.2 dB` total SNR in Shipping + Shrimp, ZERO Oracle):** **`10/10` (`100%`) blind lock onto `IPI = 3.60 ms` (`±0.02 ms`)** with **zero overlap vs null on both axes** (`ipi_min = 1.476` vs null `0.679`; `ici_min = 0.933` vs null `0.465`), lifting median SI-SNR from `-12.2 dB` $\to$ **`+2.08 dB`** (`+17.0 dB` above Universal Broadband Gate's `-14.93 dB`).
- **10-Seed Severe Off-Axis Smearing (`±35%` IPI jitter, `0.1×` crushed echoes):** Honest physical collapse of micro-IPI (`median 0.121`), cleanly rescued on **`7/10` seeds** by the 3rd orthogonal subspace axis (`Δt_ICI`), lifting median SI-SNR to **`+7.50 dB`**.
- **Real Public-Domain Ocean Hydrophones (Wikimedia Commons, offline SHA-256 pinned in `results/source_pins.json`):**
  - `Sperm_Whale_Buoy_Recording.ogg` (contains `33.3%` real ocean low-frequency rumble, `180 Hz` kurtosis `3.25`): blindly rejects low-frequency rumble and locks onto wild sperm whale clicks at `f = 950 Hz`, **`ICI = 648.5 ms`** (`z = 4.96, score = 0.792`).
  - `Sperm_Whale_Normal_Clicks.ogg`: blindly locks **`f = 7.2 kHz`, `ICI = 673.5 ms`**, with `5/5` bands (`1.8–11 kHz`) converging on **`IPI ≈ 3.04 ms`** (`~9.2 m` whale via Gordon 1991). **Honest `S=0` SNR floor:** when these sparse broadband wild clicks are re-buried under `-11.5 dB` artificial shipping + snapping shrimp, blind scores drop below threshold (`0` false locks, `0` extraction), defining the exact real-data blind SNR floor.

## Prior Art Credit & Honest `S=0` Scope Boundary

**This repository does not claim to invent matched filtering or marine IPI processing.**
- **Marine Bioacoustics & PAM:** **Valerio Teloni**, **Walter M. X. Zimmer**, **Peter T. Madsen**, **Mark Johnson**, **Marie-Sophie Beslin**, **Eva-Marie Nosal**, **Jonathan Gordon (1991)**, and **Brian Miller (`PAMGuard`)** pioneered autocorrelation, ensemble cepstrum averaging, and IPI click-train processing for sperm whales.
- **Classical Physics:** **North (1943)** matched filtering and **Robert H. Dicke (1946)** phase-switched lock-in radiometry (*Rev. Sci. Instrum.* 17, 268).
- **Honest Scope:** `DFI-T1..T3` report oracle local-chart upper bounds in stationary white noise; `DFI-T6` removes the oracle entirely and tests blind 3D subspace discovery in realistic colored shipping + snapping shrimp + public-domain real hydrophones, documenting both its zero-overlap separation regime and its honest physical limits (off-axis IPI collapse & sparse wild-click SNR floor).

## Reproduce Offline

```bash
python3 -B -W error scripts/verify_dicke_denoiser.py --strict-sums
python3 -B scripts/verify_dicke_denoiser.py --recompute
```

*Scope:* `certifies_zero_unknowns = false`. Reinforces the **Theorem of Generality, Not Universality** (linked to `Atlas3DSS/bio-diphthong-local-chart` and `Atlas3DSS/unlv-masters-thesis`).
