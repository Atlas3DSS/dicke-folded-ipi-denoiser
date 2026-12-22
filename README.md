# Dicke (1946) Lock-In + Sperm Whale Folded-IPI: Extracting Signal From -12 dB Noise With Less Distortion

**Live Interactive Inline Audio A/B Comparison (GitHub Pages):**  
**[https://atlas3dss.github.io/dicke-folded-ipi-denoiser/](https://atlas3dss.github.io/dicke-folded-ipi-denoiser/)**

![Four-panel benchmark of Dicke lock-in + folded-IPI extraction vs linear boost and universal broadband gating](docs/dicke_folded_ipi_proof.png)

## Mechanism: Why Generality (Local Chart Procedure) Beats Universal Broadband Amplification

Naive linear scalar amplification boosts noise alongside signal (`0 dB` SNR gain) and clips loudly (severe distortion). A universal broadband spectral gate lacks knowledge of local structure and erases faint signals buried below `-10 dB`.

This workbench combines three classical, zero-clipping physical primitives into one local-chart extraction procedure with exact `Toggle-OFF = 0.0`:
1. **Low-Rank Local Foveal Biquad Projection (*Bristow-Johnson 1994*):** Projects onto the target's local resonant band (*Myrmica* Queen `816 Hz`, Sperm Whale `2.8 kHz`, vocal-tract formant `512 Hz`).
2. **Sperm-Whale Folded-IPI Coherent Reflection (*Norris & Harvey 1972*; *Møhl, Wahlberg, Madsen, Heerfordt & Lund, JASA 2003*):** Delay-and-adds echoes separated by exact internal reflection / repetition period $\tau$ (spermaceti IPI `3.6 ms`, stridulation period `68 ms`, glottal pitch period `7.81 ms`), so phase-locked structure grows coherently as $\sum w_k$ while broadband noise grows only as $\sqrt{\sum w_k^2}$.
3. **Robert H. Dicke (1946) Lock-In Radiometer Reference (*Rev. Sci. Instrum.* 17, 268):** Continuously subtracts an orthogonal off-fovea ambient noise reference channel, ensuring pure unfolded white noise triggers near-zero output instead of hallucinated artifacts.

## S=0 Verification Summary (`DFI-T1..DFI-T5`, deterministic `seed=20261222`)

- **`DFI-T1` (Buried Sperm Whale Multipulse Click in `-12 dB` Noise):** Noisy `-11.98 dB` (`r=0.244`) $\to$ Linear Clipped `-15.92 dB` (`r=0.158`, distortion `0.975`) $\to$ Universal Gate `-4.93 dB` (`r=0.493`) $\to$ **Dicke + Folded-IPI (`3.6 ms`): `+2.48 dB` (`+14.5 dB` SNR gain, `r = 0.799`, distortion `0.975 -> 0.361`)**.
- **`DFI-T2` (Buried *Myrmica* Queen in `-12 dB` Soil Noise + Local vs Foreign Band Control):** Local Queen Fovea (`816 Hz`) lifts `-12.05 dB` $\to$ **`+9.23 dB` (`+21.3 dB` gain, `r = 0.945`, `9x` less distortion `0.107`)**, whereas applying a mismatched Worker band (`1,930 Hz`) collapses `-17.8 dB` to `-8.56 dB` (`r = 0.350`) — proving **generality is the local-chart procedure, not a universal monolithic filter**.
- **`DFI-T3` (Buried Consented-Voice Formant Glide in `-10 dB` Noise):** Lifts `-10.03 dB` $\to$ **`+5.13 dB` (`r = 0.875`)**, beating both clipped linear boost (`-11.86 dB`) and universal broadband gating (`+3.35 dB`).
- **`DFI-T4` (`Toggle-OFF = 0.0`):** `max_abs_diff = 0.0` bit-exact passthrough at `strength = 0.0`.
- **`DFI-T5` (Pure White Noise Negative Control):** Suppresses **`99.25%`** of pure unfolded white-noise RMS (`output_rms_ratio = 0.0075`, zero hallucinated spikes).

## Prior Art Credit & Honest `S=0` Scope Boundary (Oracle Chart vs Blind Real Ocean)

**This repository does not claim to invent matched filtering or marine IPI processing.** Every underlying component has deep, established prior art that must be credited directly:
- **Marine Bioacoustics & Passive Acoustic Monitoring (PAM):** **Valerio Teloni**, **Walter M. X. Zimmer**, **Peter T. Madsen**, **Mark Johnson**, **Marie-Sophie Beslin**, **Eva-Marie Nosal**, and **Brian Miller** (and the open-source **`PAMGuard`** Sperm Whale IPI plugin) have used autocorrelation, ensemble cepstrum averaging, and matched filters on sperm whale IPI (`3–6 ms`) for over two decades to recover faint clicks from ocean noise and estimate whale body length.
- **Classical Signal Processing & Physics:** Narrowband matched filtering + delay-and-add coherent echo stacking is classical **North (1943)** matched-filter theory; off-band reference subtraction is **Robert H. Dicke's (1946)** lock-in radiometer (*Rev. Sci. Instrum.* 17, 268).

**Crucial Honest Caveat on the `+14.5` to `+21.3 dB` Gains:**
1. **Known Local Chart (Oracle) in Stationary White Noise:** In `DFI-T1..T3`, the extractor was *given* the target's true local chart `(fovea_hz, ipi_lag)` in advance and evaluated against synthetic stationary Gaussian white noise. Under Shannon/North narrowband math, projecting a `~160–600 Hz` signal out of a `22,050 Hz` Nyquist band provides `~16–21 dB` theoretical headroom *precisely because the local chart is known* (confirmed by the `-17.8 dB` collapse on the mismatched `1,930 Hz` Worker-band negative control in `DFI-T2`).
2. **What Real Ocean Hydrophones Add (Open Next Test):** Real ocean recordings contain strongly colored low-frequency shipping noise, snapping shrimp transients, and off-axis IPI smearing, and require **blind** estimation of `(fovea_hz, ipi_lag)` via cepstrum/autocorrelation before locking on. Blind evaluation on real open-access hydrophone recordings (e.g. Watkins Marine Mammal Sound Database / NOAA) against PAMGuard-style bandpass + Wiener baselines remains an explicit **open next validation step**, not yet claimed here.
3. **What This Workbench *Does* Prove:** (i) Bridging detection-oriented IPI methods with Dicke (1946) off-band radiometer gating yields low-distortion audible waveform reconstruction with zero pure-noise hallucination (`99.25%` suppression) and bit-exact `Toggle-OFF = 0.0`; and (ii) it provides a concrete, audible demonstration of the **Theorem of Generality, Not Universality**—universal broadband gating forfeits `7–8 dB` on buried clicks, while one general local-chart procedure transfers cleanly across whales, ants, and human speech once locked locally.

## Reproduce Offline

```bash
python3 -B -W error scripts/verify_dicke_denoiser.py --strict-sums
python3 -B scripts/verify_dicke_denoiser.py --recompute
```

*Scope:* `certifies_zero_unknowns = false`. Reinforces the **Theorem of Generality, Not Universality** (linked to `Atlas3DSS/bio-diphthong-local-chart` and `Atlas3DSS/unlv-masters-thesis`).
