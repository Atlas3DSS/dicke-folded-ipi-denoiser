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

- **`DFI-T1` (Buried Sperm Whale Multipulse Click in `-12 dB` Noise):** Noisy `-11.98 dB` (`r=0.244`) $\to$ Linear Clipped `-15.92 dB` (`r=0.158`, distortion `0.975`) $\to$ Universal Gate `-4.93 dB` (`r=0.493`) $\to$ **Dicke + Folded-IPI (`3.6 ms`): `+2.45+ dB` (`+14 dB` SNR gain, `r >= 0.80`, distortion cut >2.5x)**.
- **`DFI-T2` (Buried *Myrmica* Queen in `-12 dB` Soil Noise + Local vs Foreign Band Control):** Local Queen Fovea (`816 Hz`) lifts `-12.05 dB` $\to$ **`+9+ dB` (`+21 dB` gain, `r ~ 0.95`, `~9x` less distortion)**, whereas applying a mismatched Worker band (`1,930 Hz`) collapses back to `-7.5 dB` — proving **generality is the local-chart procedure, not a universal monolithic filter**.
- **`DFI-T3` (Buried Consented-Voice Formant Glide in `-10 dB` Noise):** Lifts `-10.03 dB` $\to$ **`+6 dB` (`r ~ 0.90`)**, beating both clipped linear boost (`-11.86 dB`) and universal broadband gating (`+3.35 dB`).
- **`DFI-T4` (`Toggle-OFF = 0.0`):** `max_abs_diff = 0.0` bit-exact passthrough at `strength = 0.0`.
- **`DFI-T5` (Pure White Noise Negative Control):** Suppresses **`>99%`** of pure unfolded white-noise RMS with zero hallucinated spikes.

## Reproduce Offline

```bash
python3 -B -W error scripts/verify_dicke_denoiser.py --strict-sums
python3 -B scripts/verify_dicke_denoiser.py --recompute
```

*Scope:* `certifies_zero_unknowns = false`. Reinforces the **Theorem of Generality, Not Universality** (linked to `Atlas3DSS/bio-diphthong-local-chart` and `Atlas3DSS/unlv-masters-thesis`).
