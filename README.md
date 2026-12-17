# Independent Reproduction & Mathematical Audit of Enhanced Diffusion Sampling (arXiv:2602.16634v2)

Independent NumPy/SciPy reproduction and critical audit of:
> **Enhanced Diffusion Sampling: Efficient Rare Event Sampling and Free Energy Calculation with Diffusion Models**  
> Yu Xie, Ludwig Winkler, Lixin Sun, ..., Cecilia Clementi, Christopher M. Bishop, Frank Noé (*Microsoft Research AI for Science*, arXiv:2602.16634v2)

## Key Verification Findings

1. **Core Claims Verified (Genuine & Reproducible)**
   - **Fig. 1 (Linear Tilt + Direct Reweighting, Eqs. 8–13 & 18)**: Across $\Delta G \in [-2, -14]\ k_B T$, unbiased sampling requires exponentially growing sample counts ($30 \to >10^6$), whereas FKC-steered sampling converges in **$10 \sim 300$ samples** with accurate $\Delta G$ estimates.
   - **Fig. 2 (2D Hidden Off-Path Metastable State — UmbrellaDiff vs MD)**: On a 3-state 2D potential ($\Delta G_{\text{exact}} = -1.099\ k_B T$), traditional Langevin MD umbrella sampling gets kinetically trapped ($\Delta G = -0.215\ k_B T$, 0.1% hidden-state hits), while **UmbrellaDiff + Weighted MBAR** cleanly samples the off-path state (36.4% hits) and recovers **$\Delta G = -1.137\ k_B T$**.
   - **Fig. 3 (MetaDiff on $\Delta G = -13.8\ k_B T$ Double-Well)**: Unbiased diffusion sees 0/4000 rare-state samples ($p \approx 10^{-6}$), while batchwise well-tempered **MetaDiff + online MBAR** discovers the rare basin and reconstructs the PMF within 4,000 total samples.

2. **Critical Mathematical & Practical Audit Findings**
   - **Sign Typo in Eq. (9) of `2602.16634v2`**: For target biased marginals $q_t(x) \propto p_t(x)e^{-b_t(x)}$, the exact Feynman-Kac / Fokker-Planck derivation requires control drift $-\frac{\tilde{\sigma}_t^2}{2}\nabla b_t(x_t)$ (**minus** sign) so that $\Delta b_t$ cancels and Eq. (11) holds. The paper printed `+` in Eq. (9) (a sign slip from reward $r_t = -b_t$). Numerically on a harmonic umbrella ($E_q[x]_{\text{exact}} = +2.0000$): corrected `-` gives `+1.9923`, literal `+` gives biased `+1.7860`.
   - **Unspoken Sensitivity to Schedule $\lambda(t)$**: The interpolation schedule $b_t(x) = \lambda(t)b(x)$ must ramp up *before* the diffusion mode-bifurcation time; a late ramp (e.g., $\lambda(t) = t^2$) fails on extreme rare states ($\Delta G \le -10\ k_B T$), whereas an early bifurcation-aware ramp converges reliably.
   - **Model Mismatch Limitation (Audit 4)**: Standard EDS reweights back to the *pretrained diffusion distribution* $p_\theta(x)$, not the true physical potential $e^{-\beta U(x)}$. When $p_\theta$ has a $3\ k_B T$ bias ($\Delta G_{\text{model}} = -5.0$ vs $\Delta G_{\text{phys}} = -8.0$), EDS faithfully reproduces the wrong value (`-4.89 kBT`), whereas **Dual Calibration** (bias removal + physical energy reweighting) recovers `-7.89 kBT`.

## Reproduced Figures

### Fig. 1 Reproduction (Linear Tilt + Direct Reweighting)
![Fig 1 Reproduction](repro_fig1.png)

### Fig. 2 Reproduction (UmbrellaDiff vs Traditional Langevin MD)
![Fig 2 Reproduction](repro_fig2.png)

### Fig. 3 Reproduction (MetaDiff on $\Delta G = -13.8\ k_B T$)
![Fig 3 Reproduction](repro_fig3.png)

## Quickstart

```bash
pip install numpy scipy matplotlib
python reproduce_eds.py
```
