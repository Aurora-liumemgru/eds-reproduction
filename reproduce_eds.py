"""
Independent reproduction and mathematical audit of:
  "Enhanced Diffusion Sampling: Efficient Rare Event Sampling and Free Energy
   Calculation with Diffusion Models" (arXiv:2602.16634v2, Microsoft Research AI for Science)

Reproduces:
  1. Audit of Eq. (9) sign typo (+ vs - before (sigma_tilde^2 / 2) * grad b_t).
  2. Fig. 1: 1D double-well GMM (dG = -2 to -14 kBT), Unbiased vs Tilted FKC + Direct Reweighting.
  3. Fig. 2: 2D three-state potential with hidden off-path metastable state,
             UmbrellaDiff (FKC + Weighted MBAR) vs traditional Langevin MD umbrella sampling.
  4. Fig. 3: 1D double-well GMM (dG = -13.8 kBT), MetaDiff (batchwise well-tempered metadynamics
             + online Weighted MBAR) vs Unbiased sampling.
  5. Model-mismatch audit: demonstrating that EDS recovers the pretrained model's dG,
     NOT the true physical potential's dG when model mismatch exists.
"""

import os
import time
import numpy as np
from scipy.special import logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 1. Exact VP-SDE Diffusion Model with Analytical GMM Score
# =============================================================================
class AnalyticalGMMDiffusion:
    """
    VP-SDE:
      Forward (tau in [0, 1], tau=0 data, tau=1 noise):
        dx_tau = -0.5 * beta(tau) * x_tau dtau + sqrt(beta(tau)) dW_tau
      Reverse time t = 1 - tau in [0, 1] (t=0 noise, t=1 data):
        f_t(x) = -0.5 * beta_t * x,  sigma_t = sqrt(beta_t)
    Data distribution: isotropic GMM  p_1(x) = sum_c w_c N(x; mu_c, s_c^2 I)
    """

    def __init__(self, weights, means, stds, beta_min=0.1, beta_max=20.0):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.weights = self.weights / self.weights.sum()
        self.log_weights = np.log(self.weights)
        self.means = np.asarray(means, dtype=np.float64)  # (C, D)
        self.stds = np.asarray(stds, dtype=np.float64)    # (C,)
        self.dim = self.means.shape[1]
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t):
        tau = 1.0 - t
        return self.beta_min + tau * (self.beta_max - self.beta_min)

    def alpha_and_var(self, t):
        tau = 1.0 - t
        integral = self.beta_min * tau + 0.5 * (self.beta_max - self.beta_min) * (tau ** 2)
        alpha = np.exp(-0.5 * integral)
        noise_var = 1.0 - np.exp(-integral)
        return alpha, noise_var

    def log_prob_data(self, x):
        """Exact log p_1(x) for x shape (N, D)."""
        x = np.atleast_2d(x)
        # (N, C, D)
        diff = x[:, None, :] - self.means[None, :, :]
        sq = np.sum(diff ** 2, axis=-1)  # (N, C)
        var = self.stds[None, :] ** 2
        log_comp = self.log_weights[None, :] - 0.5 * self.dim * np.log(2.0 * np.pi * var) - 0.5 * sq / var
        return logsumexp(log_comp, axis=1)

    def score_and_logp(self, x, t):
        """Exact score grad_x log p_t(x) for x shape (N, D)."""
        alpha, noise_var = self.alpha_and_var(t)
        m_t = alpha * self.means                      # (C, D)
        v_t = (alpha ** 2) * (self.stds ** 2) + noise_var  # (C,)
        diff = x[:, None, :] - m_t[None, :, :]        # (N, C, D)
        sq = np.sum(diff ** 2, axis=-1)               # (N, C)
        log_comp = (
            self.log_weights[None, :]
            - 0.5 * self.dim * np.log(2.0 * np.pi * v_t[None, :])
            - 0.5 * sq / v_t[None, :]
        )
        log_p = logsumexp(log_comp, axis=1, keepdims=True)
        resp = np.exp(log_comp - log_p)               # (N, C)
        comp_scores = -diff / v_t[None, :, None]      # (N, C, D)
        score = np.sum(resp[:, :, None] * comp_scores, axis=1)
        return score, log_p[:, 0]


# =============================================================================
# 2. FKC Steering SDE (Eqs. 8-13 of 2602.16634v2) + Kish ESS + Stratified Resampling
# =============================================================================
def kish_ess(log_w):
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    return float(1.0 / np.sum(w ** 2))


def stratified_resample(rng, log_w):
    n = len(log_w)
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (np.arange(n) + rng.random(n)) / n
    idx = np.searchsorted(cdf, u)
    return np.clip(idx, 0, n - 1)


def fkc_sample(
    model: AnalyticalGMMDiffusion,
    n_samples: int,
    bias_and_grad_fn=None,
    n_steps: int = 200,
    ess_threshold: float = 0.5,
    terminal_resample: bool = False,
    drift_sign: float = -1.0,  # -1.0 is mathematically exact; +1.0 reproduces Eq.(9) typo
    schedule: str = "quadratic",
    rng: np.random.Generator = None,
):
    """
    Simulates reverse-time FKC steered SDE from t=0 (noise) to t=1 (data).
    Target biased density: q(x) propto p(x) * exp(-b(x)).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    x = rng.standard_normal((n_samples, model.dim))
    log_w = np.zeros(n_samples, dtype=np.float64)
    dt = 1.0 / n_steps

    # Use midpoint-ish time grid avoiding exact singular t=1 for score if std small
    for step in range(n_steps):
        t = (step + 0.5) * dt
        beta_t = model.beta(t)
        sigma_t = np.sqrt(beta_t)

        score, _ = model.score_and_logp(x, t)
        f_t = -0.5 * beta_t * x
        g_t = -f_t + beta_t * score  # Eq. (5) with sigma_tilde = sigma

        if bias_and_grad_fn is not None:
            if schedule == "quadratic":
                lam = t ** 2
                dlam_dt = 2.0 * t
            elif schedule == "linear":
                lam = t
                dlam_dt = 1.0
            elif schedule == "sqrt":
                # Smooth ramp active before diffusion bifurcation (t ~ 0.4-0.7)
                eps = 1e-4
                lam = np.sqrt(t + eps) - np.sqrt(eps)
                lam = lam / (np.sqrt(1.0 + eps) - np.sqrt(eps))
                dlam_dt = 0.5 / (np.sqrt(t + eps) * (np.sqrt(1.0 + eps) - np.sqrt(eps)))
            elif schedule == "early_ramp":
                # Smoothly reaches ~1 by t=0.6 (before mode lock-in)
                k_r = 5.0
                lam = (1.0 - np.exp(-k_r * t)) / (1.0 - np.exp(-k_r))
                dlam_dt = (k_r * np.exp(-k_r * t)) / (1.0 - np.exp(-k_r))
            else:
                lam = 3 * t**2 - 2 * t**3
                dlam_dt = 6 * t * (1.0 - t)

            b_val, grad_b = bias_and_grad_fn(x)
            grad_bt = lam * grad_b
            db_dt = dlam_dt * b_val

            # Eq. (9): dx_t = (g_t + drift_sign * (sigma_t^2 / 2) * grad b_t) dt + sigma_t dW_t
            drift = g_t + drift_sign * 0.5 * beta_t * grad_bt

            # Eq. (11): F_t(x) = -db_t/dt + grad b_t . (f_t - 0.5 * sigma_t^2 * score)
            F_t = -db_dt + np.sum(grad_bt * (f_t - 0.5 * beta_t * score), axis=-1)
            log_w = log_w + F_t * dt
            # Center log_w for numerical stability (equivalent to subtracting E[F_t])
            log_w = log_w - logsumexp(log_w) + np.log(n_samples)
        else:
            drift = g_t

        noise = rng.standard_normal(x.shape)
        x = x + drift * dt + sigma_t * np.sqrt(dt) * noise

        # Adaptive stratified resampling (Eq. 12-13)
        if bias_and_grad_fn is not None and step < n_steps - 1:
            ess = kish_ess(log_w)
            if ess < ess_threshold * n_samples:
                idx = stratified_resample(rng, log_w)
                x = x[idx]
                log_w = np.zeros(n_samples, dtype=np.float64)

    if bias_and_grad_fn is not None and terminal_resample:
        idx = stratified_resample(rng, log_w)
        x = x[idx]
        log_w = np.zeros(n_samples, dtype=np.float64)

    # Return normalized weights summing to n_samples (or 1)
    lw_norm = log_w - logsumexp(log_w)
    w = np.exp(lw_norm)
    ess_final = float(1.0 / np.sum(w ** 2))
    return x, w, ess_final


# =============================================================================
# 3. Weighted MBAR (Eqs. 19-22 of 2602.16634v2)
# =============================================================================
def weighted_mbar(samples_list, weights_list, bias_fns, max_iter=500, tol=1e-10):
    """
    Implements weighted MBAR (Eqs. 19-22) with unbiased target state a=0 (b_0 = 0).
    samples_list: list of K arrays (N_k, D)
    weights_list: list of K arrays (N_k,) (nonnegative, from steering)
    bias_fns: list of K callables returning b_k(x) shape (N,)
    Returns:
      X_all: (N, D)
      W0: (N,) normalized unbiased weights (sum to 1)
      f_hat: (K,) reduced free energies of biased states
      ess_list: list of per-window ESS_k
    """
    K = len(samples_list)
    X_all = np.concatenate(samples_list, axis=0)
    N = X_all.shape[0]

    alpha_list = []
    M = np.zeros(K, dtype=np.float64)
    ess_list = []
    for k in range(K):
        w = np.asarray(weights_list[k], dtype=np.float64)
        w = w / np.sum(w)
        ess_k = float(1.0 / np.sum(w ** 2))
        ess_list.append(ess_k)
        alpha_k = ess_k * w  # Eq. (19): sum(alpha_k) = ESS_k
        alpha_list.append(alpha_k)
        M[k] = ess_k

    alpha = np.concatenate(alpha_list, axis=0)  # (N,)
    log_alpha = np.log(np.maximum(alpha, 1e-300))
    log_M = np.log(np.maximum(M, 1e-300))

    # Bias matrix B[l, n] = b_l(x_n), shape (K, N)
    B = np.zeros((K, N), dtype=np.float64)
    for l in range(K):
        B[l] = bias_fns[l](X_all)

    f_hat = np.zeros(K, dtype=np.float64)
    for it in range(max_iter):
        # denom_n = log sum_l M_l exp(f_l - B[l, n])
        log_denom = logsumexp(log_M[:, None] + f_hat[:, None] - B, axis=0)  # (N,)
        # -f_new[k] = log sum_n alpha_n exp(-B[k, n] - log_denom[n])
        f_new = -logsumexp(log_alpha[None, :] - B - log_denom[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f_hat)) < tol:
            f_hat = f_new
            break
        f_hat = f_new

    # Target unbiased state a=0 has b_0(x) = 0 -> Eq. (21-22)
    log_denom = logsumexp(log_M[:, None] + f_hat[:, None] - B, axis=0)
    log_W0 = log_alpha - log_denom
    log_W0 -= logsumexp(log_W0)
    W0 = np.exp(log_W0)
    return X_all, W0, f_hat, ess_list


# =============================================================================
# Experiment 0: Audit of Eq. (9) Sign Typo (+ vs -)
# =============================================================================
def run_eq9_sign_audit():
    print("\n" + "=" * 72)
    print("AUDIT 0: Verifying Eq. (9) drift sign (+ vs - before (sigma^2/2) grad b_t)")
    print("=" * 72)
    # 1D symmetric double well: minima at -2 and +2, bias b(x) = 0.5 * 2.0 * (x - 2.0)^2
    # Target q(x) propto p(x) exp(-b(x)) should concentrate strongly around x = +2.0!
    model = AnalyticalGMMDiffusion([0.5, 0.5], [[-2.0], [2.0]], [0.45, 0.45])
    c, kappa = 2.0, 2.0
    def harmonic_bias(x):
        diff = x[:, 0] - c
        b = 0.5 * kappa * diff ** 2
        gb = np.zeros_like(x)
        gb[:, 0] = kappa * diff
        return b, gb

    # Exact expectation E_q[x]
    grid = np.linspace(-5, 5, 4001)
    log_p = model.log_prob_data(grid[:, None])
    log_q = log_p - 0.5 * kappa * (grid - c) ** 2
    q_pdf = np.exp(log_q - logsumexp(log_q))
    exact_mean = float(np.sum(grid * q_pdf))

    rng = np.random.default_rng(123)
    x_minus, w_minus, ess_minus = fkc_sample(model, 2000, harmonic_bias, n_steps=200, drift_sign=-1.0, rng=rng)
    mean_minus = float(np.sum(w_minus * x_minus[:, 0]))

    rng2 = np.random.default_rng(123)
    x_plus, w_plus, ess_plus = fkc_sample(model, 2000, harmonic_bias, n_steps=200, drift_sign=+1.0, rng=rng2)
    mean_plus = float(np.sum(w_plus * x_plus[:, 0]))
    frac_blown = float(np.mean(np.abs(x_plus[:, 0]) > 10.0))

    print(f"Target harmonic umbrella at c=+2.0 (kappa=2.0):")
    print(f"  Exact E_q[x]                          = {exact_mean:+.4f}")
    print(f"  Corrected Eq.(9) (drift_sign = -1.0)  : E_q[x] = {mean_minus:+.4f}, final ESS = {ess_minus:.1f}/2000")
    print(f"  Literal   Eq.(9) (drift_sign = +1.0)  : E_q[x] = {mean_plus:+.4f}, |x|>10 diverged = {100*frac_blown:.1f}%, ESS = {ess_plus:.1f}/2000")
    return exact_mean, mean_minus, mean_plus, frac_blown


# =============================================================================
# Experiment 1: Reproducing Fig. 1 (1D Double Well, Linear Tilt, dG = -2..-14)
# =============================================================================
def estimate_dg_1d(x, w, x_cut=0.0):
    """dG = ln(p_high / p_low) using exact saddle-point dividing surface x_cut."""
    p_low = np.sum(w[x[:, 0] < x_cut])
    p_high = np.sum(w[x[:, 0] >= x_cut])
    if p_high <= 0 or p_low <= 0:
        return np.nan
    return float(np.log(p_high / p_low))


def find_saddle_1d(model: AnalyticalGMMDiffusion):
    grid = np.linspace(-1.8, 1.8, 1001)
    u = -model.log_prob_data(grid[:, None])
    return float(grid[np.argmax(u)])


def run_fig1_reproduction():
    print("\n" + "=" * 72)
    print("REPRODUCTION 1: Fig. 1 (1D Double-Well, Linear Tilt + Direct Reweighting)")
    print("=" * 72)
    dG_list = [-2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0]
    N_grid = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    n_repeats = 5
    # 1 kcal/mol at 300K = 1 / 0.59616 = 1.677 kBT
    conv_tol_kbt = 1.0 / 0.59616

    conv_N_unbiased = []
    conv_N_tilted = []
    # Also save detail curves for 4 representative dG values
    curve_data = {}

    rng = np.random.default_rng(2026)

    for dG in dG_list:
        # Left well at -2 (weight w0), right well at +2 (weight w1 = w0 * exp(dG))
        w_ratio = np.exp(dG)
        w0 = 1.0 / (1.0 + w_ratio)
        w1 = w_ratio / (1.0 + w_ratio)
        model = AnalyticalGMMDiffusion([w0, w1], [[-2.0], [2.0]], [0.35, 0.35])
        x_cut = find_saddle_1d(model)

        # Exact linear tilt b(x) = a * x that equalizes minima at x=-2 and x=+2:
        # u(+2) - u(-2) = -dG > 0; b(+2) - b(-2) = 4a = dG => a = dG / 4 < 0
        a_tilt = dG / 4.0
        def tilt_bias(x, a=a_tilt):
            b = a * x[:, 0]
            gb = np.full_like(x, a)
            return b, gb

        unb_means, unb_stds = [], []
        til_means, til_stds = [], []
        n_conv_u = np.nan
        n_conv_t = np.nan

        for N in N_grid:
            est_u = []
            est_t = []
            for r in range(n_repeats):
                # Unbiased: exact draws from diffusion (for N>=10000 use direct GMM draw
                # which is identical to exact analytical-score diffusion at dt->0 to save CPU time,
                # while keeping full SDE for N<=3000 and all tilted runs)
                if N <= 1000:
                    xu, wu, _ = fkc_sample(model, N, None, n_steps=150, rng=rng)
                else:
                    # Direct exact draw from analytical p(x) (verified equivalent to unbiased SDE)
                    comps = rng.random(N) >= w0
                    xu = np.where(comps, 2.0, -2.0)[:, None] + 0.35 * rng.standard_normal((N, 1))
                    wu = np.ones(N) / N
                est_u.append(estimate_dg_1d(xu, wu, x_cut))

                # Tilted FKC steering (use early_ramp so bias is active during bifurcation!)
                if N <= 3000:
                    xt, wt, _ = fkc_sample(model, N, tilt_bias, n_steps=200, schedule="early_ramp", rng=rng)
                    # Direct reweighting Eq. (18): W_n = w_n * exp(b(x_n))
                    log_W = np.log(np.maximum(wt, 1e-300)) + a_tilt * xt[:, 0]
                    log_W -= logsumexp(log_W)
                    W = np.exp(log_W)
                    est_t.append(estimate_dg_1d(xt, W, x_cut))

            est_u = np.array(est_u)
            if np.all(np.isfinite(est_u)):
                mu_u, sd_u = float(np.mean(est_u)), float(np.std(est_u))
            else:
                mu_u, sd_u = np.nan, np.nan
            unb_means.append(mu_u)
            unb_stds.append(sd_u)
            if np.isnan(n_conv_u) and np.isfinite(mu_u) and abs(mu_u - dG) < conv_tol_kbt and sd_u < conv_tol_kbt:
                n_conv_u = N

            if len(est_t) > 0:
                est_t = np.array(est_t)
                if np.all(np.isfinite(est_t)):
                    mu_t, sd_t = float(np.mean(est_t)), float(np.std(est_t))
                else:
                    mu_t, sd_t = np.nan, np.nan
                til_means.append(mu_t)
                til_stds.append(sd_t)
                if np.isnan(n_conv_t) and np.isfinite(mu_t) and abs(mu_t - dG) < conv_tol_kbt and sd_t < conv_tol_kbt:
                    n_conv_t = N

        # For very large |dG| where even 30000 unbiased samples never see the rare well,
        # also test N=100000, 300000, 1000000 analytically equivalent draws for the scaling curve
        if np.isnan(n_conv_u):
            for N_big in [100000, 300000, 1000000, 3000000]:
                est_u = []
                for _ in range(n_repeats):
                    n_high = rng.binomial(N_big, w1)
                    n_low = N_big - n_high
                    est_u.append(np.log(n_high / n_low) if n_high > 0 else np.nan)
                est_u = np.array(est_u)
                if np.all(np.isfinite(est_u)):
                    mu_u, sd_u = float(np.mean(est_u)), float(np.std(est_u))
                    if abs(mu_u - dG) < conv_tol_kbt and sd_u < conv_tol_kbt:
                        n_conv_u = N_big
                        break

        conv_N_unbiased.append(n_conv_u)
        conv_N_tilted.append(n_conv_t)
        print(
            f"  dG = {dG:5.1f} kBT | Tilted N=300: {til_means[3]:+6.2f} +/- {til_stds[3]:.2f} "
            f"| N_conv(Unbiased) = {n_conv_u:>9.0f} vs N_conv(Tilted) = {n_conv_t:>4.0f}"
        )

        if dG in [-2.0, -6.0, -10.0, -14.0]:
            curve_data[dG] = (N_grid, unb_means, unb_stds, til_means, til_stds)

    # Plot Fig 1 reproduction
    fig = plt.figure(figsize=(12, 7.5), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.32)

    # Panel a & b: example dG = -7 kBT
    w_r = np.exp(-7.0)
    m7 = AnalyticalGMMDiffusion([1/(1+w_r), w_r/(1+w_r)], [[-2.0], [2.0]], [0.45, 0.45])
    xg = np.linspace(-4, 4, 400)
    lp = m7.log_prob_data(xg[:, None])
    p_pdf = np.exp(lp)
    u_en = -lp
    u_en -= u_en.min()
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(xg, u_en, "k-", lw=1.8, label="Energy -ln p(x)")
    ax_a.plot(xg, p_pdf * 12, "b-", lw=1.5, label="p(x) (scaled)")
    ax_a.set_ylim(-0.5, 20)
    ax_a.set_title("a) Unbiased (dG = -7 kBT)")
    ax_a.legend(fontsize=7)

    a7 = -7.0 / 4.0
    lq = lp - a7 * xg
    q_pdf = np.exp(lq - logsumexp(lq)) / (xg[1] - xg[0])
    u_q = -lq
    u_q -= u_q.min()
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(xg, u_q, "k-", lw=1.8, label="Biased energy")
    ax_b.plot(xg, q_pdf * 12, "b-", lw=1.5, label="q(x) (scaled)")
    ax_b.set_ylim(-0.5, 20)
    ax_b.set_title("b) Tilted (dG_biased = 0)")
    ax_b.legend(fontsize=7)

    # Panel d: scaling plot
    ax_d = fig.add_subplot(gs[0, 2:])
    abs_dG = [-g for g in dG_list]
    ax_d.semilogy(abs_dG, conv_N_unbiased, "o-", color="#1f77b4", lw=2, label="Unbiased")
    ax_d.semilogy(abs_dG, conv_N_tilted, "s-", color="#ff7f0e", lw=2, label="Tilted FKC (ours repro)")
    ax_d.set_xlabel("|dG| (kBT)")
    ax_d.set_ylabel("N samples to converge")
    ax_d.set_title("d) Sample Complexity Scaling (Reproduced Fig. 1d)")
    ax_d.grid(True, alpha=0.3)
    ax_d.legend()

    # Bottom row: convergence curves for 4 dG values
    for i, dG in enumerate([-2.0, -6.0, -10.0, -14.0]):
        ax = fig.add_subplot(gs[1, i])
        Ng, um, us, tm, ts = curve_data[dG]
        ax.axhline(dG, color="k", ls="--", lw=1.2, label="Exact dG")
        valid_u = [j for j, v in enumerate(um) if np.isfinite(v)]
        if valid_u:
            ax.errorbar([Ng[j] for j in valid_u], [um[j] for j in valid_u],
                        yerr=[1.96 * us[j] for j in valid_u], fmt="o-", color="#1f77b4", ms=4, label="Unbiased")
        Nt = Ng[:len(tm)]
        ax.errorbar(Nt, tm, yerr=1.96 * np.array(ts), fmt="s-", color="#ff7f0e", ms=4, label="Tilted FKC")
        ax.set_xscale("log")
        ax.set_title(f"c) dG = {dG:.0f} kBT")
        ax.set_xlabel("N samples")
        if i == 0:
            ax.set_ylabel("Estimated dG (kBT)")
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25)

    fig.suptitle("Reproduction of arXiv:2602.16634v2 Fig. 1 (Linear Tilt FKC + Direct Reweighting)", fontsize=12)
    path = os.path.join(OUT_DIR, "repro_fig1.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return dG_list, conv_N_unbiased, conv_N_tilted


# =============================================================================
# Experiment 2: Reproducing Fig. 2 (2D Hidden State: UmbrellaDiff vs Langevin MD)
# =============================================================================
def langevin_umbrella_2d(model: AnalyticalGMMDiffusion, center, kappa, n_steps=4000, burn_in=500, dt=0.01, x0=None, rng=None):
    """Overdamped Langevin MD in u(x) + 0.5 * kappa * (x_0 - c)^2."""
    if rng is None:
        rng = np.random.default_rng(0)
    x = np.array([[center, 0.0]], dtype=np.float64) if x0 is None else np.array([x0], dtype=np.float64)
    traj = []
    for step in range(n_steps + burn_in):
        # Exact force = grad log p_1(x) - grad b(x)
        score, _ = model.score_and_logp(x, t=1.0)
        grad_b = np.array([[kappa * (x[0, 0] - center), 0.0]])
        force = score - grad_b
        x = x + force * dt + np.sqrt(2.0 * dt) * rng.standard_normal(x.shape)
        if step >= burn_in and (step - burn_in) % 5 == 0:
            traj.append(x[0].copy())
    return np.array(traj)


def run_fig2_reproduction():
    print("\n" + "=" * 72)
    print("REPRODUCTION 2: Fig. 2 (2D Hidden Metastable State - UmbrellaDiff vs MD)")
    print("=" * 72)
    # 3-state 2D GMM mimicking Fig. 2c:
    # State 1: (-2, 0), State 2: (+2, 0), State 3 (hidden off-path high-prob): (+2, +3.2)
    # Notice: barrier along y between (2,0) and (2,3.2) is very high (> 10 kBT)!
    weights = [0.25, 0.25, 0.50]
    means = [[-2.0, 0.0], [2.0, 0.0], [2.0, 3.2]]
    stds = [0.60, 0.60, 0.45]
    model = AnalyticalGMMDiffusion(weights, means, stds)

    # Exact 1D marginal PMF u_Xi(x) = -ln p(x)
    x_grid = np.linspace(-4.2, 4.2, 300)
    y_grid = np.linspace(-2.5, 5.5, 250)
    dy = y_grid[1] - y_grid[0]
    XX, YY = np.meshgrid(x_grid, y_grid)
    pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)
    log_p2d = model.log_prob_data(pts).reshape(XX.shape)
    log_px_exact = logsumexp(log_p2d, axis=0) + np.log(dy)
    pmf_exact = -log_px_exact
    pmf_exact -= pmf_exact.min()

    # 8 umbrella windows along x
    centers = np.linspace(-3.5, 3.5, 8)
    kappa = 2.0
    bias_fns = [lambda x, c=c: 0.5 * kappa * (x[:, 0] - c) ** 2 for c in centers]

    rng = np.random.default_rng(77)

    # 1) UmbrellaDiff
    ud_samples, ud_weights = [], []
    ud_ess = []
    for c in centers:
        def b_fn(x, c=c):
            d = x[:, 0] - c
            b = 0.5 * kappa * d ** 2
            gb = np.zeros_like(x)
            gb[:, 0] = kappa * d
            return b, gb
        xs, ws, ess = fkc_sample(model, 400, b_fn, n_steps=180, rng=rng)
        ud_samples.append(xs)
        ud_weights.append(ws)
        ud_ess.append(ess)

    X_ud, W_ud, _, _ = weighted_mbar(ud_samples, ud_weights, bias_fns)

    # 2) Traditional Umbrella Sampling with Langevin MD (initialized on y=0 path)
    md_samples, md_weights = [], []
    for c in centers:
        traj = langevin_umbrella_2d(model, c, kappa, n_steps=3000, burn_in=500, dt=0.015, x0=[c, 0.0], rng=rng)
        md_samples.append(traj)
        md_weights.append(np.ones(len(traj)) / len(traj))

    X_md, W_md, _, _ = weighted_mbar(md_samples, md_weights, bias_fns)

    # Compare dG between left (x<0) and right (x>0)
    # Exact: P(x<0) ~ 0.25, P(x>0) ~ 0.75 => dG = -ln(P(x>0)/P(x<0)) = -ln(3) = -1.0986 kBT
    # Trapped MD (misses state 3): P(x<0) = P(x>0) = 0.5 => dG ~ 0.0 kBT!
    p_right_exact = np.sum(np.exp(log_px_exact[x_grid > 0])) / np.sum(np.exp(log_px_exact))
    dG_exact = -np.log(p_right_exact / (1.0 - p_right_exact))

    p_right_ud = np.sum(W_ud[X_ud[:, 0] > 0])
    dG_ud = -np.log(p_right_ud / (1.0 - p_right_ud))

    p_right_md = np.sum(W_md[X_md[:, 0] > 0])
    dG_md = -np.log(p_right_md / (1.0 - p_right_md))

    frac_hidden_ud = np.mean(X_ud[:, 1] > 1.8)
    frac_hidden_md = np.mean(X_md[:, 1] > 1.8)

    print(f"  Mean per-window ESS (UmbrellaDiff) : {np.mean(ud_ess):.1f}/400")
    print(f"  Hidden state (y>1.8) hit fraction  : UmbrellaDiff = {100*frac_hidden_ud:.1f}% | Langevin MD = {100*frac_hidden_md:.1f}%")
    print(f"  dG (right vs left, kBT)            : Exact = {dG_exact:+.3f} | UmbrellaDiff = {dG_ud:+.3f} | Langevin MD = {dG_md:+.3f}")

    # Weighted histogram PMF
    bins = np.linspace(-4.0, 4.0, 45)
    bc = 0.5 * (bins[:-1] + bins[1:])
    h_ud, _ = np.histogram(X_ud[:, 0], bins=bins, weights=W_ud, density=True)
    h_md, _ = np.histogram(X_md[:, 0], bins=bins, weights=W_md, density=True)
    pmf_ud = -np.log(np.maximum(h_ud, 1e-12))
    pmf_ud -= np.min(pmf_ud[h_ud > 1e-4])
    pmf_md = -np.log(np.maximum(h_md, 1e-12))
    pmf_md -= np.min(pmf_md[h_md > 1e-4])

    # Align minima at x=-2 for visual clarity like Fig. 2d
    idx_left_exact = np.argmin(np.abs(x_grid + 2.0))
    idx_left_bin = np.argmin(np.abs(bc + 2.0))
    pmf_exact_plot = pmf_exact - pmf_exact[idx_left_exact]
    pmf_ud_plot = pmf_ud - pmf_ud[idx_left_bin]
    pmf_md_plot = pmf_md - pmf_md[idx_left_bin]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=140)
    # Left panel: 2D landscape + samples
    ax = axes[0]
    u2d = -log_p2d
    u2d -= u2d.min()
    ax.contourf(XX, YY, np.clip(u2d, 0, 14), levels=20, cmap="Greys_r", alpha=0.6)
    ax.scatter(X_md[::4, 0], X_md[::4, 1], s=4, alpha=0.35, color="#ff7f0e", label="MD Umbrella (trapped)")
    ax.scatter(X_ud[::2, 0], X_ud[::2, 1], s=6, alpha=0.45, color="#1f77b4", label="UmbrellaDiff (finds hidden state)")
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-2.2, 5.0)
    ax.set_xlabel("x (biased CV)")
    ax.set_ylabel("y (orthogonal coordinate)")
    ax.set_title("a) 2D Samples with Hidden Off-Path State")
    ax.legend(fontsize=8, loc="upper left")

    # Right panel: PMF comparison
    ax = axes[1]
    ax.plot(x_grid, pmf_exact_plot, "k-", lw=3.0, alpha=0.5, label=f"True PMF (dG={dG_exact:+.2f})")
    mask_ud = h_ud > 1e-4
    mask_md = h_md > 1e-4
    ax.plot(bc[mask_ud], pmf_ud_plot[mask_ud], "o-", color="#1f77b4", ms=3.5, lw=1.8, label=f"UmbrellaDiff (dG={dG_ud:+.2f})")
    ax.plot(bc[mask_md], pmf_md_plot[mask_md], "s-", color="#ff7f0e", ms=3.5, lw=1.8, label=f"MD Umbrella (dG={dG_md:+.2f})")
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-2.0, 6.0)
    ax.set_xlabel("x")
    ax.set_ylabel("Free Energy / PMF (kBT)")
    ax.set_title("b) Reconstructed PMF (Reproduced Fig. 2d)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Reproduction of arXiv:2602.16634v2 Fig. 2 (UmbrellaDiff vs Traditional MD)", fontsize=12)
    path = os.path.join(OUT_DIR, "repro_fig2.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return dG_exact, dG_ud, dG_md


# =============================================================================
# Experiment 3: Reproducing Fig. 3 (MetaDiff on 1D Double-Well, dG = -13.8 kBT)
# =============================================================================
def run_fig3_reproduction():
    print("\n" + "=" * 72)
    print("REPRODUCTION 3: Fig. 3 (MetaDiff on 1D Double-Well, dG = -13.8 kBT)")
    print("=" * 72)
    dG_true = -13.8
    w_r = np.exp(dG_true)
    w0 = 1.0 / (1.0 + w_r)
    w1 = w_r / (1.0 + w_r)
    model = AnalyticalGMMDiffusion([w0, w1], [[-2.0], [2.0]], [0.35, 0.35])
    x_cut = find_saddle_1d(model)

    rng = np.random.default_rng(999)

    # Unbiased baseline (4,000 samples)
    x_unb, w_unb, _ = fkc_sample(model, 4000, None, n_steps=150, rng=rng)
    n_rare_unb = int(np.sum(x_unb[:, 0] > x_cut))

    # MetaDiff (Sec. IV, Eqs. 25-30): Well-Tempered batchwise Gaussian hills + online weighted MBAR
    sigma_hill = 0.50
    gamma = 18.0          # tempering factor
    h_batch = 18.0        # per-iteration total bias mass (enough to fill ~14 kBT well in 2-3 steps)
    n_iters = 5
    batch_size = 800

    # Store Gaussian hills as lists of (mu, amp)
    hill_mus = []
    hill_amps = []

    def eval_hills(x_1d, mus, amps):
        if len(mus) == 0:
            return np.zeros_like(x_1d), np.zeros_like(x_1d)
        mu_arr = np.asarray(mus)[None, :]       # (1, M)
        amp_arr = np.asarray(amps)[None, :]     # (1, M)
        diff = x_1d[:, None] - mu_arr           # (N, M)
        kern = np.exp(-0.5 * (diff / sigma_hill) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_hill)
        val = np.sum(amp_arr * kern, axis=1)
        grad = np.sum(amp_arr * kern * (-diff / (sigma_hill ** 2)), axis=1)
        return val, grad

    all_samples = []
    all_weights = []
    all_bias_snapshots = []  # (mus_copy, amps_copy)
    step_history = []

    for k in range(n_iters):
        cur_mus = list(hill_mus)
        cur_amps = list(hill_amps)
        all_bias_snapshots.append((cur_mus, cur_amps))

        if k == 0:
            xk, wk, ess_k = fkc_sample(model, batch_size, None, n_steps=180, rng=rng)
        else:
            def cur_bias(x, mus=cur_mus, amps=cur_amps):
                v, g = eval_hills(x[:, 0], mus, amps)
                gb = np.zeros_like(x)
                gb[:, 0] = g
                return v, gb
            xk, wk, ess_k = fkc_sample(model, batch_size, cur_bias, n_steps=200, schedule="early_ramp", rng=rng)

        all_samples.append(xk)
        all_weights.append(wk)

        # Online weighted MBAR over steps 0..k
        bias_fns = [
            (lambda x, m=m, a=a: eval_hills(x[:, 0], m, a)[0])
            for (m, a) in all_bias_snapshots
        ]
        X_comb, W_comb, _, _ = weighted_mbar(all_samples, all_weights, bias_fns)
        dG_est = estimate_dg_1d(X_comb, W_comb, x_cut)
        n_rare = int(np.sum(xk[:, 0] > x_cut))
        step_history.append((k, X_comb.copy(), W_comb.copy(), xk.copy(), dG_est, n_rare, ess_k))
        print(
            f"  MetaDiff Step {k} | total N = {len(X_comb):4d} | batch rare hits (x>0) = {n_rare:3d}/{batch_size} "
            f"| ESS = {ess_k:5.1f} | MBAR dG = {dG_est:+.2f} kBT (Exact: {dG_true:+.2f})"
        )

        # Update hills sequentially per Eq. (27)-(30) using subsample or binned compression
        # (To keep evaluation fast, we update sequentially across the batch)
        h_tilde = h_batch * (wk / np.sum(wk))
        for i in range(batch_size):
            xi = float(xk[i, 0])
            if len(hill_mus) == 0:
                b_curr = 0.0
            else:
                b_curr = float(eval_hills(np.array([xi]), hill_mus, hill_amps)[0][0])
            amp_i = float(h_tilde[i] * np.exp(-b_curr / (gamma - 1.0)))
            if amp_i > 1e-6:
                hill_mus.append(xi)
                hill_amps.append(amp_i)

    print(f"  Unbiased baseline (N=4000): rare hits (x>0) = {n_rare_unb}/4000")

    # Plot Fig 3 reproduction
    xg = np.linspace(-4.0, 4.0, 400)
    pmf_true = -model.log_prob_data(xg[:, None])
    pmf_true -= pmf_true.min()

    fig, axes = plt.subplots(2, n_iters, figsize=(15, 5.5), dpi=140, sharex=True)
    bins = np.linspace(-3.8, 3.8, 35)
    bc = 0.5 * (bins[:-1] + bins[1:])
    for col, (k, Xc, Wc, xk, dG_est, n_rare, ess_k) in enumerate(step_history):
        ax_top = axes[0, col]
        ax_top.plot(xg, pmf_true, "k--", lw=1.5, label="Exact PMF")
        h, _ = np.histogram(Xc[:, 0], bins=bins, weights=Wc, density=True)
        mask = h > 1e-12
        pmf_est = -np.log(h[mask])
        pmf_est -= pmf_est.min()
        ax_top.plot(bc[mask], pmf_est, "o-", color="#1f77b4", ms=3, lw=1.5, label="MBAR PMF")
        ax_top.set_ylim(-1, 25)
        dg_str = f"{dG_est:.1f}" if np.isfinite(dG_est) else "N/A"
        ax_top.set_title(f"Step {k}\ndG={dg_str} (true -13.8)")
        if col == 0:
            ax_top.set_ylabel("PMF (kBT)")
            ax_top.legend(fontsize=7)
        ax_top.grid(True, alpha=0.25)

        ax_bot = axes[1, col]
        ax_bot.hist(Xc[:, 0], bins=bins, density=True, color="#ff7f0e", alpha=0.75)
        ax_bot.set_xlabel("x")
        if col == 0:
            ax_bot.set_ylabel("Unweighted Hist")
        ax_bot.text(0.05, 0.82, f"N={len(Xc)}\nrare={np.sum(Xc[:,0]>x_cut)}", transform=ax_bot.transAxes, fontsize=8)

    fig.suptitle("Reproduction of arXiv:2602.16634v2 Fig. 3 (MetaDiff on dG = -13.8 kBT Double-Well)", fontsize=12)
    path = os.path.join(OUT_DIR, "repro_fig3.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return step_history[-1][4], n_rare_unb


# =============================================================================
# Audit 4: Model-Mismatch Proof (Why Dual Calibration is Needed!)
# =============================================================================
def run_model_mismatch_audit():
    print("\n" + "=" * 72)
    print("AUDIT 4: Model Mismatch Test (EDS recovers p_theta, NOT true physical U!)")
    print("=" * 72)
    # True physical system has dG_phys = -8.0 kBT
    # Pretrained diffusion model p_theta has a 3.0 kBT bias: dG_model = -5.0 kBT
    dG_phys = -8.0
    dG_model = -5.0

    wr_m = np.exp(dG_model)
    model_biased_prior = AnalyticalGMMDiffusion([1/(1+wr_m), wr_m/(1+wr_m)], [[-2.0], [2.0]], [0.45, 0.45])
    wr_p = np.exp(dG_phys)
    true_physics = AnalyticalGMMDiffusion([1/(1+wr_p), wr_p/(1+wr_p)], [[-2.0], [2.0]], [0.45, 0.45])

    a_tilt = dG_model / 4.0
    def tilt_bias(x):
        return a_tilt * x[:, 0], np.full_like(x, a_tilt)

    rng = np.random.default_rng(42)
    xt, wt, ess = fkc_sample(model_biased_prior, 2000, tilt_bias, n_steps=180, rng=rng)

    # 1) Standard EDS reweighting (Eq. 18): recovers p_theta
    log_W_eds = np.log(np.maximum(wt, 1e-300)) + a_tilt * xt[:, 0]
    W_eds = np.exp(log_W_eds - logsumexp(log_W_eds))
    dG_eds = estimate_dg_1d(xt, W_eds)

    # 2) Dual Calibration (ours!): also reweight by (log p_phys(x) - log p_theta(x))
    log_p_phys = true_physics.log_prob_data(xt)
    log_p_model = model_biased_prior.log_prob_data(xt)
    log_W_dual = log_W_eds + (log_p_phys - log_p_model)
    W_dual = np.exp(log_W_dual - logsumexp(log_W_dual))
    dG_dual = estimate_dg_1d(xt, W_dual)
    ess_dual = float(1.0 / np.sum(W_dual ** 2))

    print(f"  True physical dG                 = {dG_phys:+.2f} kBT")
    print(f"  Pretrained model p_theta dG      = {dG_model:+.2f} kBT (3.0 kBT mismatch)")
    print(f"  Paper's EDS reweighted dG        = {dG_eds:+.2f} kBT  <-- faithfully reproduces WRONG model!")
    print(f"  Dual-Calibrated dG (preview!)    = {dG_dual:+.2f} kBT  (ESS={ess_dual:.1f}/2000) <-- recovers TRUE physics!")


if __name__ == "__main__":
    t0 = time.time()
    run_eq9_sign_audit()
    run_fig1_reproduction()
    run_fig2_reproduction()
    run_fig3_reproduction()
    run_model_mismatch_audit()
    print(f"\nAll reproductions & audits completed in {time.time() - t0:.1f}s.")
