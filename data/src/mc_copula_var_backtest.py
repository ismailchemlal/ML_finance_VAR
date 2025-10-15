# 04_mc_copula_var_backtest.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2, t as student_t

# ------------------------------
# Paramètres généraux
# ------------------------------
DATA = Path("data/processed")
RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)

WINDOW = 500             # taille de fenêtre d'estimation
ALPHAS = [0.01, 0.05]    # niveaux VaR
NSIM = 10000             # scénarios MC (augmenter si rapide)
SEED = 42
NU_MVT = 6               # ddl pour MVT portefeuille
NU_COP = 6               # ddl pour copule t
EPS = 1e-10

rng = np.random.default_rng(SEED)

# ------------------------------
# Tests de backtest (Kupiec / Christoffersen)
# ------------------------------
def kupiec_pof(breaches: pd.Series, alpha: float):
    T = len(breaches)
    x = int(breaches.sum())
    p_hat = min(max(x / max(T, 1), EPS), 1-EPS)
    lr_uc = -2.0 * (
        (T - x) * np.log(1 - alpha + EPS) + x * np.log(alpha + EPS)
        - ((T - x) * np.log(1 - p_hat + EPS) + x * np.log(p_hat + EPS))
    )
    pval = 1 - chi2.cdf(lr_uc, df=1)
    return lr_uc, pval, x, T

def christoffersen_independence(breaches: pd.Series):
    b = breaches.astype(int).values
    if len(b) < 2:
        return np.nan, np.nan
    n00 = n01 = n10 = n11 = 0
    for i in range(1, len(b)):
        p, c = b[i-1], b[i]
        if   p == 0 and c == 0:
            n00 += 1
        elif p == 0 and c == 1:
            n01 += 1
        elif p == 1 and c == 0:
            n10 += 1
        else:
            n11 += 1
    n0, n1 = n00 + n01, n10 + n11
    pi0 = n01 / n0 if n0 > 0 else 0.0
    pi1 = n11 / n1 if n1 > 0 else 0.0
    pi  = (n01 + n11) / max(n0 + n1, 1)
    # Correction: ajout des exposants manquants
    L_ind = ((1 - pi0 + EPS)**n00) * ((pi0 + EPS)**n01) * ((1 - pi1 + EPS)**n10) * ((pi1 + EPS)**n11)
    L_iid = ((1 - pi + EPS)**(n00 + n10)) * ((pi + EPS)**(n01 + n11))
    lr_ind = -2.0 * np.log(max(L_iid, EPS) / max(L_ind, EPS))
    pval = 1 - chi2.cdf(lr_ind, df=1)
    return lr_ind, pval

def backtest_series(real_ret: pd.Series, q_pred: pd.Series, alpha: float):
    df = pd.concat({"r": real_ret, "q": q_pred}, axis=1).dropna()
    breaches = (df["r"] < df["q"]).astype(int)
    lr_uc, p_uc, x, T = kupiec_pof(breaches, alpha)
    lr_ind, p_ind = christoffersen_independence(breaches)
    lr_cc = lr_uc + lr_ind
    p_cc = 1 - chi2.cdf(lr_cc, df=2)
    es_real = -df.loc[breaches.astype(bool), "r"].mean() if x > 0 else np.nan
    return {
        "T": T, "breaches": int(x), "hit_rate": x / max(T, 1),
        "Kupiec_p": p_uc, "Christoff_p": p_ind, "Joint_p": p_cc,
        "ES_realised": es_real
    }

# ------------------------------
# Monte-Carlo helpers
# ------------------------------
def _shrink_cov(S, shrink=1e-6):
    """Assure PD: S + shrink*I."""
    k = S.shape[0]
    return S + shrink * np.eye(k)

def mc_var_mvn(window_ret: np.ndarray, w: np.ndarray, alphas, nsim=NSIM):
    """MVN: r ~ N(μ, Σ) → simuler, agréger, lire quantiles."""
    mu = window_ret.mean(axis=0)
    S = np.cov(window_ret.T, ddof=1)
    S = _shrink_cov(S)
    sims = rng.multivariate_normal(mu, S, size=nsim, method="cholesky")
    port = sims @ w
    return {a: np.quantile(port, a) for a in alphas}

def mc_var_mvt(window_ret: np.ndarray, w: np.ndarray, alphas, nu=NU_MVT, nsim=NSIM):
    """MVT(ν): Cov = S ⇒ scale = S*(ν-2)/ν ; Y = μ + Z/sqrt(U)."""
    mu = window_ret.mean(axis=0)
    S = np.cov(window_ret.T, ddof=1)
    S = _shrink_cov(S)
    scale = S * (nu - 2.0) / nu
    Z = rng.multivariate_normal(np.zeros(S.shape[0]), scale, size=nsim, method="cholesky")
    U = rng.chisquare(nu, size=nsim) / nu
    sims = mu + Z / np.sqrt(U)[:, None]
    port = sims @ w
    return {a: np.quantile(port, a) for a in alphas}

def empirical_ppf(u, sample_1d):
    """Quantile empirique (interpolation linéaire)."""
    u = np.clip(u, 1e-6, 1-1e-6)
    return np.quantile(sample_1d, u)

def mc_var_copula_t(window_ret: np.ndarray, w: np.ndarray, alphas, nu=NU_COP, nsim=NSIM):
    """
    Copule t(ν) : 
      1) pseudo-U par rangs sur chaque marginale
      2) z = t^{-1}(U; ν) -> corrélation R
      3) simuler z~MVT(0,R,ν) -> U* = t_cdf(z;ν)
      4) inverser chaque marginale via quantile empirique
    """
    n, k = window_ret.shape
    # 1) U pseudo-observations (rangs)
    U = np.empty_like(window_ret)
    for j in range(k):
        ranks = pd.Series(window_ret[:, j]).rank(method="average", pct=True).values
        U[:, j] = np.clip(ranks, 1/(n+1), n/(n+1))
    # 2) z = t^{-1}(U; ν), corrélation
    Z = student_t.ppf(U, df=nu)
    R = np.corrcoef(Z, rowvar=False)
    R = _shrink_cov(R)  # légère régularisation

    # 3) simuler MVT(0,R,ν) puis map vers U*
    scale = R * (nu - 2.0) / nu
    Zs = rng.multivariate_normal(np.zeros(k), scale, size=nsim, method="cholesky")
    # Correction: diviser par sqrt(U) pour obtenir MVT
    Us = rng.chisquare(nu, size=nsim) / nu
    Zs = Zs / np.sqrt(Us)[:, None]
    Ustar = student_t.cdf(Zs, df=nu)

    # 4) inverser marginales empiriques
    sims = np.empty((nsim, k))
    for j in range(k):
        sims[:, j] = empirical_ppf(Ustar[:, j], window_ret[:, j])
    port = sims @ w
    return {a: np.quantile(port, a) for a in alphas}

# ------------------------------
# Rolling VaR pour un univers multi-actifs
# ------------------------------
def rolling_mc_for_universe(df_returns: pd.DataFrame, weights: np.ndarray, label: str):
    """
    df_returns: DataFrame (index datetime, colonnes actifs)
    weights: vecteur des poids (somme 1)
    label: 'P_A' | 'P_B' | 'P_C'
    """
    cols = []
    for a in ALPHAS:
        cols += [f"q_MVN_{int(a*100)}", f"q_MVT{NU_MVT}_{int(a*100)}", f"q_COPt{NU_COP}_{int(a*100)}"]
    out = pd.DataFrame(index=df_returns.index, columns=cols, dtype=float)

    arr = df_returns.values
    w = weights / weights.sum()
    # Boucle temporelle (fenêtre roulante)
    for i in range(WINDOW, len(df_returns)):
        win = arr[i-WINDOW:i, :]
        # MVN
        q_mvn = mc_var_mvn(win, w, ALPHAS)
        # MVT
        q_mvt = mc_var_mvt(win, w, ALPHAS, nu=NU_MVT)
        # Copule t
        q_cop = mc_var_copula_t(win, w, ALPHAS, nu=NU_COP)

        # Écrire à la date i (prévision pour t=i)
        for a in ALPHAS:
            out.iloc[i, out.columns.get_loc(f"q_MVN_{int(a*100)}")] = q_mvn[a]
            out.iloc[i, out.columns.get_loc(f"q_MVT{NU_MVT}_{int(a*100)}")] = q_mvt[a]
            out.iloc[i, out.columns.get_loc(f"q_COPt{NU_COP}_{int(a*100)}")] = q_cop[a]

    out = out.dropna(how="all")
    out.to_csv(RESULTS / f"var_preds_{label}_MC.csv")
    return out

# ------------------------------
# Main
# ------------------------------
def main():
    # Univers & poids (comme à l'étape 1)
    stocks = pd.read_csv(DATA / "returns_stocks.csv", index_col=0, parse_dates=True)
    crypto = pd.read_csv(DATA / "returns_crypto.csv", index_col=0, parse_dates=True)
    mix    = pd.read_csv(DATA / "returns_mix.csv",    index_col=0, parse_dates=True)

    w_stocks = np.ones(stocks.shape[1]) / stocks.shape[1]
    w_crypto = np.ones(crypto.shape[1]) / crypto.shape[1]
    w_mix    = np.array([0.5, 0.5])  # SPY, BTC-USD

    preds_A = rolling_mc_for_universe(stocks.dropna(how="any"), w_stocks, "P_A")
    preds_B = rolling_mc_for_universe(crypto.dropna(how="any"), w_crypto, "P_B")
    preds_C = rolling_mc_for_universe(mix.dropna(how="any"),    w_mix,    "P_C")

    # Rendements portefeuilles correspondants (recalcul pour l'alignement)
    rA = (stocks @ w_stocks).rename("P_A")
    rB = (crypto @ w_crypto).rename("P_B")
    rC = (mix @ w_mix).rename("P_C")
    ports = {"P_A": (rA, preds_A), "P_B": (rB, preds_B), "P_C": (rC, preds_C)}

    # Backtests & plots
    summaries = []
    for name, (r, preds) in ports.items():
        for a in ALPHAS:
            for col in [f"q_MVN_{int(a*100)}", f"q_MVT{NU_MVT}_{int(a*100)}", f"q_COPt{NU_COP}_{int(a*100)}"]:
                res = backtest_series(r, preds[col], a)
                res.update({"portfolio": name, "alpha": a, "model": col})
                summaries.append(res)

            # Plot visuel
            fig, ax = plt.subplots(figsize=(10, 4))
            r.plot(ax=ax, label="retour")
            preds[f"q_MVN_{int(a*100)}"].plot(ax=ax, label=f"MVN@{int(a*100)}")
            preds[f"q_MVT{NU_MVT}_{int(a*100)}"].plot(ax=ax, label=f"MVT(ν={NU_MVT})@{int(a*100)}")
            preds[f"q_COPt{NU_COP}_{int(a*100)}"].plot(ax=ax, label=f"Copule t(ν={NU_COP})@{int(a*100)}")
            ax.axhline(0, lw=0.8, color="k")
            ax.set_title(f"{name} — VaR Monte-Carlo (α={a})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(RESULTS / f"plot_{name}_MC_a{int(a*100)}.png", dpi=160)
            plt.close(fig)

    df_sum = pd.DataFrame(summaries).sort_values(["portfolio", "alpha", "model"]).reset_index(drop=True)
    df_sum.to_csv(RESULTS / "backtest_summary_MC.csv", index=False)

    print("\n=== Résumé Backtests Monte-Carlo ===")
    print(df_sum[["portfolio", "alpha", "model", "T", "breaches", "hit_rate", "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised"]]
          .to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

if __name__ == "__main__":
    main()