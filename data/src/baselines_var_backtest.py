from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2

# ------------------------------
# Paramètres
# ------------------------------
DATA_RET = Path("data/processed/returns_portfolios.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 500                 # taille de fenêtre roulante
ALPHAS = [0.01, 0.05]        # niveaux de VaR
PORTS = ["P_A", "P_B", "P_C"]  # noms des colonnes
EPS = 1e-10                  # stabilité num.

# ------------------------------
# Utils: tests de backtest
# ------------------------------
def kupiec_pof(breaches: pd.Series, alpha: float):
    """Test de couverture inconditionnelle (Kupiec, 1995)."""
    T = len(breaches)
    x = int(breaches.sum())
    p_hat = max(EPS, min(1-EPS, x / T))  # éviter log(0)
    lr_uc = -2.0 * (
        (T - x) * np.log(1 - alpha + EPS) + x * np.log(alpha + EPS)
        - ((T - x) * np.log(1 - p_hat + EPS) + x * np.log(p_hat + EPS))
    )
    pval = 1 - chi2.cdf(lr_uc, df=1)
    return lr_uc, pval, x, T

def christoffersen_independence(breaches: pd.Series):
    """Test d'indépendance des dépassements (Christoffersen, 1998)."""
    b = breaches.astype(int).values
    if len(b) < 2:
        return np.nan, np.nan
    # Compter transitions n_ij
    n00 = n01 = n10 = n11 = 0
    for i in range(1, len(b)):
        prev, curr = b[i-1], b[i]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1
    n0 = n00 + n01
    n1 = n10 + n11
    # Probabilités MLE
    pi0 = n01 / n0 if n0 > 0 else 0.0
    pi1 = n11 / n1 if n1 > 0 else 0.0
    pi = (n01 + n11) / (n0 + n1 + EPS)

    # Vraisemblances (corrigé: exposants entre parenthèses)
    L_ind = ((1 - pi0 + EPS)**n00) * ((pi0 + EPS)**n01) * ((1 - pi1 + EPS)**n10) * ((pi1 + EPS)**n11)
    L_iid = ((1 - pi + EPS)**(n00 + n10)) * ((pi + EPS)**(n01 + n11))
    lr_ind = -2.0 * np.log(L_iid / (L_ind + EPS) + EPS)
    pval = 1 - chi2.cdf(lr_ind, df=1)
    return lr_ind, pval

def backtest_series(real_ret: pd.Series, q_pred: pd.Series, alpha: float):
    """Évalue les prédictions de quantile (retours) : breaches si r_t < q_pred_t."""
    df = pd.concat({"r": real_ret, "q": q_pred}, axis=1).dropna()
    breaches = (df["r"] < df["q"]).astype(int)
    lr_uc, p_uc, x, T = kupiec_pof(breaches, alpha)
    lr_ind, p_ind = christoffersen_independence(breaches)
    lr_cc = lr_uc + lr_ind
    p_cc = 1 - chi2.cdf(lr_cc, df=2)
    es_real = -df.loc[breaches.astype(bool), "r"].mean() if breaches.sum() > 0 else np.nan
    hit_rate = x / T if T > 0 else np.nan
    return {
        "T": T, "breaches": int(x), "hit_rate": hit_rate,
        "Kupiec_LR": lr_uc, "Kupiec_p": p_uc,
        "Christoff_LR": lr_ind, "Christoff_p": p_ind,
        "Joint_LR": lr_cc, "Joint_p": p_cc,
        "ES_realised": es_real
    }

# ------------------------------
# Estimateurs de VaR (quantiles de retours)
# ------------------------------
def rolling_hist_quantile(series: pd.Series, alpha: float, window: int) -> pd.Series:
    """Quantile empirique sur fenêtre roulante -> retourne q_alpha (retour)."""
    q = series.rolling(window, min_periods=window).quantile(alpha)
    # On prédit le quantile pour t+1 : décaler d'un cran
    return q.shift(1).rename(f"q_HS_{int(alpha*100)}")

def rolling_varcov_quantile(series: pd.Series, alpha: float, window: int, ewma: bool=False, lam: float=0.94) -> pd.Series:
    """Quantile gaussien µ + zα σ sur fenêtre roulante (option EWMA)."""
    if ewma:
        # EWMA mean/var
        r = series
        mu = r.ewm(alpha=1-lam, adjust=False).mean()
        var = (r - mu)**2
        sigma = np.sqrt(var.ewm(alpha=1-lam, adjust=False).mean())
        mu_roll = mu
        sigma_roll = sigma
    else:
        mu_roll = series.rolling(window, min_periods=window).mean()
        sigma_roll = series.rolling(window, min_periods=window).std(ddof=1)

    z = norm.ppf(alpha)
    q = mu_roll + z * sigma_roll
    return q.shift(1).rename(f"q_VC_{'EWMA_' if ewma else ''}{int(alpha*100)}")

# ------------------------------
# Main
# ------------------------------
def main():
    # Charger rendements portefeuille
    rets = pd.read_csv(DATA_RET, index_col=0, parse_dates=True)
    rets = rets[PORTS].dropna(how="any")

    summaries = []
    all_preds = []

    for port in PORTS:
        r = rets[port].copy()

        for alpha in ALPHAS:
            # 1) VaR Historique
            q_hs = rolling_hist_quantile(r, alpha, WINDOW)
            # 2) VaR Variance-Covariance (simple) + EWMA (bonus)
            q_vc = rolling_varcov_quantile(r, alpha, WINDOW, ewma=False)
            q_ew = rolling_varcov_quantile(r, alpha, WINDOW, ewma=True, lam=0.94)

            # Sauvegarder prédictions
            preds = pd.concat([q_hs, q_vc, q_ew], axis=1)
            preds.to_csv(RESULTS_DIR / f"var_preds_{port}_a{int(alpha*100)}.csv")
            all_preds.append(preds.add_prefix(f"{port}_a{int(alpha*100)}_"))

            # Backtest
            for name, q in {"HS": q_hs, "VC": q_vc, "VC_EWMA": q_ew}.items():
                res = backtest_series(r, q, alpha)
                res.update({"portfolio": port, "alpha": alpha, "model": name})
                summaries.append(res)

            # Plot (facultatif, 1 figure par combinaison)
            fig, ax = plt.subplots(figsize=(10, 4))
            r.plot(ax=ax, label="retour")
            q_hs.plot(ax=ax, label=f"q_HS@{int(alpha*100)}")
            q_vc.plot(ax=ax, label=f"q_VC@{int(alpha*100)}")
            q_ew.plot(ax=ax, label=f"q_VC_EWMA@{int(alpha*100)}")
            ax.set_title(f"{port} — quantiles de retours (α={alpha})")
            ax.legend()
            ax.axhline(0, lw=0.8, color="k")
            fig.tight_layout()
            fig.savefig(RESULTS_DIR / f"plot_{port}_a{int(alpha*100)}.png", dpi=160)
            plt.close(fig)

    # Tableau récapitulatif
    df_sum = pd.DataFrame(summaries)
    # Ordonner joliment
    df_sum = df_sum.sort_values(["portfolio", "alpha", "model"]).reset_index(drop=True)
    # Ajouter VaR en perte moyenne lors des dépassements (déjà dans ES_realised)
    df_sum.to_csv(RESULTS_DIR / "backtest_summary.csv", index=False)

    # Aperçu console
    print("\n=== Résumé Backtests ===")
    cols_show = ["portfolio", "alpha", "model", "T", "breaches", "hit_rate",
                 "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised"]
    print(df_sum[cols_show].to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

    # Sauvegarde d'un fichier combiné de toutes les prédictions (optionnel)
    pd.concat(all_preds, axis=1).to_csv(RESULTS_DIR / "all_var_predictions_wide.csv")

if __name__ == "__main__":
    main()