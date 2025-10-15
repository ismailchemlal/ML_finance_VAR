# 03_garch_var_backtest.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2, norm, t as student_t
from arch import arch_model

# ------------------------------
# Paramètres globaux
# ------------------------------
DATA_RET = Path("data/processed/returns_portfolios.csv")
RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)

PORTS  = ["P_A", "P_B", "P_C"]     # colonnes attendues
ALPHAS = [0.01, 0.05]              # niveaux VaR
WINDOW = 750                       # fenêtre d'estimation (jours)
REFIT_EVERY = 20                   # refit complet tous les N jours (compromis vitesse/qualité)
DIST = "t"                         # innovations: "t" recommandé
EPS = 1e-12

# ------------------------------
# Tests de backtest (Kupiec/Christoffersen)
# ------------------------------
def kupiec_pof(breaches: pd.Series, alpha: float):
    T = len(breaches)
    x = int(breaches.sum())
    p_hat = min(max(x / max(T, 1), EPS), 1-EPS)
    lr_uc = -2.0 * (
        (T - x) * np.log(1 - alpha + EPS) + x * np.log(alpha + EPS)
        - ((T - x) * np.log(1 - p_hat + EPS) + x * np.log(p_hat + EPS))
    )
    return lr_uc, 1 - chi2.cdf(lr_uc, 1), x, T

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
    return lr_ind, 1 - chi2.cdf(lr_ind, 1)

def backtest_series(real_ret: pd.Series, q_pred: pd.Series, alpha: float):
    df = pd.concat({"r": real_ret, "q": q_pred}, axis=1).dropna()
    breaches = (df["r"] < df["q"]).astype(int)
    lr_uc, p_uc, x, T = kupiec_pof(breaches, alpha)
    lr_ind, p_ind = christoffersen_independence(breaches)
    lr_cc = lr_uc + lr_ind
    p_cc = 1 - chi2.cdf(lr_cc, 2)
    es_real = -df.loc[breaches.astype(bool), "r"].mean() if x > 0 else np.nan
    return {
        "T": T, "breaches": int(x), "hit_rate": x / max(T, 1),
        "Kupiec_LR": lr_uc, "Kupiec_p": p_uc,
        "Christoff_LR": lr_ind, "Christoff_p": p_ind,
        "Joint_LR": lr_cc, "Joint_p": p_cc,
        "ES_realised": es_real
    }

# ------------------------------
# GARCH(1,1) rolling avec refit périodique
# ------------------------------
def garch_var_forecasts(r: pd.Series, alphas, window=750, refit_every=20, dist="t"):
    """
    r : rendements quotidien en décimal (ex: 0.01), index datetime.
    Retourne un DataFrame des quantiles prédits (VaR sur retours) alignés en t (prévision pour t).
    Implémentation rapide : refit GARCH sur fenêtre glissante tous les 'refit_every' jours,
    mise à jour entre refits via la récurrence sigma^2_t = w + a*eps^2_{t-1} + b*sigma^2_{t-1}.
    """
    # arch préfère les pourcentages
    y = (r * 100.0).dropna()
    idx = y.index

    cols = [f"q_GARCH_{dist}_{int(a*100)}" for a in alphas]
    q = pd.DataFrame(index=idx, columns=cols, dtype=float)

    # états du modèle (init vide)
    mu = omega = alpha_param = beta = None
    nu = None
    sigma2_prev = None
    last_refit = None

    for i in range(window, len(y)):
        # Refit si nécessaire (au démarrage ou tous les refit_every jours)
        if (last_refit is None) or ((i - last_refit) >= refit_every):
            train = y.iloc[i-window:i]
            # GARCH(1,1) avec moyenne constante
            am = arch_model(train, vol="GARCH", p=1, o=0, q=1, mean="constant", dist=dist)
            res = am.fit(disp="off")
            par = res.params
            mu = float(par.get("mu", 0.0))
            omega = float(par.get("omega", 0.0))
            alpha_param = float(par[[k for k in par.index if k.startswith("alpha")][0]])
            beta  = float(par[[k for k in par.index if k.startswith("beta")][0]])
            nu    = float(par.get("nu", np.nan)) if dist == "t" else None
            # variance conditionnelle au dernier point observé (i-1)
            sigma2_prev = float(res.conditional_volatility.iloc[-1])**2
            last_refit = i

        # Mise à jour récursive pour la variance de t (prévision 1-step ahead)
        eps_prev = y.iloc[i-1] - mu
        sigma2_t = omega + alpha_param * (eps_prev**2) + beta * sigma2_prev
        sigma2_prev = sigma2_t  # pour l'itération suivante

        # Quantiles (innovations t-Student standard ou Normale)
        for a in alphas:
            if dist == "t" and nu and np.isfinite(nu):
                z = student_t.ppf(a, df=nu)
            else:
                z = norm.ppf(a)
            q.iloc[i, q.columns.get_loc(f"q_GARCH_{dist}_{int(a*100)}")] = (mu + z * np.sqrt(sigma2_t)) / 100.0

    # On ne garde que la partie utile (après window)
    return q.dropna(how="all")

# ------------------------------
# Main
# ------------------------------
def main():
    rets = pd.read_csv(DATA_RET, index_col=0, parse_dates=True)[PORTS].dropna(how="any")
    summaries = []
    for port in PORTS:
        r = rets[port].copy()
        preds = garch_var_forecasts(r, ALPHAS, window=WINDOW, refit_every=REFIT_EVERY, dist=DIST)
        preds.to_csv(RESULTS / f"var_preds_{port}_GARCH_{DIST}.csv")

        # Backtests
        for a in ALPHAS:
            name = f"q_GARCH_{DIST}_{int(a*100)}"
            res = backtest_series(r, preds[name], a)
            res.update({"portfolio": port, "alpha": a, "model": f"GARCH(1,1)-{DIST}"})
            summaries.append(res)

            # Plot rapide
            fig, ax = plt.subplots(figsize=(10, 4))
            r.plot(ax=ax, label="retour")
            preds[name].plot(ax=ax, label=f"{name}")
            ax.axhline(0, lw=0.8, color="k")
            ax.set_title(f"{port} — VaR GARCH (α={a})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(RESULTS / f"plot_{port}_GARCH_{DIST}_a{int(a*100)}.png", dpi=160)
            plt.close(fig)

    df_sum = pd.DataFrame(summaries).sort_values(["portfolio", "alpha"]).reset_index(drop=True)
    df_sum.to_csv(RESULTS / "backtest_summary_GARCH.csv", index=False)

    print("\n=== Résumé Backtests GARCH ===")
    cols = ["portfolio", "alpha", "model", "T", "breaches", "hit_rate", "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised"]
    print(df_sum[cols].to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

if __name__ == "__main__":
    main()