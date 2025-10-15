# 06_quantile_regression_var.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.linear_model import QuantileRegressor

# ------------------------------
# Paramètres globaux
# ------------------------------
DATA_RET = Path("data/processed/returns_portfolios.csv")
RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)

PORTS  = ["P_A", "P_B", "P_C"]        # portefeuilles
ALPHAS = [0.01, 0.05]                 # niveaux VaR
LOOKBACK_FEAT = 252                   # profondeur max pour features (≈ 1 an)
TRAIN_LEN = 750                       # taille fenêtre d'entraînement (≈ 3 ans)
REFIT_EVERY = 5                       # refit tous les N jours (compromis vitesse/qualité)
QR_ALPHA = 1e-4                       # régularisation L1 du QuantileRegressor (faible)
EPS = 1e-12

# ------------------------------
# Tests de backtest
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
# Construction des features X_t (basées sur r_{t-1}, r_{t-2}, …)
# ------------------------------
def make_features(r: pd.Series) -> pd.DataFrame:
    """
    Construit des features purement 'retardées' (pas de fuite d'info) :
    - lags 1..10
    - moyennes mobiles 5, 21, 63 (sur r.shift(1))
    - volat std roulante 5, 21, 63
    - volat EWMA (lambda=0.94 et 0.97)
    - puissances/abs (moyennes de |r|, r^2)
    - quantiles empiriques roulants (5% et 1%)
    Tout est calculé à partir de r.shift(1) pour ne pas inclure r_t.
    """
    s = r.copy()
    df = pd.DataFrame(index=s.index)

    # Lags
    for k in range(1, 11):
        df[f"lag{k}"] = s.shift(k)

    s1 = s.shift(1)
    # MM
    for w in (5, 21, 63):
        df[f"ma{w}"] = s1.rolling(w).mean()
    # STD
    for w in (5, 21, 63):
        df[f"std{w}"] = s1.rolling(w).std(ddof=1)
    # EWMA vol (lambda = 0.94, 0.97)
    # pandas ewm alpha = 1-lambda
    df["ewm_vol_94"] = (s1 - s1.ewm(alpha=0.06, adjust=False).mean())**2
    df["ewm_vol_94"] = np.sqrt(df["ewm_vol_94"].ewm(alpha=0.06, adjust=False).mean())
    df["ewm_vol_97"] = (s1 - s1.ewm(alpha=0.03, adjust=False).mean())**2
    df["ewm_vol_97"] = np.sqrt(df["ewm_vol_97"].ewm(alpha=0.03, adjust=False).mean())

    # |r| et r^2 moyens
    for w in (5, 21, 63):
        df[f"mean_abs_{w}"] = s1.abs().rolling(w).mean()
        df[f"mean_sq_{w}"]  = (s1**2).rolling(w).mean()

    # Quantiles roulants (sur s1)
    for w in (63, 126, 252):
        df[f"q05_{w}"] = s1.rolling(w).quantile(0.05)
        df[f"q01_{w}"] = s1.rolling(w).quantile(0.01)

    # Remplacement infinities
    df = df.replace([np.inf, -np.inf], np.nan)
    return df

def zscore_fit(X: pd.DataFrame):
    """Calcule mean et std pour normalisation."""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0).replace(0, 1e-8)
    return mu, sigma

def zscore_apply(X: pd.DataFrame, mu: pd.Series, sigma: pd.Series):
    """Applique la normalisation z-score."""
    return (X - mu) / sigma

# ------------------------------
# Entraînement roulant + prédiction quantiles
# ------------------------------
def rolling_quantile_regression(r: pd.Series, alphas, lookback_feat=LOOKBACK_FEAT, 
                                train_len=TRAIN_LEN, refit_every=REFIT_EVERY):
    """
    Retourne DataFrame des quantiles prédits aux dates de test.
    On commence après max(lookback_feat, train_len).
    """
    # Features et cible
    X_all = make_features(r)
    y_all = r.copy()  # y_t
    # Drop lignes initiales incomplètes
    X_all = X_all.iloc[lookback_feat:].copy()
    y_all = y_all.loc[X_all.index]

    # Indice à partir duquel on peut former un premier train
    start_i = train_len
    idx = X_all.index
    cols = [f"q_QR_{int(a*100)}" for a in alphas]
    out = pd.DataFrame(index=idx[start_i:], columns=cols, dtype=float)

    # Modèles pour chaque alpha
    models = {a: None for a in alphas}
    mu = sigma = None
    last_refit = None

    for i in range(start_i, len(idx)):
        # Refit périodique
        if (last_refit is None) or ((i - last_refit) >= refit_every):
            tr_idx = idx[i - train_len:i]
            X_tr = X_all.loc[tr_idx]
            y_tr = y_all.loc[tr_idx]

            # Normalisation (fit sur train uniquement)
            mu, sigma = zscore_fit(X_tr)
            X_tr_z = zscore_apply(X_tr, mu, sigma).fillna(0.0).to_numpy()

            # Entraîner un modèle par alpha
            for a in alphas:
                qr = QuantileRegressor(quantile=a, alpha=QR_ALPHA, solver="highs")
                qr.fit(X_tr_z, y_tr.to_numpy())
                models[a] = qr
            last_refit = i

        # Prédiction pour t = idx[i]
        X_te = X_all.iloc[[i]]
        X_te_z = zscore_apply(X_te, mu, sigma).fillna(0.0).to_numpy()
        for a in alphas:
            out.iloc[i - start_i, out.columns.get_loc(f"q_QR_{int(a*100)}")] = models[a].predict(X_te_z)[0]

    return out

# ------------------------------
# Main
# ------------------------------
def main():
    rets = pd.read_csv(DATA_RET, index_col=0, parse_dates=True)[PORTS].dropna(how="any")

    summaries = []
    for port in PORTS:
        print(f"\n[Traitement] {port}...")
        r = rets[port].copy()
        preds = rolling_quantile_regression(r, ALPHAS)
        preds.to_csv(RESULTS / f"var_preds_{port}_QR.csv")

        # Backtests + plots
        for a in ALPHAS:
            name = f"q_QR_{int(a*100)}"
            res = backtest_series(r, preds[name], a)
            res.update({"portfolio": port, "alpha": a, "model": "QR"})
            summaries.append(res)

            # Plot
            fig, ax = plt.subplots(figsize=(10, 4))
            r.plot(ax=ax, label="retour")
            preds[name].plot(ax=ax, label=f"QR@{int(a*100)}")
            ax.axhline(0, lw=0.8, color="k")
            ax.set_title(f"{port} — VaR par Régression Quantile (α={a})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(RESULTS / f"plot_{port}_QR_a{int(a*100)}.png", dpi=160)
            plt.close(fig)

    df_sum = pd.DataFrame(summaries).sort_values(["portfolio", "alpha"]).reset_index(drop=True)
    df_sum.to_csv(RESULTS / "backtest_summary_QR.csv", index=False)

    print("\n=== Résumé Backtests Régression Quantile ===")
    print(df_sum[["portfolio", "alpha", "model", "T", "breaches", "hit_rate", 
                  "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised"]]
          .to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

if __name__ == "__main__":
    main()