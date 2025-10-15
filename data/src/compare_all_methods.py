# 05_compare_all_methods.py
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom

RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)

# ---------- Helpers ----------
def read_safe(path):
    if Path(path).exists():
        return pd.read_csv(path)
    print(f"[WARN] Fichier manquant : {path}")
    return pd.DataFrame()

def nice_model_name(s: str) -> str:
    """Normalise les noms de modèles selon l'étape."""
    s0 = str(s)
    # Étape 2 (déjà propres)
    if s0 in {"HS", "VC", "VC_EWMA"}:
        return s0
    # Étape 3
    if "GARCH" in s0:
        return s0.replace("GARCH(1,1)-t", "GARCH(1,1)-t")
    # Étape 4
    if s0.startswith("q_MVN_"):
        return "MC-MVN"
    if s0.startswith("q_MVT"):
        m = re.search(r"q_MVT(\d+)_", s0)
        nu = m.group(1) if m else "?"
        return f"MC-MVT(ν={nu})"
    if s0.startswith("q_COPt"):
        m = re.search(r"q_COPt(\d+)_", s0)
        nu = m.group(1) if m else "?"
        return f"Copule-t(ν={nu})"
    return s0

def basel_zone(T: int, alpha: float, breaches: int):
    """
    Généralisation 'traffic-light' Basel via quantiles binomiaux.
    Vert : x ≤ q95 ; Jaune : q95 < x ≤ q99.99 ; Rouge : x > q99.99
    (reproduit ~ 4/9 exceptions pour T=250, α=1%).
    """
    if T is None or T <= 0:
        return "NA"
    q95   = int(binom.ppf(0.95,   T, alpha))
    q9999 = int(binom.ppf(0.9999, T, alpha))
    if breaches <= q95:
        return "green"
    elif breaches <= q9999:
        return "yellow"
    else:
        return "red"

def color_for_zone(zone: str):
    return {"green": "#2ca02c", "yellow": "#ffbf00", "red": "#d62728"}.get(zone, "#7f7f7f")

# ---------- Load & unify ----------
df2 = read_safe(RESULTS / "backtest_summary.csv")          # HS, VC, VC_EWMA
df3 = read_safe(RESULTS / "backtest_summary_GARCH.csv")    # GARCH
df4 = read_safe(RESULTS / "backtest_summary_MC.csv")       # MVN/MVT/Copule-t

df = pd.concat([df2, df3, df4], ignore_index=True)
if df.empty:
    raise SystemExit("Aucun résultat trouvé. Lance d'abord les étapes 2–4.")

needed = {"portfolio", "alpha", "model", "T", "breaches", "hit_rate",
          "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised"}
missing = needed - set(df.columns)
if missing:
    raise SystemExit(f"Colonnes manquantes: {missing}")

# Noms propres
df["model"] = df["model"].apply(nice_model_name)
# Tri, types
df["alpha"] = df["alpha"].astype(float)
df["T"] = df["T"].astype(int)
df["breaches"] = df["breaches"].astype(int)

# Métriques dérivées
df["hit_dev_abs"] = (df["hit_rate"] - df["alpha"]).abs()
df["zone"] = [basel_zone(T, a, x) for T, a, x in zip(df["T"], df["alpha"], df["breaches"])]

# ---------- Classement par (portfolio, alpha) ----------
def rank_group(g: pd.DataFrame):
    """Rangs (plus petit = meilleur)."""
    r_joint = g["Joint_p"].rank(ascending=False, method="min")
    r_kup   = g["Kupiec_p"].rank(ascending=False, method="min")
    r_hit   = g["hit_dev_abs"].rank(ascending=True,  method="min")
    # ES plus faible = mieux (pertes plus petites lors des breaches)
    r_es    = g["ES_realised"].rank(ascending=True,  method="min", na_option="keep")
    score   = (r_joint + r_kup + r_hit + r_es) / 4.0
    out = g.copy()
    out["rank_joint"] = r_joint
    out["rank_kupiec"] = r_kup
    out["rank_hitdev"] = r_hit
    out["rank_es"] = r_es
    out["rank_avg"] = score
    out = out.sort_values(["rank_avg", "Joint_p"], ascending=[True, False])
    return out

ranked = (df.groupby(["portfolio", "alpha"], group_keys=False)
            .apply(rank_group)
            .reset_index(drop=True))

# Sauvegardes
df.to_csv(RESULTS / "compare_all_methods_raw.csv", index=False)
ranked.to_csv(RESULTS / "compare_all_methods_ranked.csv", index=False)

# Winners par groupe
winners = (ranked.groupby(["portfolio", "alpha"], as_index=False)
                  .first()[["portfolio", "alpha", "model", "rank_avg", "zone", 
                           "Kupiec_p", "Christoff_p", "Joint_p", "ES_realised", 
                           "breaches", "T", "hit_rate"]]
                  .rename(columns={"model": "winner_model"}))
winners.to_csv(RESULTS / "winners_by_portfolio_alpha.csv", index=False)

print("\n=== TOP modèles par (portfolio, α) ===")
print(winners.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

# ---------- Plots (optionnels) ----------
def plot_group_table(g: pd.DataFrame):
    """Génère un graphique de comparaison pour un groupe."""
    name = f"{g['portfolio'].iloc[0]}_a{int(g['alpha'].iloc[0]*100)}"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    # Barres : Joint_p
    order = g.sort_values(["rank_avg", "Joint_p"], ascending=[True, False])
    y = order["Joint_p"].values
    labels = order["model"].values
    colors = [color_for_zone(z) for z in order["zone"].values]
    ax.bar(range(len(y)), y, tick_label=labels, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Joint p-value (↑ mieux)")
    ax.set_title(f"{name} — Comparatif méthodes (couleur = zone Basel)")
    for i, (p, r) in enumerate(zip(y, order["rank_avg"].values)):
        # Gérer les NaN dans le rank
        rank_text = f"rk {int(r)}" if not np.isnan(r) else "rk N/A"
        ax.text(i, p + 0.02, rank_text, ha="center", va="bottom", fontsize=8, rotation=0)
    fig.tight_layout()
    fig.savefig(RESULTS / f"compare_{name}.png", dpi=160)
    plt.close(fig)

for (p, a), g in ranked.groupby(["portfolio", "alpha"]):
    plot_group_table(g)

print(f"\nFichiers générés dans {RESULTS.resolve()}:")
print(" - compare_all_methods_raw.csv")
print(" - compare_all_methods_ranked.csv")
print(" - winners_by_portfolio_alpha.csv")
print(" - compare_{P_*}_a{1|5}.png (barres Joint_p, couleurs traffic-light)")