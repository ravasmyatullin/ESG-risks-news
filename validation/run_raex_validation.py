"""
RAEX ESG Rating Validation
Сравнивает агрегированные индексы риска (risk_composite) с буквенными рейтингами
RAEX ESG для 10 компаний с помощью ранговой корреляции Спирмена.

Ожидаемое направление: более высокий рейтинг RAEX → меньший риск по нашей модели
(отрицательная корреляция).
"""
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES  = os.path.join(BASE, "results", "tables")
FIGURES = os.path.join(BASE, "results", "figures")
os.makedirs(FIGURES, exist_ok=True)

# ── Данные RAEX (актуальны на 2026-05-17, источник: raex-rr.com) ─────────────
RAEX_RAW = {
    "Сбербанк":   "AAA",
    "ФосАгро":    "AAA",
    "Норникель":  "AAA",
    "Роснефть":   "AA",
    "Полюс":      "AA",
    "Северсталь": "AA",
    "ММК":        "AA",
    "МТС":        "A",
    "Магнит":     "A",
    "Уралкалий":  "A",
    # РЖД — рейтинг отозван, исключена из выборки
}

# Числовая шкала: AAA=9, AA=7, A=4 (с учётом + / -)
GRADE_TO_INT = {"AAA": 9, "AA+": 8, "AA": 7, "AA-": 6,
                "A+": 5, "A": 4, "A-": 3,
                "BBB": 2, "BB": 1, "B": 0}

raex_df = pd.DataFrame([
    {"company": c, "raex_grade": g, "raex_score": GRADE_TO_INT.get(g, np.nan)}
    for c, g in RAEX_RAW.items()
])

# ── Загрузка наших оценок риска ──────────────────────────────────────────────
risk_df = pd.read_csv(os.path.join(TABLES, "risk_scores_overall_v2.csv"))

merged = raex_df.merge(risk_df[["company","risk_composite","risk_E","risk_S","risk_G",
                                  "n_articles","well_covered"]],
                        on="company", how="inner")

print(f"\n=== RAEX Validation — {len(merged)} companies ===\n")
print(merged[["company","raex_grade","raex_score","risk_composite"]].to_string(index=False))

# ── Ранговая корреляция Спирмена ─────────────────────────────────────────────
# Более высокий рейтинг RAEX → меньший риск: ожидаем отрицательный ρ
rho, pval = stats.spearmanr(merged["raex_score"], merged["risk_composite"])
print(f"\nSpearman ρ (RAEX score vs risk_composite) = {rho:.4f}  p = {pval:.4f}")
print(f"Direction: {'✓ negative (higher rating = lower risk)' if rho < 0 else '✗ positive (unexpected)'}")

# Проверка по отдельным измерениям
for dim in ["risk_E", "risk_S", "risk_G"]:
    r, p = stats.spearmanr(merged["raex_score"], merged[dim])
    print(f"  {dim:12s}: ρ = {r:+.4f}  p = {p:.4f}")

# ── Сохранение результатов ───────────────────────────────────────────────────
merged["spearman_rho_composite"] = rho
merged["spearman_p_composite"]   = pval
merged.to_csv(os.path.join(TABLES, "raex_validation.csv"), index=False)
print(f"\nSaved: results/tables/raex_validation.csv")

# ── Визуализация ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Слева: scatter с линией регрессии
ax = axes[0]
sc = ax.scatter(merged["risk_composite"], merged["raex_score"],
                s=120, c=merged["raex_score"], cmap="RdYlGn",
                vmin=3, vmax=9, zorder=3, edgecolors="black", linewidths=0.6)
for _, row in merged.iterrows():
    ax.annotate(row["company"],
                (row["risk_composite"], row["raex_score"]),
                textcoords="offset points", xytext=(6, 3), fontsize=7.5)

# Линия тренда для наглядности (не для статистического вывода при n=10)
x = merged["risk_composite"].values
y = merged["raex_score"].values
m, b = np.polyfit(x, y, 1)
xr = np.linspace(x.min() - 1, x.max() + 2, 100)
ax.plot(xr, m * xr + b, "b--", lw=1.2, alpha=0.6)

ax.set_xlabel("Наш индекс риска (risk_composite)", fontsize=10)
ax.set_ylabel("RAEX ESG-рейтинг (числовой)", fontsize=10)
grade_labels = {4: "A", 7: "AA", 9: "AAA"}
ax.set_yticks(sorted(grade_labels.keys()))
ax.set_yticklabels([grade_labels[k] for k in sorted(grade_labels.keys())])
ax.set_title(f"RAEX vs risk_composite\nSpearman ρ = {rho:.3f}  p = {pval:.3f}",
             fontsize=11, fontweight="bold")
ax.grid(True, alpha=0.3)

# Справа: бары компаний, цвет по рейтингу RAEX
ax2 = axes[1]
df_sorted = merged.sort_values("risk_composite", ascending=True)
colors = plt.cm.RdYlGn([(s - 3) / 6 for s in df_sorted["raex_score"]])
bars = ax2.barh(df_sorted["company"], df_sorted["risk_composite"],
                color=colors, edgecolor="black", linewidth=0.5)
for bar, (_, row) in zip(bars, df_sorted.iterrows()):
    ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
             row["raex_grade"], va="center", fontsize=8.5, fontweight="bold")
ax2.set_xlabel("risk_composite (наш индекс)", fontsize=10)
ax2.set_title("Компании: наш риск + RAEX-рейтинг", fontsize=11, fontweight="bold")
ax2.grid(axis="x", alpha=0.3)

patches = [mpatches.Patch(color=plt.cm.RdYlGn(1.0), label="AAA"),
           mpatches.Patch(color=plt.cm.RdYlGn(0.67), label="AA"),
           mpatches.Patch(color=plt.cm.RdYlGn(0.17), label="A")]
ax2.legend(handles=patches, title="RAEX", loc="lower right", fontsize=8)

plt.tight_layout()
fig_path = os.path.join(FIGURES, "raex_validation.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"Saved: results/figures/raex_validation.png")
plt.close()

# ── Sanity check: «тихие» компании ──────────────────────────────────────────
# Компании с исторически низким уровнем ESG-инцидентов должны иметь риск
# ниже медианы по корпусу — базовая проверка здравого смысла
print("\n=== 'Тихие' компании (sanity test) ===")
QUIET = ["ФосАгро", "РусГидро", "Акрон", "РУСАЛ", "Полюс", "Алроса"]
quiet_df = risk_df[risk_df["company"].isin(QUIET)][
    ["company","n_articles","risk_composite","risk_E","risk_S","risk_G"]].copy()
quiet_df = quiet_df.sort_values("risk_composite")
median_risk = risk_df["risk_composite"].median()
print(f"Медианный risk_composite по всему корпусу: {median_risk:.2f}")
print(quiet_df.to_string(index=False))
all_below = (quiet_df["risk_composite"] < median_risk).all()
print(f"\nВсе 'тихие' компании ниже медианы? {'✓ Да' if all_below else '✗ Нет'}")

# ── Межисточниковая согласованность предсказаний ─────────────────────────────
# Проверяем, насколько коррелируют оценки риска, построенные по разным источникам
pred_path = os.path.join(BASE, "data", "processed", "raw_predictions.parquet")
try:
    pred_df = pd.read_parquet(pred_path, columns=["company","source","pred_esg","pred_sentiment"])
    sources = pred_df["source"].dropna().unique()
    print(f"\n=== Cross-source consistency ===")
    print(f"Источники в корпусе: {list(sources)}")

    neg_by_source = (
        pred_df.assign(is_neg=pred_df["pred_esg"].isin(["E","S","G"]) &
                                (pred_df["pred_sentiment"] == "НЕГ"))
        .groupby(["company","source"])
        .agg(n=("is_neg","count"), n_neg=("is_neg","sum"))
        .reset_index()
    )
    neg_by_source["risk"] = neg_by_source["n_neg"] / np.log1p(neg_by_source["n"])
    pivot = neg_by_source.pivot(index="company", columns="source", values="risk").fillna(np.nan)

    src_list = [c for c in pivot.columns]
    print(f"\nSpearman ρ между источниками (per-company risk):")
    for i in range(len(src_list)):
        for j in range(i+1, len(src_list)):
            s1, s2 = src_list[i], src_list[j]
            common = pivot[[s1,s2]].dropna()
            if len(common) >= 5:
                r, p = stats.spearmanr(common[s1], common[s2])
                print(f"  {s1} vs {s2}: ρ={r:.3f}  p={p:.3f}  n={len(common)}")
except Exception as e:
    print(f"\nCross-source: {e}")
