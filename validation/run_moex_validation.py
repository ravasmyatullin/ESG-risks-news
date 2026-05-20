"""
MOEX MRSV Sustainability Index Validation
Проверяет гипотезу: компании, включённые в индекс устойчивого развития
Московской биржи (MRSV), демонстрируют систематически более низкие
оценки ESG-риска по сравнению с компаниями вне индекса.

Статистика: U-критерий Манна–Уитни (непараметрический, n мало),
            точечно-бисериальная корреляция.
"""
import os

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES  = os.path.join(BASE, "results", "tables")
FIGURES = os.path.join(BASE, "results", "figures")

# ── Состав индекса MOEX MRSV ─────────────────────────────────────────────────
# Источник: данные ISS API на 2026-05-17, сопоставлены с нашими названиями компаний
MRSV_IN = {
    "Газпром", "Лукойл", "Роснефть", "Норникель", "Северсталь", "РУСАЛ",
    "Сбербанк", "ВТБ", "МТС", "ФосАгро", "Магнит", "Новатэк",
    "НЛМК", "Аэрофлот", "Полюс", "Алроса", "ММК"
}
# Компании нашего корпуса, не входящие в MRSV:
# ВымпелКом, Яндекс, РЖД, РусГидро, Уралкалий, Акрон, Т-Банк, Ozon, Wildberries, Ростех

# ── Загрузка данных ──────────────────────────────────────────────────────────
risk_df = pd.read_csv(os.path.join(TABLES, "risk_scores_overall_v2.csv"))
risk_df["in_mrsv"] = risk_df["company"].isin(MRSV_IN)

in_idx  = risk_df[risk_df["in_mrsv"]]["risk_composite"]
out_idx = risk_df[~risk_df["in_mrsv"]]["risk_composite"]

print(f"=== MOEX MRSV Validation ===")
print(f"Компаний в MRSV:      {risk_df['in_mrsv'].sum()} / {len(risk_df)}")
print(f"Компаний вне MRSV:    {(~risk_df['in_mrsv']).sum()} / {len(risk_df)}")

print(f"\nRisk_composite — IN MRSV:")
print(f"  Mean = {in_idx.mean():.2f}  Median = {in_idx.median():.2f}  Std = {in_idx.std():.2f}")
print(f"\nRisk_composite — OUT of MRSV:")
print(f"  Mean = {out_idx.mean():.2f}  Median = {out_idx.median():.2f}  Std = {out_idx.std():.2f}")

# U-критерий Манна–Уитни: предпочтителен перед t-критерием при малом n
stat, pval = stats.mannwhitneyu(in_idx, out_idx, alternative='two-sided')
print(f"\nMann-Whitney U = {stat:.1f},  p = {pval:.4f}")
print(f"Direction: IN median ({in_idx.median():.2f}) {'>' if in_idx.median() > out_idx.median() else '<'} OUT median ({out_idx.median():.2f})")

# Точечно-бисериальная корреляция — дополняет U-критерий величиной эффекта
r, p_pb = stats.pointbiserialr(risk_df["in_mrsv"].astype(int), risk_df["risk_composite"])
print(f"Point-biserial r = {r:.4f},  p = {p_pb:.4f}")

# Анализ по отдельным измерениям E, S, G
print(f"\nPer-dimension (IN vs OUT medians):")
for dim in ["risk_E", "risk_S", "risk_G"]:
    i = risk_df[risk_df["in_mrsv"]][dim]
    o = risk_df[~risk_df["in_mrsv"]][dim]
    u, p = stats.mannwhitneyu(i, o, alternative='two-sided')
    print(f"  {dim}: IN={i.median():.2f}  OUT={o.median():.2f}  p={p:.3f}")

# ── Сохранение таблицы ───────────────────────────────────────────────────────
out_table = risk_df[["company","risk_composite","risk_E","risk_S","risk_G","n_articles","in_mrsv"]].copy()
out_table = out_table.sort_values(["in_mrsv","risk_composite"], ascending=[False, False])
out_table.to_csv(os.path.join(TABLES, "moex_validation.csv"), index=False)
print(f"\nSaved: results/tables/moex_validation.csv")

# ── Визуализация ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Слева: ящик с усами + точечная диаграмма (jitter)
ax = axes[0]
groups = [in_idx.values, out_idx.values]
bp = ax.boxplot(groups, labels=["В MRSV\n(n=17)", "Вне MRSV\n(n=10)"],
                patch_artist=True, widths=0.5,
                boxprops=dict(facecolor="#AED6F1", alpha=0.7),
                medianprops=dict(color="navy", linewidth=2))
bp["boxes"][1].set_facecolor("#F1948A")

# Jitter — отдельные наблюдения поверх ящика
np.random.seed(42)
for i, (grp, col) in enumerate(zip(groups, ["#2980B9","#C0392B"]), 1):
    jitter = np.random.uniform(-0.08, 0.08, len(grp))
    ax.scatter([i + j for j in jitter], grp, color=col, alpha=0.7, s=60, zorder=5)

ax.set_ylabel("risk_composite", fontsize=10)
ax.set_title(f"MOEX MRSV: риск IN vs OUT\nMann-Whitney p = {pval:.3f}", fontsize=11, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.text(0.97, 0.97, f"IN median = {in_idx.median():.2f}\nOUT median = {out_idx.median():.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.8))

# Справа: горизонтальные бары, цвет по принадлежности к MRSV
ax2 = axes[1]
df_s = risk_df.sort_values("risk_composite", ascending=True)
colors = ["#2980B9" if v else "#C0392B" for v in df_s["in_mrsv"]]
ax2.barh(df_s["company"], df_s["risk_composite"], color=colors,
         edgecolor="black", linewidth=0.4)
ax2.set_xlabel("risk_composite", fontsize=10)
ax2.set_title("Все компании: синий = в MRSV, красный = вне", fontsize=10, fontweight="bold")
ax2.grid(axis="x", alpha=0.3)

from matplotlib.patches import Patch
ax2.legend(handles=[Patch(color="#2980B9", label="В MRSV (n=17)"),
                    Patch(color="#C0392B", label="Вне MRSV (n=10)")],
           loc="lower right", fontsize=9)

plt.tight_layout()
fig_path = os.path.join(FIGURES, "moex_validation.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"Saved: results/figures/moex_validation.png")
plt.close()

# ── Примечательные случаи ────────────────────────────────────────────────────
print(f"\nТоп-5 по риску В MRSV:")
print(risk_df[risk_df["in_mrsv"]].nlargest(5, "risk_composite")[
    ["company","risk_composite","in_mrsv"]].to_string(index=False))
print(f"\nТоп-5 по риску ВНЕ MRSV:")
print(risk_df[~risk_df["in_mrsv"]].nlargest(5, "risk_composite")[
    ["company","risk_composite","in_mrsv"]].to_string(index=False))
