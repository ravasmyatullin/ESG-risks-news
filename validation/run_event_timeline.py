"""
Event-Timeline Validation
Проверяет, порождают ли известные ESG-события измеримые всплески риска
в соответствующем квартале (данные: risk_scores_quarterly_v2.csv).

Условие захвата (CAUGHT): значение риска в квартале события >= 75-го перцентиля
истории этой компании по данному измерению.
"""
import os

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Пути формируются относительно корня репозитория, чтобы скрипт работал
# на любой машине без правки абсолютных путей
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(BASE, "results", "tables")
FIGS   = os.path.join(BASE, "results", "figures")

# ── Список событий ────────────────────────────────────────────────────────────
# Поля: company, yq (квартал события), dim (измерение риска),
#        event (описание), case_study (True = уже разобрано как кейс)
EVENTS = [
    # Контрольная группа: кейс-стади (ожидаем захват)
    dict(company="Норникель",   yq="2020-Q2", dim="risk_E",
         event="Разлив р.Амбарная 29.05.2020 (21 тыс.т дизтоплива)",
         case_study=True),
    dict(company="Норникель",   yq="2021-Q1", dim="risk_E",
         event="Судебные разбирательства, штраф 147 млрд руб.",
         case_study=True),
    dict(company="Wildberries", yq="2024-Q1", dim="risk_S",
         event="Пожар склада Шушары 13.01.2024",
         case_study=True),
    dict(company="Wildberries", yq="2024-Q3", dim="risk_G",
         event="Корпоративный конфликт Бакальчук, август 2024",
         case_study=True),
    dict(company="Лукойл",      yq="2025-Q4", dim="risk_G",
         event="Санкции SDN США+UK, деконсолидация ноябрь 2025",
         case_study=True),

    # Новые события (не входят в кейс-стади) — тест обобщаемости метода
    dict(company="Сбербанк",    yq="2022-Q1", dim="risk_G",
         event="Санкции ЕС/США, отключение от SWIFT 24.02.2022",
         case_study=False),
    dict(company="ВТБ",         yq="2022-Q1", dim="risk_G",
         event="Санкции, заморозка зарубежных активов 24.02.2022",
         case_study=False),
    dict(company="Газпром",     yq="2022-Q3", dim="risk_G",
         event="Прекращение поставок газа в ЕС + взрывы СП-1/СП-2",
         case_study=False),
    dict(company="Аэрофлот",    yq="2022-Q1", dim="risk_S",
         event="Закрытие европейского неба 28.02.2022, отмена рейсов",
         case_study=False),
    dict(company="Яндекс",      yq="2023-Q4", dim="risk_G",
         event="Объявление о продаже Yandex N.V., реструктуризация",
         case_study=False),
    dict(company="Норникель",   yq="2021-Q3", dim="risk_G",
         event="Выплата штрафа 147 млрд руб. Росприроднадзору",
         case_study=False),
    dict(company="Новатэк",     yq="2023-Q4", dim="risk_G",
         event="Санкции США против Arctic LNG 2, ноябрь 2023",
         case_study=False),
]

# ── Загрузка квартальных данных ──────────────────────────────────────────────
q = pd.read_csv(os.path.join(TABLES, "risk_scores_quarterly_v2.csv"))

# ── Оценка каждого события ───────────────────────────────────────────────────
# Порог выбран на уровне 75-го перцентиля истории компании:
# это стандартный подход для выявления аномальных значений в малых выборках
records = []
for ev in EVENTS:
    co, yq, dim = ev["company"], ev["yq"], ev["dim"]
    co_hist = q[q["company"] == co][dim].dropna()
    row = q[(q["company"] == co) & (q["yq"] == yq)]

    if row.empty:
        records.append({**ev, "value": np.nan, "p75": np.nan,
                        "verdict": "NO DATA", "low_n": True})
        continue

    value  = row[dim].values[0]
    low_n  = row["low_n"].values[0]
    n_art  = row["n_articles"].values[0]
    p75    = co_hist.quantile(0.75)
    p50    = co_hist.quantile(0.50)

    if value >= p75:
        verdict = "CAUGHT"
    elif value >= p50:
        # Значение выше медианы, но не достигает p75 — частичное совпадение
        verdict = "PARTIAL"
    else:
        verdict = "MISSED"

    records.append({**ev, "value": round(value, 3),
                    "p75": round(p75, 3), "p50": round(p50, 3),
                    "n_articles": n_art, "low_n": low_n,
                    "verdict": verdict})

df_ev = pd.DataFrame(records)

# ── Вывод результатов ────────────────────────────────────────────────────────
print("=== Event-Timeline Validation ===\n")
print(f"{'#':<3} {'Company':<13} {'Quarter':<8} {'Dim':<9} {'Value':>6} {'p75':>6} {'Verdict':<9} {'LowN':<5} {'Case'}")
print("-" * 90)
for i, r in df_ev.iterrows():
    flag = "⚠" if r["low_n"] else " "
    cs   = "✓" if r["case_study"] else "NEW"
    print(f"{i+1:<3} {r['company']:<13} {r['yq']:<8} {r['dim']:<9} "
          f"{r['value']:>6.3f} {r['p75']:>6.3f} {r['verdict']:<9} {flag:<5} {cs}")

print()
total   = len(df_ev)
caught  = (df_ev["verdict"] == "CAUGHT").sum()
partial = (df_ev["verdict"] == "PARTIAL").sum()
missed  = (df_ev["verdict"] == "MISSED").sum()

# Отдельная статистика для новых событий (не кейс-стади)
novel = df_ev[~df_ev["case_study"]]
n_caught_novel  = (novel["verdict"] == "CAUGHT").sum()
n_partial_novel = (novel["verdict"] == "PARTIAL").sum()
n_missed_novel  = (novel["verdict"] == "MISSED").sum()

print(f"ИТОГО ({total} событий):")
print(f"  CAUGHT  (>= p75): {caught}  ({caught/total*100:.0f}%)")
print(f"  PARTIAL (>= p50): {partial}  ({partial/total*100:.0f}%)")
print(f"  MISSED  (< p50):  {missed}  ({missed/total*100:.0f}%)")
print(f"\nТолько новые события ({len(novel)}):")
print(f"  CAUGHT: {n_caught_novel}  PARTIAL: {n_partial_novel}  MISSED: {n_missed_novel}")

# ── Сохранение CSV ───────────────────────────────────────────────────────────
df_ev.to_csv(os.path.join(TABLES, "event_timeline_validation.csv"), index=False)
print(f"\nSaved: results/tables/event_timeline_validation.csv")

# ── Визуализация ─────────────────────────────────────────────────────────────
COLORS = {"CAUGHT": "#27AE60", "PARTIAL": "#F39C12", "MISSED": "#E74C3C", "NO DATA": "#95A5A6"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Слева: горизонтальные бары — значение риска vs порог p75
ax = axes[0]
labels, values, p75s, colors_bar = [], [], [], []
for _, r in df_ev.iterrows():
    label = f"{r['company']} {r['yq']}\n{r['dim']} {'[NEW]' if not r['case_study'] else '[CS]'}"
    labels.append(label)
    values.append(r["value"])
    p75s.append(r["p75"])
    colors_bar.append(COLORS[r["verdict"]])

y = np.arange(len(labels))
ax.barh(y, values, color=colors_bar, edgecolor="black", linewidth=0.4, height=0.6, label="Фактический риск")
ax.scatter(p75s, y, marker="|", s=300, color="navy", linewidths=2, zorder=5, label="75-й перцентиль")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel("Значение риска в квартале события", fontsize=9)
ax.set_title("Event-Timeline: риск vs порог (p75)", fontsize=11, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
patches = [mpatches.Patch(color=COLORS[v], label=v) for v in ["CAUGHT","PARTIAL","MISSED"]]
ax.legend(handles=patches + [
    plt.Line2D([0],[0], marker="|", color="navy", lw=2, markersize=10, label="p75 порог")
], fontsize=8, loc="lower right")

# Справа: сводная диаграмма (donut)
ax2 = axes[1]
sizes  = [caught, partial, missed]
clrs   = [COLORS["CAUGHT"], COLORS["PARTIAL"], COLORS["MISSED"]]
explode = (0.05, 0.05, 0.05)
wedges, texts, autotexts = ax2.pie(
    sizes, labels=["CAUGHT", "PARTIAL", "MISSED"],
    colors=clrs, explode=explode, autopct="%1.0f%%",
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(width=0.55, edgecolor="white")
)
for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight("bold")
ax2.set_title(f"Итого: {total} событий\n"
              f"CAUGHT+PARTIAL = {caught+partial}/{total} ({(caught+partial)/total*100:.0f}%)",
              fontsize=11, fontweight="bold")

ax2.text(0, -1.35,
         f"Новые события: {n_caught_novel} CAUGHT + {n_partial_novel} PARTIAL + {n_missed_novel} MISSED "
         f"из {len(novel)}",
         ha="center", fontsize=9,
         bbox=dict(boxstyle="round", fc="#EBF5FB", ec="#2980B9", alpha=0.8))

plt.tight_layout()
fig.savefig(os.path.join(FIGS, "event_timeline_validation.png"), dpi=150, bbox_inches="tight")
print(f"Saved: results/figures/event_timeline_validation.png")
plt.close()
