"""EDA de los 35 instrumentos del universo para el capítulo de la tesis."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from team_agent.config.universe import UNIVERSE  # noqa: E402

OUT = Path(__file__).parent / "eda"
OUT.mkdir(exist_ok=True)
FIN = pd.Timestamp("2026-09-18 23:59")
CLASES = {"forex": "Divisas", "index_us": "Índices EE. UU.", "index_intl": "Índices intl.",
          "metals": "Metales", "energy": "Energía", "stocks_us": "Acciones EE. UU.", "crypto": "Cripto"}

# Días de cotización por año para anualizar: las criptomonedas cotizan todos los días
# (365); el resto, en días hábiles (252). Antes se usaba 252 para todos y la
# volatilidad de las criptomonedas quedaba subestimada en un factor √(252/365).
DIAS_ANIO = {"crypto": 365}
INICIO_EVAL = pd.Timestamp("2022-03-01")  # inicio aproximado del tramo de evaluación

filas, diarios, horarios = [], {}, {}
for ins in UNIVERSE:
    df = pd.read_parquet(REPO / "data" / "broker" / f"{ins.symbol}.parquet")
    df = df[(df.index >= pd.Timestamp(ins.start)) & (df.index <= FIN)]
    n_crudo = len(df)
    plana = (df.open == df.high) & (df.high == df.low) & (df.low == df.close) & (df.volume == 0)
    df = df[~plana]
    h = df["close"].resample("1h").last().dropna()
    r = np.log(h).diff().dropna()
    d = df["close"].resample("1D").last().dropna()
    diarios[ins.symbol] = np.log(d).diff().dropna()
    huecos = df.index.to_series().diff().dt.total_seconds() / 86400
    rd = diarios[ins.symbol]
    horarios[ins.symbol] = r
    k = np.sqrt(DIAS_ANIO.get(ins.asset_class, 252))
    anios = (df.index[-1] - df.index[0]).days / 365.25
    filas.append({
        "instrumento": ins.symbol, "clase": CLASES[ins.asset_class], "cohorte": ins.cohort,
        "inicio": df.index[0].date(), "fin": df.index[-1].date(), "anios": round(anios, 1),
        "barras_m5": len(df), "pct_planas": round(100 * plana.sum() / max(n_crudo, 1), 2),
        "hueco_max_dias": round(huecos.max(), 1),
        "ret_anual_pct": round(100 * (np.log(d.iloc[-1] / d.iloc[0]) / anios), 1),
        "vol_anual_pct": round(100 * rd.std() * k, 1),
        "vol_ajuste_pct": round(100 * rd[rd.index < INICIO_EVAL].std() * k, 1),
        "vol_evaluacion_pct": round(100 * rd[rd.index >= INICIO_EVAL].std() * k, 1),
        "acf1_r_1h": round(r.autocorr(1), 3),
        "acf1_absr_1h": round(r.abs().autocorr(1), 2),
        "acf24_absr_1h": round(r.abs().autocorr(24), 2),
        "ratio_vol_hora_max_min": round((lambda g: g.max() / g.min())(r.abs().groupby(r.index.hour).mean()), 1),
        "asimetria_1h": round(r.skew(), 2), "curtosis_1h": round(r.kurt(), 1),
        "ret_1h_max_abs_pct": round(100 * r.abs().max(), 2),
        "vol_ticks_mediana": int(df["volume"].median()),
    })

t = pd.DataFrame(filas)
t.to_csv(OUT / "resumen.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(t.to_string(index=False))
print("\nTOTAL barras:", t.barras_m5.sum())
print("\nPor clase:")
print(t.groupby("clase").agg(n=("instrumento", "count"), vol=("vol_anual_pct", "median"),
                             kurt=("curtosis_1h", "median"), barras=("barras_m5", "sum")).to_string())

nuc = [i.symbol for i in UNIVERSE if i.cohort == "nucleo"]
R = pd.DataFrame({s: diarios[s] for s in nuc}).dropna()
C = R.corr()
pares = C.where(np.triu(np.ones(C.shape, dtype=bool), 1)).stack().dropna().sort_values()
print("\nCorrelaciones diarias núcleo, n días:", len(R))
print("más altas:\n", pares.tail(6).round(2).to_string())
print("más bajas:\n", pares.head(4).round(2).to_string())
print("mediana |rho|:", round(pares.abs().median(), 2))

# Estabilidad: correlación de los retornos diarios año por año en los pares más correlacionados
anual = {}
for a, b in [("xbrusd", "xtiusd"), ("sp500", "ndx"), ("audusd", "nzdusd"), ("xauusd", "xagusd")]:
    x = pd.concat([diarios[a], diarios[b]], axis=1, join="inner").dropna()
    x.columns = ["a", "b"]
    anual[f"{a}-{b}"] = x.groupby(x.index.year).apply(lambda g: g.a.corr(g.b)).round(2)
anual = pd.DataFrame(anual)
anual.to_csv(OUT / "correlacion_anual.csv")
print("\nCorrelación anual de los pares más correlacionados:\n", anual.to_string())
print("rangos:", {c: (anual[c].min(), anual[c].max()) for c in anual})

print("\nAutocorrelación horaria: |acf1(r)| máx", t.acf1_r_1h.abs().max(),
      "| acf1(|r|)", t.acf1_absr_1h.min(), "a", t.acf1_absr_1h.max(),
      "| acf24(|r|)", t.acf24_absr_1h.min(), "a", t.acf24_absr_1h.max())
print("Ratio de volatilidad entre la hora más y menos volátil (mediana por clase):")
print(t.groupby("clase").ratio_vol_hora_max_min.median().to_string())
print("\nVolatilidad antes y después de", INICIO_EVAL.date())
print(t[["instrumento", "clase", "vol_ajuste_pct", "vol_evaluacion_pct"]].to_string(index=False))
print("mediana del cociente evaluación/ajuste:",
      round((t.vol_evaluacion_pct / t.vol_ajuste_pct).median(), 2),
      "| cambio >20%:", int(((t.vol_evaluacion_pct / t.vol_ajuste_pct - 1).abs() > 0.2).sum()), "de", len(t))

# ---------------- Figuras (estilo común en estilo.py) ----------------
sys.path.insert(0, str(Path(__file__).parent))
import estilo as E  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
E.aplicar()
clase_de = {i.symbol: CLASES[i.asset_class] for i in UNIVERSE}

# Figura 5: volatilidad anualizada por instrumento, agrupada por clase como la Figura 4
fig, ax = E.figura(6.4)
y, ticks, labs, cabeceras = 0, [], [], []
for c in E.ORDEN_CLASES:
    sub = t[t.clase == c].sort_values("vol_anual_pct", ascending=False)
    cabeceras.append((y, c))
    y += 1
    for _, r in sub.iterrows():
        ax.barh(y, r.vol_anual_pct, height=0.72, color=E.AZUL, lw=0)
        ticks.append(y); labs.append(r.instrumento)
        y += 1
    y += 0.5
for y0, c in cabeceras:
    ax.text(-0.11, y0, c, ha="left", va="center", fontsize=8.5, fontweight="bold",
            transform=ax.get_yaxis_transform())
ax.set_yticks(ticks, labs, fontsize=7.5)
ax.set_ylim(y - 0.5, -0.8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="x")
ax.set_xlabel("Volatilidad anualizada de los retornos diarios (%)")
E.guardar(fig, OUT / "fig1_volatilidad.png")

# Figura 6: matriz de correlación del núcleo, con separadores entre clases
fig, ax = E.figura(5.3)
im = ax.imshow(C.values, cmap=E.DIVERGENTE, vmin=-1, vmax=1)
ax.set_xticks(range(len(nuc)), nuc, rotation=90, fontsize=7.5)
ax.set_yticks(range(len(nuc)), nuc, fontsize=7.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cl = [clase_de[s] for s in nuc]
for k in range(1, len(nuc)):
    if cl[k] != cl[k - 1]:
        ax.axhline(k - 0.5, color="white", lw=2.2)
        ax.axvline(k - 0.5, color="white", lw=2.2)
cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
cb.set_label("Correlación de retornos diarios")
cb.outline.set_visible(False)
cb.set_ticks([-1, -0.5, 0, 0.5, 1])
E.coma_decimal(cb.ax.yaxis, 1)
E.guardar(fig, OUT / "fig2_correlacion.png")

# Figura 7: precio normalizado (base 100) de un representante por clase, un panel cada uno
rep = ["eurusd", "sp500", "gdaxi", "xauusd", "xbrusd", "nvda", "btcusd"]
series = {s: np.exp(diarios[s].cumsum()) * 100 for s in rep}
fig, axs = E.figura(5.6, nrows=4, ncols=2, sharex=True, sharey=True)
for ax, s in zip(axs.flat, rep):
    for o in rep:
        if o != s:
            ax.plot(series[o].index, series[o].values, lw=0.6, color=E.GRIS_CLARO)
    ax.plot(series[s].index, series[s].values, lw=1.2, color=E.AZUL)
    ax.set_title(f"{clase_de[s]}: {s}", fontsize=8.5)
    ax.grid(axis="y")
vacio = axs.flat[-1]
vacio.axis("off")
vacio.text(0.08, 0.5, "En azul, el instrumento del panel;\nen gris, los otros seis.",
           transform=vacio.transAxes, va="center", fontsize=8.5, color=E.TENUE)
a0 = axs.flat[0]
a0.set_yscale("log")
a0.set_yticks([30, 100, 300, 1000, 3000])
E.coma_decimal(a0.yaxis, 0)
a0.yaxis.set_minor_formatter(NullFormatter())
for ax in axs[:, 0]:
    ax.set_ylabel("Base 100 (log.)")
a0.xaxis.set_major_locator(mdates.YearLocator(2))
a0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axs[2, 1].tick_params(labelbottom=True)
E.guardar(fig, OUT / "fig3_precios.png")

print("\nfiguras en", OUT)
