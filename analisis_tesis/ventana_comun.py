"""H4: análisis en la ventana común (19/09 al 27/11/2026), Tabla 14 y Figura 7 (decisiones 0192 a 0194).

Lee las re-ejecuciones que deja `hacia_adelante.py` (salida_h4/adelante_crudo.pkl) y recorta todas
las estrategias a la misma ventana, la única posterior a todo el experimento.

Uso: python analisis_tesis/ventana_comun.py
Escribe salida_h4/adelante_ventana_comun*.json/csv y salida_h4/fig7_hacia_adelante.png.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from team_agent.data.market_data import load  # noqa: E402

OUT = Path(__file__).parent / "salida_h4"
INICIO, FIN = "2026-09-18", "2026-11-27"
MEMORIA = {"xauusd", "btcusd", "ndx"}
SEMILLA = 20261129


def series():
    raw = pd.read_pickle(OUT / "adelante_crudo.pkl")
    raw = raw[raw.veredicto.isin(["identica", "solo_ultima_barra"]) & raw.serie.notna()]
    s = {}
    for _, r in raw.iterrows():
        x = pd.read_json(io.StringIO(r.serie), typ="series")
        x = x[x.index > INICIO]
        if len(x) >= 10 and x.std() > 0:
            s[(r.brazo, r.id)] = (r.aprobada, r.symbol, x)
    return s


def precio_diario(sym):
    d = load(sym, "1h", source="broker")["close"].resample("1D").last().dropna()
    return d


def main():
    S = series()
    defl = pd.read_csv(OUT / "deflacion_por_estrategia.csv")[["brazo", "id", "p_real", "p_fwd_pos"]]
    d = pd.DataFrame([dict(brazo=k[0], id=k[1], aprobada=v[0], symbol=v[1], ret=v[2].sum(),
                           t=v[2].mean() / v[2].std() * np.sqrt(len(v[2])))
                      for k, v in S.items()]).merge(defl, on=["brazo", "id"], how="left")
    d.to_csv(OUT / "adelante_ventana_comun_por_estrategia.csv", index=False)
    out, apr = {}, d[d.aprobada]
    for (b, a), g in d.groupby(["brazo", "aprobada"]):
        k = int((g.ret > 0).sum())
        lo, hi = stats.binomtest(k, len(g)).proportion_ci()
        out[f"{b}_{'apr' if a else 'rech'}"] = dict(n=len(g), positivas=k / len(g), ic=[lo, hi],
                                                    predicho=g.p_fwd_pos.mean(), t_mediano=g.t.median())
    for b, g in d.groupby("brazo"):
        out[f"apr_vs_rech_{b}_p"] = stats.mannwhitneyu(g[g.aprobada].t, g[~g.aprobada].t,
                                                       alternative="greater").pvalue
    out["mesa_vs_control_p"] = stats.mannwhitneyu(apr[apr.brazo == "mesa"].t,
                                                  apr[apr.brazo == "control"].t).pvalue
    mem = apr.symbol.str.split("-").apply(lambda xs: any(x in MEMORIA for x in xs))
    out["memorizacion"] = dict(t_mem=apr[mem].t.median(), t_resto=apr[~mem].t.median(),
                               p=stats.mannwhitneyu(apr[mem].t, apr[~mem].t).pvalue)
    out["spearman_preal_t"] = stats.spearmanr(apr.p_real, apr.t)[0]

    # Cartera a pesos iguales contra comprar y mantener a igual volatilidad
    rng = np.random.default_rng(SEMILLA)
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)  # noqa: E731
    valores = {}
    for b in ("control", "mesa"):
        ks = [k for k in S if k[0] == b and S[k][0]]
        cart = pd.concat({k[1]: S[k][2] for k in ks}, axis=1).fillna(0).mean(axis=1)
        syms = sorted({S[k][1].split("-")[0] for k in ks})
        bm = pd.concat([precio_diario(s).pct_change().rename(s) for s in syms], axis=1).mean(axis=1)
        bm = bm.reindex(cart.index).fillna(0)
        bm = bm * (cart.std() / bm.std())
        n, boots = len(cart), []
        for _ in range(5000):
            idx = np.concatenate([np.arange(s0, min(s0 + 5, n)) for s0 in rng.integers(0, n, n // 5 + 1)])[:n]
            boots.append(sh(cart.iloc[idx]) - sh(bm.iloc[idx]))
        out[f"cartera_{b}"] = dict(sharpe_cartera=sh(cart), sharpe_bench=sh(bm), dif=sh(cart) - sh(bm),
                                   ic=list(np.percentile(boots, [2.5, 97.5])))
        # Figura 7: retorno mediano de aprobadas, rechazadas y comprar y mantener
        g = d[d.brazo == b]
        bh = {s: (lambda w: w.iloc[-1] / w.iloc[0] - 1)(precio_diario(s)[INICIO:FIN]) for s in syms}
        valores[b] = [100 * g[g.aprobada].ret.median(), 100 * g[~g.aprobada].ret.median(),
                      100 * g[g.aprobada].symbol.map(lambda x: bh[x.split("-")[0]]).median()]
    (OUT / "adelante_ventana_comun.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    (OUT / "fig7_valores.json").write_text(json.dumps(valores, default=float), "utf-8")
    figura(valores)
    print(json.dumps(out, indent=1, default=float))


def figura(val):
    """Figura 10: retorno mediano por grupo, con los equipos en los colores de estilo.py."""
    sys.path.insert(0, str(Path(__file__).parent))
    import estilo as E
    E.aplicar()
    fig, ax = E.figura(3.4)
    grupos = ["Aprobadas", "Rechazadas", "Comprar y mantener\nsus activos"]
    x, w = np.arange(3), 0.36
    for k, clave in enumerate(["control", "mesa"]):
        nombre, color = E.EQUIPOS[clave]
        xs = x + (k - 0.5) * (w + 0.03)
        ax.bar(xs, val[clave], w, color=color, label=nombre, zorder=3)
        for xb, vb in zip(xs, val[clave]):
            ax.text(xb, vb - 0.35, f"{vb:.1f}%".replace(".", ",").replace("-", "−"),
                    ha="center", va="top", fontsize=8)
    ax.axhline(0, color=E.BORDE, lw=0.8, zorder=4)
    ax.set_ylim(min(min(v) for v in val.values()) - 2.5, 1)
    ax.set_xticks(x, grupos)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.xaxis.set_ticks_position("top")
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y")
    from matplotlib.ticker import MultipleLocator
    ax.yaxis.set_major_locator(MultipleLocator(4))
    E.coma_decimal(ax.yaxis, 0)
    ax.set_ylabel("Retorno mediano (%)")
    ax.legend(loc="lower left")
    E.guardar(fig, OUT / "fig7_hacia_adelante.png")


if __name__ == "__main__":
    main()
