"""Análisis H1: mesa autónoma (30 sesiones limpias, decisión 0179 de la rama de corrida)
contra el control lineal con el mismo laboratorio v2 (sesiones 391-420).

Uso: python analisis_tesis/analisis_mesa.py [ruta_db_mesa]
Escribe analisis_tesis/salida_mesa/ con tablas CSV y figuras.
"""
import sys
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from team_agent.config.universe import NUCLEO  # noqa: E402

DIR_CONTROL = REPO / "experiment-claude"
DIR_MESA = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / "mesa" / "experiment-mesa")
SHA = "9cb19fea3ab546bc481ba391bb355cab37a52d65709955b27d4633e7e8704499"
OUT = Path(__file__).parent / "salida_mesa"
OUT.mkdir(exist_ok=True)
SPLITS = {"aapl", "tsla"}

LIMPIAS_SQL = """select session_num from mesa_sessions m
where termino='ok' and n_envios>=presupuesto
  and (select count(*) from strategies s where s.team='claude-mesa'
       and s.session_num=m.session_num)>=20 order by session_num"""


def cargar(dirx, team, sesiones):
    c = sqlite3.connect(dirx / "experiment.db")
    q = f"""select s.id, s.session_num, s.name, s.symbol, s.timeframe, s.status,
              i.status as idea_status, i.strategy_type
            from strategies s left join ideas i on i.strategy_id = s.id
            where s.team = ? and s.session_num in ({','.join('?' * len(sesiones))})"""
    st = pd.read_sql(q, c, params=[team, *sesiones])
    bt = pd.read_sql("select strategy_id, phase, sharpe, max_dd, total_return, n_trades, returns_file "
                     "from backtest_results", c)
    vr = pd.read_sql("select strategy_id, deflated_sharpe from validation_reports", c)
    ses = pd.read_sql(f"select * from sessions where team=? and session_num in "
                      f"({','.join('?' * len(sesiones))})", c, params=[team, *sesiones])
    return c, st, bt, vr, ses


def newcombe(k1, n1, k2, n2):
    def wilson(k, n):
        z = 1.959964
        p = k / n
        d = 1 + z * z / n
        centro = (p + z * z / (2 * n)) / d
        m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return centro - m, centro + m
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


FAMILIAS = {"tendencia": "trend_following", "trend": "trend_following", "ruptura": "breakout",
            "volatility_breakout": "breakout", "reversion": "mean_reversion",
            "primas": "premium", "overnight_risk_premium": "premium", "volatility_premium": "premium",
            "carry_premium": "premium"}


def familia(t):
    t = str(t).strip().lower()
    return FAMILIAS.get(t, t)


def nucleo(sym):
    return all(p in NUCLEO for p in str(sym).split("-"))


def toca_split(sym):
    return any(p in SPLITS for p in str(sym).split("-"))


def main():
    cm = sqlite3.connect(DIR_MESA / "experiment.db")
    lim = [r[0] for r in cm.execute(LIMPIAS_SQL)]
    ms = pd.read_sql("select * from mesa_sessions", cm).set_index("session_num").loc[lim]
    ctrl_ses = list(range(391, 421))

    _, st_m, bt_m, vr_m, ses_m = cargar(DIR_MESA, "claude-mesa", lim)
    _, st_c, bt_c, vr_c, ses_c = cargar(DIR_CONTROL, "claude-cli", ctrl_ses)
    assert set(ses_m.config_sha) == {SHA} and set(ses_c.config_sha) == {SHA}

    filas = []
    res = {}
    for nombre, st, ses, envios in [
            ("mesa", st_m, ses_m, ms.n_envios.sum()),
            ("control", st_c, ses_c, ses_c.n_ideas_generated.sum())]:
        st = st.assign(aprob=st.status.eq("ACTIVE"), nuc=st.symbol.map(nucleo),
                       split=st.symbol.map(toca_split))
        res[nombre] = st
        tok = (ses.input_tokens.fillna(0) + ses.output_tokens.fillna(0)).sum()
        if nombre == "mesa":
            tok += ms.tokens_subagentes.fillna(0).sum()
        filas.append({
            "brazo": nombre, "sesiones": len(ses), "envios": int(envios),
            "estrategias": len(st), "aprobadas": int(st.aprob.sum()),
            "tasa_%": 100 * st.aprob.sum() / envios,
            "envios_nucleo": int(st.nuc.sum()), "aprobadas_nucleo": int((st.aprob & st.nuc).sum()),
            "aprobadas_sin_aapl_tsla": int((st.aprob & ~st.split).sum()),
            "tokens_M": tok / 1e6, "aprobadas_por_Mtok": st.aprob.sum() / (tok / 1e6),
            "duracion_mediana_min": ses.duration_seconds.median() / 60,
            "memory_mode": ",".join(sorted(set(ses.memory_mode))),
        })
    t = pd.DataFrame(filas)
    t["tasa_nucleo_%"] = 100 * t.aprobadas_nucleo / t.envios_nucleo
    t.to_csv(OUT / "resumen_brazos.csv", index=False)
    print(t.T.to_string())

    m, c = t.iloc[0], t.iloc[1]
    print("\n== H1: tasa de aprobación (unidad: envío) ==")
    for etiqueta, km, nm, kc, nc in [
            ("universo completo", m.aprobadas, m.envios, c.aprobadas, c.envios),
            ("solo núcleo", m.aprobadas_nucleo, m.envios_nucleo, c.aprobadas_nucleo, c.envios_nucleo),
            ("sin aapl/tsla", m.aprobadas_sin_aapl_tsla, m.envios, c.aprobadas_sin_aapl_tsla, c.envios)]:
        orr, p = stats.fisher_exact([[km, nm - km], [kc, nc - kc]])
        lo, hi = newcombe(km, nm, kc, nc)
        print(f"{etiqueta}: mesa {km}/{nm} ({100*km/nm:.1f}%) control {kc}/{nc} ({100*kc/nc:.1f}%) "
              f"OR={orr:.2f} Fisher p={p:.2e} dif={100*(km/nm-kc/nc):.1f} pp IC95 [{100*lo:.1f}; {100*hi:.1f}]")

    por_ses_m = res["mesa"].groupby("session_num").aprob.sum().reindex(lim, fill_value=0)
    por_ses_c = ses_c.set_index("session_num").n_approved.reindex(ctrl_ses, fill_value=0)
    u, pu = stats.mannwhitneyu(por_ses_m, por_ses_c, alternative="two-sided")
    print(f"Mann-Whitney por sesión: mesa mediana {por_ses_m.median()} (rango {por_ses_m.min()}-{por_ses_m.max()}), "
          f"control mediana {por_ses_c.median()} (rango {por_ses_c.min()}-{por_ses_c.max()}), p={pu:.2e}")
    pd.DataFrame({"mesa": por_ses_m.values, "control": por_ses_c.values}).to_csv(OUT / "aprobadas_por_sesion.csv", index=False)

    print("\n== Tandas de la mesa (bloques de 10 limpias) ==")
    for i in range(3):
        bloque = lim[10 * i:10 * i + 10]
        k = int(por_ses_m.loc[bloque].sum())
        print(f"tanda {i+1} (sesiones {bloque[0]}-{bloque[-1]}): {k}/230 = {100*k/230:.1f}%")
    print("control por bloques de 10:", [int(por_ses_c.iloc[10*i:10*i+10].sum()) for i in range(3)])

    print("\n== Calidad de las aprobadas ==")
    calidad = []
    for nombre, st, bt, vr in [("mesa", res["mesa"], bt_m, vr_m), ("control", res["control"], bt_c, vr_c)]:
        a = st[st.aprob]
        oos = bt[bt.phase.eq("outsample")].drop_duplicates("strategy_id").set_index("strategy_id")
        ins = bt[bt.phase.eq("insample")].drop_duplicates("strategy_id").set_index("strategy_id")
        dsr = vr.drop_duplicates("strategy_id", keep="last").set_index("strategy_id").deflated_sharpe
        d = pd.DataFrame({"brazo": nombre, "sharpe_oos": oos.sharpe.reindex(a.id).values,
                          "sharpe_is": ins.sharpe.reindex(a.id).values,
                          "maxdd_oos": oos.max_dd.reindex(a.id).values,
                          "trades_oos": oos.n_trades.reindex(a.id).values,
                          "dsr": dsr.reindex(a.id).values,
                          "familia": a.strategy_type.map(familia).values, "symbol": a.symbol.values,
                          "timeframe": a.timeframe.values, "id": a.id.values})
        calidad.append(d)
    q = pd.concat(calidad)
    q.to_csv(OUT / "aprobadas.csv", index=False)
    print(q.groupby("brazo")[["sharpe_is", "sharpe_oos", "maxdd_oos", "trades_oos", "dsr"]].median().round(3).to_string())
    u, p = stats.mannwhitneyu(q[q.brazo == "mesa"].sharpe_oos.dropna(), q[q.brazo == "control"].sharpe_oos.dropna())
    print(f"Sharpe OOS mesa vs control: Mann-Whitney p={p:.3f}")
    print("fracción con Sharpe OOS > 0:", q.groupby("brazo").sharpe_oos.apply(lambda s: round((s > 0).mean(), 3)).to_dict())

    print("\n== Concentración de las aprobadas ==")
    for nombre in ["mesa", "control"]:
        d = q[q.brazo == nombre]
        celdas = d.groupby(["familia", "symbol", "timeframe"]).size().sort_values(ascending=False)
        fam = d.familia.value_counts(normalize=True)
        sym = d.symbol.value_counts(normalize=True)
        hhi = float((sym ** 2).sum())
        print(f"{nombre}: {len(d)} aprobadas, {d.symbol.nunique()} instrumentos, {d.familia.nunique()} familias, "
              f"{len(celdas)} celdas; top-3 instrumentos {sym.head(3).round(2).to_dict()}; "
              f"top-3 familias {fam.head(3).round(2).to_dict()}; HHI instrumentos {hhi:.3f}; "
              f"celda más repetida {celdas.index[0]} x{celdas.iloc[0]}")

    print("\n== Correlación entre aprobadas (retornos diarios OOS) ==")
    for nombre, dirx, bt in [("mesa", DIR_MESA, bt_m), ("control", DIR_CONTROL, bt_c)]:
        ids = q[q.brazo == nombre].id
        files = bt[bt.phase.eq("outsample") & bt.strategy_id.isin(ids)].drop_duplicates("strategy_id")
        series = {}
        for r in files.itertuples():
            f = dirx / str(r.returns_file).replace("\\", "/")
            if f.exists():
                s = pd.read_parquet(f).iloc[:, 0]
                series[r.strategy_id] = s.resample("1D").sum()
        R = pd.DataFrame(series).fillna(0)
        C = R.corr().values
        iu = np.triu_indices_from(C, 1)
        vals = C[iu][~np.isnan(C[iu])]
        print(f"{nombre}: {R.shape[1]} series; mediana rho {np.median(vals):.3f}; "
              f"pares con rho>0,7: {100*(vals>0.7).mean():.1f}%")
        sub = q[(q.brazo == nombre) & (q.symbol == "xauusd") & (q.timeframe == "4h")].id
        sub = [x for x in sub if x in R.columns]
        if len(sub) > 2:
            Cs = R[sub].corr().values
            iu2 = np.triu_indices_from(Cs, 1)
            print(f"  {nombre} xauusd 4h: {len(sub)} series, mediana rho {np.nanmedian(Cs[iu2]):.3f}, "
                  f"pares rho>0,7 {100*np.nanmean(Cs[iu2] > 0.7):.1f}%")

    print("\n== Mesa: dinámica interna (sesiones limpias) ==")
    print(ms[["n_descartadas", "n_revisiones", "n_forense", "n_iteraciones_enviadas",
              "aprobadas_de_iteracion", "n_celda_saturada", "n_idea_invalida", "n_turnos"]].describe().round(1).to_string())
    print("aprobadas que vienen de iteraciones:", int(ms.aprobadas_de_iteracion.sum()))

    # Figuras 8 y 9, con el estilo común (estilo.py): pipeline en azul claro, mesa en azul
    sys.path.insert(0, str(Path(__file__).parent))
    import estilo as E
    E.aplicar()
    ses = np.arange(1, 31)
    fig, ax = E.figura(3.3)
    for clave, serie, marca in [("control", por_ses_c, "s"), ("mesa", por_ses_m, "o")]:
        nombre, color = E.EQUIPOS[clave]
        ax.plot(ses, serie.values, marker=marca, color=color, lw=1.2, label=nombre, zorder=3)
        med = serie.median()
        ax.plot([0.3, 30.4], [med, med], color=color, lw=0.9, ls=(0, (4, 3)), zorder=2)
        ax.text(30.6, med, f"mediana {med:g}", va="center", fontsize=8, color=E.TINTA)
    ax.set_xlim(0.3, 34)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y")
    ax.set_xlabel("Sesión limpia (orden de ejecución)")
    ax.set_ylabel("Estrategias aprobadas\n(de 23 envíos)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.08))
    E.guardar(fig, OUT / "fig4_aprobadas_por_sesion.png")

    fig, ax = E.figura(3.3)
    rng = np.random.default_rng(0)
    for k, clave in enumerate(["control", "mesa"]):
        nombre, color = E.EQUIPOS[clave]
        v = q[q.brazo == clave].sharpe_oos.dropna().values
        b = ax.boxplot([v], positions=[k], widths=0.45, patch_artist=True, showfliers=False,
                       medianprops=dict(color="white" if clave == "mesa" else E.TINTA, lw=1.6),
                       boxprops=dict(facecolor=color, edgecolor=E.BORDE, lw=0.8),
                       whiskerprops=dict(color=E.BORDE, lw=0.8), capprops=dict(color=E.BORDE, lw=0.8))
        ax.scatter(k + 0.34 + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=E.TINTA, alpha=0.45,
                   lw=0, zorder=3)
        ax.text(k - 0.27, np.median(v), f"{np.median(v):.2f}".replace(".", ","), ha="right",
                va="center", fontsize=8)
    ax.axhline(0, color=E.BORDE, lw=0.8)
    ax.set_xticks([0, 1], [E.EQUIPOS["control"][0], E.EQUIPOS["mesa"][0]])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y")
    E.coma_decimal(ax.yaxis, 1)
    ax.set_ylabel("Sharpe fuera de muestra\n(anualizado)")
    E.guardar(fig, OUT / "fig5_sharpe_oos.png")


if __name__ == "__main__":
    main()
