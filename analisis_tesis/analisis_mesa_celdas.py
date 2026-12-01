"""Complemento de analisis_mesa.py: de dónde sale la ventaja de la mesa.

1. Descomposición por celda: tasa dentro y fuera de las tres celdas más usadas por la mesa.
2. Número efectivo de estrategias independientes (ratio de participación de los autovalores
   de la correlación de retornos diarios fuera de muestra).
3. Comparación de las aprobadas contra comprar y mantener y contra la referencia sin habilidad.

Requiere haber corrido antes analisis_mesa.py (lee salida_mesa/aprobadas.csv).
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DIR_CONTROL = REPO / "experiment-claude"
DIR_MESA = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / "mesa" / "experiment-mesa")
OUT = Path(__file__).parent / "salida_mesa"
TOP = {("xauusd", "4h"), ("btcusd", "4h"), ("ndx", "4h")}
LIMPIAS_SQL = """select session_num from mesa_sessions m
where termino='ok' and n_envios>=presupuesto
  and (select count(*) from strategies s where s.team='claude-mesa'
       and s.session_num=m.session_num)>=20 order by session_num"""


def estrategias(dirx, team, sesiones):
    c = sqlite3.connect(dirx / "experiment.db")
    d = pd.read_sql(f"select session_num, symbol, timeframe, status from strategies where team='{team}' "
                    f"and session_num in ({','.join(map(str, sesiones))})", c)
    d["top"] = [(a, b) in TOP for a, b in zip(d.symbol, d.timeframe)]
    d["ap"] = d.status.eq("ACTIVE")
    return d


def main():
    lim = [r[0] for r in sqlite3.connect(DIR_MESA / "experiment.db").execute(LIMPIAS_SQL)]
    m = estrategias(DIR_MESA, "claude-mesa", lim)
    c = estrategias(DIR_CONTROL, "claude-cli", range(391, 421))

    print("== 1. Descomposición por celda (xauusd, btcusd y ndx a 4h) ==")
    for nombre, d in [("mesa", m), ("control", c)]:
        g = d.groupby("top").ap.agg(["sum", "count"])
        print(f"{nombre}: envíos a las celdas {g.loc[True, 'count']}/{len(d)} ({100*d.top.mean():.1f}%); "
              f"tasa dentro {100*g.loc[True,'sum']/g.loc[True,'count']:.1f}%, "
              f"fuera {100*g.loc[False,'sum']/g.loc[False,'count']:.1f}%")
    for etiqueta, mm, cc in [("dentro", m[m.top], c[c.top]), ("fuera", m[~m.top], c[~c.top])]:
        orr, p = stats.fisher_exact([[mm.ap.sum(), len(mm) - mm.ap.sum()], [cc.ap.sum(), len(cc) - cc.ap.sum()]])
        print(f"  {etiqueta} de las celdas: OR={orr:.2f} p={p:.3g}")
    w = m.top.mean()
    td, tf = c[c.top].ap.mean(), c[~c.top].ap.mean()
    contrafactual = w * td + (1 - w) * tf
    brecha = m.ap.mean() - c.ap.mean()
    print(f"  tasa que tendría el control con el reparto de la mesa: {100*contrafactual:.1f}% "
          f"-> el reparto explica {100*(contrafactual - c.ap.mean())/brecha:.0f}% de la brecha")
    hist = estrategias(DIR_CONTROL, "claude-cli", range(1, 417))
    print(f"  historia del control hasta S0 (sesión 416): celdas {hist[hist.top].ap.sum()}/{hist.top.sum()} "
          f"({100*hist[hist.top].ap.mean():.1f}%), resto {hist[~hist.top].ap.sum()}/{(~hist.top).sum()} "
          f"({100*hist[~hist.top].ap.mean():.1f}%)")

    q = pd.read_csv(OUT / "aprobadas.csv")
    print("\n== 2. Número efectivo de estrategias independientes ==")
    print("== 3. Contra comprar y mantener y contra la referencia sin habilidad ==")
    for nombre, dirx in [("mesa", DIR_MESA), ("control", DIR_CONTROL)]:
        con = sqlite3.connect(dirx / "experiment.db")
        ids = q[q.brazo == nombre].id.tolist()
        bt = pd.read_sql("select strategy_id, returns_file from backtest_results where phase='outsample'", con)
        bt = bt.drop_duplicates("strategy_id").set_index("strategy_id")
        series = {i: pd.read_parquet(dirx / str(bt.loc[i, "returns_file"]).replace("\\", "/")).iloc[:, 0]
                  .resample("1D").sum() for i in ids}
        lam = np.linalg.eigvalsh(pd.DataFrame(series).fillna(0).corr().fillna(0).values)
        lam = lam[lam > 0]
        v = pd.read_sql("select strategy_id, tiempo_en_mercado, sharpe_referencia, sharpe_sin_habilidad "
                        "from validation_reports", con).drop_duplicates("strategy_id", keep="last").set_index("strategy_id")
        d = q[q.brazo == nombre].set_index("id").join(v)
        print(f"{nombre}: N={len(ids)}, N efectivo={lam.sum()**2/(lam**2).sum():.1f}; "
              f"tiempo en mercado mediano {d.tiempo_en_mercado.median():.2f}; "
              f"Sharpe OOS > comprar y mantener {100*(d.sharpe_oos > d.sharpe_referencia).mean():.0f}%; "
              f"> referencia sin habilidad {100*(d.sharpe_oos > d.sharpe_sin_habilidad).mean():.0f}% "
              f"(exceso mediano {(d.sharpe_oos - d.sharpe_sin_habilidad).median():.2f})")


if __name__ == "__main__":
    main()
