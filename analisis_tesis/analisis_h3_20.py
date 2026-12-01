"""Análisis H3: la ablación del líder (PREREG-H3, decisiones 0185 y 0187).

No correr antes de que A1 y A2 tengan 10 sesiones limpias cada uno (enmienda 1, decisión 0189): el pre-registro
prohíbe mirar tasas intermedias. El script se niega si no están completas, salvo
con --humo (para probarlo sobre las copias de humo).

Uso: python analisis_tesis/analisis_h3.py [--humo]
Escribe analisis_tesis/salida_h3/ con tablas CSV y los datos de la Figura 6 (la escalera).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from team_agent.config.universe import NUCLEO  # noqa: E402

SHA = "9cb19fea3ab546bc481ba391bb355cab37a52d65709955b27d4633e7e8704499"
OUT = Path(__file__).parent / "salida_h3_20_exploratorio"
DIR_CONTROL = REPO / "experiment-claude"
DIR_MESA = REPO / "mesa" / "experiment-mesa"
BRAZOS = {"A1": ("experiment-h3-a1", "ninguno"), "A2": ("experiment-h3-a2", "thompson")}
OBJETIVO = 20  # extensión exploratoria, enmienda 2 (decisión 0196)
MESA_CELDAS = {("tendencia", "4h", "xauusd"), ("tendencia", "4h", "btcusd"),
               ("tendencia", "4h", "ndx")}


def nucleo(sym):
    return all(p in NUCLEO for p in str(sym).split("-"))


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


def limpias(c, asignador):
    filas = c.execute(
        "SELECT session_num, n_ideas_generated, dropped_at_coder, dropped_at_optimizer,"
        " dropped_at_gates FROM sessions WHERE team='claude-cli' AND session_num > 420"
        " AND finished_at IS NOT NULL AND config_sha=? AND memory_mode='v2' AND asignador=?"
        " ORDER BY session_num", (SHA, asignador)).fetchall()
    out = []
    for n, ideas, a, b, g in filas:
        apr = c.execute("SELECT count(*) FROM strategies WHERE team='claude-cli' AND"
                        " session_num=? AND status='ACTIVE'", (n,)).fetchone()[0]
        if (ideas or 0) > 0 and (ideas or 0) - (a or 0) - (b or 0) - (g or 0) - apr <= 2:
            out.append(n)
    return out[:OBJETIVO]


def estrategias(c, team, sesiones):
    q = (f"SELECT s.id, s.session_num, s.symbol, s.timeframe, s.status FROM strategies s"
         f" WHERE s.team=? AND s.session_num IN ({','.join('?' * len(sesiones))})")
    st = pd.read_sql(q, c, params=[team, *sesiones])
    from team_agent.agents.terreno import familia_de, instrumento_agregado
    st["familia"] = st.id.str.split("_").str[0].map(familia_de)
    st["celda"] = list(zip(st.familia, st.timeframe.str.lower(),
                           st.symbol.str.lower().map(instrumento_agregado)))
    return st.assign(aprob=st.status.eq("ACTIVE"), nuc=st.symbol.map(nucleo))


def resumen(nombre, st, horas, usd):
    return {"brazo": nombre, "envios": len(st), "aprobadas": int(st.aprob.sum()),
            "tasa_%": 100 * st.aprob.mean(), "envios_nucleo": int(st.nuc.sum()),
            "aprobadas_nucleo": int((st.aprob & st.nuc).sum()),
            "tasa_nucleo_%": 100 * st[st.nuc].aprob.mean(),
            "en_celdas_de_la_mesa_%": 100 * st.celda.isin(MESA_CELDAS).mean(),
            "horas": horas, "usd": usd}


def fisher(a, b, nuc=True):
    sa, sb = (a[a.nuc], b[b.nuc]) if nuc else (a, b)
    ka, na, kb, nb = int(sa.aprob.sum()), len(sa), int(sb.aprob.sum()), len(sb)
    orr, p = stats.fisher_exact([[ka, na - ka], [kb, nb - kb]])
    lo, hi = newcombe(ka, na, kb, nb)
    return {"k1": ka, "n1": na, "k2": kb, "n2": nb, "OR": orr, "p": p,
            "dif_pp": 100 * (ka / na - kb / nb), "ic_lo": 100 * lo, "ic_hi": 100 * hi}


def fraccion_de_brecha(ctrl, brazo, mesa, reps=10_000, semilla=0):
    """(tasa_brazo − tasa_control) / (tasa_mesa − tasa_control), con bootstrap por sesión."""
    def tasa(df, ses):
        sub = df[df.session_num.isin(ses)]
        return sub.aprob.mean()
    rng = np.random.default_rng(semilla)
    sc, sb, sm = (sorted(d.session_num.unique()) for d in (ctrl, brazo, mesa))
    punto = (brazo.aprob.mean() - ctrl.aprob.mean()) / (mesa.aprob.mean() - ctrl.aprob.mean())
    boot = []
    for _ in range(reps):
        rc = rng.choice(sc, len(sc)); rb = rng.choice(sb, len(sb)); rm = rng.choice(sm, len(sm))
        tc = pd.concat([ctrl[ctrl.session_num == s] for s in rc]).aprob.mean()
        tb = pd.concat([brazo[brazo.session_num == s] for s in rb]).aprob.mean()
        tm = pd.concat([mesa[mesa.session_num == s] for s in rm]).aprob.mean()
        if tm != tc:
            boot.append((tb - tc) / (tm - tc))
    return punto, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humo", action="store_true")
    ap.add_argument("--reps", type=int, default=10_000)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    datos, filas = {}, []
    for nombre, (carpeta, asig) in BRAZOS.items():
        d = REPO / (carpeta.replace("h3-", "h3-humo-") if a.humo else carpeta)
        c = sqlite3.connect(f"file:{d / 'experiment.db'}?mode=ro", uri=True)
        ses = limpias(c, asig)
        if len(ses) < OBJETIVO and not a.humo:
            raise SystemExit(f"{nombre}: {len(ses)} sesiones limpias; el pre-registro exige "
                             f"{OBJETIVO} antes de mirar")
        st = estrategias(c, "claude-cli", ses)
        horas = c.execute(f"SELECT sum(duration_seconds)/3600.0 FROM sessions WHERE team="
                          f"'claude-cli' AND session_num IN ({','.join('?' * len(ses))})",
                          ses).fetchone()[0] if ses else 0
        usd = c.execute(f"SELECT sum(cost_usd) FROM session_costs WHERE team='claude-cli' AND"
                        f" session_num IN ({','.join('?' * len(ses))})", ses).fetchone()[0] \
            if ses else 0
        datos[nombre] = st
        filas.append(resumen(nombre, st, horas, usd))
        if nombre == "A2":
            cum = [json.loads(r[0]) for r in c.execute(
                f"SELECT celdas_asignadas FROM sessions WHERE team='claude-cli' AND session_num IN"
                f" ({','.join('?' * len(ses))})", ses) if r[0]]
            fuera = sum(x["fuera_de_celda"] for x in cum)
            sin = sum(len(x["sin_cubrir"]) for x in cum)
            print(f"A2: {fuera} ideas fuera de su celda; {sin} celdas sin cubrir")

    cc = sqlite3.connect(f"file:{DIR_CONTROL / 'experiment.db'}?mode=ro", uri=True)
    datos["control"] = estrategias(cc, "claude-cli", list(range(391, 421)))
    if DIR_MESA.exists():
        cm = sqlite3.connect(f"file:{DIR_MESA / 'experiment.db'}?mode=ro", uri=True)
        lim = [r[0] for r in cm.execute(
            "select session_num from mesa_sessions m where termino='ok' and n_envios>=presupuesto"
            " and (select count(*) from strategies s where s.team='claude-mesa'"
            " and s.session_num=m.session_num)>=20 order by session_num")]
        datos["mesa"] = estrategias(cm, "claude-mesa", lim)
    for n in ("control", "mesa"):
        if n in datos:
            filas.append(resumen(n, datos[n], None, None))
    t = pd.DataFrame(filas)
    t.to_csv(OUT / "resumen_brazos.csv", index=False)
    print(t.to_string(index=False))

    comps = [("A2 vs A1 (principal, núcleo)", "A2", "A1", True),
             ("A2 vs A1 (universo completo)", "A2", "A1", False),
             ("A1 vs control (núcleo)", "A1", "control", True),
             ("mesa vs A2 (núcleo)", "mesa", "A2", True)]
    res = []
    for et, x, y, nuc in comps:
        if x in datos and y in datos:
            r = fisher(datos[x], datos[y], nuc)
            res.append({"comparacion": et, **r})
    pd.DataFrame(res).to_csv(OUT / "fisher.csv", index=False)
    print(pd.DataFrame(res).to_string(index=False))

    if "mesa" in datos:
        esc = []
        for b in ("A1", "A2"):
            p, lo, hi = fraccion_de_brecha(datos["control"], datos[b], datos["mesa"], a.reps)
            esc.append({"brazo": b, "fraccion_brecha": p, "ic_lo": lo, "ic_hi": hi})
        pd.DataFrame(esc).to_csv(OUT / "escalera.csv", index=False)
        print(pd.DataFrame(esc).to_string(index=False))


if __name__ == "__main__":
    main()
